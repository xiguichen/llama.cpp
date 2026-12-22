// CPU expert slot cache for MoE layers (fork: iOS expert streaming, see docs/fork/HANDOFF.md).
//
// Each MoE layer gets n_slots copies of its routed experts (gate, up, down) in host RAM. The expert weights in the
// model file stay where they are (mmap). A graph node computes, for the router's selected experts of a layer, the
// slot each one occupies. An expert that is not in the cache is copied into a victim slot when that node runs.
//
// Prefetch (step 2): while layer l computes, a graph node predicts layer l+1's experts from layer l's router input
// (layer l+1's router applied to it). The predicted experts are queued for a background thread, which copies them into
// victim slots of layer l+1. The demand node of layer l+1 waits for a slot that is still loading, and copies on a miss.
//
// Slots used by the current demand node are pinned and never evicted. Slots being loaded are never evicted.
// Constraint: a batch needs at most n_slots distinct experts of one layer (pinned slots cannot be evicted).
// --no-expert-prefetch turns the background prefetch off (demand fill only), for A/B tests.

#pragma once

#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <condition_variable>
#include <cstdint>
#include <deque>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

struct llama_model;

class llama_expert_stream {
public:
    llama_expert_stream(const llama_model & model, int n_slots, bool prefetch, int prefetch_cap,
            llama_context_type ctx_type = LLAMA_CONTEXT_TYPE_DEFAULT);
    ~llama_expert_stream();

    llama_expert_stream(const llama_expert_stream &) = delete;
    llama_expert_stream & operator=(const llama_expert_stream &) = delete;

    bool has_layer(int il) const;
    bool prefetch_enabled() const { return prefetch_on_; }

    // the cache tensors of layer il: same type and shape as the expert tensors, with n_slots instead of n_expert
    ggml_tensor * gate(int il) const;
    ggml_tensor * up  (int il) const;
    ggml_tensor * down(int il) const;

    // graph: the slots, int32 [n_expert_used, n_tokens], of the experts in selected_experts [n_expert_used, n_tokens].
    // The node waits for the prefetch of this layer (if any) and fills the cache on a miss when it runs.
    ggml_tensor * build_slots(ggml_context * ctx, int il, ggml_tensor * selected_experts);

    // graph: predict layer il's experts. logits is [n_expert, n_tokens] = router of layer il applied to the router
    // input of the layer before. The node queues the top n_used experts of each token for a background copy.
    // Call before build_slots(il). Requires prefetch_enabled().
    void build_prefetch(ggml_context * ctx, int il, ggml_tensor * logits, int64_t n_used);

    // the cache size in bytes (gate, up and down of every cached layer)
    size_t size_bytes() const { return bytes_; }

    // counters over all layers: one per (token, expert) lookup
    uint64_t hits()   const { return hits_; }
    uint64_t misses() const { return misses_; }
    // prefetch: experts queued, copied by the background thread, and demand lookups served by a prefetched slot
    uint64_t prefetch_queued() const { return pf_queued_; }
    uint64_t prefetch_loaded() const { return pf_loaded_; }
    uint64_t prefetch_hits()   const { return pf_hits_; }

private:
    struct layer {
        bool                  active = false;
        const ggml_tensor *   src[3] = { nullptr, nullptr, nullptr }; // gate, up, down in the model
        ggml_tensor *         cache[3] = { nullptr, nullptr, nullptr };
        int64_t               n_expert = 0;
        int64_t               n_used = 0;           // set by build_prefetch
        std::vector<int32_t>  slot_of;      // expert -> slot, -1
        std::vector<int32_t>  expert_of;    // slot -> expert, -1
        std::vector<uint64_t> last_use;     // slot -> tick of its last use
        std::vector<char>     pinned;       // slot -> used by the current demand node
        std::vector<char>     loading;      // slot -> being copied by the background thread
        std::vector<char>     from_prefetch;// slot -> filled by the prefetch and not used by a demand lookup yet
        llama_expert_stream * owner = nullptr;
        int                   il    = -1;
    };

    static void op(ggml_tensor * dst, int ith, int nth, void * userdata);
    static void op_prefetch(ggml_tensor * dst, int ith, int nth, void * userdata);

    // the lock mu_ must be held by the caller for the following
    int32_t pick_victim(const layer & st) const;    // LRU slot that is not pinned and not loading, -1 if none
    void    map_slot(layer & st, int32_t slot, int32_t e);
    void    copy_expert(const layer & st, int32_t slot, int32_t e) const;

    void worker_main();

    int n_slots_;
    int prefetch_cap_ = 1;   // max experts queued per layer and token batch
    bool prefetch_on_ = false;
    std::vector<layer> layers_;
    std::vector<ggml_tensor *> pending_dep_; // prefetch node of layer il, consumed by build_slots(il - 1)
    ggml_context * ctx_ = nullptr;
    ggml_backend_buffer_t buf_ = nullptr;
    size_t bytes_ = 0;

    std::mutex mu_;
    std::condition_variable cv_work_;   // queue not empty, or stop
    std::condition_variable cv_done_;   // a slot finished loading
    std::deque<std::pair<int, int>> queue_; // (layer, expert) waiting for the background copy
    bool stop_ = false;
    std::thread worker_;

    uint64_t tick_ = 0;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t pf_queued_ = 0;
    uint64_t pf_loaded_ = 0;
    uint64_t pf_hits_ = 0;
};
