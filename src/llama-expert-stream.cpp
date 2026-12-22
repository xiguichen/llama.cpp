#include "llama-expert-stream.h"

#include "llama-impl.h"
#include "llama-model.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

llama_expert_stream::llama_expert_stream(const llama_model & model, int n_slots, bool prefetch, int prefetch_cap,
        llama_context_type ctx_type) : n_slots_(n_slots) {
    GGML_ASSERT(n_slots > 0);

    layers_.resize(model.layers.size());
    pending_dep_.assign(model.layers.size(), nullptr);

    // an MTP model has trunk layers and nextn layers, and a context only runs one of them:
    // the default context runs the trunk and extracts the nextn input hidden state, the MTP
    // context runs the nextn layers (same split as llama_moe_cache and the KV cache filters)
    const bool split_nextn = model.hparams.n_layer_nextn > 0 && model.hparams.n_layer() > 0 && model.hparams.router_layer < 0;
    const bool cache_nextn = ctx_type == LLAMA_CONTEXT_TYPE_MTP;
    auto is_cached_layer = [&](size_t il) {
        return !split_nextn || ((il >= model.hparams.n_layer()) == cache_nextn);
    };

    size_t n_active = 0;
    for (size_t il = 0; il < model.layers.size(); ++il) {
        const auto & L = model.layers[il];
        if (!is_cached_layer(il)) {
            continue;
        }
        if (L.ffn_gate_exps && L.ffn_up_exps && L.ffn_down_exps) {
            GGML_ASSERT(L.ffn_gate_up_exps == nullptr && "merged gate_up experts are not supported by the expert stream");
            n_active++;
        }
    }

    ggml_init_params ip = {
        /*.mem_size   =*/ ggml_tensor_overhead() * 3 * n_active + 1024,
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_ = ggml_init(ip);
    GGML_ASSERT(ctx_ != nullptr);

    for (size_t il = 0; il < model.layers.size(); ++il) {
        const auto & L = model.layers[il];
        if (!is_cached_layer(il) || !L.ffn_gate_exps || !L.ffn_up_exps || !L.ffn_down_exps) {
            continue;
        }

        layer & st = layers_[il];
        st.active   = true;
        st.owner    = this;
        st.il       = (int) il;
        st.src[0]   = L.ffn_gate_exps;
        st.src[1]   = L.ffn_up_exps;
        st.src[2]   = L.ffn_down_exps;
        st.n_expert = L.ffn_gate_exps->ne[2];

        for (int i = 0; i < 3; ++i) {
            const ggml_tensor * s = st.src[i];
            GGML_ASSERT(s->ne[2] == st.n_expert);
            st.cache[i] = ggml_new_tensor_3d(ctx_, s->type, s->ne[0], s->ne[1], n_slots_);
            ggml_format_name(st.cache[i], "expert_stream.%s-%zu", i == 0 ? "gate" : i == 1 ? "up" : "down", il);
        }

        st.slot_of.assign(st.n_expert, -1);
        st.expert_of.assign(n_slots_, -1);
        st.last_use.assign(n_slots_, 0);
        st.pinned.assign(n_slots_, 0);
        st.loading.assign(n_slots_, 0);
        st.from_prefetch.assign(n_slots_, 0);
    }

    buf_ = ggml_backend_alloc_ctx_tensors_from_buft(ctx_, ggml_backend_cpu_buffer_type());
    if (buf_ == nullptr) {
        throw std::runtime_error("expert stream: failed to allocate the expert cache in RAM");
    }
    bytes_ = ggml_backend_buffer_get_size(buf_);

    prefetch_on_  = prefetch;
    prefetch_cap_ = prefetch_cap > 0 ? prefetch_cap : std::max(1, std::min(4, n_slots_ / 2));

    LLAMA_LOG_INFO("%s: expert cache: %d slots per layer, %zu layers, %.2f MiB in RAM, prefetch %s (cap %d per layer)\n",
            __func__, n_slots_, n_active, bytes_/1024.0/1024.0, prefetch_on_ ? "on" : "off", prefetch_cap_);

    if (prefetch_on_) {
        worker_ = std::thread(&llama_expert_stream::worker_main, this);
    }
}

llama_expert_stream::~llama_expert_stream() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_ = true;
    }
    cv_work_.notify_all();
    if (worker_.joinable()) {
        worker_.join();
    }

    if (hits_ + misses_ > 0) {
        fprintf(stderr, "%s: expert cache: %llu lookups, %llu hits, %llu misses (%.1f%% hit)\n", __func__,
                (unsigned long long) (hits_ + misses_), (unsigned long long) hits_, (unsigned long long) misses_,
                100.0 * hits_ / (hits_ + misses_));
    }
    if (pf_queued_ > 0) {
        fprintf(stderr, "%s: expert prefetch: %llu queued, %llu loaded, %llu demand lookups served by a prefetched slot\n", __func__,
                (unsigned long long) pf_queued_, (unsigned long long) pf_loaded_, (unsigned long long) pf_hits_);
    }
    ggml_backend_buffer_free(buf_);
    ggml_free(ctx_);
}

bool llama_expert_stream::has_layer(int il) const {
    return il >= 0 && il < (int) layers_.size() && layers_[il].active;
}

ggml_tensor * llama_expert_stream::gate(int il) const { return layers_[il].cache[0]; }
ggml_tensor * llama_expert_stream::up  (int il) const { return layers_[il].cache[1]; }
ggml_tensor * llama_expert_stream::down(int il) const { return layers_[il].cache[2]; }

ggml_tensor * llama_expert_stream::build_slots(ggml_context * ctx, int il, ggml_tensor * ids) {
    GGML_ASSERT(has_layer(il));
    GGML_ASSERT(ids->type == GGML_TYPE_I32);

    // the prefetch of the NEXT layer, built before this node, is a source of this node. The graph then runs it right
    // before this layer's expert matmuls, so the reads overlap with this layer's compute. If it were a source of the
    // next layer's node it would run after this layer finished, with no time to load anything.
    ggml_tensor * dep = nullptr;
    if ((size_t) il + 1 < pending_dep_.size()) {
        dep = pending_dep_[il + 1];
        pending_dep_[il + 1] = nullptr;
    }

    ggml_tensor * args[2] = { ids, dep };
    return ggml_custom_4d(ctx, GGML_TYPE_I32, ids->ne[0], ids->ne[1], 1, 1, args, dep ? 2 : 1, op, 1, &layers_[il]);
}

void llama_expert_stream::build_prefetch(ggml_context * ctx, int il, ggml_tensor * logits, int64_t n_used) {
    GGML_ASSERT(has_layer(il) && prefetch_on_);
    GGML_ASSERT(logits->type == GGML_TYPE_F32 && logits->ne[0] == layers_[il].n_expert);

    layer & st = layers_[il];
    st.n_used = n_used;

    ggml_tensor * args[1] = { logits };
    pending_dep_[il] = ggml_custom_4d(ctx, GGML_TYPE_I32, 1, 1, 1, 1, args, 1, op_prefetch, 1, &st);
}

int32_t llama_expert_stream::pick_victim(const layer & st) const {
    int32_t victim = -1;
    for (int32_t c = 0; c < n_slots_; ++c) {
        if (st.pinned[c] || st.loading[c]) {
            continue;
        }
        if (victim < 0 || st.last_use[c] < st.last_use[victim]) {
            victim = c;
        }
    }
    return victim;
}

void llama_expert_stream::map_slot(layer & st, int32_t slot, int32_t e) {
    if (st.expert_of[slot] >= 0) {
        st.slot_of[st.expert_of[slot]] = -1;
    }
    st.slot_of[e] = slot;
    st.expert_of[slot] = e;
}

void llama_expert_stream::copy_expert(const layer & st, int32_t slot, int32_t e) const {
    for (int i = 0; i < 3; ++i) {
        const ggml_tensor * src = st.src[i];
        const ggml_tensor * cache = st.cache[i];
        GGML_ASSERT(cache->nb[2] == src->nb[2]);
        std::memcpy((char *) cache->data + (size_t) slot*cache->nb[2],
                    (const char *) src->data + (size_t) e*src->nb[2], src->nb[2]);
    }
}

// runs when the graph reaches the node: slot of every (k, token) expert. A slot being loaded by the prefetch is waited
// for. A miss copies the expert into a victim slot here.
void llama_expert_stream::op(ggml_tensor * dst, int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }

    auto * st = (layer *) userdata;
    llama_expert_stream * self = st->owner;
    const ggml_tensor * ids = dst->src[0];

    const int64_t n_used = dst->ne[0];
    const int64_t n_tok  = dst->ne[1];

    std::unique_lock<std::mutex> lk(self->mu_);

    // the previous node of this layer is finished, so its slots are no longer pinned
    std::fill(st->pinned.begin(), st->pinned.end(), 0);

    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t k = 0; k < n_used; ++k) {
            const int32_t e = *(const int32_t *) ((const char *) ids->data + k*ids->nb[0] + t*ids->nb[1]);
            GGML_ASSERT(e >= 0 && e < st->n_expert);

            // wait while the expert is being loaded. The lock is released while waiting, so the slot can be taken by
            // another expert after the load finishes: look the expert up again every time
            int32_t s = st->slot_of[e];
            while (s >= 0 && st->loading[s]) {
                self->cv_done_.wait(lk);
                s = st->slot_of[e];
            }
            if (s >= 0) {
                self->hits_++;
                if (st->from_prefetch[s]) {
                    self->pf_hits_++;
                    st->from_prefetch[s] = 0;
                }
            } else {
                s = self->pick_victim(*st);
                while (s < 0 && std::find(st->loading.begin(), st->loading.end(), 1) != st->loading.end()) {
                    self->cv_done_.wait(lk);
                    s = self->pick_victim(*st);
                }
                if (s < 0) {
                    GGML_ABORT("expert stream: layer %d needs more than %d distinct experts in one batch, use a larger cache or a smaller batch",
                            st->il, self->n_slots_);
                }
                self->map_slot(*st, s, e);
                st->from_prefetch[s] = 0;
                self->copy_expert(*st, s, e);
                self->misses_++;
            }

            st->pinned[s] = 1;
            st->last_use[s] = ++self->tick_;
            *(int32_t *) ((char *) dst->data + k*dst->nb[0] + t*dst->nb[1]) = s;
        }
    }
}

// runs on the graph thread: the experts of layer st->il predicted from logits [n_expert, n_tokens]. The top n_used of
// each token are merged (best logit per expert) and queued, highest first, up to the cap. The queue entries of this
// layer from an earlier prediction are dropped, and the pins of this layer are released (its previous node is done).
void llama_expert_stream::op_prefetch(ggml_tensor * dst, int ith, int nth, void * userdata) {
    GGML_UNUSED(nth);
    if (ith != 0) {
        return;
    }

    auto * st = (layer *) userdata;
    llama_expert_stream * self = st->owner;
    const ggml_tensor * logits = dst->src[0];

    const int64_t n_expert = logits->ne[0];
    const int64_t n_tok    = logits->ne[1];
    const int64_t n_used   = st->n_used;

    std::vector<float> best(n_expert, -INFINITY);
    std::vector<char>  picked(n_expert, 0);
    std::vector<float> row(n_expert);
    std::vector<int>   idx(n_expert);
    for (int64_t t = 0; t < n_tok; ++t) {
        for (int64_t e = 0; e < n_expert; ++e) {
            row[e] = *(const float *) ((const char *) logits->data + e*logits->nb[0] + t*logits->nb[1]);
            idx[e] = (int) e;
        }
        std::partial_sort(idx.begin(), idx.begin() + n_used, idx.end(), [&](int a, int b) { return row[a] > row[b]; });
        for (int64_t k = 0; k < n_used; ++k) {
            const int e = idx[k];
            picked[e] = 1;
            best[e] = std::max(best[e], row[e]);
        }
    }

    std::vector<int> cand;
    for (int64_t e = 0; e < n_expert; ++e) {
        if (picked[e]) {
            cand.push_back((int) e);
        }
    }
    std::sort(cand.begin(), cand.end(), [&](int a, int b) { return best[a] > best[b]; });
    if ((int) cand.size() > self->prefetch_cap_) {
        cand.resize(self->prefetch_cap_);
    }

    std::lock_guard<std::mutex> lk(self->mu_);
    std::fill(st->pinned.begin(), st->pinned.end(), 0);
    self->queue_.erase(std::remove_if(self->queue_.begin(), self->queue_.end(),
            [&](const std::pair<int, int> & q) { return q.first == st->il; }), self->queue_.end());
    for (int e : cand) {
        self->queue_.emplace_back(st->il, e);
        self->pf_queued_++;
    }
    self->cv_work_.notify_one();
}

// background thread: copies queued experts into victim slots. An entry is skipped when its expert is already in a
// slot (a demand lookup got there first) or when no slot is free.
void llama_expert_stream::worker_main() {
    std::unique_lock<std::mutex> lk(mu_);
    for (;;) {
        cv_work_.wait(lk, [this] { return stop_ || !queue_.empty(); });
        if (stop_) {
            return;
        }

        const std::pair<int, int> job = queue_.front();
        queue_.pop_front();

        layer & st = layers_[job.first];
        const int32_t e = job.second;
        if (st.slot_of[e] >= 0) {
            continue;
        }
        const int32_t s = pick_victim(st);
        if (s < 0) {
            continue;
        }

        map_slot(st, s, e);
        st.from_prefetch[s] = 1;
        st.loading[s] = 1;
        // not used yet: the oldest stamp, so an unused prediction is the first victim and does not push out a used expert
        st.last_use[s] = 0;

        lk.unlock();
        copy_expert(st, s, e);
        lk.lock();

        st.loading[s] = 0;
        pf_loaded_++;
        cv_done_.notify_all();
    }
}
