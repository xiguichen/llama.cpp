// LRU/CRF slot map of the MoE cache, split out so that it can be tested without a device.
// See docs/fork/ios-metal-moe-cache.md.

#pragma once

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <numeric>
#include <vector>

// The experts a token is predicted to use: the n_used highest router logits of each token, merged over the
// tokens of the ubatch (one read-ahead per expert), capped at cap. Ties go to the lower expert id.
inline void moe_cache_predict_topk(const float * logits, int64_t n_expert, int64_t n_tokens, int32_t n_used, int32_t cap,
        std::vector<int32_t> & out) {
    out.clear();
    if (logits == nullptr || n_expert <= 0 || n_tokens <= 0 || n_used <= 0 || cap <= 0) {
        return;
    }
    std::vector<int32_t> idx((size_t) n_expert);
    const int32_t k = std::min<int32_t>(n_used, (int32_t) n_expert);
    for (int64_t t = 0; t < n_tokens && (int32_t) out.size() < cap; ++t) {
        const float * row = logits + t*n_expert;
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [row](int32_t a, int32_t b) {
            return row[a] != row[b] ? row[a] > row[b] : a < b;
        });
        for (int32_t i = 0; i < k && (int32_t) out.size() < cap; ++i) {
            if (std::find(out.begin(), out.end(), idx[i]) == out.end()) {
                out.push_back(idx[i]);
            }
        }
    }
}

// The distinct experts of read that the demand plan then selected: ids holds the selected experts of the ubatch,
// negative ids are ignored.
inline size_t moe_cache_count_used(const std::vector<int32_t> & read, const int32_t * ids, size_t n_ids) {
    size_t n = 0;
    for (int32_t e : read) {
        if (e >= 0 && ids != nullptr && std::find(ids, ids + n_ids, e) != ids + n_ids) {
            n++;
        }
    }
    return n;
}

// Read-ahead cap of one layer, adapted to its precision: the share of the experts read ahead for the layer that its
// demand plan then selected, as an EWMA over the read-aheads that read at least one expert.
// The cap starts at min(start, ceiling), grows by one while the precision is at least grow_at, shrinks by one while it is
// below shrink_at, and stays within [1, ceiling]. A read-ahead that finds every predicted expert cached reads nothing and
// is not an observation.
struct moe_cache_prefetch_ctl {
    static constexpr float alpha     = 0.125f;
    static constexpr float grow_at   = 0.6f;
    static constexpr float shrink_at = 0.3f;

    float   precision = 0.5f;
    uint32_t guarded_rounds = 0;

    bool guard_hot() {
        // Allow probes so that a layer with only hot victims can recover its precision.
        return precision < grow_at && (++guarded_rounds % 8 != 0);
    }
    int32_t cap       = 0; // 0 until the first current()

    int32_t current(int32_t start, int32_t ceiling) {
        ceiling = std::max<int32_t>(ceiling, 1);
        if (cap <= 0) {
            cap = std::clamp<int32_t>(start, 1, ceiling);
        }
        cap = std::clamp<int32_t>(cap, 1, ceiling);
        return cap;
    }

    void observe(size_t n_read, size_t n_used, int32_t ceiling) {
        if (n_read == 0 || cap <= 0) {
            return;
        }
        const float p = (float) std::min(n_used, n_read) / (float) n_read;
        precision += alpha*(p - precision);
        if (precision >= grow_at) {
            cap++;
        } else if (precision < shrink_at) {
            cap--;
        }
        cap = std::clamp<int32_t>(cap, 1, std::max<int32_t>(ceiling, 1));
    }
};

// ClassLRU: one LRU list per frequency class, over the experts of a group of layers
// slot_map[il][e] is the slot of expert e of layer il, n_slots or later if not cached, the host slot map tensor
// CRF (combined recency and frequency) = uses of an expert, decayed with a half-life of N tokens, retained across evictions
// class = floor(log2(CRF)), at most n_class - 1; each slot is in the LRU list of the class, as of its last use
// victim: an empty slot, or the least recently used slot of each list not in the current plan() with the max age/2^class
struct moe_cache_lru {
    static constexpr int   n_class  = 8; // floor(log2(1/(1 - 2^(-1/crf_half_life)))) = 7, class of CRF_max for half-life of 128
    static constexpr float crf_half_life = 128.0f; // tokens

    int32_t n_expert = 0;
    int32_t n_slots  = 0;
    bool favor_hot = false;
    int32_t empty    = 0; // slot of the experts that are not cached

    // [n_layer] data of the slot maps, the experts at slot n_slots or later are not cached
    // the experts computed on the CPU read zero slots after the cached ones on the device
    std::vector<int32_t *> slot_map;
    std::vector<int32_t>   key_of;   // [n_slots] key of the expert in the slot, -1 if empty

    // one LRU list per class, the head is the least recently used end
    std::vector<int32_t> prev;    // [n_slots] -1 at the ends
    std::vector<int32_t> next;    // [n_slots]
    int32_t head[n_class];
    int32_t tail[n_class];
    std::vector<int8_t>  list_of; // [n_slots] class list of the slot
    int32_t n_filled = 0;         // slots that hold an expert

    std::vector<float>   crf;      // [n_layer*n_expert]
    std::vector<int64_t> last_use; // [n_layer*n_expert] layer clock at the last use, -1 if not used
    std::vector<int64_t> clock;    // [n_layer] tokens seen by the layer (as added by plan() for each ubatch)

    std::vector<uint32_t> seen; // [n_expert] seen[e] == seen_gen if expert e is selected by the current plan()
    uint32_t seen_gen = 0;
    std::vector<int32_t> uniq;  // the distinct selected experts
    std::vector<int32_t> misses;
    std::vector<uint64_t> token_zero; // [n_tokens] zero slots used by each token

    // prefetch state: a predicted expert stays pinned until the next plan() of its layer, so neither a demand plan()
    // nor another prediction evicts it. active_layer is the layer plan() last filled: the graph still uses its slots.
    std::vector<char> pinned;           // [n_slots] a prediction holds the slot
    std::vector<char> cold;             // [n_slots] filled by a prediction and not used yet
    std::vector<char> prefetch_pending; // [n_layer] a prediction waits for the demand plan() of its layer
    int32_t n_pinned     = 0;
    int32_t active_layer = -1;

    void init(int32_t n_layer, int32_t n_expert, int32_t n_slots) {
        GGML_ASSERT(n_class == (int) std::log2(1.0f/(1.0f - std::exp2(-1.0f/crf_half_life))) + 1);
        this->n_expert = n_expert;
        this->n_slots  = n_slots;
        this->empty    = n_slots;
        slot_map.assign(n_layer, nullptr);
        key_of.assign(n_slots, -1);
        prev.resize(n_slots);
        next.resize(n_slots);
        for (int32_t s = 0; s < n_slots; ++s) {
            prev[s] = s - 1;
            next[s] = s + 1 < n_slots ? s + 1 : -1;
        }
        for (int c = 0; c < n_class; ++c) {
            head[c] = -1;
            tail[c] = -1;
        }
        head[0] = 0;
        tail[0] = n_slots - 1;
        list_of.assign(n_slots, 0);
        crf.assign((size_t) n_layer*n_expert, 0.0f);
        last_use.assign((size_t) n_layer*n_expert, -1);
        clock.assign(n_layer, 0);
        seen.assign(n_expert, 0);
        pinned.assign(n_slots, 0);
        cold.assign(n_slots, 0);
        prefetch_pending.assign(n_layer, 0);
        n_pinned     = 0;
        active_layer = -1;
    }

    void pin(int32_t s) {
        if (!pinned[s]) {
            pinned[s] = 1;
            n_pinned++;
        }
    }

    // remove slot s from the list of its class
    void unlink(int32_t s) {
        const int from = list_of[s];
        if (prev[s] >= 0) {
            next[prev[s]] = next[s];
        } else {
            head[from] = next[s];
        }
        if (next[s] >= 0) {
            prev[next[s]] = prev[s];
        } else {
            tail[from] = prev[s];
        }
    }

    // move slot s to the most recently used end of list c
    void move(int32_t s, int c) {
        if (list_of[s] == c && s == tail[c]) {
            return;
        }
        unlink(s);

        prev[s] = tail[c];
        next[s] = -1;
        if (tail[c] >= 0) {
            next[tail[c]] = s;
        } else {
            head[c] = s;
        }
        tail[c] = s;
        list_of[s] = c;
    }

    // move slot s to the least recently used end of list c
    void move_front(int32_t s, int c) {
        if (list_of[s] == c && s == head[c]) {
            return;
        }
        unlink(s);

        next[s] = head[c];
        prev[s] = -1;
        if (head[c] >= 0) {
            prev[head[c]] = s;
        } else {
            tail[c] = s;
        }
        head[c] = s;
        list_of[s] = c;
    }

    // key = index of an expert of a layer in crf and last_use
    int32_t make_key(int32_t il, int32_t e) const { return il*n_expert + e; }
    int32_t key_layer (int32_t key) const { return key / n_expert; }
    int32_t key_expert(int32_t key) const { return key % n_expert; }

    // for a key after use(): its CRF is >= 1, so log2 is >= 0 and the cast is the floor
    int class_of(int32_t key) const {
        return std::min(n_class - 1, (int) std::log2(crf[key]));
    }

    // the CRF of a key, decayed by the time since its last use
    float decayed_crf(int32_t il, int32_t key) const {
        return crf[key]*std::exp2(-(clock[il] - last_use[key])/crf_half_life);
    }

    // an unused key gets 1 because crf[key] is 0 prior to first use
    void use(int32_t il, int32_t key) {
        crf[key]      = decayed_crf(il, key) + 1.0f;
        last_use[key] = clock[il];
    }

    // the experts selected by this plan() must not be evicted, nor the slots this plan() filled already
    bool is_selected(int32_t il, int32_t key) const {
        if (key < 0) {
            return false; // unused slot
        }
        if (key_layer(key) != il) {
            return false; // seen is per expert index, an expert of another layer can have the same index
        }
        return seen[key_expert(key)] == seen_gen;
    }

    // the experts selected by the active layer must not be evicted by a prediction
    bool is_active_selected(int32_t key) const {
        return key >= 0 && key_layer(key) == active_layer && seen[key_expert(key)] == seen_gen;
    }

    // the least recently used slot of list c that this plan() may evict, -1 if none
    // protect_active: the slots of the last demand plan() are still read by the graph
    int32_t candidate(int c, int32_t il, bool protect_active) const {
        for (int32_t s = head[c]; s >= 0; s = next[s]) {
            if (pinned[s]) {
                continue;
            }
            const int32_t key = key_of[s];
            if (is_selected(il, key) || (protect_active && is_active_selected(key))) {
                continue;
            }
            return s;
        }
        return -1;
    }

    // a slot filled by a prediction that its layer did not use is the first to go
    int32_t cold_victim(int32_t il, bool protect_active) const {
        for (int32_t s = 0; s < n_slots; ++s) {
            if (!cold[s] || pinned[s]) {
                continue;
            }
            const int32_t key = key_of[s];
            if (is_selected(il, key) || (protect_active && is_active_selected(key))) {
                continue;
            }
            return s;
        }
        return -1;
    }

    int32_t victim(int32_t il, bool protect_active, bool must_find) const {
        {
            const int32_t s = cold_victim(il, protect_active);
            if (s >= 0) {
                return s;
            }
        }
        int32_t res = -1;
        double res_score = -1.0;
        for (int c = 0; c < n_class; ++c) {
            const int32_t s = candidate(c, il, protect_active);
            if (s < 0) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key < 0) {
                return s; // unused slot
            }
            const int64_t age   = clock[key_layer(key)] - last_use[key];
            // Extra half bit of protection per class, without pow() in the victim loop.
            const double score = favor_hot
                ? std::ldexp((double) age, -(3*c/2)) * (c % 2 ? 0.7071067811865476 : 1.0)
                : std::ldexp((double) age, -c);
            if (score > res_score) {
                res       = s;
                res_score = score;
            }
        }
        if (res < 0 && must_find) {
            GGML_ABORT("no MoE cache victim");
        }
        return res;
    }

    struct fill {
        int32_t expert;
        int32_t slot;
    };

    // the demand plan() of layer il takes over the slots reserved for it by plan_prefetch()
    // the caller waits for the fills of layer il before this call, so no fill is in flight
    void release_prefetch(int32_t il) {
        if (il < 0 || il >= (int32_t) prefetch_pending.size() || !prefetch_pending[il]) {
            return;
        }
        prefetch_pending[il] = 0;
        for (int32_t s = 0; s < n_slots; ++s) {
            if (!pinned[s]) {
                continue;
            }
            const int32_t key = key_of[s];
            if (key >= 0 && key_layer(key) == il) {
                pinned[s] = 0;
                n_pinned--;
            }
        }
    }

    // give a slot to each expert selected by ids (n_tokens tokens) in layer il
    // n_cpu(n) of the n misses are left to the CPU and read a zero slot on the device, they are not cached
    // a zero slot is used at most once per token, a miss that does not get one is cached instead
    // returns false if the ids select more distinct experts than there are slots
    template <typename F>
    bool plan(int32_t il, const int32_t * ids, size_t n_ids, int64_t n_tokens, int32_t n_used, int32_t n_zero, F && n_cpu,
            std::vector<fill> & fills, std::vector<fill> & cpu, size_t & n_hit) {
        fills.clear();
        cpu.clear();
        n_hit = 0;

        if (++seen_gen == 0) {
            std::fill(seen.begin(), seen.end(), 0);
            seen_gen = 1;
        }
        uniq.clear();
        for (size_t i = 0; i < n_ids; ++i) {
            GGML_ASSERT(ids[i] >= 0 && ids[i] < n_expert);
            if (seen[ids[i]] != seen_gen) {
                seen[ids[i]] = seen_gen;
                uniq.push_back(ids[i]);
            }
        }
        if (uniq.size() > (size_t) n_slots) {
            return false;
        }

        // the predicted slots are now demand slots, protected by seen instead of pinned
        release_prefetch(il);

        int32_t * slots = slot_map[il];

        // update the CRF of all selected experts and promote hits before choosing victims for misses
        misses.clear();
        for (int32_t e : uniq) {
            const int32_t key = make_key(il, e);
            use(il, key);
            if (slots[e] < n_slots) {
                cold[slots[e]] = 0;
                move(slots[e], class_of(key));
                n_hit++;
            } else {
                misses.push_back(e);
            }
        }

        // the misses with the lowest CRF are left to the CPU, a miss that keeps being used gains CRF and enters the cache
        // all misses are used at the same clock, so their CRF compare without decay
        const size_t n_c = std::min(n_cpu(misses.size()), misses.size());
        if (n_c > 0) {
            std::sort(misses.begin(), misses.end(), [&](int32_t a, int32_t b) {
                const float crf_a = crf[make_key(il, a)];
                const float crf_b = crf[make_key(il, b)];
                return crf_a != crf_b ? crf_a < crf_b : a < b;
            });
            GGML_ASSERT((size_t) n_tokens*n_used == n_ids);
            token_zero.assign(n_tokens, 0);
            size_t n_keep = n_c;
            for (size_t i = 0; i < n_keep; ) {
                const int32_t e = misses[i];
                uint64_t used = 0;
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            used |= token_zero[it];
                        }
                    }
                }
                int32_t z = 0;
                while (z < 64 && (used >> z & 1)) {
                    z++;
                }
                if (z >= n_zero) {
                    std::swap(misses[i], misses[--n_keep]);
                    continue;
                }
                for (int64_t it = 0; it < n_tokens; ++it) {
                    for (int32_t k = 0; k < n_used; ++k) {
                        if (ids[it*n_used + k] == e) {
                            token_zero[it] |= 1ull << z;
                        }
                    }
                }
                slots[e] = n_slots + z;
                cpu.push_back({ e, n_slots + z });
                i++;
            }
            misses.erase(misses.begin(), misses.begin() + n_keep);
        }

        // fill the misses in expert order: victim() takes unused slots, and slots filled by one plan(), in list order,
        // so consecutive experts often get consecutive slots and one upload
        std::sort(misses.begin(), misses.end());
        for (int32_t e : misses) {
            const int32_t s = victim(il, false, true);
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            const int32_t key = make_key(il, e);
            key_of[s] = key;
            slots[e]  = s;
            cold[s]   = 0;
            move(s, class_of(key));
            fills.push_back({ e, s });
        }
        clock[il] += n_tokens;
        active_layer = il;
        return true;
    }

    // reserve slots for the predicted experts of layer il before the graph selects them
    // call after the demand plan() of the previous layer and before the demand plan() of il
    // n_reserve slots stay free for the next demand plan(), so that it can always make progress
    // a prediction does not update the CRF: it is not a use, and a wrong prediction is evicted first
    // returns false if layer il already has a prediction, or if it is not a cached layer
    bool plan_prefetch(int32_t il, const int32_t * experts, size_t n_experts, int32_t n_reserve, std::vector<fill> & fills,
            bool guard_hot = false) {
        fills.clear();
        if (il < 0 || il >= (int32_t) prefetch_pending.size() || prefetch_pending[il] || slot_map[il] == nullptr) {
            return false;
        }
        prefetch_pending[il] = 1;
        int32_t * slots = slot_map[il];
        for (size_t i = 0; i < n_experts; ++i) {
            const int32_t e = experts[i];
            if (e < 0 || e >= n_expert) {
                continue;
            }
            int32_t s = slots[e];
            if (s < n_slots) {
                if (!pinned[s]) {
                    // keep a cached prediction in place until the demand plan(), within the same reservation
                    if (n_pinned + std::max(n_reserve, 0) >= n_slots) {
                        break;
                    }
                    pin(s);
                }
                continue;
            }
            if (n_pinned + std::max(n_reserve, 0) >= n_slots) {
                break;
            }
            s = victim(-1, true, false);
            if (s < 0) {
                break;
            }
            const int32_t key = key_of[s];
            if (guard_hot && key >= 0 && !cold[s] && decayed_crf(key_layer(key), key) >= 2.0f) {
                break;
            }
            if (key_of[s] >= 0) {
                slot_map[key_layer(key_of[s])][key_expert(key_of[s])] = empty;
            } else {
                n_filled++;
            }
            key_of[s] = make_key(il, e);
            slots[e]  = s;
            cold[s]   = 1;
            move_front(s, 0);
            pin(s);
            fills.push_back({ e, s });
        }
        return true;
    }
};
