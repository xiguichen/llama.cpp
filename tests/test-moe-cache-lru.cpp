#include "llama-moe-cache-lru.h"

#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <vector>

#define REQUIRE(cond) do { \
    if (!(cond)) { \
        std::fprintf(stderr, "test-moe-cache-lru: %s:%d: %s\n", __FILE__, __LINE__, #cond); \
        return false; \
    } \
} while (0)

struct harness {
    moe_cache_lru lru;
    int32_t n_layer;
    int32_t n_expert;
    int32_t n_slots;

    std::vector<moe_cache_lru::fill> fills;
    std::vector<moe_cache_lru::fill> cpu;
    std::vector<std::vector<int32_t>> slot_storage;

    harness(int32_t n_layer, int32_t n_expert, int32_t n_slots) :
            n_layer(n_layer), n_expert(n_expert), n_slots(n_slots) {
        lru.init(n_layer, n_expert, n_slots);
        slot_storage.assign(n_layer, std::vector<int32_t>(n_expert, lru.empty));
        for (int32_t il = 0; il < n_layer; ++il) {
            lru.slot_map[il] = slot_storage[il].data();
        }
    }

    bool demand(int32_t il, std::initializer_list<int32_t> ids, size_t & n_hit) {
        std::vector<int32_t> v(ids);
        const int64_t n_tokens = 1;
        const int32_t n_used   = (int32_t) v.size();
        return lru.plan(il, v.data(), v.size(), n_tokens, n_used, 0,
            [](size_t) { return (size_t) 0; }, fills, cpu, n_hit);
    }

    bool prefetch(int32_t il, std::initializer_list<int32_t> ids, int32_t n_reserve) {
        std::vector<int32_t> v(ids);
        return lru.plan_prefetch(il, v.data(), v.size(), n_reserve, fills);
    }

    bool check_invariants() const {
        int32_t n_filled = 0;
        int32_t n_pinned = 0;
        for (int32_t s = 0; s < n_slots; ++s) {
            const int32_t key = lru.key_of[s];
            if (key >= 0) {
                n_filled++;
                const int32_t l = lru.key_layer(key);
                const int32_t e = lru.key_expert(key);
                REQUIRE(l >= 0 && l < n_layer);
                REQUIRE(e >= 0 && e < n_expert);
                REQUIRE(lru.slot_map[l][e] == s);
            }
            if (lru.pinned[s]) {
                n_pinned++;
            }
            REQUIRE(!lru.cold[s] || key >= 0);
        }
        REQUIRE(n_filled == lru.n_filled);
        REQUIRE(n_pinned == lru.n_pinned);

        for (int32_t l = 0; l < n_layer; ++l) {
            REQUIRE(lru.slot_map[l] != nullptr);
            for (int32_t e = 0; e < n_expert; ++e) {
                const int32_t s = lru.slot_map[l][e];
                REQUIRE(s >= 0 && s < n_slots + 1); // n_slots marks an expert that is not cached
                if (s < n_slots) {
                    REQUIRE(lru.key_of[s] == lru.make_key(l, e));
                }
            }
        }
        return true;
    }

    int32_t slot(int32_t il, int32_t e) const {
        return lru.slot_map[il][e];
    }
};

static bool test_basic() {
    harness h(2, 8, 4);
    size_t hit = 0;

    REQUIRE(h.demand(0, {0, 1, 2, 3}, hit));
    REQUIRE(hit == 0);
    REQUIRE(h.fills.size() == 4);

    REQUIRE(h.demand(0, {0, 1, 2, 3}, hit));
    REQUIRE(hit == 4);
    REQUIRE(h.fills.empty());

    REQUIRE(h.demand(0, {4, 5, 6, 7}, hit));
    REQUIRE(hit == 0);
    REQUIRE(h.fills.size() == 4);
    REQUIRE(h.lru.n_filled == 4);
    REQUIRE(h.check_invariants());
    return true;
}

static bool test_hot_policies() {
    size_t hit = 0;
    for (bool hot : { false, true }) {
        harness h(1, 4, 3);
        h.lru.favor_hot = hot;
        for (int e : { 0, 0, 0, 2, 2, 1, 2, 3 }) {
            REQUIRE(h.demand(0, {e}, hit));
        }
        // Expert 0 (class 1, age 5) competes with expert 1 (class 0, age 2).
        REQUIRE(h.slot_storage[0][hot ? 1 : 0] == h.lru.empty);
        REQUIRE(h.check_invariants());
    }
    moe_cache_prefetch_ctl ctl;
    for (int i = 1; i <= 8; ++i) {
        REQUIRE(ctl.guard_hot() == (i != 8));
    }
    ctl.precision = moe_cache_prefetch_ctl::grow_at;
    REQUIRE(!ctl.guard_hot());
    harness h(2, 4, 2);
    for (int i = 0; i < 3; ++i) {
        REQUIRE(h.demand(1, {0}, hit));
    }
    REQUIRE(h.demand(0, {0}, hit));
    const int32_t predicted = 1;
    REQUIRE(h.lru.plan_prefetch(1, &predicted, 1, 1, h.fills, true));
    REQUIRE(h.fills.empty() && h.lru.n_pinned == 0);
    REQUIRE(h.demand(1, {0}, hit) && hit == 1);
    REQUIRE(h.demand(0, {0}, hit));
    REQUIRE(h.prefetch(1, {1}, 1) && h.fills.size() == 1);
    REQUIRE(h.demand(1, {1}, hit) && hit == 1);
    REQUIRE(h.check_invariants());
    return true;
}

static bool test_prefetch() {
    harness h(2, 8, 8);
    size_t hit = 0;

    REQUIRE(h.demand(0, {0, 1, 2, 3}, hit));
    REQUIRE(hit == 0);

    // the prediction of layer 1 takes two slots that the active layer does not use
    REQUIRE(h.prefetch(1, {0, 1}, 2));
    REQUIRE(h.fills.size() == 2);
    REQUIRE(h.lru.n_pinned == 2);

    // the demand of layer 1 finds both experts, without an upload
    REQUIRE(h.demand(1, {0, 1}, hit));
    REQUIRE(hit == 2);
    REQUIRE(h.fills.empty());
    REQUIRE(h.lru.n_pinned == 0);
    REQUIRE(h.check_invariants());

    // a wrong prediction is cold: the next demand evicts it before used experts
    REQUIRE(h.prefetch(1, {2, 3}, 2));
    REQUIRE(h.fills.size() == 2);
    const int32_t s2 = h.slot(1, 2);
    const int32_t s3 = h.slot(1, 3);
    REQUIRE(h.lru.cold[s2]);
    REQUIRE(h.lru.cold[s3]);

    REQUIRE(h.demand(1, {4, 5, 6, 7}, hit));
    REQUIRE(hit == 0);
    REQUIRE(h.fills.size() == 4);
    bool used2 = false;
    bool used3 = false;
    for (const auto & f : h.fills) {
        used2 = used2 || f.slot == s2;
        used3 = used3 || f.slot == s3;
    }
    REQUIRE(used2);
    REQUIRE(used3);
    REQUIRE(h.check_invariants());
    return true;
}

static bool test_reserve() {
    harness h(2, 8, 8);

    // no active layer: the prediction may pin at most n_slots - n_reserve slots
    REQUIRE(h.prefetch(0, {0, 1, 2, 3, 4, 5, 6, 7}, 6));
    REQUIRE(h.fills.size() == 2);
    REQUIRE(h.lru.n_pinned == 2);
    REQUIRE(h.check_invariants());

    // a demand of 6 experts still has enough slots
    size_t hit = 0;
    REQUIRE(h.demand(1, {0, 1, 2, 3, 4, 5}, hit));
    REQUIRE(hit + h.fills.size() == 6);
    REQUIRE(h.check_invariants());
    return true;
}

static bool test_active_layer() {
    harness h(3, 8, 8);
    size_t hit = 0;

    REQUIRE(h.demand(0, {0, 1, 2, 3, 4}, hit));
    int32_t before[5];
    for (int32_t e = 0; e < 5; ++e) {
        before[e] = h.slot(0, e);
    }

    // the active layer's slots must not be evicted by a prediction
    REQUIRE(h.prefetch(1, {0, 1, 2, 3}, 2));
    for (int32_t e = 0; e < 5; ++e) {
        REQUIRE(h.slot(0, e) == before[e]);
    }
    REQUIRE(h.check_invariants());
    return true;
}

static bool test_pins_across_layers() {
    harness h(3, 8, 8);
    size_t hit = 0;

    REQUIRE(h.demand(0, {0, 1}, hit));
    REQUIRE(h.prefetch(1, {0, 1}, 2));
    const int32_t p0 = h.slot(1, 0);
    const int32_t p1 = h.slot(1, 1);

    // another layer plans while the prediction is in flight
    REQUIRE(h.demand(2, {2, 3, 4, 5}, hit));
    REQUIRE(h.slot(1, 0) == p0);
    REQUIRE(h.slot(1, 1) == p1);
    REQUIRE(h.check_invariants());
    return true;
}

static bool test_one_prediction_per_layer() {
    harness h(2, 8, 8);
    size_t hit = 0;

    REQUIRE(h.demand(0, {0}, hit));
    REQUIRE(h.prefetch(1, {1}, 2));
    REQUIRE(h.fills.size() == 1);

    // a second prediction before the demand of layer 1 is ignored
    REQUIRE(!h.prefetch(1, {2}, 2));
    REQUIRE(h.fills.empty());

    REQUIRE(h.demand(1, {1}, hit));
    REQUIRE(hit == 1);

    // after the demand, the layer can be predicted again
    REQUIRE(h.prefetch(1, {2}, 2));
    REQUIRE(h.fills.size() == 1);
    REQUIRE(h.check_invariants());
    return true;
}

static bool test_predict_topk() {
    // 2 tokens x 4 experts: token 0 predicts {0, 2}, token 1 predicts {1, 3}
    const float logits[8] = { 0.9f, 0.1f, 0.8f, 0.2f,  0.1f, 0.9f, 0.2f, 0.8f };
    std::vector<int32_t> out;
    moe_cache_predict_topk(logits, 4, 2, 2, 4, out);
    REQUIRE((out == std::vector<int32_t>{ 0, 2, 1, 3 }));

    // the cap is a hard limit, in token order
    moe_cache_predict_topk(logits, 4, 2, 2, 3, out);
    REQUIRE((out == std::vector<int32_t>{ 0, 2, 1 }));

    // one read-ahead per expert, even when both tokens predict it
    const float same[8] = { 0.9f, 0.1f, 0.2f, 0.3f,  0.9f, 0.1f, 0.2f, 0.3f };
    moe_cache_predict_topk(same, 4, 2, 2, 4, out);
    REQUIRE((out == std::vector<int32_t>{ 0, 3 }));

    // ties go to the lower expert id, so the plan is deterministic
    const float ties[4] = { 1.0f, 1.0f, 1.0f, 1.0f };
    moe_cache_predict_topk(ties, 4, 1, 2, 2, out);
    REQUIRE((out == std::vector<int32_t>{ 0, 1 }));

    // n_used above n_expert clamps, and bad input is empty rather than a crash
    moe_cache_predict_topk(ties, 4, 1, 8, 8, out);
    REQUIRE(out.size() == 4);
    moe_cache_predict_topk(nullptr, 4, 1, 2, 2, out);
    REQUIRE(out.empty());
    return true;
}

static bool test_count_used() {
    const int32_t ids[6] = { 3, 5, 7,  5, 9, -1 };
    REQUIRE(moe_cache_count_used({ 5, 9, 11 }, ids, 6) == 2);
    REQUIRE(moe_cache_count_used({}, ids, 6) == 0);
    REQUIRE(moe_cache_count_used({ -1 }, ids, 6) == 0);
    REQUIRE(moe_cache_count_used({ 5 }, nullptr, 0) == 0);
    return true;
}

static bool test_prefetch_ctl() {
    // starts at the start value, bounded by the ceiling
    moe_cache_prefetch_ctl c;
    REQUIRE(c.current(4, 16) == 4);
    moe_cache_prefetch_ctl small;
    REQUIRE(small.current(4, 2) == 2);

    // read-aheads that are all used grow the cap up to the ceiling, never beyond
    for (int i = 0; i < 40; ++i) {
        c.observe(4, 4, 16);
    }
    REQUIRE(c.current(4, 16) == 16);

    // read-aheads that are never used shrink it to 1, never below
    for (int i = 0; i < 80; ++i) {
        c.observe(4, 0, 16);
    }
    REQUIRE(c.current(4, 16) == 1);

    // a precision between the thresholds holds the cap
    moe_cache_prefetch_ctl mid;
    mid.current(4, 16);
    for (int i = 0; i < 80; ++i) {
        mid.observe(10, 4, 16);
    }
    REQUIRE(mid.current(4, 16) == 4);

    // nothing read is no observation; a lower ceiling clamps the current cap
    const float before = mid.precision;
    mid.observe(0, 0, 16);
    REQUIRE(mid.precision == before);
    REQUIRE(mid.current(4, 2) == 2);
    return true;
}

static bool test_random() {
    harness h(4, 16, 8);
    uint32_t seed = 12345;
    auto rnd = [&]() {
        seed = seed*1664525u + 1013904223u;
        return seed >> 8;
    };

    for (int step = 0; step < 2000; ++step) {
        const int32_t il = (int32_t) (rnd() % 4);
        if (rnd() % 3 == 0) {
            std::vector<int32_t> pred;
            const int n = (int) (rnd() % 4);
            for (int i = 0; i < n; ++i) {
                pred.push_back((int32_t) (rnd() % 16));
            }
            h.lru.plan_prefetch(il, pred.data(), pred.size(), 6, h.fills);
        } else {
            std::vector<int32_t> ids;
            const int n = 1 + (int) (rnd() % 6);
            while ((int) ids.size() < n) {
                const int32_t e = (int32_t) (rnd() % 16);
                bool dup = false;
                for (int32_t x : ids) {
                    dup = dup || x == e;
                }
                if (!dup) {
                    ids.push_back(e);
                }
            }
            size_t hit = 0;
            REQUIRE(h.lru.plan(il, ids.data(), ids.size(), 1, (int32_t) ids.size(), 0,
                [](size_t) { return (size_t) 0; }, h.fills, h.cpu, hit));
            REQUIRE(hit + h.fills.size() == ids.size());
        }
        REQUIRE(h.check_invariants());
    }
    return true;
}

int main() {
    const bool ok =
        test_basic() &&
        test_hot_policies() &&
        test_prefetch() &&
        test_reserve() &&
        test_active_layer() &&
        test_pins_across_layers() &&
        test_one_prediction_per_layer() &&
        test_predict_topk() &&
        test_count_used() &&
        test_prefetch_ctl() &&
        test_random();

    if (!ok) {
        return 1;
    }
    std::printf("test-moe-cache-lru: all tests OK\n");
    return 0;
}
