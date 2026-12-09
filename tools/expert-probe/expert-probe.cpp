// expert-probe: how well does layer l's router input predict layer l+1's routed experts?
//
// Pipeline prefetch needs this: while layer l computes, the experts of layer l+1 are read ahead.
// The prediction is layer l+1's router applied to layer l's router input (the approximation Strata uses).
// This tool runs one prompt, captures the router input and the actual top-k of every MoE layer through the
// eval callback, and reports how often the prediction names the experts that were really selected.
// Fork-only diagnostic (iOS expert prefetch, step 1).

#include "common.h"
#include "llama.h"
#include "ggml.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <vector>

struct probe_state {
    std::map<int, std::vector<float>>   x;     // layer -> router input [n_tok][n_embd]
    std::map<int, std::vector<int32_t>> topk;  // layer -> actual selected experts [n_tok][n_used]
    std::map<int, std::vector<float>>   gate;  // layer -> router weights [n_expert][n_embd]
    int64_t n_tok = 0, n_embd = 0, n_expert = 0, n_used = 0;
};

static bool probe_cb(struct ggml_tensor * t, bool ask, void * ud) {
    auto * st = (probe_state *) ud;
    const char * name = ggml_get_name(t);

    int il = -1;
    if (std::sscanf(name, "ffn_moe_logits-%d", &il) == 1 && std::strncmp(name, "ffn_moe_logits-", 15) == 0) {
        if (ask) {
            return true;
        }
        ggml_tensor * w = t->src[0];
        ggml_tensor * x = t->src[1];
        if (w == nullptr || x == nullptr || w->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 ||
            w->data == nullptr || x->data == nullptr) {
            return true;
        }
        if (st->x.empty()) {
            std::fprintf(stderr, "probe: first %s: w %s ne %lld %lld, x %s ne %lld %lld\n", name,
                         ggml_type_name(w->type), (long long) w->ne[0], (long long) w->ne[1],
                         ggml_type_name(x->type), (long long) x->ne[0], (long long) x->ne[1]);
        }
        const int64_t n_embd   = x->ne[0];
        const int64_t n_tok    = x->ne[1];
        const int64_t n_expert = w->ne[1];
        st->n_embd   = n_embd;
        st->n_tok    = n_tok;
        st->n_expert = n_expert;

        if (st->gate.count(il) == 0) {
            std::vector<float> g(n_expert * n_embd);
            for (int64_t e = 0; e < n_expert; ++e) {
                for (int64_t k = 0; k < n_embd; ++k) {
                    g[e * n_embd + k] = *(const float *) ((const char *) w->data + e * w->nb[1] + k * w->nb[0]);
                }
            }
            st->gate[il] = std::move(g);
        }

        std::vector<float> xv(n_tok * n_embd);
        for (int64_t t_i = 0; t_i < n_tok; ++t_i) {
            for (int64_t k = 0; k < n_embd; ++k) {
                xv[t_i * n_embd + k] = *(const float *) ((const char *) x->data + t_i * x->nb[1] + k * x->nb[0]);
            }
        }
        st->x[il] = std::move(xv);
        return true;
    }

    if (std::sscanf(name, "ffn_moe_topk-%d", &il) == 1 && std::strncmp(name, "ffn_moe_topk-", 13) == 0) {
        if (ask) {
            return true;
        }
        if (t->data == nullptr) {
            return true;
        }
        const int64_t n_used = t->ne[0];
        const int64_t n_tok  = t->ne[1];
        st->n_used = n_used;
        std::vector<int32_t> ids(n_tok * n_used);
        for (int64_t t_i = 0; t_i < n_tok; ++t_i) {
            for (int64_t k = 0; k < n_used; ++k) {
                ids[t_i * n_used + k] = *(const int32_t *) ((const char *) t->data + k * t->nb[0] + t_i * t->nb[1]);
            }
        }
        st->topk[il] = std::move(ids);
        return true;
    }

    return !ask;
}

static std::vector<int> top_n(const float * v, int64_t n, int64_t k) {
    std::vector<int> idx(n);
    for (int64_t i = 0; i < n; ++i) idx[i] = (int) i;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return v[a] > v[b]; });
    idx.resize(k);
    return idx;
}

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s <model.gguf> <text file> [n_tokens=256]\n", argv[0]);
        return 1;
    }
    const int n_probe = argc > 3 ? std::atoi(argv[3]) : 256;

    common_params params;
    params.model.path = argv[1];
    params.n_ctx = 512;
    params.n_batch = 512;
    params.n_ubatch = 512;
    params.n_gpu_layers = 0;
    params.cpuparams.n_threads = 8;
    params.cpuparams_batch = params.cpuparams;
    params.warmup = false;
    params.no_extra_bufts = true;

    probe_state st;
    params.cb_eval = probe_cb;
    params.cb_eval_user_data = &st;

    common_init_result_ptr init = common_init_from_params(params);
    llama_model   * model = init->model();
    llama_context * ctx   = init->context();
    if (model == nullptr || ctx == nullptr) {
        std::fprintf(stderr, "failed to load %s\n", argv[1]);
        return 1;
    }

    std::ifstream f(argv[2], std::ios::binary);
    std::stringstream ss;
    ss << f.rdbuf();
    std::vector<llama_token> toks = common_tokenize(ctx, ss.str(), true);
    if ((int) toks.size() > n_probe) toks.resize(n_probe);
    std::fprintf(stderr, "probe: %zu tokens\n", toks.size());

    llama_batch batch = llama_batch_get_one(toks.data(), (int32_t) toks.size());
    if (llama_decode(ctx, batch) != 0) {
        std::fprintf(stderr, "decode failed\n");
        return 1;
    }

    const int n_layer = llama_model_n_layer(model);
    const int64_t n_tok = st.n_tok, n_embd = st.n_embd, n_expert = st.n_expert, n_used = st.n_used;
    std::fprintf(stderr, "captured: %zu router inputs, %zu topk, n_tok %lld, n_embd %lld, n_expert %lld, n_used %lld, layers %d\n",
                 st.x.size(), st.topk.size(), (long long) n_tok, (long long) n_embd, (long long) n_expert, (long long) n_used, n_layer);

    // prediction for layer l+1 from layer l's router input; baseline: layer l's own actual routing
    double sum_recall = 0, sum_top1 = 0, sum_reuse = 0;
    int64_t n_eval = 0;
    std::vector<double> layer_recall(n_layer, -1.0);
    for (int l = 0; l + 1 < n_layer; ++l) {
        if (st.x.count(l) == 0 || st.gate.count(l + 1) == 0 || st.topk.count(l + 1) == 0 || st.topk.count(l) == 0) {
            continue;
        }
        const auto & x  = st.x.at(l);
        const auto & g  = st.gate.at(l + 1);
        const auto & a1 = st.topk.at(l + 1);
        const auto & a0 = st.topk.at(l);
        double lsum = 0;
        const int64_t nx = (int64_t) x.size() / n_embd;
        if (nx != (int64_t) a1.size() / n_used) continue;  // the last layer computes only the output tokens
        for (int64_t t = 0; t < nx; ++t) {
            std::vector<float> logits(n_expert);
            for (int64_t e = 0; e < n_expert; ++e) {
                float s = 0;
                for (int64_t k = 0; k < n_embd; ++k) s += g[e * n_embd + k] * x[t * n_embd + k];
                logits[e] = s;
            }
            std::vector<int> pred = top_n(logits.data(), n_expert, n_used);
            std::set<int> actual(a1.begin() + t * n_used, a1.begin() + (t + 1) * n_used);
            std::set<int> prev(a0.begin() + t * n_used, a0.begin() + (t + 1) * n_used);

            int hit = 0, reuse = 0;
            for (int e : pred) hit += actual.count(e);
            for (int e : prev) reuse += actual.count(e);
            const double recall = (double) hit / n_used;
            const double top1 = actual.count(pred[0]) ? 1.0 : 0.0;
            sum_recall += recall;
            sum_top1   += top1;
            sum_reuse  += (double) reuse / n_used;
            lsum       += recall;
            n_eval++;
        }
        layer_recall[l + 1] = lsum / nx;
    }

    if (n_eval == 0) {
        std::fprintf(stderr, "nothing to evaluate\n");
        return 1;
    }
    std::printf("predictor: layer l router on layer l router input, scored against the actual top-%lld of layer l+1\n", (long long) n_used);
    std::printf("token x layer pairs: %lld\n", (long long) n_eval);
    std::printf("recall@%lld (mean fraction of the actual experts named by the prediction): %.4f\n", (long long) n_used, sum_recall / n_eval);
    std::printf("top-1 hit (prediction's best expert is among the actual ones):           %.4f\n", sum_top1 / n_eval);
    std::printf("baseline, random guess recall:                                           %.4f\n", (double) n_used / n_expert);
    std::printf("baseline, reuse layer l's actual experts for layer l+1 (recall):         %.4f\n", sum_reuse / n_eval);
    double lo = 1.0, hi = 0.0;
    for (int l = 1; l < n_layer; ++l) {
        if (layer_recall[l] < 0) continue;
        lo = std::min(lo, layer_recall[l]);
        hi = std::max(hi, layer_recall[l]);
    }
    std::printf("per-layer recall range: %.4f .. %.4f\n", lo, hi);
    std::printf("per-layer recall:");
    for (int l = 1; l < n_layer; ++l) {
        if (layer_recall[l] >= 0) std::printf(" %d:%.3f", l, layer_recall[l]);
    }
    std::printf("\n");
    return 0;
}
