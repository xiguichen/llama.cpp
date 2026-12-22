# Handoff: iOS MoE expert prefetch fork

Read this first when resuming. It records what is done, what is left, and the facts a new session needs. Remove or update this file when the work moves on.

## 1. Goal

Run `Qwen/Qwen4-35B-A3B` (MoE, 256 experts per layer, 8 active per token, 40 layers, hybrid linear/full attention) on an iPhone 17 Pro Max (12 GB RAM). The full model does not fit in memory, so expert weights are read from flash on demand and prefetched.

- Reply to the user in Simplified Chinese. Code, paths, commands, commit messages and docs stay in English.
- Only iOS-relevant changes. Desktop, CUDA, Vulkan and server work is out of scope unless iOS needs it.
- The iPhone app repo `git@github.com:xiguichen/LlamaServer.git` consumes this fork's iOS releases (`LLAMA_TAG=latest`); see [releasing.md](releasing.md).

## 2. Repository state

- Repo: `C:\code\llama.cpp`
- Branch: `fork/ios-moe-prefetch`, at upstream `aa16847d7` (synced with `upstream/master`, fast-forward, no fork commits yet)
- `master`: local mirror of `upstream/master` at `aa16847d7`. Not pushed.
- Remotes:
  - `origin` = `git@github.com:xiguichen/llama.cpp.git` (the user's fork)
  - `upstream` = `https://github.com/ggml-org/llama.cpp.git`, push set to `DISABLED` on purpose. Never push to upstream.
- Uncommitted files (nothing has been committed or pushed):
  - `FORK.md` (fork notice and sync procedure)
  - `docs/fork/ios-moe-prefetch.md` (design document)
  - `docs/fork/HANDOFF.md` (this file)
- Untracked files that were already there before the work. Do not commit them and do not delete them: `compile_commands.json`, `learn/`.
- Commit rule: commit or push only when the user asks. Commit messages use the trailer from the session instructions (`Co-Authored-By: Claude Haiku 5.5 <noreply@anthropic.com>`). `AGENTS.md` rules apply only to ggml-org/llama.cpp; this fork is exempt.

## 3. Reference repos (local clones, outside the llama.cpp repo)

- `C:\code\refs\strata` at `7f7dda3` (Niko1221/Strata)
- `C:\code\refs\magnitude` at `7e00001` (magnitudedev/magnitude). The I/O code is under `inference\seismic\io\src\` (`scheduler\queue.rs`, `accounting.rs`).

Use these local clones. Do not search GitHub through WebFetch again; the user asked for clones.

## 4. Done

1. Created the branch, added the `upstream` remote, disabled its push.
2. Wrote `FORK.md`: fork notice, sync procedure (merge upstream, not rebase), rules.
3. Verified the model:
   - Official `Qwen/Qwen4-35B-A3B` config: `model_type` `qwen4_moe`, architecture `Qwen4MoeForConditionalGeneration`, 40 layers, hidden 2048, 256 experts, 8 per token, expert FFN 512, shared expert FFN 512, 16 query heads, 2 KV heads, head dim 256, vocab 248320, linear-attention layers with a 3:1 pattern.
   - Upstream converter `conversion/qwen4exp.py` maps these names to `LLM_ARCH_QWEN4EXP`. Added by PR #33626 (`74e7f4465`), which is in `upstream/master` and therefore in this branch.
   - Upstream qwen4exp also uses hyper-connections, QSA sparse attention on full layers, and PLE n-gram hash embeddings on one layer.
   - GGUF sizes from ggml-org/Qwen4-35B-A3B-GGUF: Q2_K 27.9 GB, Q4_K_M 32.9 GB, Q8_0 49 GB.
4. Synced upstream into the branch (130 upstream commits pulled in).
5. Read the reference source. Findings are written up in section 4.3 of `ios-moe-prefetch.md`. Key points:
   - Strata CUDA path (`engine/src/core/expert_cache.cpp`, `expert_source.cpp`): fill-only cache at startup, adaptive swaps for refresh, confidence-gated prefetch with a per-window byte budget and a "drop if late" deadline, budget feedback from measured use.
   - Strata Metal path (`engine/metal/src/engine/stream.cpp`, `stream.h`): per-size-class LRU pools, router-predicted read-ahead (layer l+1 router applied to layer l FFN input, top-K per token, merged over the window), pinned slots not evictable, read-ahead depth 10 for small experts and 6 for large, one `pread` per expert with `F_NOCACHE` and `F_RDAHEAD=0`, arena growth checked against OS memory. This is the closest model for iOS.
   - Magnitude (`seismic/io/src/`): due reads and read-ahead reads are separated, read-ahead is limited by a per-device "knee" depth. Its Apple direct-IO code is gated on `target_os = "macos"`, so iOS falls into the generic branch.
6. Updated the design doc: corrected the earlier claim that "plain LRU is wrong" (it was based on the CUDA path only; withdrawn). Current recommendation is the Strata Metal design.

## 4.4 Metal MoE cache: prefetch wired, uploads still synchronous (2026-12-14)

- New `llama_context_params.moe_cache_prefetch` / `.moe_cache_prefetch_cap` (default off), plumbed through
  `llama_cparams` into `llama_moe_cache`.
- `llm_graph_context::build_moe_ffn` builds the next cached MoE layer's router logits from this layer's
  expert input (a normal GPU matmul, `n_tokens*n_expert_used <= slots`), expands it before the slot lookup,
  and hands it to `llama_moe_cache::build_lookup`.
- `llama_moe_cache::copy` reads those logits with the same synchronize as the selected ids, ranks them with
  `moe_cache_predict_topk` (pure, unit-tested), calls `plan_prefetch(il+1)` with `n_reserve = n_expert_used`,
  and stages the fills through the existing upload path.
- The reader now reads ahead: `queue()` dispatches the prefetch reads into the staging ring without
  waiting, and `flush()` (start of the next layer's `copy()`, before its `plan()`) uploads them. The ring
  is a slot pool (free / queued / in flight), the read-ahead is capped at a quarter of it, and a range
  that does not fit falls back to mmap at demand time.
- The cache stats also log every 4096 `copy()` calls (about 100 decode tokens on this 40-layer model), not
  only at unload, so a device test can read the hit rate and `read ahead` count while it runs.
- Not done: no Apple build, no end-to-end run and no device test. The reader has no test either — the next
  step is a CPU-backend integration test (`docs/fork/ios-metal-moe-cache.md` §10).

## 5. Left to do

**Design requirement (user, 2026-12-08): the expert loading must be a pipeline.** Data is prefetched before the layer needs it, not loaded when it is first demanded. Concretely: while layer l computes, the experts that layer l+1 is predicted to route to are already being read (router prediction from layer l's FFN input, as Strata does in `ExpertStream::finish_layer` / `ahead`). Demand misses are the fallback, not the normal path. The upstream `llama-moe-cache` (see item 4) only uploads on demand, so it does not meet this requirement by itself. Any use of it needs a prefetch stage added.

Ordered. Each phase must be built and tested on iOS before the next one starts.

1. DONE (read only, no code changes). Findings:
   - Strata router prediction: `window.cpp` ~L1472 runs `gemv` of `blk.(l+1).ffn_gate_inp.weight` on layer l's FFN input into `predL_` (T x 512), and `blk.(l+2)` into `predL2_` when `STRATA_METAL_PREFETCH2` > 0. Called through `at_cut` (`hy4flash_gguf/experts.cpp` L203) into `ExpertStream::at_layer`.
   - Strata split turn: `begin_layer` (stream.cpp L725) looks up the window's experts, pins hits (`stamp_`), cancels queued read-aheads that are no longer wanted, promotes late read-aheads to urgent, submits misses to LRU victims. `finish_layer` (L815) waits only for the slots in `pend_wait_`, then calls `ahead(l+1)` and `ahead(l+2)`. `ahead_early_` (`set_ahead_before_wait`) moves the read-ahead before the wait; hy4-flash turns it on, Qwen does not.
   - `ahead` (L664): per token, top-K of the predicted logits, merged over the window (max logit per expert), sorted by logit. Each non-resident expert takes an LRU victim of its size class and is submitted as a non-urgent read. Pinned slots are not evicted.
   - Strata has no shared I/O scheduler: `io_main` plus two queues, `urgent_q_` (demand) and `pre_q_` (read-ahead). Defaults: `nio_` 6 threads, `pre_k_` 10, `split_` 2.
   - Magnitude (`inference/seismic/io/src/scheduler/queue.rs`): demand ("due") and read-ahead ("Ahead") pieces are separate classes. A read-ahead starts only when no due head is queued (`take`, L476-L520). Due depth is `shape.due`, read-ahead depth is `shape.knee`, and "any due head held back holds back everything behind it". Piece size scales with total due bytes (`due_read` 1 MiB to `ahead_read`). Useful later if the single-queue Strata model shows I/O contention. Not needed for P1/P2.
   - Iterating on the Strata design doc: the arena LRU and the read-ahead design in section 4.3 of `ios-moe-prefetch.md` still hold.
2. SKIPPED for now, by the user's decision. No on-device P0 baseline is needed yet. Do not ask for device access. Phase gating in item 4 onward therefore cannot rely on device numbers; use desktop correctness tests and state that clearly in each report.
   - Code paths for P1 (read only, checked): `src/models/qwen4exp.cpp` L309-310 creates `ffn_*_exps` tensors (`create_tensor_gate_up_exps`); the FFN call is at L1246-1254. `common/arg.cpp` L2743-2760 handles `tensor_buft_overrides` and `llm_ffn_exps_cpu_override`. `src/llama-model-loader.cpp`: `use_mmap` L564, `init_mappings` L1591.
3. Confirm the tensor layout of the GGUF. The estimate in the design doc (about 18 GB of routed experts at Q4) does not explain the 32.9 GB file size. Read the tensor table of the GGUF (name, shape, bytes) and fix the resident-set and cache budget numbers.
   - DONE (headers only). Source: `ggml-org/Qwen4-35B-A3B-GGUF`, Q4_K_M, 3 shards (`Qwen4-35B-A3B-Q4_K_M-0000{1,2,3}-of-00003.gguf`). Each shard's first 16 MB was fetched by HTTP range. Headers are in `C:\Users\xiguic\AppData\Local\Temp\qwen4-hdr\`. The full model is NOT downloaded. Tensor table parsed by `C:\Users\xiguic\AppData\Local\Temp\qwen4-tools\gguf_tensors.py` (stdlib only). Shard 1 has 0 tensor infos. Shards 2 and 3 have 118 and 764 tensors, so 882 in total, and shard 1 holds metadata only.
   - Measured sizes (sum of tensor infos = 32.887 GB, matches the published size):
     - routed experts `ffn_*_exps`, Q4_K, 120 tensors: 18.12 GB. About 1.77 MB per expert per matrix set (18.12 GB / 40 layers / 256 experts).
     - PLE `per_layer_token_embd`, IQ4_NL: 11.52 GB. Token-indexed, so only the rows used should be read. Do not keep it resident.
     - attention / ssm / norms: about 1.56 GB (Q8_0 1.54 GB).
     - `token_embd` and `output`, Q8_0: 0.54 GB each.
     - router and shared expert: about 0.22 GB.
     - the rest (BF16 blk, hyper-connection tensors): about 0.37 GB.
   - Consequence for the budget: resident dense data is about 3.2 GB, plus whatever expert cache fits. Each token reads 8 experts x 40 layers = 320 expert sets, about 0.57 GB with no cache hits. This is the number the P1 cache has to beat.
   - The earlier "18 GB routed + ~15 GB other" estimate is now replaced by these measured numbers.
4. P1: expert slice index and per-size-class LRU cache, built into the llama.cpp code path for qwen4exp. Start from the existing `tensor_buft_overrides` / `llm_ffn_exps_cpu_override` mechanism (`common/arg.cpp`) and the mmap loader (`src/llama-model-loader.cpp`, `init_mappings`).
   - STATUS (user-confirmed scope: correctness only, no performance numbers, unit tests first; the integration comparison waits for a machine with enough RAM):
     - REMOVED (2026-12-08): the header-only slot class `src/llama-expert-cache.h` and its UT `tests/test-expert-cache.cpp`. Nothing used them. `llama-expert-stream` has its own LRU.
     - NOT DONE: the byte side (reading expert slices into slots from the mmap or the `.gguf` file), the graph wiring in `qwen4exp`, and the expert slice index. Those come next.
     - FINDING (after the UT): upstream already has most of this. `src/llama-moe-cache.{h,cpp}` (1753 lines) keeps MoE experts in a device cache with an LRU/CRF slot map, reads host experts with O_DIRECT when they do not fit in RAM (`upload_experts`, `flush_uploads`), and computes a share of the misses on the CPU (`--moe-cache-cpu-share`). Enabled by `--moe-cache-mib N` (`common/arg.cpp` L2764). It is written for GPU buffers. Whether it works on a CPU-only build is NOT yet tested. Next: decide whether `src/llama-expert-cache.h` (my slot class) is redundant. Probably yes, and it should be removed rather than kept as dead code.
   - MEMORY DESIGN (user, 2026-12-08): group memory by purpose. Each group is a cache with a budget. Load what is needed, evict what is not. Target: the whole process fits in 8 GB on the iPhone. Speed on this VM is not a goal, because the phone has more bandwidth. The test here is "stays under the budget and gives the same output".
     - G1 dense weights (attention, shared experts, router, output, token_embd, norms): about 3.2 GB, resident, not evicted.
     - G2 PLE table (`per_layer_token_embd`, 11.5 GB): row cache. Read only the rows of the tokens in use (a small per-token row), keep a few recent rows.
     - G3 routed experts (18.1 GB): LRU cache per size class, with the prefetch pipeline from section 5. This group takes most of the remaining budget.
     - G4 KV cache: grows with context. Sized from the context limit, so it is fixed up front.
     - G5 compute scratch: graph buffers, fixed.
     - Budget example for 8 GB: G1 3.2 + G4/G5 about 0.5 + G2 about 0.1 + G3 about 3.5 to 4. Headroom must leave room for iOS limits. Check `os_proc_available_memory()` on the device. Per-app limits on iOS are usually below the physical RAM.
     - Test on this VM: set the budget to 8 GB, measure the process's working set, confirm it stays under budget, and compare the output with the reference run. The VM has enough RAM that a budget violation would show up as over-budget memory, not as a crash.
   - DECISIONS (user, 2026-12-08):
     - Context: 128K. Not the default (the default is 1M, which fails to allocate here).
     - KV cache: q4_0 for K and V, with `-fa on`. Measured at 128K: 720 MiB (attention KV) + 180 MiB (QSA indexer K) = 900 MiB, against 3200 MiB for f16. PPL on 8 chunks of 512-token technical docs: f16 5.4957 +/- 0.30335, q4_0 5.5510 +/- 0.30778, a +1.0% change. Greedy output diverges after the first sentence, which is accepted.
     - Weights: load with `-nr` (no repack). Without it, CPU_REPACK copies about 17 GB of experts into RAM.
     - Still to measure: peak working set on this VM against the 8 GB budget, and the 128K compute buffer (548 MiB) in the budget.
   - RESIDENT DENSE OPTION (implemented 2026-12-08): `--load-mode mmap-resident` (`-lm mmap-resident`). The MoE experts (`*_exps`) stay mmap'd. Every other weight is read into RAM (`CPU model buffer`). Code: `llama_load_mode` value 5 in `include/llama.h`, `resident_dense` in `llama-model-loader.{h,cpp}` (its own context per key, `ctx_key.resident`), and the mapping check in `llama-model.cpp`. Output matches the mmap run byte for byte.
     - Private memory, 128K, q4_0 KV, -nr, 32 tokens: mmap 2,327 MiB, mmap-resident 5,430 MiB. The difference (3,103 MiB) equals the dense weights (`CPU model buffer size = 3096.75 MiB`).
     - Peak working set: mmap 8,655 MiB (one run), mmap-resident 12,266 MiB. Working set includes file-backed pages, so it is not the number to compare with the iPhone limit.
     - Decode speed, 32 tokens, 3 runs each (`-n 32`, decode line only): mmap 3.74 / 3.48 / 6.66 tok/s, mmap-resident 2.63 / 5.76 / 6.18 tok/s. Medians 3.7 vs 5.8. The spread is larger than the difference, so no reliable speed difference yet. Runs need more tokens and more repeats before they show a real gap.
     - Budget read: fixed private memory with resident dense is about 5.4 GiB, leaving about 2.7 GiB of an 8 GiB device for experts, PLE rows and the iOS headroom.
   - DECISION (user, 2026-12-08): use mmap for now (default load mode). `-lm mmap-resident` stays in the code as an option. Reason: 10 runs at 128 tokens, 5 per mode, first run of each dropped. mmap median 7.2 tok/s, mmap-resident median 6.7 tok/s. The ranges overlap, and this VM has enough free RAM that the resident dense weights are never evicted, so the test cannot show the memory-pressure case. Revisit resident dense when the memory-pressure test is run.
   - PIPELINE PREFETCH, STEP 1 DONE (2026-12-08): router prediction accuracy. Tool `tools/expert-probe/` (`llama-expert-probe`). It captures each layer's router input (`ffn_moe_logits-l`, src[1]) and actual top-8 (`ffn_moe_topk-l`) through the eval callback, then applies layer l+1's router to layer l's input.
     - Prefill, 16 tokens (608 token-layer pairs): recall@8 0.633, top-1 hit 0.898. Random 0.031, reuse-layer-l's-experts 0.029.
     - Prefill, 256 tokens (9,728 pairs): recall@8 0.601, top-1 hit 0.862.
     - Decode-time accuracy is NOT measured yet. The probe only covers prefill. Measure it when the decode path is hooked.
     - Callback pitfalls found: ggml wants `return true` when `ask == false` (continue the computation). Returning false silently stops the graph after the first node. The last layer computes only output tokens, so token counts differ by layer.
     - Cleanup pending before commit: remove `PROBE_TRACE`, `PROBE_NOCB`, and the `stage:` / `probe: skip` prints in the tool.
   - UPSTREAM MoE CACHE DOES NOT RUN ON CPU: `--moe-cache-mib` fails with "MoE cache requires a GPU backend". So the fork uses its own cache (option B).
   - EXPERT CACHE, STEP 2 IMPLEMENTED (2026-12-08): CPU slot cache with synchronous fill on miss. Files: `src/llama-expert-stream.{h,cpp}`, the `expert_stream` field in `llm_graph_params`/`llm_graph_context`/`llama_context`, and the stream branch in `build_moe_ffn` (`src/llama-graph.cpp`).
     - Switched on by env `LLAMA_EXPERT_CACHE_SLOTS=N` (slots per MoE layer). A CLI flag comes later. Memory: N x 40 layers x 1.77 MB, so 16 slots is about 1.1 GB.
     - How it works: a `ggml_custom_4d` node takes the router ids and returns each (k, token) slot. On a miss it memcpys the expert from the mmap'd model tensor into an LRU victim slot. The victim cannot be a slot already used in the same node. Expert matmuls read the cache tensors (`mul_mat_id` with the slots as `mm_ids`).
     - Correctness, verified byte for byte (after stripping ANSI colour codes): 64 slots with a batched prompt = baseline. 8 and 16 slots with `-ub 1` (eviction during decode) = the same run with no cache.
     - Constraint: one batch needs at most N distinct experts per layer, else the node aborts. A 5-token prompt in one batch needs more than 24, so the prompt needs `-ub 1` or a bigger N.
     - Still missing: prefetch (step 3) and the decode-time router prediction. The hit rate in this step is demand-only.
   - NEW GOAL (user, 2026-12-08): the iPhone has less RAM than this VM (about 32 GB visible, about 10 GB free). The whole pipeline must run on this VM at a budget below the iPhone limit, so the integration test is possible here.
   - Local model: `C:\Users\xiguic\models\qwen4-35b-a3b-q4km\` (3 shards of Q4_K_M, full download in progress via parallel_download.py). Reference CPU binary: `llama-cli` in `build\bin`, built with `build-cli.bat` in `qwen4-tools`.
     - Build note: running cmake from a bash shell fails with missing `stdbool.h` and `windows.h`. Run it through a `.bat` that calls `vcvars64.bat`. A working one is `C:\Users\xiguic\AppData\Local\Temp\qwen4-tools\build-expert-cache.bat`.
5. P2: router-predicted read-ahead on a background I/O thread, with pinning and a "drop if late" rule.
   - IMPLEMENTED (2026-12-08), not yet a win. `llama-expert-stream.{h,cpp}`: a graph node predicts layer l+1 experts from layer l's router input (router of l+1 applied to it), queues the top-8 per token (capped at slots/2), and a worker thread copies them into victim slots. Demand nodes pin their slots, wait for slots still loading, and re-check the mapping after a wait. Switch: `LLAMA_EXPERT_PREFETCH=0` turns it off.
   - BUG FOUND AND FIXED: a demand node waiting on a loading slot could wake after the worker had already reused that slot for another expert, and then use the wrong weights. Output diverged on about 1 run in 2 until the wait re-looked-up the mapping. Fixed.
   - Output check (Qwen4-35B-A3B Q4_K_M, 32 greedy tokens, `-st -ub 1 -ctk q4_0 -ctv q4_0`, 16 slots): demand-only and prefetch runs match the no-cache baseline byte for byte (4 prefetch runs).
   - Hit rate (27104 lookups): demand-only 13262 hits (48.9%). Prefetch 13198 hits (48.7%), 125 demand lookups served by a prefetched slot. So prefetch gives no hit-rate gain yet. Likely causes: 16 slots per layer is small against 8 active per token, and 8 predictions per token at about 61% recall add churn. Next: tune the cap and slot count, then look at decode-time recall (not measured yet).
6. P3: iOS memory budget from `os_proc_available_memory()`, replacing the macOS calls used in Strata (`sysctl hw.memsize`, `recommended_working_set`, wiring). Check behavior under memory warnings.
7. P4: tuning (cache size, read-ahead depth, CPU compute for cold experts only if it is faster on the A19 Pro).
8. Confirm `F_NOCACHE` and `F_RDAHEAD` behavior on iOS on the device.

## 6. Known gaps and risks

- The metal path of Strata has not been read in full. Only the first ~150 lines, `ahead()`, and the LRU helpers were read.
- Metal may count mapped pages toward the working set on iOS. The mmap baseline may already fail. P0 will show this.
- iOS terminates the app under memory pressure rather than swapping. The budget must leave headroom.
- Strata's documented defaults (lookahead, threads, gate) come from the CUDA-side docs. Check them against the Metal code before using them.
- PLE n-gram table and hyper-connections add tensors that the simple expert design does not cover. Their memory placement is not decided.
- Nothing has been compiled or run. All findings are from reading code and configs.

## 7. How to resume in a new session

1. Read this file, then `docs/fork/ios-moe-prefetch.md`, then `FORK.md`.
2. Check state: `git -C C:/code/llama.cpp status --short` and `git -C C:/code/llama.cpp log --oneline -3`.
3. Reference code is at `C:\code\refs\strata` and `C:\code\refs\magnitude`. Read those files directly.
4. Start with section 5, item 1, then ask the user for device access before item 2.
5. Keep replies in Chinese. Ask before committing, pushing, or touching `LlamaServer`.

## 8. Session handoff (2026-12-08, end of session)

Status: P0 skipped by user. P1 (cache, correctness) done. P2 (background prefetch) implemented and output-verified, but NO hit-rate gain yet. Nothing committed or pushed.

### 8.1 Working tree (uncommitted, branch `fork/ios-moe-prefetch`)
- `src/llama-expert-stream.{h,cpp}` (new): CPU slot cache per MoE layer, demand node `op`, prefetch node `op_prefetch`, background thread `worker_main`. Env: `LLAMA_EXPERT_CACHE_SLOTS=N` (on), `LLAMA_EXPERT_PREFETCH=0` (off).
- `src/llama-graph.cpp` `build_moe_ffn` (~L2604): builds the prefetch for layer il+1 from `cur` (router input) before `build_slots`.
- `src/llama-context.cpp` (~L602): creates the stream. Other modified files from earlier work (memory-group load mode, `-lm mmap-resident`, `llama-model-loader`, `include/llama.h`, etc.) are unchanged in this session.
- `tools/expert-probe/` (new): router-prediction probe. Debug output already removed.
- Removed this session: `src/llama-expert-cache.h` and `tests/test-expert-cache.cpp` (redundant; nothing used them). `tests/CMakeLists.txt` is back to unmodified.
- `.omc/` is untracked and was NOT created by this work. Check it before any commit.
- No debug prints remain (`grep DBG` is empty).

### 8.2 Results so far
- Router prediction (prefill, 52 tokens): recall@8 0.612, top-1 0.859, random 0.031.
- Output check: 32 greedy tokens, `-st -ub 1 -ctk q4_0 -ctv q4_0 -fa on -nr -t 8`, 16 slots. Demand-only and prefetch outputs match the no-cache run `-ub 1` byte for byte (4 prefetch runs).
- Hit counts (27104 lookups): demand-only 13262 (48.9%); prefetch 13198 (48.7%), 125 lookups served by a prefetched slot. No gain yet.

### 8.3 Bugs fixed (do not reintroduce)
- Demand node waited on a loading slot, lock released, slot reused by another expert, then used with the wrong weights. Fix: after each wait, re-read `slot_of[e]` and wait again while it is loading.
- Prefetched slots must get `last_use = 0` (oldest). With a fresh stamp, unused predictions evicted useful experts and hit rate fell (12819 vs 13262).

### 8.4 Reproduce the tests
- Model: `C:/Users/xiguic/models/qwen4-35b-a3b-q4km/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf` (+ shards 2, 3). Full download present (~32.9 GB).
- Build: `cmd //c "C:\Users\xiguic\AppData\Local\Temp\qwen4-tools\build-probe.bat"` (builds `llama-expert-probe`, `llama-cli`, `llama-completion`).
- Pitfalls:
  - `llama-cli` is chat-only. Use `-st` (single turn). `-no-cnv` is rejected by `llama-cli`.
  - Pass prompts as bash arrays (`"${ARGS[@]}"`), not a flat string: `-p` splits on spaces otherwise.
  - Compare with a baseline that also uses `-ub 1`. Without `-ub 1` the batching changes and the output differs.
  - Strip ANSI codes and the `Prompt:` timing line before `cmp`.
  - `llama-cli` does not print the `expert cache` stats. A temporary `fprintf` in the stream destructor was used and then removed. Re-add it if you need stats.
  - A prefetch race can pass by luck. Run the prefetch case several times before trusting a fix.

### 8.5 Next steps (in order)
1. Tune prefetch so it helps: prefetch cap (currently slots/2), slot count (16 vs 32, 64), and whether to skip prefetch when recall is low. Measure hit rate each time.
2. Measure decode-time router recall (the probe only covers prefill).
3. Only then consider P3 (iOS budget via `os_proc_available_memory()`) and P4 (tuning on the phone). P0 device access is still skipped by the user.
4. Before any commit: decide what to do with `.omc/`, re-run the output check, and get user approval. Use the commit trailer from the session instructions.

### 8.6 Open questions for the user
- Accept 0% hit-rate gain from prefetch as a stepping stone, or require a measurable gain first?
- Commit the fork work now, or wait until P2 shows a gain?

## 9. Prefetch tuning sweep (2026-12-08, later)

Setup: Qwen4-35B-A3B Q4_K_M, `-st -ub 1 -ctk q4_0 -ctv q4_0 -fa on -nr -t 8 -n 32 --temp 0`, prompt "Explain hash tables." (19616 lookups). Stats now print to stderr from the stream destructor. New env `LLAMA_EXPERT_PREFETCH_CAP=N` overrides the per-layer prefetch cap.

| slots | prefetch | cap | hit rate | queued | loaded in time | demand served by prefetch |
|---|---|---|---|---|---|---|
| 16 | off | - | 49.5% | - | - | - |
| 16 | on | 4 | 50.2% | 9672 | 2151 | 264 |
| 16 | on | 8 | 48.8% | 19344 | 6571 | 113 |
| 32 | off | - | 65.2% | - | - | - |
| 32 | on | 8 | 65.6% | 19344 | 5170 | 137 |
| 32 | on | 16 | 65.6% | 19344 | 5129 | 133 |

Reading: doubling the slots gives +16 points; prefetch gives at most +0.7 points. Only 25-35% of queued reads finish before the next layer needs them, so the window (one layer of compute) is too short for the worker on this CPU build. Cap 4 is the best of the caps tried at 16 slots. Output equality was not re-run for this sweep. Decode-time recall is still unmeasured.

Slot sweep, prefetch off, same setup (19616 lookups): 48 slots 72.4% (about 3.2 GiB), 64 slots 76.2% (about 4.2 GiB), 96 slots 78.4%, 128 slots 78.7%. The curve flattens after about 64 slots. The remaining ~4200 misses are mostly cold (first-use) misses in a 32-token run, so a longer run is needed to see the steady-state hit rate.

32-slot run, prefetch off, 256 tokens, 128K context, q4_0 KV, `-nr -fa on -ub 1 -t 8` (script `qwen4-tools\measure-slots.ps1`): peak private memory 4,028 MiB, hit rate 63.7% (85040 lookups), peak working set 16,792 MiB (includes file-backed mmap pages, not comparable to the iOS limit). Decision (user): use 32 slots. Output equality not re-checked for this run.

DECISION (user, 2026-12-08): use `LLAMA_EXPERT_CACHE_SLOTS=32` for now. Raise it later (48 gives about 72% hit, about +1 GiB) only if the memory test on the device shows enough headroom. The default in code is still "cache off when the variable is unset".

### Prefetch timing fix (2026-12-08, later)
Root cause of "no gain": the prefetch node of layer l+1 was a source of layer l+1's demand node, so the graph ran it after layer l finished (no overlap). Now it is a source of layer l's demand node (`build_slots(il)` consumes `pending_dep_[il+1]`), so it runs before layer l's expert matmuls.
Result, 32 slots, 32 tokens (19616 lookups): no prefetch 65.2%; cap 2 67.1%; cap 4 67.8% (544 demand lookups served by prefetch, was 137); cap 6 66.4%; cap 8 66.5%; cap 16 66.3%. Default cap is now min(4, slots/2). Output equals the no-cache run byte for byte (3 prefetch runs, cap 4).
Flags: `LLAMA_EXPERT_PREFETCH=0` disables prefetch, `LLAMA_EXPERT_PREFETCH_CAP=N` sets the cap, `LLAMA_EXPERT_CACHE_SLOTS=N` sets the cache. These are env vars, no CLI flag yet.

### Config moved from env vars to API + CLI (2026-12-08, later)
Env vars `LLAMA_EXPERT_*` are removed. Now:
- C API (`include/llama.h`, `llama_context_params`): `expert_cache_slots` (0 = off), `expert_prefetch` (default true), `expert_prefetch_cap` (0 = min(4, slots/2)). LlamaServer sets them in Swift on `llama_context_params`.
- CLI (`common/arg.cpp`): `--expert-cache-slots N`, `--expert-prefetch` / `--no-expert-prefetch`, `--expert-prefetch-cap N` (env `LLAMA_ARG_EXPERT_*` via the standard arg mechanism).
- Checked: output equals the no-cache run for slots 32 with prefetch, with `--no-expert-prefetch`, and with cap 8. Hit rate 68.0% / 65.2% / 66.2%.

### LlamaServer integration notes (repo cloned read-only at `C:\code\refs\LlamaServer`)
- It links the OFFICIAL prebuilt xcframework pinned to `b11557` (`scripts/fetch-llama-xcframework.sh`, `.github/workflows/build.yml`, `project.yml`). Switching needs a fork workflow that runs `build-xcframework.sh` and publishes `llama-<tag>-xcframework.zip`, plus a `LLAMA_REPO` variable in the fetch script.
- iOS per-app limit in its docs is 6 GiB (8 GiB with Game Mode), not 8 GB. Our measured private memory is 4.0 GiB at 32 slots, 128K.
- It uses Metal with `n_gpu_layers=999`. The fork's `llama_expert_stream` path is a CPU buffer plus a CPU custom op, so expert matmuls would run on the CPU and split the graph. The upstream `llama_moe_cache` path (device banks, host slot map, copy callback) does keep the matmuls on Metal, but it has no router-predicted read-ahead yet. See [ios-metal-moe-cache.md](ios-metal-moe-cache.md). NOT tested; needs a Mac or device.
- `LlamaExtShim.cpp` declares MTP functions by C++ mangled name; in the fork they are in public `llama.h`, so the shim will likely fail to link and must go. ~1500 builds of API drift (b11557 to b13085) to re-check.

## 10. Session 2026-12-10 (Linux VM): decode recall + prefetch sweep

The work moved from `C:\code\llama.cpp` (Windows) to a Linux VM at `/content/llama.cpp`. The branch content is the same: `master` contains the merged fork branch (`9ef8b9dd4` plus the CI commits). The decode probe change was committed in `f320c20c8`.

### 10.1 Machine and inputs
- VM: 2 CPU cores, 12 GiB RAM, no swap, 106 GiB disk. `build/` is a Release build without tests.
- Build: `cmake -B build -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF -DGGML_NATIVE=ON` then `cmake --build build --target llama-cli llama-expert-probe -j2`.
- Model: `/content/models/qwen4-35b-a3b-q4km/` (Q4_K_M, 3 shards, 32.9 GB total). Shard 1 is metadata only.
- References cloned from GitHub: `/content/refs/strata`, `/content/refs/magnitude`, `/content/refs/LlamaServer`. Use these paths instead of the old `C:\code\refs` paths.
- The old Windows-only helper scripts (`build-probe.bat`, `measure-slots.ps1`) are not needed. Build and run directly on Linux.

### 10.2 Decode-time router recall (handoff item 8.5.2)
`llama-expert-probe <model> <text> <n_tokens> <n_decode>`: prefill `n_tokens`, then decode `n_decode` greedy tokens and score the same predictor on every decode step. Layers 0..38 are evaluated; the last layer has no successor.

| prefill / decode | pairs | recall@8 | top-1 hit | reuse layer l |
|---|---|---|---|---|
| 32 / 16 | 1216 / 624 | 0.5706 / 0.5597 | 0.8331 / 0.8397 | 0.0362 / 0.0421 |
| 64 / 32 | 2432 / 1248 | 0.5671 / 0.5954 | 0.8310 / 0.8438 | 0.0350 / 0.0332 |
| 128 / 64 | 4864 / 2496 | 0.5716 / 0.5723 | 0.8388 / 0.8349 | 0.0342 / 0.0369 |

Reading: decode-time recall is the same as prefill recall, about 0.57. It does not collapse after the prompt. Random is 0.031. So the predictor quality is not the reason prefetch is weak.

### 10.3 Expert cache and prefetch sweep (16 greedy tokens)
Setup: `-st -ub 1 -ctk q4_0 -ctv q4_0 -fa on -nr -t 2 --no-warmup --expert-cache-slots 32 --temp 0`, prompt `Explain hash tables.` 13,864 lookups. Output was compared with the no-cache run and is byte for byte the same (after stripping ANSI codes).

| config | hit rate | queued | loaded in time | demand served by prefetch | loaded share |
|---|---|---|---|---|---|
| no prefetch | 63.1% | - | - | - | - |
| cap 2 | 65.5% | 3432 | 850 | 352 | 24.8% |
| cap 4 (default) | 66.0% | 6864 | 1955 | 427 | 28.5% |
| cap 8 | 63.6% | 13728 | 3947 | 109 | 28.7% |

Reading: cap 4 is still the best. More queued predictions do not help because only about 28% finish before the layer needs them, and cap 8 adds churn. This matches the earlier 32-token sweep (cap 4 best, about +2.6 points). The bottleneck is load-in-time, not prediction quality.

Speed on this VM is 0.3-0.4 tok/s, both with and without the cache. It is not a useful comparison: 2 cores and a 33 GB mmap file. Keep using hit rate and output equality for tuning here.

### 10.4 What is still open
1. P3 (iOS memory budget from `os_proc_available_memory()`) is not started. It needs an Apple build and a device; the Linux VM cannot test it.
2. The Metal path is designed in [ios-metal-moe-cache.md](ios-metal-moe-cache.md). The transport is the upstream `llama_moe_cache` (device banks), not the CPU `llama_expert_stream`. The device-independent prefetch planner is implemented and tested; the wiring into the copy callback, the async reader queue and the Metal test are open. This is still the main blocker for LlamaServer.
3. Two-layer lookahead (`STRATA_METAL_PREFETCH2`) was not implemented. Strata leaves it off by default for Qwen, so do not add it without a measurement that shows the one-layer window is too short on the target device.
4. The decode mode of `tools/expert-probe/expert-probe.cpp` is committed in `f320c20c8`. Re-run the probe after any change to the probe callback.

### 10.5 Reproduce
```sh
PROBE=build/bin/llama-expert-probe
MODEL=/content/models/qwen4-35b-a3b-q4km/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf
$PROBE "$MODEL" /tmp/opencode/prompt.txt 128 64

build/bin/llama-cli -m "$MODEL" -p "Explain hash tables." -n 16 --temp 0 \
  -st -ub 1 -ctk q4_0 -ctv q4_0 -fa on -nr -t 2 --no-warmup \
  --expert-cache-slots 32
```
The cache and prefetch counters print from the `llama_expert_stream` destructor. A prompt without `-ub 1` needs more than 32 distinct experts in one batch and aborts.

## 11. Session 2026-12-10 (later): Metal cache design and slot planner

The design is in [ios-metal-moe-cache.md](ios-metal-moe-cache.md). This section records what was done and what
was only designed.

### 11.1 Done and tested on the Linux VM
- Split the class-LRU slot map out of `src/llama-moe-cache.cpp` into `src/llama-moe-cache-lru.h`, so it can be
  tested without a device.
- Added prefetch planning to `moe_cache_lru`: `plan_prefetch`, `pinned`, `cold`, `prefetch_pending`,
  `active_layer` and `n_reserve`. A prediction pins its slots until the demand plan of its layer, does not
  update the CRF, and fills the coldest slot first. The demand plan evicts a wrong prediction before any used
  expert, protects the active layer's selected slots, and stops the prediction from pinning the slots the next
  demand needs.
- Added `tests/test-moe-cache-lru.cpp`: basic cache behavior, a prefetch hit, a wrong prediction, the reserve
  limit, active-layer protection, pins across layers, one prediction per layer, and 2000 randomized
  demand/prefetch operations with a slot-map invariant check after every step.
- Build: `cmake -B build-tests -DCMAKE_BUILD_TYPE=Release -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=ON -DGGML_NATIVE=ON`,
  then `cmake --build build-tests --target test-moe-cache-lru -j2`, then `./build-tests/bin/test-moe-cache-lru`.
  The test also passes under ASan/UBSan. The `llama` target still builds with the extracted header.

### 11.2 Not done
- `plan_prefetch` is not called by `llama_moe_cache` yet. The wiring needs a GPU to test.
- `moe_cache_reader` still has only the blocking `upload()`. The async `queue()` and the batch completion event are
  designed but not written.
- The next-layer router and top-k node is not added to `build_moe_ffn` for `moe_cache`.
- No Apple build. The Metal `MUL_MAT_ID` bank and shared-buffer read-ahead are untested.
- `scripts/moe-cache-tune.py` still mirrors the demand-only planner. It stays valid for demand-only tuning; it
  must follow `plan_prefetch` when the read-ahead is wired.

### 11.3 Key design point
The CPU path (`llama_expert_stream`) is the wrong transport for `n_gpu_layers=999`: its bank is on the CPU, so
the expert matmuls are CPU matmuls. The upstream `llama_moe_cache` already puts the banks on the device and
uploads through a copy callback. The Metal work is to add prediction/read-ahead to that cache, not to make the
CPU cache device-aware.

## 12. Session 2026-12-22 (Linux VM): MTP MoE cache and draft graph

### 12.1 Done (CPU compile only, no device run)
- `llama_moe_cache` now takes the context type (`LLAMA_CONTEXT_TYPE_DEFAULT` / `MTP`) and filters the layers
  the same way the KV cache does: a default context caches the trunk layers (`il < n_layer()`), an MTP context
  caches the nextn layers. No filter when the model has no trunk or when `router_layer >= 0`. The cache size
  is now divided only among the layers the context actually runs, and the target no longer prefetches the
  MTP layer from the last trunk layer.
- `llama_model_qwen4exp::graph_mtp` now skips the FFN and output head when a ubatch has no output rows and
  does not need unmasked nextn hidden states (the LlamaServer draft prompt mirror). When nextn hidden states
  are masked, it crops the residual to `inp_out_ids` before the FFN, so the seed rows of a draft decode no
  longer run the FFN. `build_inp_out_ids()` is only added when a node reads it. The MTP-off graph is
  unchanged.
- The CPU expert slot cache (`llama_expert_stream`) also takes the context type and filters the same way:
  a default context caches the trunk layers, an `LLAMA_CONTEXT_TYPE_MTP` context caches the nextn layer.
  Before this an MTP draft context with `expert_cache_slots > 0` would have allocated CPU slots for all 41
  layers (580 MB for 8 slots) while only running the nextn FFN.

### 12.2 LlamaServer wiring (app commits, no device run yet)
- LlamaServer plans both caches in `ExpertStreamSpec.planMTP` and passes them in `LlamaInference` init,
  `setupDraftContext`, and `recreateContext` (app commits `5d5e890`, `950fdee`, `9f924b6`, `54d14d4`;
  app pin `21ee0de` pins fork `b13146`). The target verify floor is 24 fork group slices: one planned slot
  on the shared device bank (39 usable slices after the extra bank slice), or 8 per-layer slots on the
  CPU path at `n_ubatch = 1`. The draft cache is a separate nextn-layer group, at least 8 slots at
  ~1.77 MB/slot plus the extra-slice overhead (~16 MB), capped at 32 slots, same transport as the target,
  prefetch off. MTP off keeps the original single-cache plan unchanged.
- The app's logic tests (`ExpertStreamSpecTests`) passed in CI run #283; the wiring/floor/pin commits were
  still queued for CI when this note was written.

### 12.3 Next
- Verify on a Mac/device: MTP-off output and speed unchanged, draft prompt mirror and seed-row crop produce
  the same draft logits, and MTP decode speed improves with the draft cache. Fork release `b13146` was
  published with `llama-b13146-xcframework.zip`.
