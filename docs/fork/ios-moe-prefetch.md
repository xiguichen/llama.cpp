# iOS expert prefetch for Qwen4 MoE models

Status: P1 (expert slot cache) and P2 (router-predicted prefetch) are implemented on the CPU path. Results and the current state are in [HANDOFF.md](HANDOFF.md). P3, P4 and the Metal path are open; the Metal design is in [ios-metal-moe-cache.md](ios-metal-moe-cache.md).

Target device: iPhone 17 Pro Max (12 GB RAM, A19 Pro, Metal GPU).

Target model: `Qwen/Qwen4-35B-A3B` (official, Hugging Face, published 2026-12-03). GGUF builds used for reference: `ggml-org/Qwen4-35B-A3B-GGUF` (Q2_K 27.9 GB, Q4_K_M 32.9 GB, Q8_0 49 GB). The full model cannot fit in the phone's memory at any quantization.

## 1. Model facts (from the official config.json)

| Item | Value |
| --- | --- |
| HF model_type / architecture | `qwen4_moe` / `Qwen4MoeForConditionalGeneration` |
| llama.cpp arch | `qwen4exp` (converter `conversion/qwen4exp.py`, added by upstream PR #33626) |
| Layers | 40. Layer types repeat as 3 x `linear_attention` then 1 x `full_attention` (10 full, 30 linear). |
| Hidden size | 2048 |
| Experts | 256 routed per layer, 8 active per token, expert FFN size 512 |
| Shared expert FFN size | 512 |
| Attention | 16 query heads, 2 KV heads, head dim 256 (full layers) |
| Linear attention | key heads 16, value heads 32, head dim 128, conv kernel 4 |
| Vocab | 248320 |

Other features in the upstream `qwen4exp` implementation (from the commit messages and file headers): hyper-connections in place of layer norms, QSA sparse attention on full-attention layers, and PLE n-gram hash embeddings on a single layer. The PLE table is a large lookup table that is read sparsely, which is the same kind of data Strata keeps on disk (see 3.1). The config.json fields for these were not fully read; check the GGUF tensor list when it is available.

## 2. Memory estimate

Estimates, to be replaced by measurements:

- Routed expert weights: 40 layers x 256 experts x (3 x 2048 x 512 weights) is about 10,240 expert slices and about 16 billion weights. At Q4 this is about 1.8 MB per slice and about 18 GB in total.
- Per token, 8 experts x 40 layers = 320 slices, about 0.6 GB at Q4 if none are cached. This is the I/O load per token on a cache miss.
- The Q4_K_M file is 32.9 GB. The difference between this and the expert estimate (about 15 GB) is not yet explained. Check the GGUF tensor table (name and size per tensor) before fixing the budget.
- Resident set (always in memory): embeddings and output head, attention and linear-attention weights, norms, router weights, shared experts, and the KV and recurrent state. Size must be measured from the GGUF.

The app's memory limit on iOS is well below the 12 GB physical RAM. Read the real limit at run time with `os_proc_available_memory()` and do not hard-code it.

## 3. What the current code does (verified in this repository)

| Area | Location | Behavior |
| --- | --- | --- |
| mmap loading | `src/llama-mmap.cpp`, `src/llama-model-loader.cpp` (`init_mappings`) | Model file is memory-mapped. The OS pages data in on access and can page it out under pressure. `mlock` is optional and is used only when requested. |
| Metal buffers from mmap | `ggml/src/ggml-metal/ggml-metal-device.m` (around lines 2230-2326) | Mapped memory is wrapped with `newBufferWithBytesNoCopy`. Whether untouched pages stay out of the working set on iOS must be measured. |
| Memory limit | `ggml/src/ggml-metal/ggml-metal-device.m` (`recommendedMaxWorkingSetSize`) | The Metal backend reads the recommended working set size. |
| Tensor placement | `common/arg.cpp` (`tensor_buft_overrides`, `llm_ffn_exps_cpu_override`) | Expert tensors can be placed on the CPU buffer type. There is no cache, prefetch or eviction. |
| qwen4exp in this branch | `src/llama-arch.h`, `src/models/qwen4exp.cpp` | The arch exists in this branch, but upstream master has newer qwen4exp commits (for example 74e7f4465 "model: qwen4 (#33626)"). The fork must sync first. |

Consequence: the default mmap path lets the OS decide which expert pages stay in memory. This is a baseline, not a design. The first task is to measure it on the iPhone 17 Pro Max.

## 4. Reference algorithms

### 4.1 Strata (github.com/Niko1221/Strata)

From the README and the HOW_IT_WORKS page. The selection, eviction and budget formulas are in `DETAILS.md` and `paper/Strata-Paper.pdf`, which were not read yet.

- Experts are tiered. The most-used experts stay in GPU memory and the rest stay in host RAM. The GPU cache is refreshed during a conversation.
- Experts not on the GPU are computed on the CPU in place, in parallel with GPU work on cached experts.
- One-layer lookahead: while layer L attention runs, the experts for layer L+1 are copied to the GPU.
- Long inputs are processed in chunks.
- Rarely used large data on disk (a 28.8 GB n-gram table) is read a few rows per token through the OS page cache.
- Follow-up turns only process new text.

Relevance to iOS: tiering and one-layer lookahead apply. CPU compute for cold experts is useful only if the CPU path is fast enough on the A19 Pro, which must be measured. The sparse n-gram table read is directly relevant to the PLE table of this model.

### 4.2 Magnitude (github.com/magnitudedev/magnitude)

From the README and FAQ. The source under `inference/` was not read yet.

- Three tiers: VRAM, RAM, SSD. Shared layers and the most-used experts stay in VRAM, the next tier in RAM, the rest on SSD.
- For each token, the engine predicts the upcoming experts and prefetches them up the tiers before the GPU needs them.
- SSD reads are direct, uncached reads, not OS swap. The engine manages its own buffers.
- The active experts must fit in VRAM. More cached experts makes it faster.

Relevance to iOS: the explicit predict-then-prefetch step and direct reads are the parts to copy. On iOS, VRAM and RAM are one shared pool, so the budget comes from the app's available memory.

### 4.3 Findings from the reference source (cloned to C:\code\refs, outside this repo)

Strata, read from `engine/src/core/expert_cache.cpp` and `engine/src/core/expert_source.cpp`:

- The GPU expert cache is filled at startup and does not evict on the admit path. The code comment says this is deliberate (`expert_cache.cpp` around line 801). Per-layer quotas (`layer_next_`, `layer_slot_range`) are used in the per-layer path. Cache content changes only through the separate adaptive swap (`--adapt-every`, `--adapt-swaps`, `--adapt-decay`).
- Prefetch admission (`warm_scored`, `expert_source.cpp` around line 1246): a predicted expert is admitted only if its router confidence clears a bar. The bar rises with queue fill (`pressure = queue bytes / budget`). Speculative bytes per window must stay within the budget. Each job carries a deadline: the layer epoch plus `ahead`. The worker drops a job whose layer has already been reached.
- Budget (`io_budget_now`, around line 1213): `io_bw x threads x window_time x budget_frac x scale`, with a 16 MB floor and a 256 MB default until both rates are measured. The scale is feedback: it shrinks by 0.7 per window when the share of prefetched bytes actually used is below target, and grows back by 1.1 when it is above.
- Defaults from the docs: `STRATA_IO_PREFETCH_DEPTH` 2, `STRATA_IO_PF_THREADS` 8, prefetch gate on a page-cache fraction between 0.55 and 0.65. Non-cached experts are computed on the CPU (`--pool-workers`, default not stated).
- Reads are whole-blob `pread` into staging buffers. After use, the code calls `madvise(MADV_DONTNEED)` on the file mapping (`expert_source.cpp` around line 962). The file tier uses `O_DIRECT` preads when that is available.

Magnitude, read from `seismic/io/src/` and `seismic/io/src/disk/platform.rs`:

- The residency controller in `service/server/src/residency/` manages whole-model load and idle release. It does not do per-expert prefetch. The per-expert I/O logic is in the `seismic/io` crate.
- The I/O engine separates "due" pieces (needed now) from "read ahead" pieces. Each volume (device) has a "knee": the queue depth below which the link is idle. Read-ahead is limited by the knee, so it cannot delay due reads (`accounting.rs`, `disk.rs`). The engine uses io_uring on Linux (`scheduler/uring.rs`).
- Direct I/O on Apple: `disk/platform.rs` uses `F_NOCACHE` and `F_RDAHEAD` only under `target_os = "macos"`. iOS (`target_os = "ios"`) falls into the generic branch. Enabling the same calls on iOS is a change this fork must make and test.

Strata Metal path, read from `engine/metal/src/engine/stream.cpp` and `stream.h`. This is the path closest to iOS (Apple GPU, Apple file APIs), so it matters more than the CUDA path above:

- Cache: one LRU pool per slot size class. Classes merge the layers' slice sizes so no member wastes more than `STRATA_METAL_CLASS_WASTE` (0.15). Demand misses go into LRU victims. A slot with a read queued or running, or pinned by the current window, is not evictable (`victim`, `pin` stamp).
- Router prediction: the host computes layer l+1's router logits from layer l's FFN input (`pred`, T x 512 logits per window). `ahead()` takes the top-K experts of each token, merges them across the window (best logit wins), sorts by logit, and submits reads for the ones not resident. Layer l+2 can use a second prediction (`STRATA_METAL_PREFETCH2`, default off).
- Depth follows expert size: `STRATA_METAL_PREFETCH` defaults to 10 for small experts and 6 for large ones. Small experts are placed at the LRU front (MRU); large ones at the LRU back, so they are evicted first if the prediction was wrong.
- Read-ahead is cancelled if the layer is reached before it starts (`pre_cancel_`). Demand reads that wait on a queued read-ahead promote it (`promote_slot`).
- Each expert is one `pread` with `F_NOCACHE` and `F_RDAHEAD=0` (`open_file`). An optional expert-contiguous copy file (`<gguf>.experts`) makes each expert one request; it is checked against the GGUF at open.
- Memory growth: the arena grows in steps (`STRATA_METAL_ARENA_STEP_GB`) and asks the OS before each step (`arena_grow`). On macOS, slots can be wired (`STRATA_METAL_WIRE_ARENA`). Both matter for iOS, where the app is killed rather than swapped.
- Ordering: the read-ahead for layer l+1 is issued before the wait for layer l's misses only when `set_ahead_before_wait` is on. Qwen keeps the default order.

What this changes in the plan:

- The cache policy follows the Metal path: per-size-class LRU, with router-predicted read-ahead that pins its slots. The CUDA path's fill-and-swap design is for a fixed VRAM pool and is not the model for iOS. My earlier note "do not start with plain LRU" was based on the CUDA path only and is withdrawn.
- Speculative reads must not evict slots that demand reads still need. Use the pin stamp and do not evict a slot with a read in flight.
- Read-ahead needs a bounded depth per window and a "drop if late" rule (the layer was reached before the read started). Use the Metal path's cancellation rule first. The Magnitude knee-based budget is a later refinement.
- Due reads and read-ahead reads should use separate I/O threads, as Magnitude does.
- Strata's Metal engine is written for macOS. The file calls should be the same on iOS (`F_NOCACHE` is expected in the iOS SDK; confirm on device). The memory calls (`sysctl hw.memsize`, `recommended_working_set`, wiring) do not, and must be replaced with iOS equivalents such as `os_proc_available_memory()`.

## 5. Proposed design for this fork

Keep the change small and isolated, so upstream merges stay simple (see [FORK.md](../../FORK.md)).

1. Resident set (always loaded): embeddings, output head, attention and linear-attention weights, norms, routers, shared experts. Size is known at load time.
2. Expert store: each expert slice (gate, up, down of one expert in one layer) is addressable by (layer, expert id) with a known file offset and size. The loader records these offsets.
3. Expert cache: a fixed byte budget, computed from `os_proc_available_memory()` at load time, minus the resident set and a safety margin. Entries are whole expert slices. Per-size-class LRU pools, following the Strata Metal path (see 4.3). Slots pinned by the current window or with a read in flight are not evictable.
4. Reads: on a cache miss, read the slice with `pread` (or an unbuffered equivalent) into a staging buffer, then wrap it for Metal. Do not rely on OS paging to decide what stays resident.
5. Prefetch: apply layer L+1's router to layer L's FFN input to get predicted logits. Take the top-K per token (K about 6 to 10, by expert size), merge across the window by best logit, and submit async reads for the experts not resident. Cancel a read if its layer is reached before it starts. Overlap the reads with the compute of layer L.
6. Cold experts: the first version reads and then computes on the GPU. Measure CPU compute for cold experts before adding that path.

Phases:

- P0 measure: run the current code on the iPhone 17 Pro Max with mmap on and off. Record tokens per second, peak memory, page-in activity and time per layer. This is the baseline.
- P1 expert store and cache: add the (layer, expert) index and a fixed budget cache.
- P2 async prefetch: one-layer lookahead with a background read thread.
- P3 iOS budget: derive the budget from `os_proc_available_memory()`, and re-check it under memory warnings.
- P4 tuning: eviction policy, cache size, and the CPU path for cold experts, decided from measurements.

Each phase must be built and tested on iOS before the next starts.

## 6. Risks

- Metal may count mapped pages toward the working set. If so, the mmap baseline may already fail on iPhone.
- Flash read speed limits decode speed on cache misses. Cache hit rate decides whether the design is usable.
- iOS terminates the app under memory pressure. The budget must leave room for the system.
- The PLE n-gram table and hyper-connections add tensors that the simple expert model does not cover. Their memory placement must be decided.
