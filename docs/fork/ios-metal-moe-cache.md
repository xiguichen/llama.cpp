# Metal expert cache for iOS

Status: design, device-independent slot planner, and the prefetch path from the graph into
`llama_moe_cache` with a non-blocking read-ahead queue (all default off). Compile-checked on the CPU
backend with the pure planner tests; an Apple build, an end-to-end run and any speed number are still
open. See [HANDOFF.md](HANDOFF.md) for the measured CPU-path results.

## 1. Goal

Run `Qwen4-35B-A3B` (Q4_K_M, 32.9 GB, 40 layers, 256 experts, 8 used per token) on an iPhone with about
8-12 GB of RAM. The dense part and the KV cache fit in memory, the expert weights do not. The expert
weights stay in host memory and the ones a token needs are read from flash ahead of time.

Two constraints shape the design:

1. The expert matmuls must run on Metal. A CPU matmul here would leave the GPU idle and split the graph on
   every layer.
2. The read-ahead must start before the layer needs the experts. A demand-only cache measured 63.1% hits;
   router prediction with a one-layer window measured 66.0% at 32 slots on the CPU path.

## 2. Why `llama_expert_stream` cannot run with `n_gpu_layers = 999`

The fork's CPU path (`src/llama-expert-stream.cpp`) allocates its slot banks on the CPU backend and swaps
`up_exps` / `gate_exps` / `down_exps` for those CPU tensors in `build_moe_ffn`. The scheduler then places
the expert `MUL_MAT_ID` on the CPU. It also uses `GGML_OP_CUSTOM` for the slot lookup and the prediction
node, and custom ops are CPU-only, so each layer would add a split.

That path is still useful for measurement on a machine without a GPU. It is not the path to ship on iOS.

## 3. Reuse `llama_moe_cache` as the device transport

The upstream cache (`src/llama-moe-cache.cpp`) already does the device part:

- Layers with the same expert layout share a group, and a group has one bank per expert tensor on one
  device. The bank holds `n_slots + n_zero + 1` copies of the expert.
- The selected experts are looked up in a host slot map with `get_rows`. The scheduler copies the map to
  the device, and the copy callback (`llama_moe_cache::copy`) plans the demand misses and uploads them.
- `moe_cache_reader` already reads the mmap'd experts with direct I/O. It has an iOS path (`F_NOCACHE`,
  page aligned reads) and it already writes through a CPU staging buffer when the device has no pinned
  host buffer type.
- The cache only handles layers whose expert tensors are host weights, so it can coexist with Metal
  attention. The app keeps the experts in the CPU buffer with the `--cpu-moe` tensor override and offloads
  everything else with `n_gpu_layers = 999`.

On iOS the default Metal buffer type is shared (unified memory, `use_shared_buffers` is true for a device
with `has_unified_memory`). A bank slot is therefore CPU writable, and `ggml_backend_tensor_set_async` is a
`memcpy` for a shared Metal buffer. The device reads the slot after the next command buffer, so a
background fill is safe as long as the slot is not read by a command buffer that is already in flight.

What is missing is the read-ahead. This document adds it to `llama_moe_cache` instead of building a second
cache.

## 4. Data flow

For layer `il`, `build_moe_ffn` keeps the current demand lookup. Add one prediction:

1. While building layer `il`, apply the router of layer `il + 1` to this layer's expert input `cur`:
   `logits_next = gate_inp[il + 1] * cur`, shape `[n_expert, n_tokens]`. This is the same predictor that
   measured recall@8 = 0.57 on prefill and decode.
2. Take the top `n_used` experts per token, merge them over the window, and cap them at
   `prefetch_cap` (default 4). Do the top-k on the CPU. The router matmul stays on Metal; only the small
   logits tensor is copied to the host. The scheduler already stops at the slot-map copy and synchronizes
   to read the selected experts, so the prediction is read at the same point. The extra host work is a
   copy of the router logits (256 floats per token) and a top-k per layer.
3. In the copy callback of layer `il`, after `plan()` for `il`, call `plan_prefetch(il + 1, ...)`. The
   callback already synchronizes the backend to read the actual selected experts. Read the predicted ids in
   the same place, then queue the reads. No extra synchronization.
4. The reader reads each predicted expert into a staging slot and uploads it into the bank slot. The
   existing worker pool can do this; the new part is a non-blocking queue, so the callback does not wait
   for the read.
5. At the start of the demand callback of layer `il + 1`, wait for all fills of that layer to finish,
   then release the prediction pins and plan the demand. A prefetched expert is then a normal hit. Waiting
   for the whole batch (at most `prefetch_cap` fills) is simpler than tracking each slot and removes the
   race between a fill and a re-upload of the same slot.
6. A prediction that the layer does not use is `cold`. The next demand plan evicts cold slots before any
   used slot.

The timing is the same as the CPU path: the prediction for layer `il + 1` is planned at layer `il`, so the
reads overlap with layer `il`'s Metal split. The CPU path uses a custom op as a graph dependency. This design
uses the copy callback instead, because it already runs on the host between splits.

## 5. Slot ownership

The planner is in `src/llama-moe-cache-lru.h` (`moe_cache_lru::plan` and `plan_prefetch`). It is independent
of the device, and `tests/test-moe-cache-lru.cpp` covers it without a GPU.

State per slot:

- `pinned`: a prediction holds the slot. It is released by the demand plan of its layer, or when the
  prediction is dropped. Pinned slots are never victims.
- `cold`: the slot was filled by a prediction and not used yet. Cold slots are the first victims, so a
  wrong prediction does not push out a used expert.
- `active_layer`: the layer of the last demand plan. Its selected experts are still read by the graph, so a
  prediction for another layer must not evict them.
- `prefetch_pending[il]`: at most one prediction per layer is in flight. A second one is ignored. The demand
  plan of `il` clears it.

`plan_prefetch(il, experts, n, n_reserve, fills)` rules:

1. Do nothing if layer `il` already has a prediction, or is not cached.
2. A predicted expert that is already cached is pinned, no fill.
3. Otherwise take a victim that is not pinned, not selected by the active layer, and not selected by the
   current demand plan. If the victim is unused, `n_filled` grows.
4. Never pin more than `n_slots - n_reserve` slots. The caller passes `n_reserve = n_expert_used`, so the
   next demand plan always has enough free slots to make progress even if every selected expert misses.
5. Do not update the CRF or the last-use clock. A prediction is not a use.

`plan(il, ...)` changes:

1. After marking the selected experts `seen`, release the prediction pins of `il`.
2. Clear `cold` on a hit.
3. Choose victims among unpinned, non-selected slots; a cold slot first.
4. Set `active_layer = il` at the end.

Invariant: `slot_map[l][e] == s` iff `key_of[s] == l*n_expert + e` (for `s < n_slots`), and `n_filled` and
`n_pinned` equal the number of set entries. The randomized test checks this after every operation.

## 6. Reader changes

`moe_cache_reader::upload()` currently runs on the callback thread and waits for each piece. For read-ahead
it needs a separate `queue(backend, ranges)`:

- Reuse the worker pool and the staging ring. A staging slot stays busy until its upload event is recorded
  and later synchronized.
- The demand callback of a layer waits for the whole prediction batch of that layer before it calls
  `plan()`. The prediction pins are released only after that wait, so the reader never writes a slot that
  the planner may hand to a new fill. Keep one completion event per queued batch.
- If the ring is full, either wait for the oldest upload or drop the prediction. Dropping is safe: the
  demand miss uploads the expert as today.
- The reader mutates only the bank memory. The slot planner is mutated only by the callback thread, so the
  `moe_cache_lru` state does not need a lock.

On iOS, if the bank slot is a shared Metal buffer, the reader can `pread` directly into
`bank->data + slot*expert_size`. That removes the staging copy. Keep the staging path for backends whose
bank is not host addressable (macOS with a discrete GPU, CUDA, Vulkan).

This queue is the one open item above: `copy()` currently passes the prefetched ranges to the demand
`upload()`, which waits for every read, so a read-ahead is only correct, not concurrent.

## 7. Budget

The cache size is set by `llama_context_params.moe_cache_size` (currently `--moe-cache-mib`). It covers the
device banks, including the per-tensor scales and the zero slots. The slot maps stay in host memory and are
small.

For iOS, compute the cache size from the process limit, not from a constant:

```text
moe_cache_bytes = os_proc_available_memory()
                - attention and dense weights
                - KV cache for the requested context
                - compute buffers and the Metal residency
                - headroom for the OS and the app (about 1 GiB)
```

The per-app limit reported by LlamaServer is 6 GiB, or 8 GiB with Game Mode. The 32-slot CPU run on the
desktop had 4.0 GiB private memory at 128K context; on iOS the bank lives in the Metal budget, so the split
between host and device must be measured again. Leave the headroom first, then increase the slot count.

## 8. LlamaServer changes (after the iOS path is tested)

- Add the equivalent of `--cpu-moe` to the model params: a `llama_model_tensor_buft_override` for the
  expert tensors, plus `n_gpu_layers = 999` for everything else.
- Set `moe_cache_size` and the prefetch cap on `llama_context_params`.
- Keep the existing `llama_expert_stream` path off when the cache is on. The context already prefers
  `moe_cache` and only creates the CPU stream when `moe_cache == nullptr`.

Do not switch LlamaServer to the fork until the iOS path is built and measured.

## 9. Open risks

1. Metal `MUL_MAT_ID` with a bank of `n_slots + n_zero + 1` experts and ids below `n_slots` is untested.
   The backend already supports `MUL_MAT_ID` and reads ids at run time, so this is expected to work, but it
   must be checked on a Mac before the phone.
2. The one-layer window may be too short on the phone. On the Linux VM only 28.5% of the predicted reads
   finished before demand at cap 4. That is a load-in-time problem, not a recall problem. Measure on the
   phone before adding the two-layer lookahead.
3. Shared buffer writes from the reader thread must not race with an in-flight command buffer. The pinned
   slots and the per-slot events are the protection. There is no Thread Sanitizer for the Metal command
   buffer, so test with assertions and a debug build on the Mac.
4. Direct I/O on iOS (`F_NOCACHE`) and the page alignment of the mmap'd model files still need a device
   check.
5. The group budget split assumes all layers of a group fit the same bank. With a very small budget the
   current code disables a group. The iOS budget code must report that instead of silently turning the
   cache off.

## 10. Next steps

1. **DONE (2026-12-14, device-untested).** `plan_prefetch` is called from `llama_moe_cache::copy`; the next
   layer's router logits are built in `build_moe_ffn` as a normal GPU matmul and read with the same
   synchronize as the selected ids; `moe_cache_predict_topk` (pure, tested) merges the per-token top-k and
   caps it. New context params `moe_cache_prefetch` / `moe_cache_prefetch_cap`, both default off. The
   read-ahead keeps `n_expert_used` slots free so the next demand plan always makes progress.
2. **DONE (2026-12-14, device-untested).** `moe_cache_reader::queue()` starts the prefetch reads without
   waiting and `flush()` uploads them at the start of the next layer's `copy()`, before its `plan()` reuses
   the reserved slots. Slots are a pool: free, held by a read-ahead, or in flight after the bank upload;
   an in-flight slot is synchronized before reuse. The read-ahead is capped at a quarter of the ring so the
   demand path keeps the rest, and a range that does not fit is read through mmap when it is demanded.
   `n_running` keeps a worker's late `state[i]` write from hitting a compacted list.
3. **DONE.** Next-layer router and top-k behind a context param, default off.
4. **NEXT.** An integration test with the CPU backend as a fake device (or a Mac), so the plumbing — queue,
   flush, slot reuse, failed-read fallback — is exercised without Metal. The pure LRU tests cannot reach it.
5. Test on a Mac with Metal and a small MoE model (`--moe-cache-mib` plus the expert CPU override), then on
   the iPhone. The LlamaServer side is already wired (opt-in *Device expert cache* toggle, which sizes
   `moe_cache_size` from the KV plan); it does not set `moe_cache_prefetch` yet.
6. Replace the fixed cache size in LlamaServer with the `os_proc_available_memory()` budget (P3).
7. **DONE (2026-12-23, compile-checked and unit-tested; device-unmeasured).** Read-ahead precision and an
   adaptive per-layer cap. Each layer remembers the experts read ahead for it
   (`layer::experts_read_ahead`), and its next `copy()` counts how many its demand plan selected
   (`moe_cache_count_used`). The stats line adds `used = U of C (P%)` after `read ahead = N`; `C` counts the
   read-aheads checked so far. For decode and verify ubatches (`<= 8` tokens) each layer's
   `moe_cache_prefetch_ctl` keeps an EWMA of that precision (alpha 1/8). The cap grows by one at
   precision >= 0.6 and shrinks by one below 0.3. It starts at 4 and stays within [1, ceiling]; the
   ceiling is `moe_cache_prefetch_cap`, or the earlier default `min(4, n_slots/2)` when that is 0. So with
   the default cap of 4 the read-ahead only shrinks where it is wasted, and a higher cap lets accurate
   layers read further ahead. The periodic log also prints `adaptive read-ahead cap: min, mean, max over N
   layers`. `LLAMA_MOE_CACHE_PREFETCH_ADAPT=0` (read when the cache is created) restores the fixed cap, for
   an A/B. Pure parts tested in `tests/test-moe-cache-lru.cpp` (`test_count_used`, `test_prefetch_ctl`).
8. **Contiguous per-expert layout: assessed, not built.** Today a miss reads each expert tensor separately: 3
   ranges of ~0.32 MiB for Qwen4-35B-A3B. A file with the gate/up/down slices of each expert next to each
   other would read one ~1 MiB range instead. `scripts/moe-cache-layout.py --cache-mib N trace...` replays a
   `LLAMA_MOE_CACHE_TRACE` routing trace through the demand path of `scripts/moe-cache-tune.py`. It counts reads
   as `stage_fills` and the reader split them, now and fused. On a synthetic Qwen-shaped trace (2,160 MiB cache)
   merged runs average 1.00 experts, because victim slots are scattered. So fused saves 2/3 of the reads for
   the same bytes. That only pays if the device's flash is IOPS-bound at ~340 KiB reads with 8 threads. Next:
   capture a device trace (LlamaServer's *Record MoE routing trace* toggle writes `Documents/moe-traces/`), run
   the replay, and measure read throughput at 340 KiB vs 1 MiB on the device before writing a repack tool and
   the loader change (the banks stay per tensor, so a fused read still needs three uploads).

### Slot policy replay

`python scripts/moe-cache-tune.py --compare-policies 2160.64453125 trace.mct ...` reports
target demand uploads in MiB per routed token. Each trace starts cold; no CPU share or
predicted reads. The fractional MiB matches the 2,265,600,000 byte iOS budget (1,365
and 910 slots on the two Qwen4 groups). `baseline` uses age / 2^class, `decay` refreshes
the candidate class at eviction, and `hot` uses age / 2^(1.5 * class). MCT1 has actual
routes, not prediction logits. Across 13 iPhone samples, demand bytes rose 0.22% for
`decay` and 0.76% for `hot`. Keep `decay` replay-only and the original default.

Two independent launch environment flags (both default off, logged at context creation):

- `LLAMA_MOE_CACHE_FAVOR_HOT=1` selects `hot`. It reduced demand bytes on the 200K
  sample but not across the other 12 samples in aggregate.
- `LLAMA_MOE_CACHE_PREFETCH_GUARD=1` stops speculative fills before displacing an expert
  with current CRF >= 2 when the next layer's smoothed precision is below 60%. Every
  eighth low-precision round allows a probe. Only applies to adaptive read-ahead on
  small batches. Demand fills, unused slots and unused predictions are not blocked.

Next: run baseline vs guard alone on the same phone and prompts before changing defaults.
Native planner tests cover eviction, pin cleanup, guard bypass and recovery probes;
device speed is unmeasured.
