#!/usr/bin/env python3
# Estimates what a contiguous per-expert layout ("fused": the gate, up and down slices of an expert next to each other
# in the file) would save in reads, from a routing trace of the MoE cache (LLAMA_MOE_CACHE_TRACE):
#   python3 scripts/moe-cache-layout.py --cache-mib 2160 trace-0000.mct [trace-0001.mct ...]
# The traces are concatenated in the order given. The replay is the demand path of scripts/moe-cache-tune.py
# (no read-ahead, no CPU share), on ubatches of at most MAX_BATCH tokens, which is the path that reads expert by expert.
# Reads are counted as moe_cache_reader splits them: stage_fills merges experts that are consecutive in id and slot
# into one range per tensor, and each range is read in pieces of at most moe_cache_reader::slot_size.

import argparse
import importlib.util
import math
import os
import sys

SLOT_SIZE = 2 * 1024 * 1024  # moe_cache_reader::slot_size


def load_tune():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "moe-cache-tune.py")
    spec = importlib.util.spec_from_file_location("moe_cache_tune", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def runs_of(fills):
    """lengths of the runs of fills (expert, slot), sorted by expert, consecutive in both"""
    runs = []
    i = 0
    while i < len(fills):
        n = 1
        while i + n < len(fills) and fills[i + n][0] == fills[i][0] + n and fills[i + n][1] == fills[i][1] + n:
            n += 1
        runs.append(n)
        i += n
    return runs


def pieces(nbytes):
    return max(1, math.ceil(nbytes / SLOT_SIZE))


def analyse(tune, trace, size_mib, skip_tokens):
    n_layer, n_expert_used, groups, records = trace
    caches, group_of = [], {}
    for ig, g in enumerate(groups):
        n = tune.n_slots_of(g, size_mib, 0, n_expert_used)
        caches.append(tune.ClassLRU(g.layers, g.n_expert, n) if n > 0 else None)
        group_of.update((il, ig) for il in g.layers)
    if all(c is None for c in caches):
        sys.exit(f"a {size_mib} MiB cache holds no slots for this trace")

    first = min(il for il, _, _ in records)
    seen = tokens = 0
    st = {"misses": 0, "runs": 0, "bytes": 0, "reads_now": 0, "reads_fused": 0, "plans": 0, "plans_with_miss": 0}
    for il, n_used, ids in records:
        n_tokens = len(ids) // n_used
        if il == first:
            seen += n_tokens
            if seen > skip_tokens:
                tokens += n_tokens
        count = seen > skip_tokens
        g, c = groups[group_of[il]], caches[group_of[il]]
        if c is None or n_tokens > tune.MAX_BATCH or min(n_tokens * n_used, g.n_expert) > c.n_slots:
            continue
        uniq = sorted(set(e for e in ids if e >= 0))
        missing = [e for e in uniq if c.slot_map[il][e] >= c.n_slots]
        c.plan(il, ids, n_used, 0, lambda n: 0)
        if not count:
            continue
        st["plans"] += 1
        if not missing:
            continue
        st["plans_with_miss"] += 1
        fills = [(e, c.slot_map[il][e]) for e in missing]
        runs = runs_of(fills)
        st["misses"] += len(missing)
        st["runs"] += len(runs)
        st["bytes"] += len(missing) * g.expert_bytes
        for n in runs:
            st["reads_now"] += sum(pieces(n * nb2) for nb2 in g.nb2)
            st["reads_fused"] += pieces(n * g.expert_bytes)
    st["tokens"] = max(tokens, 1)
    st["n_tensors"] = sorted({len(g.nb2) for g in groups})
    st["expert_mib"] = sorted({round(g.expert_bytes / 2**20, 3) for g in groups})
    return st


def main():
    ap = argparse.ArgumentParser(description="reads saved by a contiguous per-expert layout, from MoE cache traces")
    ap.add_argument("--cache-mib", type=int, required=True, help="moe_cache_size of the traced run, in MiB")
    ap.add_argument("--skip-tokens", type=int, default=0, help="tokens to replay before counting (cache warm-up)")
    ap.add_argument("traces", nargs="+", help="LLAMA_MOE_CACHE_TRACE files, in order")
    args = ap.parse_args()

    tune = load_tune()
    trace = tune.concat_traces(args.traces)
    st = analyse(tune, trace, args.cache_mib, args.skip_tokens)
    t = st["tokens"]
    print(f"tokens counted: {t}, cached-layer plans: {st['plans']}, plans with a miss: {st['plans_with_miss']}")
    print(f"expert tensors per layer: {st['n_tensors']}, MiB per expert: {st['expert_mib']}")
    if st["misses"] == 0:
        print("no misses: the layout cannot matter for this trace")
        return
    print(f"misses: {st['misses'] / t:.1f}/token, {st['bytes'] / 2**20 / t:.2f} MiB/token, "
          f"{st['misses'] / st['runs']:.2f} experts per merged run")
    now, fused = st["reads_now"], st["reads_fused"]
    print(f"reads now:   {now / t:.1f}/token, {st['bytes'] / now / 1024:.0f} KiB each")
    print(f"reads fused: {fused / t:.1f}/token, {st['bytes'] / fused / 1024:.0f} KiB each "
          f"({100.0 * (1 - fused / now):.0f}% fewer reads, same bytes)")


if __name__ == "__main__":
    main()
