#!/usr/bin/env python3
"""Summarize a ceiling diagnosis: per qualify run, the preemptions and peak KV use; over the whole boot, KV pool use
by number of running requests (samples with no request waiting), in percent and in pool blocks.

    python3 -I ceiling_diag_summary.py <result-dir> [--blocks 1089]

Reads <dir>/metrics.txt(.gz) ("<unix time> <prometheus line>", one scrape of the engine's /metrics every 0.5 s while
the qualify runs ran) and <dir>/runs.tsv (run, start_unix, end_unix, rc). --blocks is the pool size in blocks from the
boot log ("Extended KV cache to N blocks"; 1,089 blocks of 2,240 tokens on the served r8 recipe). Stdlib only.
"""
import argparse, collections, gzip, os, sys

KEEP = ("vllm:num_requests_running", "vllm:num_requests_waiting", "vllm:kv_cache_usage_perc",
        "vllm:num_preemptions_total")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--blocks", type=int, default=1089)
    a = ap.parse_args()
    path = os.path.join(a.dir, "metrics.txt")
    f = gzip.open(path + ".gz", "rt") if not os.path.exists(path) else open(path)
    rows = collections.OrderedDict()
    for line in f:
        p = line.split()
        if len(p) < 3:
            continue
        name = p[1].split("{")[0]
        if name in KEEP:
            rows.setdefault(float(p[0]), {})[name] = float(p[-1])
    rows = {t: r for t, r in rows.items() if all(k in r for k in KEEP)}
    ts = sorted(rows)
    print(f"samples {len(ts)}, pool {a.blocks} blocks")
    with open(os.path.join(a.dir, "runs.tsv")) as fr:
        runs = [l.split("\t") for l in fr.read().splitlines()[1:] if l.strip()]
    for run, t0, t1, rc in runs:
        w = [t for t in ts if float(t0) <= t <= float(t1)]
        if not w:
            continue
        hi = [t for t in w if rows[t]["vllm:kv_cache_usage_perc"] > 0.85]
        pre = rows[w[-1]]["vllm:num_preemptions_total"] - rows[w[0]]["vllm:num_preemptions_total"]
        peak = max(rows[t]["vllm:kv_cache_usage_perc"] for t in w)
        print(f"run {run}: preemptions +{pre:.0f}, peak KV use {100 * peak:.1f} % ({peak * a.blocks:.0f} blocks), "
              f"KV use above 85 % for {0.5 * len(hi):.1f} s")
    by = collections.defaultdict(list)
    for t in ts:
        r = rows[t]
        if r["vllm:num_requests_waiting"] == 0:
            by[int(r["vllm:num_requests_running"])].append(r["vllm:kv_cache_usage_perc"])
    print("running  samples  KV use p10 / p50 / max (%)   blocks p10   blocks p10 per request")
    for k in sorted(by):
        v = sorted(by[k])
        p10, p50 = v[len(v) // 10], v[len(v) // 2]
        per = f"{p10 * a.blocks / k:6.1f}" if k else "     -"
        print(f"{k:7d}  {len(v):7d}  {100 * p10:6.2f} / {100 * p50:6.2f} / {100 * v[-1]:6.2f}   "
              f"{p10 * a.blocks:10.0f}   {per}")


if __name__ == "__main__":
    sys.exit(main())
