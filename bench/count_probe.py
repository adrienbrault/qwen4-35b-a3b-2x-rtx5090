#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Usage: python3 -I count_probe.py <base-url, e.g. http://127.0.0.1:18022/v1> <streams> <count> [churn:<gap-s>]

Long greedy counting streams at concurrency N: each stream counts 1..M, one number per line, after a filler prefix of
a different length, so decode crosses the GDN group's 2,240-token block boundaries at different steps in every stream.
Prints per stream the first line where the count breaks (or OK) and the completion token count.
churn:<gap-s>: stream i starts i * gap seconds in and counts to a length between M / 4 and M, so streams start and
finish all the time and the running count wanders across 4 <-> 5 (the GDN replay range edge) with replay debt
outstanding."""
import concurrent.futures as cf, json, random, re, sys, time, urllib.request
base, n, m = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
gap = float(sys.argv[4].split(":", 1)[1]) if len(sys.argv) > 4 and sys.argv[4].startswith("churn:") else None
lens = [m if gap is None else random.Random(i).randint(max(1, m // 4), m) for i in range(n)]
with urllib.request.urlopen(base + "/models", timeout=30) as r:
    model = json.load(r)["data"][0]["id"]
def run(i):
    m = lens[i]
    if gap is not None:
        time.sleep(i * gap)
    filler = " ".join(["note"] * (300 + 470 * i))
    prompt = f"{filler}\n\nIgnore the text above. Count from 1 to {m}, one number per line, digits only, nothing else."
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 12000,
            "temperature": 0, "reasoning_effort": "none"}
    req = urllib.request.Request(base + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.load(r)
    text = d["choices"][0]["message"]["content"] or ""
    nums = [l.strip() for l in text.strip().splitlines() if l.strip()]
    bad = next((k for k, v in enumerate(nums) if v != str(k + 1)), None)
    return {"stream": i, "prompt_tokens": d["usage"]["prompt_tokens"], "completion_tokens": d["usage"]["completion_tokens"],
            "lines": len(nums), "first_bad": bad, "bad_text": nums[bad][:40] if bad is not None else None,
            "ok": bad is None and len(nums) == m}
with cf.ThreadPoolExecutor(n) as ex:
    res = list(ex.map(run, range(n)))
for r in res:
    print(json.dumps(r))
print(f"COUNT_PROBE n={n} m={m}{'' if gap is None else f' churn={gap}s'} ok={sum(r['ok'] for r in res)}/{n}")
