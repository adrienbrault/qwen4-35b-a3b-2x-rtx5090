#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Repeat serve-kit's greedy chat known-answer probes (N12) against a live server and count how often each answer
matches serve-kit's regex, to tell a near-tie that flips with the batch shape from a recipe that answers differently.

    python3 -I known_answer_probe.py <base-url, e.g. http://127.0.0.1:18022/v1> <label> [--n 12] [--concurrency 1,4]

Request body as serve-kit's chat probe builds it: model, the one user message, temperature 0, stream false,
max_tokens 1024. Each case runs --n times sequentially, then --n times beside (c - 1) copies of the other cases at each
extra concurrency level. One JSON line per request (label,
case, concurrency, pass, content) and a SUMMARY line per (case, concurrency). Stdlib only; no API key (loopback).
"""
import argparse, concurrent.futures as cf, json, re, sys, urllib.request

CASES = {  # name -> (prompt, serve-kit's regex)
    "chat-mult": ("What is 17*23? Answer with the number only.", r"^\s*391[.!]?\s*$"),
    "chat-canberra": ("Name the capital of Australia in one word.", r"(?i)^\s*Canberra[.!]?\s*$"),
    "chat-reverse": ("Reverse the letters of the word ELEPHANT. Answer with the reversed word only.",
                     r"(?i)^\s*TNAHPELE[.!]?\s*$"),
}


def ask(url, model, prompt):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": 1024,
            "temperature": 0, "stream": False}
    req = urllib.request.Request(url + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        msg = json.load(r)["choices"][0]["message"]
    return msg.get("content") or ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url"); ap.add_argument("label")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--concurrency", default="1,4")
    a = ap.parse_args()
    with urllib.request.urlopen(a.url + "/models", timeout=30) as r:
        model = json.load(r)["data"][0]["id"]
    names = list(CASES)
    for c in [int(x) for x in a.concurrency.split(",")]:
        for name in names:
            prompt, rx = CASES[name]
            ok = 0
            answers = {}
            with cf.ThreadPoolExecutor(max_workers=c) as ex:
                for _ in range(a.n):
                    others = [CASES[names[(names.index(name) + 1 + j) % len(names)]][0] for j in range(c - 1)]
                    futs = [ex.submit(ask, a.url, model, prompt)] + [ex.submit(ask, a.url, model, p) for p in others]
                    content = futs[0].result()
                    for f in futs[1:]:
                        f.result()
                    hit = bool(re.match(rx, content))
                    ok += hit
                    answers[content.strip()[:40]] = answers.get(content.strip()[:40], 0) + 1
                    print(json.dumps({"label": a.label, "case": name, "c": c, "pass": hit, "content": content[:80]}),
                          flush=True)
            print(f"SUMMARY {a.label} {name} c{c}: {ok}/{a.n} match; answers {json.dumps(answers)}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
