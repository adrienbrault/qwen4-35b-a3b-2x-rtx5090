#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Drive a live server with a mix of sampling classes at once, so a candidate-exchange verify boot
(FLAN_CAND_SAMPLE=verify) compares its fast path against the batch-sharded sampler on real logits for every class.

    python3 -I sampled_probe.py <base-url, e.g. http://127.0.0.1:18022/v1> [--rounds 4] [--concurrency 16]
        [--classes defaults,k20_t07,p095]   (a subset, e.g. only fast-path classes so no step falls back)

Classes per round:
- no sampling fields (the checkpoint's generation_config defaults: top_k 20, top_p 0.95, T 1.0);
- greedy;
- T 0.7 with top_k 20 / 64 / 200 / 300;
- top_p 0.8 and 0.95;
- min_p 0.05;
- min_tokens;
- logprobs;
- presence penalty;
- a JSON-schema response format.
Each request asks for a short varied text, 200-600 tokens. One JSON line per request (class, finish reason, tokens,
error) and a SUMMARY line. The verdict is in the server's log (the cand-sample counter lines that
docker/overlay/r7/cand_exchange.py writes), not here.
Stdlib only, loopback, no API key.
"""
import argparse, concurrent.futures as cf, json, random, sys, urllib.request

TOPICS = ["a lighthouse keeper", "compilers", "sourdough", "orbital mechanics", "a chess endgame", "tide pools",
          "the history of paper", "a rainy market", "binary search", "glaciers", "a jazz trio", "beekeeping"]
CLASSES = {
    "defaults": {},
    "greedy": {"temperature": 0},
    "k20_t07": {"temperature": 0.7, "top_k": 20},
    "k64_t07": {"temperature": 0.7, "top_k": 64},
    "k200_t07": {"temperature": 0.7, "top_k": 200},
    "k300_t07": {"temperature": 0.7, "top_k": 300},
    "p08": {"temperature": 1.0, "top_p": 0.8},
    "p095": {"temperature": 0.8, "top_p": 0.95},
    "minp": {"temperature": 0.9, "min_p": 0.05},
    "min_tokens": {"min_tokens": 150},  # below the smallest max_tokens (200): the server refuses min > max
    "logprobs": {"logprobs": True, "top_logprobs": 3},
    "presence": {"presence_penalty": 0.5},
    "json": {"response_format": {"type": "json_schema", "json_schema": {"name": "t", "schema": {
        "type": "object", "properties": {"title": {"type": "string"}, "lines": {"type": "array",
                                                                               "items": {"type": "string"}}},
        "required": ["title", "lines"]}}}},
}


def ask(url, model, cls, i):
    topic = random.Random(i).choice(TOPICS)
    body = {"model": model, "messages": [{"role": "user", "content": f"Write about {topic} in a few paragraphs."}],
            "max_tokens": random.Random(i + 7).randint(200, 600), "reasoning_effort": "none", **CLASSES[cls]}
    req = urllib.request.Request(url + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            d = json.load(r)
        c = d["choices"][0]
        return {"cls": cls, "finish": c.get("finish_reason"), "tokens": d["usage"]["completion_tokens"], "error": None}
    except Exception as e:  # report, keep going: the server log is the verdict
        return {"cls": cls, "finish": None, "tokens": 0, "error": str(e)[:200]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--classes", default=",".join(CLASSES))
    a = ap.parse_args()
    classes = a.classes.split(",")
    unknown = [c for c in classes if c not in CLASSES]
    if unknown:
        ap.error(f"unknown classes {unknown}; known: {list(CLASSES)}")
    with urllib.request.urlopen(a.url + "/models", timeout=30) as r:
        model = json.load(r)["data"][0]["id"]
    jobs = [(c, r * 100 + j) for r in range(a.rounds) for j, c in enumerate(classes)]
    random.Random(1).shuffle(jobs)
    errors = 0
    with cf.ThreadPoolExecutor(a.concurrency) as ex:
        for res in ex.map(lambda job: ask(a.url, model, *job), jobs):
            errors += res["error"] is not None
            print(json.dumps(res), flush=True)
    print(f"SUMMARY requests={len(jobs)} errors={errors} classes={len(classes)} concurrency={a.concurrency}")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
