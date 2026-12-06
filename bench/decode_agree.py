#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Does speculative decode on a live server emit the tokens the model itself ranks first? Teacher-forced agreement of
greedy decode with the same server's prefill argmax, for checks a NaN canary cannot make (a finite wrong state, e.g. a
missed GDN replay, shifts the next tokens' distribution; prefill never takes the replay path).

    python3 -I decode_agree.py <base-url, e.g. http://127.0.0.1:18022/v1> --tag gr [--n 32] [--concurrency 16]
        [--max-tokens 384] [--seed 0]

Phase 1: N greedy chat requests (code and prose prompts, reasoning off) at --concurrency, so the server runs 5-16
requests per step and the tail walks the count down through every size; each returns its prompt and completion token
IDs (return_token_ids) and, with --decode-logprobs, each token's logprob as decode computed it (requests with logprobs
take the unchanged sampler; the verify logits are the same). Phase 2, one request at a time: the prompt + completion
IDs as a /v1/completions prompt with prompt_logprobs=1 and max_tokens=1; per completion token its teacher-forced rank
(1 = the prefill argmax) and logprob. One JSON line per request (tokens, agreement, first disagreement, mean logprob,
and the decode-vs-prefill logprob gap of the same tokens) and a SUMMARY line. Agreement compares each arm's own text,
so it carries the trajectories' noise; the logprob gap compares two computations of the same tokens and does not:
compare arms by gap_mean / gap_p99 beside a repeat of the control (decode reads the fp8 KV cache and reduces in another
order than prefill, so neither number is 0 / 100 % on a correct engine). Stdlib only, loopback, no API key.
"""
import argparse, concurrent.futures as cf, json, random, sys, urllib.request

CODE = ["a Python LRU cache class with get/put and tests", "a Rust function that parses an INI file into a HashMap",
        "a bash script that rotates log files older than 7 days", "a TypeScript debounce helper with generics",
        "a Go HTTP handler that streams server-sent events", "a C function that reverses a singly linked list",
        "a SQL query for the top 3 products by revenue per month", "a Python asyncio worker pool with a bounded queue"]
PROSE = ["the history of the printing press", "how tides work", "a day in a lighthouse keeper's life",
         "why bread rises", "the rules of chess endgames with a king and a rook", "how glaciers carve valleys",
         "the life cycle of a honeybee colony", "a rainy night market in Taipei"]


def post(url, body, timeout=900):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("url")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--n", type=int, default=32)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--decode-logprobs", action="store_true")
    a = ap.parse_args()
    with urllib.request.urlopen(a.url + "/models", timeout=30) as r:
        model = json.load(r)["data"][0]["id"]
    rnd = random.Random(a.seed)
    prompts = []
    for i in range(a.n):
        if i % 2 == 0:
            text = f"Write {CODE[(i // 2) % len(CODE)]}. Code only, with short comments."
        else:
            text = f"Write about {PROSE[(i // 2) % len(PROSE)]} in a few paragraphs."
        prompts.append(text + f" (variant {rnd.randint(1000, 9999)})")

    def gen(i):
        d = post(a.url + "/chat/completions", {
            "model": model, "messages": [{"role": "user", "content": prompts[i]}], "max_tokens": a.max_tokens,
            "temperature": 0, "reasoning_effort": "none", "return_token_ids": True,
            **({"logprobs": True, "top_logprobs": 1} if a.decode_logprobs else {})})
        c = d["choices"][0]
        p_ids, g_ids = d.get("prompt_token_ids"), c.get("token_ids")
        if not p_ids or not g_ids:
            raise SystemExit(f"request {i}: no token IDs in the response (return_token_ids unsupported?): "
                             f"keys {sorted(d)} / {sorted(c)}")
        dlp = None
        if a.decode_logprobs:
            dlp = [float(t["logprob"]) for t in ((c.get("logprobs") or {}).get("content") or [])]
            if len(dlp) != len(g_ids):
                raise SystemExit(f"request {i}: {len(dlp)} decode logprobs for {len(g_ids)} tokens")
        return i, p_ids, g_ids, c.get("finish_reason"), dlp

    with cf.ThreadPoolExecutor(a.concurrency) as ex:
        outs = list(ex.map(gen, range(a.n)))

    tot = agree = 0
    lp_sum, per_req, gaps = 0.0, [], []
    for i, p_ids, g_ids, fin, dlp in outs:
        d = post(a.url + "/completions", {"model": model, "prompt": p_ids + g_ids, "max_tokens": 1, "temperature": 0,
                                          "prompt_logprobs": 1})
        pl = d["choices"][0].get("prompt_logprobs") or d.get("prompt_logprobs")
        if pl is None or len(pl) != len(p_ids) + len(g_ids):
            raise SystemExit(f"request {i}: prompt_logprobs missing or of length "
                             f"{None if pl is None else len(pl)} (want {len(p_ids) + len(g_ids)})")
        ranks, lps = [], []
        for j, tok in enumerate(g_ids):
            e = pl[len(p_ids) + j]
            ent = e.get(str(tok)) if isinstance(e, dict) else None
            if ent is None:
                raise SystemExit(f"request {i}: token {tok} at {j} absent from its prompt_logprobs entry")
            ranks.append(int(ent.get("rank", 0)))
            lps.append(float(ent["logprob"]))
        ok = sum(r == 1 for r in ranks)
        first = next((j for j, r in enumerate(ranks) if r != 1), None)
        tot, agree, lp_sum = tot + len(ranks), agree + ok, lp_sum + sum(lps)
        per_req.append(100.0 * ok / max(1, len(ranks)))
        g = [abs(x - y) for x, y in zip(dlp, lps)] if dlp is not None else []
        gaps += g
        print(json.dumps({"tag": a.tag, "req": i, "kind": "code" if i % 2 == 0 else "prose", "finish": fin,
                          "tokens": len(ranks), "agree_pct": round(per_req[-1], 3), "first_disagree": first,
                          "max_rank": max(ranks), "mean_logprob": round(sum(lps) / max(1, len(lps)), 5),
                          **({"gap_mean": round(sum(g) / len(g), 6), "gap_max": round(max(g), 5)} if g else {})}),
              flush=True)
    gs = sorted(gaps)
    gap = (f" gap_mean={sum(gs) / len(gs):.6f} gap_p99={gs[int(0.99 * (len(gs) - 1))]:.5f} gap_max={gs[-1]:.4f}"
           if gs else "")
    print(f"SUMMARY tag={a.tag} requests={len(outs)} tokens={tot} agree_pct={100.0 * agree / max(1, tot):.3f} "
          f"min_req_agree_pct={min(per_req):.2f} mean_logprob={lp_sum / max(1, tot):.5f}{gap} "
          f"concurrency={a.concurrency} max_tokens={a.max_tokens}")


if __name__ == "__main__":
    sys.exit(main())
