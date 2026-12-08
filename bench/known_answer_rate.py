#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""known_answer_rate.py -- the first-answer-token margin of sonde-llm's greedy chat known-answer prompts.

    python3 -I known_answer_rate.py <base-url .../v1> <tag> [--n 8]

sonde-llm's known-answer check (N12) sends each chat prompt once, greedy (temperature 0, max_tokens 1024), and matches
the answer with a regex: `chat-canberra` wants `^\\s*Canberra[.!]?\\s*$`, so a correct answer in markdown bold,
"**Canberra**", fails it. This sends each of the three chat prompts n times greedy with logprobs and top_logprobs 5 and
prints, per request: the content, the regex verdict, and the top-5 alternatives with logprobs at the first content token
(the last tokens of the logprobs list whose text joins to the content; reasoning tokens come before). A summary line per
prompt gives the answers and the median logprob gap between the chosen first token and the best other one. Same prompt
and request shape as sonde-llm's, so the margins of two recipes, or of a recipe and the BF16 model, compare directly."""
import argparse, json, re, statistics, sys, urllib.request

CASES = {  # name: (prompt, sonde's regex)
    "chat-mult": ("What is 17*23? Answer with the number only.", r"^\s*391[.!]?\s*$"),
    "chat-canberra": ("Name the capital of Australia in one word.", r"(?i)^\s*Canberra[.!]?\s*$"),
    "chat-reverse": ("Reverse the letters of the word ELEPHANT. Answer with the reversed word only.",
                     r"(?i)^\s*TNAHPELE[.!]?\s*$"),
}

def first_content_token(lps, content):
    """Index of the first content token: the shortest suffix of the token list (trailing special tokens such as
    <|im_end|> dropped) whose texts join to the content."""
    acc, end = "", len(lps)
    while end and re.fullmatch(r"<\|[a-z_]+\|>", lps[end - 1]["token"]):  # trailing <|im_end|> is not in the content
        end -= 1
    for i in range(end - 1, -1, -1):
        acc = lps[i]["token"] + acc
        if acc.strip() == content.strip():
            return i
        if len(acc) > len(content) + 16:
            break
    return None

def one(base, name):
    prompt, pat = CASES[name]
    body = {"model": "qwen4-35b-a3b", "messages": [{"role": "user", "content": prompt}], "max_tokens": 1024,
            "temperature": 0, "logprobs": True, "top_logprobs": 5}
    req = urllib.request.Request(base.rstrip("/") + "/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        ch = json.load(r)["choices"][0]
    text = ch["message"].get("content") or ""
    lps = (ch.get("logprobs") or {}).get("content") or []
    i = first_content_token(lps, text) if lps else None
    top, gap = None, None
    if i is not None:
        top = [(t["token"], round(t["logprob"], 4)) for t in lps[i].get("top_logprobs", [])]
        chosen = lps[i]["logprob"]
        others = [lp for tok, lp in top if tok != lps[i]["token"]]
        gap = round(chosen - max(others), 4) if others else None
    return {"case": name, "content": text[:120], "pass": bool(re.match(pat, text)), "first_index": i,
            "first_token": lps[i]["token"] if i is not None else None, "gap": gap, "top5": top}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("tag")
    ap.add_argument("--n", type=int, default=8)
    a = ap.parse_args()
    bad = 0
    for name in CASES:
        rows = []
        for _ in range(a.n):
            try:
                row = one(a.base, name)
            except Exception as e:  # noqa: BLE001 -- one failed request is counted, not fatal
                row = {"case": name, "error": repr(e)[:200]}
                bad += 1
            rows.append(row)
            print(json.dumps({"tag": a.tag, **row}), flush=True)
        ok = [r for r in rows if "error" not in r]
        answers = {}
        for r in ok:
            answers[r["content"]] = answers.get(r["content"], 0) + 1
        gaps = [r["gap"] for r in ok if r.get("gap") is not None]
        print(json.dumps({"tag": a.tag, "summary": True, "case": name, "n": a.n,
                          "pass": sum(r["pass"] for r in ok), "answers": answers,
                          "gap_median": statistics.median(gaps) if gaps else None,
                          "located": len(gaps)}), flush=True)
    return 1 if bad else 0

if __name__ == "__main__":
    sys.exit(main())
