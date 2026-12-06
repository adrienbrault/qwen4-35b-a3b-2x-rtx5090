#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Cold prefill rate and its decode stall: one long cold prompt while N short streams decode.

    python3 -I prefill_probe.py --base http://127.0.0.1:18022 --ctx 32000 --reps 3 [--bg 4] [--tag base]

Each rep sends one salted prompt of about --ctx tokens (nothing cached: a fresh random salt at the top) with
max_tokens 1, streamed, and records prompt tokens / time to first token. With --bg N, N background streams with short
prompts decode throughout, and the probe also records each background stream's largest gap between output frames
while the long prompt was in prefill: the stall a chunked prefill imposes on decoding neighbours. Prints one JSON line
per rep and a summary line.
"""
import argparse, json, random, statistics, threading, time, urllib.request

WORDS = ("the of and to in is for that with on as are by this from at be it an or was which can more data system "
         "function value return error request model token cache layer kernel memory server client index buffer").split()


def post(url, body, timeout=900):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def background(base, model, i, frames, stop):
    body = {"model": model, "messages": [{"role": "user", "content": f"[bg-{i}-{random.random()}] Write a long essay "
            "about caches."}], "max_tokens": 16000, "min_tokens": 16000, "temperature": 0, "stream": True,
            "reasoning_effort": "low"}
    try:
        with post(base + "/v1/chat/completions", body) as r:
            for line in r:
                if stop.is_set():
                    break
                if line.startswith(b"data:") and b"delta" in line:
                    frames[i].append(time.time())
    except Exception as e:  # cancelled or server error: recorded, not raised
        print(f"bg {i}: {type(e).__name__}: {e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:18022")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--ctx", type=int, default=32000)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--bg", type=int, default=0)
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    frames, stop = [[] for _ in range(a.bg)], threading.Event()
    for i in range(a.bg):
        threading.Thread(target=background, args=(a.base, a.model, i, frames, stop), daemon=True).start()
    if a.bg:
        t0 = time.time()
        while not all(frames) and time.time() - t0 < 300:
            time.sleep(0.2)
        time.sleep(3)
    rates, stalls = [], []
    for rep in range(a.reps):
        rng = random.Random()
        words = " ".join(rng.choice(WORDS) for _ in range(int(a.ctx * 0.75)))
        body = {"model": a.model, "messages": [{"role": "user", "content": f"[{rng.random()}]\n{words}\n\nSay ok."}],
                "max_tokens": 1, "temperature": 0, "stream": True, "stream_options": {"include_usage": True},
                "reasoning_effort": "none"}
        t0, ttft, ptok = time.time(), None, None
        with post(a.base + "/v1/chat/completions", body) as r:
            for line in r:
                if not line.startswith(b"data:") or line.strip() == b"data: [DONE]":
                    continue
                ttft = ttft or time.time() - t0
                u = json.loads(line[5:]).get("usage")
                if u:
                    ptok = u.get("prompt_tokens")
        t1 = t0 + ttft
        gap = None
        if a.bg:
            gaps = []
            for fr in frames:
                inside = [t for t in fr if t0 - 1 <= t <= t1 + 1]
                gaps += [y - x for x, y in zip(inside, inside[1:])]
            gap = max(gaps) if gaps else None
        rates.append(ptok / ttft)
        if gap is not None:
            stalls.append(gap)
        print(json.dumps({"tag": a.tag, "rep": rep, "prompt_tokens": ptok, "ttft_s": round(ttft, 3),
                          "prefill_tok_s": round(ptok / ttft), "bg": a.bg,
                          "max_bg_gap_ms": None if gap is None else round(gap * 1e3)}), flush=True)
    stop.set()
    print(json.dumps({"tag": a.tag, "summary": True, "ctx": a.ctx, "bg": a.bg,
                      "prefill_tok_s_median": round(statistics.median(rates)),
                      "max_bg_gap_ms_median": round(statistics.median(stalls) * 1e3) if stalls else None}))


if __name__ == "__main__":
    main()
