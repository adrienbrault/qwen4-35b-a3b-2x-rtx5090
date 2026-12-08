#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""ingest_len_probe.py -- how long the served model reasons before answering sonde-llm's image-ingest question.

    python3 -I ingest_len_probe.py <base-url /v1> <tag> [--n 20] [--images 16] [--max-tokens 1024] [--concurrency 4]

The prompt is the one of the gate's image-ingest check (sonde-llm): <images> user turns, each a solid red
1280x800 PNG plus "Screenshot k of the app.", each answered "Noted.", then "What color were all the screenshots? One
word." Sent with the gate's settings except max_tokens (64 in the gate up to sonde-llm b97f9fd, 512 from 0eb5501):
stream false, the server's default sampling and reasoning effort. Per sample: completion tokens, content, finish, whether the content is "red" (the
gate's is_red: the trimmed word, case and trailing punctuation ignored) and whether it would pass at 64 tokens
(completion_tokens <= 64 and red). One summary line: median and p90 completion tokens, pass rate at 64, red rate.
The gate salts each image; this sends identical images (the prefix cache serves every sample after the first, which
changes no sampling).
"""
import argparse
import base64
import concurrent.futures as cf
import json
import statistics
import struct
import urllib.request
import zlib


def red_png(w, h):
    raw = b"".join(b"\x00" + b"\xff\x00\x00" * w for _ in range(h))
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    png = (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
           + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))
    return "data:image/png;base64," + base64.b64encode(png).decode()


def is_red(s):
    return s.strip().strip(".!\"'*` \n").lower() == "red"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base")
    ap.add_argument("tag")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--images", type=int, default=16)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--concurrency", type=int, default=4)
    a = ap.parse_args()
    url = red_png(1280, 800)
    msgs = []
    for k in range(a.images):
        msgs.append({"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                                 {"type": "text", "text": f"Screenshot {k + 1} of the app."}]})
        msgs.append({"role": "assistant", "content": "Noted."})
    msgs.append({"role": "user", "content": "What color were all the screenshots? One word."})
    model = json.load(urllib.request.urlopen(a.base + "/models", timeout=60))["data"][0]["id"]
    body = json.dumps({"model": model, "messages": msgs, "max_tokens": a.max_tokens}).encode()

    def one(i):
        req = urllib.request.Request(a.base + "/chat/completions", body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=600) as r:
            d = json.load(r)
        ch = d["choices"][0]
        content = ch["message"].get("content") or ""
        n = d["usage"]["completion_tokens"]
        return {"tag": a.tag, "i": i, "completion_tokens": n, "finish": ch["finish_reason"], "content": content[:60],
                "reasoning_chars": len(ch["message"].get("reasoning_content") or ch["message"].get("reasoning") or ""),
                "red": is_red(content), "pass_at_64": n <= 64 and is_red(content)}

    with cf.ThreadPoolExecutor(a.concurrency) as ex:
        rows = list(ex.map(one, range(a.n)))
    for r in rows:
        print(json.dumps(r), flush=True)
    toks = sorted(r["completion_tokens"] for r in rows)
    print(json.dumps({"tag": a.tag, "summary": True, "n": len(rows), "median_completion_tokens": statistics.median(toks),
                      "p90_completion_tokens": toks[min(len(toks) - 1, int(0.9 * len(toks)))], "min": toks[0],
                      "max": toks[-1], "pass_at_64": sum(r["pass_at_64"] for r in rows),
                      "red": sum(r["red"] for r in rows)}), flush=True)


if __name__ == "__main__":
    main()
