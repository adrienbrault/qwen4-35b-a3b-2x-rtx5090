#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Per-prompt image cap probe: agent-shaped screenshot histories of growing length, beside decoding neighbours.

    python3 -I image_cap_probe.py --base http://127.0.0.1:18022 --cap 128 [--bg 15] \
        [--ladder 1280x800:1,16,32,64,128,129 --ladder 1920x1080:16,64,120,128] [--tag img128]
    python3 -I image_cap_probe.py --selftest

Each step sends one conversation of N turns, each a user turn holding one PNG screenshot (WxH, one colour of a
six-colour palette, its first pixels random so neither the prefix cache nor the encoder cache can reuse an image of
another step or request) and the text "Screenshot k of the app.", then an assistant "Noted."; a last user turn asks the
colour of screenshot N (reasoning_effort none, temperature 0, streamed with usage). A step records the HTTP status and
error text, prompt tokens, time to first token, the answer and whether it names the colour; host MemAvailable every
0.2 s (its lowest value and its drop from the step's start) and the GPUs' memory.used every second (largest value).
With --bg K, K background streams decode throughout (each restarted when it ends): with K = 15 the step is the 16th
request, as at c16 (--max-num-seqs 16). The step then records the neighbours' summed decode rate over the 10 s before
the request and during its prefill (time to first token), and their largest gap between stream frames in the prefill.
Expectation per step: N <= cap and an estimated prompt inside --window: 200 and the right colour; N > cap: a 400
naming the image limit; a prompt past the window: a 400 for length. Guard: a step whose projected host-memory drop
(bytes per image token: one float32 copy of the pixels until a step of >= 16K image tokens has completed, then the
largest measured drop per token, times the step's image tokens) would leave less than --mem-floor-gib available is skipped.
Runs on the serving host (reads /proc/meminfo, runs nvidia-smi). One JSON line per step, then a summary line.
"""
import argparse, base64, json, random, struct, subprocess, threading, time, urllib.error, urllib.request, zlib

PALETTE = {"red": (220, 30, 30), "green": (30, 170, 60), "blue": (30, 80, 220), "yellow": (240, 210, 30),
           "black": (12, 12, 12), "white": (245, 245, 245)}
PATCH = 32  # Qwen4 vision: 16-pixel patches merged 2x2 -> one token per 32x32 pixels
PRIOR_BYTES_PER_TOKEN = 4 * 3 * 2 * 16 * 16 * 4  # 24,576: one float32 copy of a token's pixel patches


def png(w, h, rgb, rng):
    """An RGB PNG of one colour whose first 16 pixels are random (a distinct image hash per call)."""
    first = bytes(rng.randrange(256) for _ in range(48)) + bytes(rgb) * (w - 16)
    raw = b"\x00" + first + (b"\x00" + bytes(rgb) * w) * (h - 1)

    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 1)) + chunk(b"IEND", b""))


def image_tokens(w, h):
    """Placeholder tokens of one image after Qwen2-VL's smart resize (inside the checkpoint's pixel bounds)."""
    return max(1, round(w / PATCH)) * max(1, round(h / PATCH))


def conversation(n, w, h, rng):
    names = list(PALETTE)
    colours = [rng.choice(names) for _ in range(n)]
    msgs = [{"role": "user", "content": f"[{rng.random()}] Here are screenshots of the app as I work."}]
    for k, c in enumerate(colours, 1):
        url = "data:image/png;base64," + base64.b64encode(png(w, h, PALETTE[c], rng)).decode()
        msgs += [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}},
                                              {"type": "text", "text": f"Screenshot {k} of the app."}]},
                 {"role": "assistant", "content": "Noted."}]
    msgs.append({"role": "user", "content": f"What is the main colour of screenshot {n}? Answer with one word."})
    return msgs, colours[-1]


def post(url, body, timeout):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(req, timeout=timeout)


def stream(base, body, timeout, on_frame=None):
    """Streamed chat completion -> (status, error text, ttft, text, usage); on_frame(time, completion tokens)."""
    t0, ttft, text, usage = time.time(), None, "", None
    try:
        with post(base + "/v1/chat/completions", body, timeout) as r:
            for line in r:
                if not line.startswith(b"data:") or line.strip() == b"data: [DONE]":
                    continue
                d = json.loads(line[5:])
                if d.get("error"):  # vLLM reports a failure after the 200 header as an error frame
                    e = d["error"]
                    return (e.get("code") if isinstance(e, dict) else None) or "stream-error", json.dumps(e)[:400], \
                        ttft, text, usage
                usage = d.get("usage") or usage
                for ch in d.get("choices") or []:
                    delta = ch.get("delta") or {}
                    piece = (delta.get("content") or "") + (delta.get("reasoning_content") or delta.get("reasoning") or "")
                    if piece and ttft is None:
                        ttft = time.time() - t0
                    text += delta.get("content") or ""
                    if piece and on_frame:
                        on_frame(time.time(), (d.get("usage") or {}).get("completion_tokens"))
        return 200, None, ttft, text, usage
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(errors="replace")[:400], None, "", None
    except Exception as e:  # timeouts and dropped connections: recorded, not raised
        return None, f"{type(e).__name__}: {e}"[:400], None, "", None


class Neighbours:
    """K decoding streams, each restarted when it ends; frames[i] = [(time, completion tokens or None, generation)],
    the generation counting the stream's requests, so differences are taken only inside one request."""

    def __init__(self, base, model, k):
        self.base, self.model, self.frames, self.stop = base, model, [[] for _ in range(k)], threading.Event()
        self.errors, self.cus = [], True  # cus: continuous usage stats in the stream (dropped if the server rejects it)
        for i in range(k):
            threading.Thread(target=self.run, args=(i,), daemon=True).start()

    def run(self, i):
        g = 0
        while not self.stop.is_set():
            g += 1
            opts = {"include_usage": True, **({"continuous_usage_stats": True} if self.cus else {})}
            body = {"model": self.model, "messages": [{"role": "user", "content": f"[bg-{i}-{random.random()}] Write a "
                    "long essay about caches."}], "max_tokens": 16000, "min_tokens": 16000, "temperature": 0,
                    "stream": True, "stream_options": opts, "reasoning_effort": "low"}
            n0 = len(self.frames[i])

            def frame(t, ct, f=self.frames[i], g=g):
                f.append((t, ct, g))
                if self.stop.is_set():
                    raise InterruptedError
            status, err, *_ = stream(self.base, body, 1800, frame)
            if self.stop.is_set():
                break
            if status == 400 and self.cus and "continuous_usage_stats" in (err or ""):
                self.cus = False
                continue
            if status != 200 or len(self.frames[i]) == n0:  # a rejected or empty stream must not spin
                self.errors.append(f"{status}: {err}"[:200])
                time.sleep(2)

    def wait(self, seconds=300):
        t0 = time.time()
        while not all(self.frames) and time.time() - t0 < seconds:
            time.sleep(0.2)
        return all(self.frames)

    def rate(self, a, b):
        """Summed decode tokens per second over [a, b]: the tokens between consecutive frames of one request inside
        the window (usage counters; one per frame where a stream has none), over the window's length."""
        tot, units = 0.0, set()
        for f in self.frames:
            inside = [x for x in f if a <= x[0] <= b]
            for (t0, c0, g0), (t1, c1, g1) in zip(inside, inside[1:]):
                if g0 != g1:
                    continue
                if c0 is not None and c1 is not None:
                    tot += c1 - c0; units.add("tokens")
                else:
                    tot += 1; units.add("frames")
        return round(tot / max(b - a, 1e-6), 1), "+".join(sorted(units)) or None

    def max_gap(self, a, b):
        """Largest gap between consecutive frames of one request, around [a, b]."""
        gaps = []
        for f in self.frames:
            inside = [x for x in f if a - 1 <= x[0] <= b + 1]
            gaps += [y[0] - x[0] for x, y in zip(inside, inside[1:]) if x[2] == y[2]]
        return round(max(gaps) * 1e3) if gaps else None


SERVING = ("vllm-rs", "vllm", "VLLM::EngineCor", "VLLM::Worker_TP", "VLLM::APIServer")


def cpu_by_process():
    """CPU seconds (user + system, all threads) of the serving processes, by command name (summed over same-named)."""
    out, tick = {}, 100.0  # Linux USER_HZ
    try:
        pids = [d for d in __import__("os").listdir("/proc") if d.isdigit()]
    except OSError:
        return out
    for pid in pids:
        try:
            with open(f"/proc/{pid}/stat") as f:
                st = f.read()
        except OSError:
            continue
        comm, rest = st[st.index("(") + 1:st.rindex(")")], st[st.rindex(")") + 2:].split()
        if comm in SERVING:
            out[comm] = out.get(comm, 0.0) + (int(rest[11]) + int(rest[12])) / tick
    return out


class Sampler:
    """MemAvailable every 0.2 s and the GPUs' memory.used every 1 s, while active."""

    def __init__(self):
        self.min_avail, self.gpu_max, self.stop = None, None, threading.Event()

    @staticmethod
    def avail():
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024

    @staticmethod
    def gpu():
        try:
            out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=10).stdout
            return [int(x) for x in out.split()]
        except Exception:
            return None

    def __enter__(self):
        self.start_avail = self.min_avail = self.avail()
        self.gpu_before = self.gpu_max = self.gpu()
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()
        return self

    def loop(self):
        n = 0
        while not self.stop.wait(0.2):
            self.min_avail = min(self.min_avail, self.avail())
            n += 1
            if n % 5 == 0:
                g = self.gpu()
                if g and self.gpu_max:
                    self.gpu_max = [max(x, y) for x, y in zip(g, self.gpu_max)]

    def __exit__(self, *exc):
        self.stop.set()
        self.thread.join()


def classify(status, err, cap, n):
    if status == 200:
        return "ok"
    text = (err or "").lower()
    if status == 400 and any(s in text for s in ("context length", "too long", "max_model_len", "maximum model length")):
        return "length"
    if status == 400 and "at most" in text and "image" in text:
        return "cap"
    return "error"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:18022")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--cap", type=int, help="the server's per-prompt image cap (required except for --selftest)")
    ap.add_argument("--ladder", action="append", help="WxH:n1,n2,... (repeatable)")
    ap.add_argument("--bg", type=int, default=15)
    ap.add_argument("--window", type=int, default=262144)
    ap.add_argument("--mem-floor-gib", type=float, default=4.0)
    ap.add_argument("--timeout", type=int, default=1200)
    ap.add_argument("--tag", default="")
    ap.add_argument("--repeat", action="store_true", help="send each step's body again, identical: the warm TTFT "
                    "(processor cache, encoder and prefix cache) of a history the server has seen")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if a.cap is None:
        ap.error("--cap is required")
    ladders = a.ladder or ["1280x800:1,16,32,64,128,129", "1920x1080:16,64,120,128"]
    rng = random.Random()
    nb = Neighbours(a.base, a.model, a.bg) if a.bg else None
    if nb and not nb.wait():
        nb.stop.set()
        print(json.dumps({"tag": a.tag, "abort": "background streams did not start", "errors": nb.errors[:3]}),
              flush=True)
        return 2
    time.sleep(10 if nb else 0)
    # Host bytes per image token, for the guard (pixel tensors scale with the image size): one float32 copy of a
    # token's pixels until a step of >= 16K image tokens has completed (smaller drops are noise), then the largest
    # drop per token of those steps.
    measured, rows, bad, prev_t1 = [], [], 0, 0.0
    for spec in ladders:
        size, counts = spec.split(":")
        w, h = (int(x) for x in size.split("x"))
        for n in (int(x) for x in counts.split(",")):
            est = n * (image_tokens(w, h) + 20) + 40
            expect = "cap" if n > a.cap else "length" if est > a.window - 16 else "ok"
            row = {"tag": a.tag, "size": size, "n": n, "image_tokens": image_tokens(w, h), "est_prompt": est,
                   "expect": expect}
            per_token_drop = max(measured) if measured else PRIOR_BYTES_PER_TOKEN
            avail, projected = Sampler.avail(), per_token_drop * n * image_tokens(w, h)
            if avail - projected < a.mem_floor_gib * 2**30:  # every step: a cap or length 400 may come after processing
                row.update(got="skipped", why=f"projected host-memory drop {projected / 2**30:.1f} GiB "
                           f"of {avail / 2**30:.1f} GiB available")
                print(json.dumps(row), flush=True); rows.append(row); bad += 1
                continue
            msgs, colour = conversation(n, w, h, rng)
            body = {"model": a.model, "messages": msgs, "max_tokens": 8, "temperature": 0, "stream": True,
                    "stream_options": {"include_usage": True}, "reasoning_effort": "none"}
            cpu0 = cpu_by_process()
            with Sampler() as s:
                t0 = time.time()
                status, err, ttft, text, usage = stream(a.base, body, a.timeout)
                t1 = time.time()
            cpu1 = cpu_by_process()
            cpu = {k: round(cpu1[k] - cpu0.get(k, 0.0), 1) for k in cpu1 if cpu1[k] - cpu0.get(k, 0.0) >= 0.1}
            got = classify(status, err, a.cap, n)
            drop = s.start_avail - s.min_avail
            if status is not None and n * image_tokens(w, h) >= 16000:
                measured.append(drop / (n * image_tokens(w, h)))
            correct = got == "ok" and colour in text.lower()
            row.update(got=got, status=status, error=err, colour=colour, answer=text.strip()[:40], correct=correct,
                       prompt_tokens=(usage or {}).get("prompt_tokens"), ttft_s=None if ttft is None else round(ttft, 2),
                       wall_s=round(t1 - t0, 2), host_avail_start_gib=round(s.start_avail / 2**30, 2),
                       host_drop_gib=round(drop / 2**30, 2), host_min_gib=round(s.min_avail / 2**30, 2),
                       gpu_mib_before=s.gpu_before, gpu_mib_max=s.gpu_max, guard_bytes_per_token=round(per_token_drop),
                       cached_tokens=((usage or {}).get("prompt_tokens_details") or {}).get("cached_tokens"), cpu_s=cpu)
            if a.repeat and got == "ok":
                c0 = cpu_by_process(); w0 = time.time()
                st2, err2, ttft2, text2, usage2 = stream(a.base, body, a.timeout)
                c1 = cpu_by_process()
                row.update(warm_status=st2, warm_error=err2, warm_ttft_s=None if ttft2 is None else round(ttft2, 2),
                           warm_wall_s=round(time.time() - w0, 2), warm_correct=colour in text2.lower(),
                           warm_cached_tokens=((usage2 or {}).get("prompt_tokens_details") or {}).get("cached_tokens"),
                           warm_cpu_s={k: round(c1[k] - c0.get(k, 0.0), 1) for k in c1 if c1[k] - c0.get(k, 0.0) >= 0.1})
            if row["prompt_tokens"]:
                row["est_off"] = abs(row["prompt_tokens"] - est) > 0.05 * est  # image tokens not as assumed: see the row
            if nb and ttft:
                row.update(bg=a.bg, bg_rate_before=nb.rate(max(t0 - 10, prev_t1 + 2), t0),
                           bg_rate_prefill=nb.rate(t0, t0 + ttft), bg_max_gap_ms=nb.max_gap(t0, t0 + ttft))
            row["pass"] = (got == expect) and (expect != "ok" or correct)
            bad += not row["pass"]
            print(json.dumps(row), flush=True); rows.append(row)
            prev_t1 = t1
            time.sleep(12 if nb else 0)  # neighbours back to steady decode: the next "before" window starts 2 s after t1
    if nb:
        nb.stop.set()
    ok = [r for r in rows if r.get("got") == "ok" and r.get("prompt_tokens")]
    print(json.dumps({"tag": a.tag, "summary": True, "cap": a.cap, "steps": len(rows), "failed": bad,
                      "largest_ok": max(((r["n"], r["size"]) for r in ok), default=None),
                      "host_drop_gib_max": max((r["host_drop_gib"] for r in ok), default=None),
                      "host_min_gib": min((r["host_min_gib"] for r in rows if "host_min_gib" in r), default=None)}),
          flush=True)
    return 0 if bad == 0 else 1


def selftest():
    import os
    rng = random.Random(1)
    p = png(64, 40, PALETTE["red"], rng)
    assert p[:8] == b"\x89PNG\r\n\x1a\n" and struct.unpack(">II", p[16:24]) == (64, 40)
    raw = zlib.decompress(p[p.index(b"IDAT") + 4:p.index(b"IEND") - 8])
    assert len(raw) == 40 * (1 + 64 * 3) and raw[1 + 48:1 + 51] == bytes(PALETTE["red"])
    assert png(64, 40, PALETTE["red"], rng) != p  # salted: a distinct image each call
    assert image_tokens(1280, 800) == 1000 and image_tokens(1920, 1080) == 2040 and image_tokens(2880, 1800) == 5040
    msgs, colour = conversation(3, 64, 40, rng)
    assert len(msgs) == 1 + 2 * 3 + 1 and colour in PALETTE and "screenshot 3" in msgs[-1]["content"].lower()
    assert classify(200, None, 64, 3) == "ok"
    assert classify(400, "At most 64 image(s) may be provided in one prompt.", 64, 65) == "cap"
    assert classify(400, "This model's maximum context length is 262144 tokens", 64, 60) == "length"
    assert classify(500, "boom", 64, 3) == "error"
    assert classify(400, "The decoder prompt (length 263720) is longer than the maximum model length of 262144. "
                    "Make sure that `max_model_len` is no smaller than the number of text tokens plus multimodal "
                    "tokens. For image inputs, ...", 128, 128) == "length"
    # Neighbours through the real run(): a 400 naming continuous_usage_stats drops it, each request is a generation,
    # an error frame or an empty stream is recorded and backs off.
    global stream
    real, calls, sleeps = stream, [], []
    nb = Neighbours.__new__(Neighbours)
    nb.base, nb.model, nb.frames, nb.stop, nb.errors, nb.cus = "x", "m", [[]], threading.Event(), [], True

    def fake(base, body, timeout, on_frame=None):
        calls.append(body["stream_options"])
        if len(calls) == 1:
            return 400, "continuous_usage_stats is not supported", None, "", None
        if len(calls) in (2, 3):
            k = len(calls) - 2
            for j, (t, c) in enumerate([(0.0, 10), (1.0, 60), (2.0, 110)] if k == 0 else [(2.5, 2), (3.0, 30)]):
                on_frame(t, c)
            return 200, None, 0.1, "x", None
        if len(calls) == 4:
            return 200, None, None, "", None  # empty stream
        nb.stop.set()
        return 200, None, None, "", None
    stream, time_sleep = fake, time.sleep
    time.sleep = lambda x: sleeps.append(x)
    try:
        nb.run(0)
    finally:
        stream, time.sleep = real, time_sleep
    assert "continuous_usage_stats" in calls[0] and "continuous_usage_stats" not in calls[1] and not nb.cus
    assert [x[2] for x in nb.frames[0]] == [2, 2, 2, 3, 3], nb.frames[0]
    assert sleeps == [2] and len(nb.errors) == 1, (sleeps, nb.errors)
    nb.frames.append([(0.0, None, 1), (0.5, None, 1), (1.0, None, 1)])
    r, unit = nb.rate(0.0, 4.0)  # tokens 100 + (30 - 2) across the restart, 2 frames: 130 over 4 s
    assert abs(r - 130 / 4) < 0.06 and unit == "frames+tokens", (r, unit)
    assert nb.max_gap(0.0, 3.0) == 1000  # the restart gap (2.0 -> 2.5) is not a stall
    if os.path.exists("/proc/meminfo"):  # Linux; macOS has none
        assert Sampler.avail() > 0
        assert isinstance(cpu_by_process(), dict)
    print("image_cap_probe selftest: OK (PNG layout and salt, token estimates 1000/2040/5040, conversation shape, "
          "400 classes incl. vLLM's length text, neighbours through run(): usage-stats fallback, generations, back-off, "
          "rates across restarts and frame fallback, gaps within one request)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
