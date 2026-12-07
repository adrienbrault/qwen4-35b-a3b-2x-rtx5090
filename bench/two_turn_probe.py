#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Usage: python3 -I two_turn_probe.py <base-url, e.g. http://127.0.0.1:18022/v1> [streams=16] [count=1500]
       python3 -I two_turn_probe.py --selftest   # no network: prompt assembly, hit accounting, summary line

Two-turn prefix-cache probe: a second turn served from the prefix cache must equal the same turn served cold. With prefix
caching in Mamba "align" mode the engine stores a GDN state checkpoint at each 2,240-token block boundary; the blocks
whose boundary was crossed during decode are written by the decode-time kernel, and their only reader is a later
request whose prompt extends past them: the second turn of the conversation. This probe makes turn 2 read them.

Turn 1, all streams at once: a chat request (greedy, reasoning_effort none, "return_token_ids": true) counting to
<count> after a filler of a different length per stream, so decode crosses at least two block boundaries (one token per
digit: 1,500 numbers are about 6,400 tokens) at different steps in every stream (checked: generated tokens). From the
response: the rendered prompt's ids P1 ("prompt_token_ids", top level or in the choice) and the generated ids C1 (the
choice's "token_ids", including the final <|im_end|> when it was generated). Absent fields stop the probe with the
response's keys.

Turn 2 goes to /completions as token ids, not as chat messages. Re-rendering [user, assistant, user] through the chat
template does not reproduce C1 (the think wrapper and the assistant prefix render differently from what was generated),
so that prompt diverged at the assistant message and never read a decode-written block (2026-12-07, on r10 and on r10 with
GDN state slots alike: 42,560 cached tokens where 136,640 were due). Prompt = P1 + C1 + <|im_end|> (only when C1 does not end with it) + the
ids of "\\n<|im_start|>user\\n<follow-up><|im_end|>\\n" + G, where G is turn 1's own generation prompt: P1 from its last
<|im_start|> on, i.e. what the server's template rendered for the same reasoning setting (an empty think block
included, if any). The new user turn is Qwen's chat format, hard-coded: no endpoint renders a template continuation
of given ids, and both sends share the suffix, so its wording can change the answer, not the verdict (the cache reuse
depends on P1 + C1 only). Ids come from the server's tokenizer: POST <base minus /v1>/tokenize, else <base>/tokenize,
with add_special_tokens false; this runs before turn 1, so a missing endpoint fails in seconds. Turn 2 runs twice, all
streams at once: first cached (hot), then each stream with its own fresh cache_salt (cold).
Salts: each run draws one fresh cache_salt and sends turn 1 and the hot turn 2 with it, so the hot send can hit only
this run's turn-1 blocks (the shared filler still lets streams hit each other's prompt blocks within the run, as
before); the cold sends get one fresh salt per stream. 2026-12-07: unsalted, a
second run on the same boot hit the first run's turn-2 prefill instead of its own decode-written blocks (r10 at 4
streams after 16: 4/4 "hits" that a fresh boot would not give), because a turn 2 that misses prefills P1 + C1 in full
and sparse retention keeps its replay boundary. The salt changes no token, so lengths and verdicts compare across runs.

Pass: every stream's turn-2 tokens are equal in both sends, and per request (usage.prompt_tokens_details.cached_tokens;
the server runs --enable-prompt-tokens-details) the cached send reads at least want = (len(P1) + len(C1) - 1) // 2,240
* 2,240 tokens and the salted send none (an absent count on a salted send is read as 0: some servers omit a zero).
The - 1: the last generated token is sampled, never computed, so a block that ends on it is not cached. With
speculative decoding the drafts accepted in the last step are not cached either: a stream whose turn 1 ends at most 8
tokens past a boundary (end_past_boundary) can fall one block short; at 16 x 1,500 the closest is 66 tokens (2026-12-07
lengths). The global vllm:prefix_cache_hits_total delta is printed for information only: it moved on the salted
sends of 2026-12-07 too (one salt for all streams then, and streams 6-15 open with the same all-filler block; it may
also count other KV groups).
A mismatch prints the first differing token and both sends' top-2 logprob margins there (a near tie or a state error).
Equal tokens can hide a state error, so each stream also reports the largest top-1 logprob difference between the
sends over their common prefix (max_dlp): run the probe on a control configuration too and compare. The last line is the
TWO_TURN summary; exit 0 on PASS, 1 otherwise."""
import concurrent.futures as cf, json, os, re, sys, threading, urllib.error, urllib.request, uuid

BLOCK = 2240
TURN2_MAX_TOKENS = 48  # the five numbers and <|im_end|> are 29 tokens
FOLLOW = "Which numbers did you write on lines 1000 to 1004? Answer with those five numbers only, comma-separated."
USER_TURN = "\n<|im_start|>user\n{}<|im_end|>\n"  # Qwen chat format, between turn 1's <|im_end|> and G


class Fail(Exception):
    """A response the probe cannot use: printed to stderr, exit 1."""


def ask(i, m):
    return (" ".join(["note"] * (200 + 397 * i)) +
            f"\n\nIgnore the text above. Count from 1 to {m}, one number per line, digits only, nothing else.")


def http_get(url):
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read().decode()


def http_post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise Fail(f"POST {url}: HTTP {e.code}: {e.read().decode(errors='replace')[:500]}") from None


def _choice(d):
    return (d.get("choices") or [{}])[0]


def _keys(d):
    return f"response keys {sorted(d)}, choice keys {sorted(_choice(d))}"


def _is_ids(v):
    return isinstance(v, list) and all(isinstance(t, int) for t in v)


def prompt_ids(d):
    """The prompt's ids from a return_token_ids response: top level (chat) or in the choice (completions)."""
    for v in (d.get("prompt_token_ids"), _choice(d).get("prompt_token_ids")):
        if _is_ids(v) and v:
            return v
    raise Fail("no prompt_token_ids (return_token_ids unsupported?): " + _keys(d))


def generated_ids(d):
    """The generated ids from a return_token_ids response: the choice's token_ids (or its message's)."""
    for v in (_choice(d).get("token_ids"), (_choice(d).get("message") or {}).get("token_ids")):
        if _is_ids(v):
            return v
    raise Fail("no generated token_ids (return_token_ids unsupported?): " + _keys(d))


def cached_tokens(d):
    """usage.prompt_tokens_details.cached_tokens, None when the server did not report it."""
    v = ((d.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
    return v if isinstance(v, int) else None


def entries(d):
    """[(token text, top logprobs high to low)] from a completions (or chat) choice's logprobs."""
    lp = _choice(d).get("logprobs") or {}
    if isinstance(lp.get("content"), list):  # chat format
        rows = [(t.get("token"), t.get("logprob"), [x.get("logprob") for x in t.get("top_logprobs") or []])
                for t in lp["content"]]
    elif isinstance(lp.get("tokens"), list):  # completions format: top_logprobs are {token: logprob} dicts
        rows = [(t, own, list((top or {}).values()))
                for t, own, top in zip(lp["tokens"], lp.get("token_logprobs") or [], lp.get("top_logprobs") or [])]
    else:
        raise Fail("no logprobs in the choice: " + _keys(d))
    out = []
    for t, own, top in rows:
        vals = sorted((v for v in top if v is not None), reverse=True) or ([own] if own is not None else [])
        if not vals:
            raise Fail(f"token {t!r} has no logprob: " + _keys(d))
        out.append((t, vals))
    return out


def want(n_prompt, n_generated):
    """Turn-1 tokens a cached turn 2 must read: whole blocks, without the sampled-never-computed last token."""
    return (n_prompt + n_generated - 1) // BLOCK * BLOCK


def turn2_prompt(p1, c1, user_turn, im_start, im_end):
    """(turn-2 prompt ids, G): turn 1 verbatim, <|im_end|> unless turn 1 generated it, the new user turn, then G =
    turn 1's generation prompt (P1 from its last <|im_start|> on)."""
    k = max((j for j, t in enumerate(p1) if t == im_start), default=None)
    if k is None:
        raise Fail(f"turn-1 prompt ids hold no <|im_start|> ({im_start}): cannot find its generation prompt")
    gen = p1[k:]
    return p1 + c1 + ([] if c1 and c1[-1] == im_end else [im_end]) + user_turn + gen, gen


def compare(a, b):
    """(first differing position or None, top-2 margin there in a and in b, max top-1 logprob difference over the
    common prefix) for two turn-2 sends {"ids": [...], "ent": entries}."""
    ia, ib = a["ids"], b["ids"]
    d = next((k for k, (x, y) in enumerate(zip(ia, ib)) if x != y),
             None if len(ia) == len(ib) else min(len(ia), len(ib)))
    common = len(ia) if d is None else d
    max_dlp = max((abs(a["ent"][k][1][0] - b["ent"][k][1][0]) for k in range(common)), default=0.0)

    def margin(s):
        e = s["ent"]
        return round(e[d][1][0] - e[d][1][1], 4) if d is not None and d < len(e) and len(e[d][1]) > 1 else None
    return d, margin(a), margin(b), max_dlp


def summary(n, m, equal, hits_cached, want_total, hits_salted, hit_ok, max_dlp, ok):
    return (f"TWO_TURN n={n} m={m} equal={equal}/{n} hits_cached={hits_cached} want>={want_total} "
            f"hits_salted={hits_salted} hit_ok={hit_ok} max_dlp={max_dlp:.5f} PASS={ok}")


def run(base, n, m, post=http_post, get=http_get, out=print, run_salt=None):
    """run_salt: turn 1's and the hot turn 2's cache_salt; None draws a fresh one (the selftest pins it)."""
    base = base.rstrip("/")
    run_salt = run_salt or uuid.uuid4().hex
    root = re.sub(r"/v1$", "", base)
    model = json.loads(get(base + "/models"))["data"][0]["id"]

    def tokenize(text):
        errs = []
        for url in (root + "/tokenize", base + "/tokenize"):
            try:
                d = post(url, {"model": model, "prompt": text, "add_special_tokens": False})
            except (OSError, ValueError, Fail) as e:
                errs.append(f"{url}: {e}")
                continue
            if _is_ids(d.get("tokens")):
                return d["tokens"]
            errs.append(f"{url}: no 'tokens', keys {sorted(d)}")
        raise Fail(f"cannot tokenize {text!r}: " + "; ".join(errs))

    def single(text):
        v = tokenize(text)
        if len(v) != 1:
            raise Fail(f"{text!r} is not one token: {v}")
        return v[0]

    def hits():  # information only
        try:
            text = get(root + "/metrics")
        except (OSError, ValueError):
            return None
        pattern = r"^vllm:prefix_cache_hits_total(?:\{[^}]*\})? ([0-9.e+]+)$"
        return sum(float(v) for v in re.findall(pattern, text, re.M))

    im_start, im_end = single("<|im_start|>"), single("<|im_end|>")
    # TWO_TURN_FOLLOW_PAD=N puts N filler words before the follow-up question, so turn 2 extends far past turn 1's last
    # boundary and the DFlash drafter group's window (2,047 tokens) is covered by turn 2's own tokens: the decode-written
    # GDN checkpoints are then read even where the drafter's decode-written pages are not cached (r10).
    pad = int(os.environ.get("TWO_TURN_FOLLOW_PAD", "0") or 0)
    follow = (" ".join(["note"] * pad) + "\n\n" + FOLLOW) if pad else FOLLOW
    assistant, user_turn = tokenize("<|im_start|>assistant\n"), tokenize(USER_TURN.format(follow))

    def turn1(i):
        d = post(base + "/chat/completions", {"model": model, "messages": [{"role": "user", "content": ask(i, m)}],
                                              "max_tokens": 6 * m + 64, "temperature": 0, "reasoning_effort": "none",
                                              "return_token_ids": True, "cache_salt": run_salt})
        return prompt_ids(d), generated_ids(d), d.get("usage") or {}

    def turn2(prompt, salt=None):
        body = {"model": model, "prompt": prompt, "max_tokens": TURN2_MAX_TOKENS, "temperature": 0, "logprobs": 2,
                "return_token_ids": True}
        if salt:
            body["cache_salt"] = salt
        d = post(base + "/completions", body)
        ids, ent = generated_ids(d), entries(d)
        if len(ids) != len(ent):
            raise Fail(f"turn 2: {len(ids)} token ids but {len(ent)} logprob entries")
        return {"ids": ids, "ent": ent, "text": _choice(d).get("text") or "", "cached": cached_tokens(d),
                "prompt_tokens": (d.get("usage") or {}).get("prompt_tokens")}

    with cf.ThreadPoolExecutor(n) as ex:
        first = list(ex.map(turn1, range(n)))
        built = [turn2_prompt(p1, c1, user_turn, im_start, im_end) for p1, c1, _ in first]
        prompts = [p for p, _ in built]
        h0 = hits()
        hot = list(ex.map(lambda p: turn2(p, run_salt), prompts))  # this run's turn-1 blocks only
        h1 = hits()
        cold = list(ex.map(lambda p: turn2(p, uuid.uuid4().hex), prompts))  # a fresh salt per stream, not run_salt
        h2 = hits()

    ok_all, hit_ok, dlps, wants = True, True, [], []
    for i, ((p1, c1, u), prompt, a, b) in enumerate(zip(first, prompts, hot, cold)):
        d, margin_hot, margin_cold, max_dlp = compare(a, b)
        deep, w = len(c1) >= 2 * BLOCK, want(len(p1), len(c1))
        hit = a["cached"] is not None and a["cached"] >= w and not b["cached"]
        ok_all &= d is None and deep
        hit_ok &= hit
        dlps.append(max_dlp)
        wants.append(w)
        out(json.dumps({"stream": i, "turn1_prompt": len(p1), "turn1_completion": len(c1),
                        "turn1_usage_ok": (u.get("prompt_tokens"), u.get("completion_tokens")) == (len(p1), len(c1)),
                        "ends_im_end": bool(c1) and c1[-1] == im_end, "two_boundaries": deep,
                        "end_past_boundary": (len(p1) + len(c1)) % BLOCK, "turn2_prompt": len(prompt),
                        "turn2_prompt_usage": [a["prompt_tokens"], b["prompt_tokens"]], "want": w,
                        "cached_hot": a["cached"], "cached_cold": b["cached"], "hit_ok": hit,
                        "turn2_tokens": len(a["ids"]), "first_diff": d,
                        "hot": a["ent"][d][0] if d is not None and d < len(a["ent"]) else None,
                        "cold": b["ent"][d][0] if d is not None and d < len(b["ent"]) else None,
                        "margin_hot": margin_hot, "margin_cold": margin_cold, "max_dlp": round(max_dlp, 5),
                        "answer": a["text"][:60]}))
    gens = [g for _, g in built]
    out(json.dumps({"info": "turn-2 generation prompt G (turn 1's, from its last <|im_start|>)", "ids": gens[0],
                    "same_in_all_streams": all(g == gens[0] for g in gens),
                    "starts_with_assistant": all(g[:len(assistant)] == assistant for g in gens)}))
    delta = lambda x, y: None if x is None or y is None else round(y - x)  # noqa: E731
    out(json.dumps({"info": "global vllm:prefix_cache_hits_total delta (all KV groups, any traffic): not the verdict",
                    "cached_send": delta(h0, h1), "salted_send": delta(h1, h2), "run_salt": run_salt}))
    equal = sum(a["ids"] == b["ids"] for a, b in zip(hot, cold))
    ok = ok_all and hit_ok
    out(summary(n, m, equal, sum(a["cached"] or 0 for a in hot), sum(wants), sum(b["cached"] or 0 for b in cold),
                hit_ok, max(dlps, default=0.0), ok))
    return 0 if ok else 1


def selftest():
    checks = [0]

    def check(cond, what):
        if not cond:
            raise AssertionError(what)
        checks[0] += 1

    def expect_fail(fn, text):
        try:
            fn()
        except Fail as e:
            check(text in str(e), f"Fail message {e} lacks {text!r}")
            return
        raise AssertionError(f"no Fail (wanted {text!r})")

    # A character-level fake tokenizer with Qwen's special tokens.
    special = ["<|im_start|>", "<|im_end|>", "<think>", "</think>"]
    S, E = 1, 2

    def tok(text):
        ids = []
        for part in re.split("(" + "|".join(map(re.escape, special)) + ")", text):
            ids += [special.index(part) + 1] if part in special else [1000 + ord(ch) for ch in part]
        return ids

    def detok(ids):
        return "".join(special[t - 1] if t <= len(special) else chr(t - 1000) for t in ids)
    gen_text = "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    render = lambda content: "<|im_start|>user\n" + content + "<|im_end|>\n" + gen_text  # noqa: E731

    # Prompt assembly: ids concatenation and end-token handling.
    p1, c1, ut = tok(render("hi")), tok("1\n2") + [E], tok(USER_TURN.format("q"))
    p, g = turn2_prompt(p1, c1, ut, S, E)
    check(p == p1 + c1 + ut + tok(gen_text) and g == tok(gen_text), "assembly, turn 1 ended with <|im_end|>")
    check(detok(p) == render("hi")[:-len(gen_text)] + gen_text + "1\n2<|im_end|>\n<|im_start|>user\nq<|im_end|>\n" +
          gen_text, "assembly renders as the Qwen conversation with turn 1 verbatim")
    p, _ = turn2_prompt(p1, c1[:-1], ut, S, E)
    check(p == p1 + c1[:-1] + [E] + ut + tok(gen_text), "assembly, turn 1 without <|im_end|>: appended once")
    p, _ = turn2_prompt(p1, [], ut, S, E)
    check(p == p1 + [E] + ut + tok(gen_text), "assembly, empty turn 1")
    expect_fail(lambda: turn2_prompt(tok("no start"), c1, ut, S, E), "no <|im_start|>")

    # want: whole blocks of turn 1, without its last token.
    check(want(251, 6393) == 4480 and want(2240, 2240) == 2240 and want(2240, 2241) == 4480 and want(100, 100) == 0,
          "want")
    check(sum(want(251 + 397 * i, 6393) for i in range(16)) == 136640, "want total at the 2026-12-07 lengths")

    # Response fields.
    chat = {"id": "x", "prompt_token_ids": [5, 6], "choices": [{"message": {"content": "1"}, "token_ids": [7, E]}]}
    check(prompt_ids(chat) == [5, 6] and generated_ids(chat) == [7, E], "chat fields")
    check(prompt_ids({"choices": [{"prompt_token_ids": [5], "token_ids": []}]}) == [5], "prompt ids in the choice")
    check(generated_ids({"choices": [{"message": {"token_ids": [9]}}]}) == [9], "generated ids in the message")
    expect_fail(lambda: prompt_ids({"id": "x", "choices": [{"message": {}}]}),
                "response keys ['choices', 'id'], choice keys ['message']")
    expect_fail(lambda: generated_ids({"choices": [{"text": ""}]}), "choice keys ['text']")
    check(cached_tokens({"usage": {"prompt_tokens_details": {"cached_tokens": 4480}}}) == 4480, "cached_tokens")
    check(cached_tokens({"usage": {"prompt_tokens_details": None}}) is None and cached_tokens({}) is None,
          "cached_tokens absent")
    comp = {"choices": [{"logprobs": {"tokens": ["a", "b"], "token_logprobs": [-0.1, -0.2],
                                      "top_logprobs": [{"a": -0.1, "c": -2.0}, {"b": -0.2}]}}]}
    check(entries(comp) == [("a", [-0.1, -2.0]), ("b", [-0.2])], "completions logprobs")
    chat_lp = {"choices": [{"logprobs": {"content": [{"token": "a", "logprob": -0.1, "top_logprobs": [
        {"token": "c", "logprob": -2.0}, {"token": "a", "logprob": -0.1}]}]}}]}
    check(entries(chat_lp) == [("a", [-0.1, -2.0])], "chat logprobs")
    expect_fail(lambda: entries({"choices": [{"text": "x"}]}), "no logprobs")

    # Comparison and summary line.
    A = {"ids": [1, 2, 3], "ent": [("a", [-0.1, -2.0]), ("b", [-0.2, -1.0]), ("c", [-0.3, -0.4])]}
    B = {"ids": [1, 2, 4], "ent": [("a", [-0.15, -2.0]), ("b", [-0.2, -1.0]), ("d", [-0.35, -0.36])]}
    check(compare(A, A) == (None, None, None, 0.0), "compare equal")
    d, mh, mc, dlp = compare(A, B)
    check((d, mh, mc) == (2, 0.1, 0.01) and abs(dlp - 0.05) < 1e-9, "compare: first diff, margins, max_dlp")
    check(compare({"ids": [1, 2], "ent": A["ent"][:2]}, A)[0] == 2, "compare: shorter send")
    line = summary(16, 1500, 16, 136640, 136640, 0, True, 0.11229, True)
    check(line == "TWO_TURN n=16 m=1500 equal=16/16 hits_cached=136640 want>=136640 hits_salted=0 hit_ok=True "
                  "max_dlp=0.11229 PASS=True", "summary line")
    check(float(re.search(r"max_dlp=([0-9.]+)", line)[1]) == 0.11229, "the canary's max_dlp regex")

    # End to end on a fake server: a block-granular prefix cache keyed by cache_salt, root /tokenize absent.
    def fake(n, m, end_token=True, ignore_salt=False, flip=None, no_ids=False, details_off=False, state=None,
             decode_cached=True, run_salt=None):
        # state: a server shared across runs; decode_cached=False: turn 1 caches its prompt blocks only (the
        # 2026-12-07 drafter bug), while a turn-2 prefill caches every block it computes.
        state = state if state is not None else {"cache": set(), "hits": [0]}
        cache, hits, urls, lock = state["cache"], state["hits"], [], threading.Lock()
        bodies, t1_salts = state.setdefault("bodies", []), state.setdefault("t1_salts", set())

        def store(seq, salt, upto):
            cache.update((salt, tuple(seq[:k * BLOCK])) for k in range(1, upto // BLOCK + 1))

        def lookup(seq, salt):
            k = 0
            while (k + 1) * BLOCK <= len(seq) - 1 and (salt, tuple(seq[:(k + 1) * BLOCK])) in cache:
                k += 1
            return k * BLOCK

        def get(url):
            if url.endswith("/v1/models"):
                return json.dumps({"data": [{"id": "fake"}]})
            if url == "http://fake/metrics":
                return f'vllm:prefix_cache_hits_total{{engine="0"}} {hits[0]}.0\n'
            raise urllib.error.HTTPError(url, 404, "Not Found", None, None)

        def post(url, body):
            with lock:
                urls.append(url)
                bodies.append((url, body))
                if url == "http://fake/v1/tokenize":
                    assert body["add_special_tokens"] is False
                    return {"count": 0, "max_model_len": 262144, "tokens": tok(body["prompt"])}
                if url == "http://fake/v1/chat/completions":
                    assert body["return_token_ids"] and body["temperature"] == 0
                    p, g = tok(render(body["messages"][0]["content"])), tok("\n".join(map(str, range(1, m + 1))))
                    g += [E] if end_token else []
                    t1_salts.add(body.get("cache_salt"))
                    store(p + g, None if ignore_salt else body.get("cache_salt"),
                          len(p) + len(g) - 1 if decode_cached else len(p))
                    r = {"id": "c", "prompt_token_ids": p,
                         "usage": {"prompt_tokens": len(p), "completion_tokens": len(g)},
                         "choices": [{"index": 0, "message": {"content": detok(g)}, "token_ids": g}]}
                    if no_ids:
                        del r["prompt_token_ids"]
                    return r
                if url == "http://fake/v1/completions":
                    p, salt = body["prompt"], body.get("cache_salt")
                    assert _is_ids(p) and body["return_token_ids"] and body["logprobs"] == 2
                    stream = (detok(p).split("<|im_end|>")[0].count("note") - 200) // 397
                    key = None if ignore_salt else salt
                    hit = lookup(p, key)
                    store(p, key, len(p) - 1)
                    hits[0] += hit
                    g = tok("1000, 1001, 1002, 1003, 1004") + [E]
                    cold = salt not in t1_salts  # the hot send carries turn 1's salt
                    lp = -0.013 if cold else -0.010
                    if cold and stream == flip:
                        g[3] = tok("7")[0]
                    r = {"usage": {"prompt_tokens": len(p), "completion_tokens": len(g)},
                         "choices": [{"index": 0, "text": detok(g[:-1]), "token_ids": g, "logprobs": {
                             "tokens": [detok([t]) for t in g], "token_logprobs": [lp] * len(g),
                             "top_logprobs": [{detok([t]): lp, "~": lp - 3} for t in g]}}]}
                    if hit and not details_off:  # a zero count omitted, as some servers do
                        r["usage"]["prompt_tokens_details"] = {"cached_tokens": hit}
                    return r
                raise urllib.error.HTTPError(url, 404, "Not Found", None, None)
        lines = []
        rc = run("http://fake/v1", n, m, post, get, lines.append, run_salt)
        return rc, lines, urls

    rc, lines, urls = fake(3, 1500)
    pass_line, rows = lines[-1], [json.loads(x) for x in lines[:3]]
    wants = [want(len(tok(render(ask(i, 1500)))), 6393) for i in range(3)]
    check(rc == 0 and lines[-1].startswith("TWO_TURN n=3 m=1500 equal=3/3 ") and lines[-1].endswith(" PASS=True"),
          f"fake pass: {lines[-1]}")
    check(f"hits_cached={sum(wants)} want>={sum(wants)} hits_salted=0 hit_ok=True max_dlp=0.00300" in lines[-1],
          f"fake pass accounting: {lines[-1]}")
    check([r["want"] for r in rows] == wants and all(r["ends_im_end"] and r["two_boundaries"] for r in rows),
          "fake pass rows")
    check(json.loads(lines[3])["starts_with_assistant"] and json.loads(lines[4])["salted_send"] == 0, "info lines")
    check("http://fake/tokenize" in urls and "http://fake/v1/tokenize" in urls,
          "tokenize falls back to <base>/tokenize")
    # Salts: turn 1 and the hot send share the run's salt, every cold send has its own, two runs differ.
    st = {"cache": set(), "hits": [0]}
    fake(3, 1500, state=st)
    b1 = list(st["bodies"])
    fake(3, 1500, state=st)
    b2 = st["bodies"][len(b1):]

    def salts(bs, path):
        return [b.get("cache_salt") for u, b in bs if u.endswith(path)]
    t1, comp = salts(b1, "/chat/completions"), salts(b1, "/v1/completions")
    hot_s, cold_s = comp[:3], comp[3:]
    check(len(t1) == 3 and len(set(t1)) == 1 and t1[0], f"turn 1: one salt for all streams {t1}")
    check(hot_s == t1, f"the hot send shares turn 1's salt: {hot_s} vs {t1}")
    check(len(set(cold_s)) == 3 and t1[0] not in cold_s and all(cold_s), f"cold salts fresh per stream: {cold_s}")
    check(salts(b2, "/chat/completions")[0] != t1[0], "two runs draw different salts")
    check(re.fullmatch(r"[0-9a-f]{32}", json.loads(lines[4])["run_salt"] or "") is not None,
          "the hits info line reports the run's salt")
    # Contamination: a server that never caches decode-written blocks fails both runs; with one salt pinned for
    # both runs, the second run's hot send hits the first run's turn-2 prefill and passes (the 2026-12-07 artefact).
    st = {"cache": set(), "hits": [0]}
    r1 = fake(3, 1500, state=st, decode_cached=False)
    r2 = fake(3, 1500, state=st, decode_cached=False)
    check(r1[0] == 1 and " hit_ok=False " in r1[1][-1] and r2[0] == 1 and " hit_ok=False " in r2[1][-1],
          f"decode-written blocks never cached: both runs fail ({r1[1][-1]} / {r2[1][-1]})")
    st = {"cache": set(), "hits": [0]}
    p1 = fake(3, 1500, state=st, decode_cached=False, run_salt="pinned")
    p2 = fake(3, 1500, state=st, decode_cached=False, run_salt="pinned")
    check(p1[0] == 1 and p2[0] == 0 and " hit_ok=True " in p2[1][-1],
          f"one salt for two runs: the second is contaminated ({p1[1][-1]} / {p2[1][-1]})")
    rc, lines, _ = fake(3, 1500, end_token=False)
    check(rc == 0 and not json.loads(lines[0])["ends_im_end"], f"fake, turn 1 without <|im_end|>: {lines[-1]}")
    rc, lines, _ = fake(3, 1500, ignore_salt=True)
    check(rc == 1 and " hit_ok=False " in lines[-1] and " hits_salted=0 " not in lines[-1],
          f"fake, salt ignored: {lines[-1]}")
    rc, lines, _ = fake(3, 1500, details_off=True)
    check(rc == 1 and " hits_cached=0 " in lines[-1] and " hit_ok=False " in lines[-1],
          f"fake, no cached_tokens: {lines[-1]}")
    rc, lines, _ = fake(3, 1500, flip=1)
    row = json.loads(lines[1])
    check(rc == 1 and " equal=2/3 " in lines[-1] and " hit_ok=True " in lines[-1] and lines[-1].endswith(" PASS=False"),
          f"fake, a differing token: {lines[-1]}")
    check((row["first_diff"], row["hot"], row["cold"], row["margin_hot"], row["margin_cold"])
          == (3, "0", "7", 3.0, 3.0), f"fake, the differing token's row: {row}")
    rc, lines, _ = fake(3, 100)
    check(rc == 1 and not json.loads(lines[0])["two_boundaries"] and lines[-1].endswith(" PASS=False"),
          "fake, turn 1 too short for two boundaries")
    expect_fail(lambda: fake(2, 1500, no_ids=True), "no prompt_token_ids")
    print(pass_line)
    print(f"SELFTEST PASS {checks[0]} checks")
    return 0


def main(argv):
    if argv[:1] == ["--selftest"]:
        return selftest()
    if not argv or argv[0].startswith("-"):
        print(__doc__.split("\n\n")[0], file=sys.stderr)
        return 2
    try:
        return run(argv[0], int(argv[1]) if len(argv) > 1 else 16, int(argv[2]) if len(argv) > 2 else 1500)
    except Fail as e:
        print(f"TWO_TURN_ERROR {e}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
