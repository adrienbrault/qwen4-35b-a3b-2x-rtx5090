#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Write the conv1d-blockn overlay: FLAN_CONV1D_BLOCK_N sets causal_conv1d_update's channel tile by batch (default 256).

    python3 -I make_conv1d_blockn_overlay.py <image vllm tree> [--out <out dir>, default ./conv1d-blockn]
    python3 -I make_conv1d_blockn_overlay.py --check <image vllm tree> [--out <out dir>]   (no torch)

The 30 Gated-DeltaNet layers run vLLM's Triton causal_conv1d_update once per target forward. Its launcher hard-codes
BLOCK_N=256 over the 4,096 channels a TP2 rank holds, so at 1-2 requests the grid is [1-2, 16] and 16-32 CTAs of the
RTX 5090's 170 SMs run it (the author's r10 c1 trace, not included: 30 launches per step, median 2.59 us, grid
[1, 16, 1]). A program owns BLOCK_N channels
(idx_feats = program_id(1) * BLOCK_N + arange) and nothing is reduced across channels, so the tile changes which CTA
computes a channel, not the arithmetic: out and conv_state keep their bits. The author's microbenchmark (results under
bench/results/, qwen4-conv1d) checks that on the GPU (torch.equal against 256) and times each tile by CUDA-graph replay.
docker/overlay/r11/ holds the written causal_conv1d.py; its SHA256SUMS line is the one this script writes.
The image file (sha256 pinned below; no recipe stage overlays it, so r10 runs it unchanged) is written byte for byte
except two edits, each on an anchor found exactly once: BLOCK below, inserted before `def causal_conv1d_update(`, and
the update launcher's `BLOCK_N=256,` replaced by `BLOCK_N=_flan_conv1d_block_n(batch),`. causal_conv1d_fn keeps 256.
FLAN_CONV1D_BLOCK_N, parsed once at import: unset or empty = 256 at every batch (the image's launch exactly);
`lo-hi:B[,lo-hi:B...]` = B in {16, 32, 64, 128, 256} when the call's sequence count (the grid's dim 0) lies in lo..hi
(`n:B` is n-n:B), ranges disjoint, 256 outside them; any other value raises ValueError at import (the boot fails).
--check, torch-free: the written files equal a fresh render and their SHA256SUMS; the file compiles; removing BLOCK and
restoring the one line gives back the image bytes; then, per flag value, a child process that stubs torch, triton and
vllm imports the image file and the overlay and asserts the parsed table, the lookups, ValueError on malformed values,
and that the served call (SERVED) launches the update kernel with the image launcher's arguments except BLOCK_N and
the grid's dim 1.
"""
import argparse
import difflib
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import types
from pathlib import Path

REL = "model_executor/layers/mamba/ops/causal_conv1d.py"
IMAGE_SHA256 = "f94ea0c6a966dbbca3964a4e4c6ae381afbc8e00aee7b6084eb3c55fa2a29063"  # vLLM 0.1.dev26393+gf247de72b
ENV = "FLAN_CONV1D_BLOCK_N"
CHOICES = (16, 32, 64, 128, 256)
DEF_ANCHOR = "def causal_conv1d_update(\n"
OLD = "        HAS_NULL_BLOCK=null_block_id is not None,\n        BLOCK_N=256,\n        PDL_SUPPORTED=pdl_supported,\n"
NEW = OLD.replace("BLOCK_N=256,", "BLOCK_N=_flan_conv1d_block_n(batch),")

# The served call, per TP2 rank: the r8 overlay's qwen_gdn_linear_attn.py:2819 (_forward_core_decode_spec_fused_norm;
# the r10 boots log "GDN spec decode kernel: cuda"), with the builder's persistent buffers (gdn_attn.py:248-296,
# 733-770). dim: conv_dim = 2 key_dim + value_dim (qwen_gdn_linear_attn.py:800); per rank in_proj_qkvz is 6,144 wide
# = key_dim/2 + value_dim (q, k, v, z), in_proj_ba 32 = 2 x 16 value heads, out_proj reads value_dim/2 = 2,048
# (the engine's boot queries), head dims 128: key_dim 2,048, value_dim 4,096, so
# (2 x 2,048 + 4,096) / 2 = 4,096 channels (the trace's 16 CTAs x 256 agrees). x is mixed_qkvz.split([4096, 2048])[0]:
# row stride 6,144, written in place (out=None). width 4 (linear_conv_kernel_dim): the boot's mamba page is
# conv 2 B x 4,096 x (width - 1 + 7) + fp32 temporal 16 x 128 x 128 x 4 B = 1,130,496 B at width 4, padded 1.45 % to
# the 2,240-token attention page (boot log) = 1,146,880 B = 512 B per token; widths 3 and 5 would pad 2.19 % / 0.72 %.
# conv_state is the SD layout (VLLM_SSM_CONV_STATE_LAYOUT unset): kv_cache[0] = [blocks, 10, 4,096] in each block's
# page (the block stride is at least that page; BLNHC may put other layers' pages between blocks), transposed to
# [blocks, 4,096, 10]; 1,849 blocks per rank in the r10 release boot. conv_state_indices is column 0 of the builder's
# [128, 8] int32 table (stride 8), num_accepted_tokens and query_start_loc slices of its int32 buffers, and
# max_query_len = 8 (num_speculative_tokens + 1) at every batch, also at 5-16 requests where each request verifies 5.
SERVED = dict(dim=4096, qkvz_row=6144, width=4, num_spec=7, max_bs=128, num_blocks=1849, page_bytes=1146880)

BLOCK = r'''# flan overlay (conv1d-blockn, flan/qwen4-35b/tools/make_conv1d_blockn_overlay.py): FLAN_CONV1D_BLOCK_N, the
# channel tile of causal_conv1d_update's launcher per batch (the image hard-codes 256: 16 CTAs per sequence over the
# 4,096 channels of a TP2 rank). A program owns BLOCK_N channels and nothing is reduced across channels, so every tile
# gives the same out and conv_state bits.
#   unset or empty   256 at every batch: the image's launch.
#   lo-hi:B[,...]    B in (16, 32, 64, 128, 256) when the call's sequence count (grid dim 0) lies in lo..hi; n:B is
#                    n-n:B; ranges disjoint; 256 outside them.
#   anything else    raises ValueError here, at import (the boot fails).
# Parsed once at import. Under a CUDA graph the launcher runs at capture only: the tile is baked into the graph.
import os as _flan_os
import re as _flan_re

_FLAN_CONV1D_BLOCK_N_ENV = "FLAN_CONV1D_BLOCK_N"
_FLAN_CONV1D_BLOCK_N_CHOICES = (16, 32, 64, 128, 256)


def _flan_parse_conv1d_block_n(text):
    """FLAN_CONV1D_BLOCK_N as sorted ((lo, hi, block_n), ...); () when unset or empty."""
    text = (text or "").strip()
    if not text:
        return ()
    entries = []
    for part in text.split(","):
        m = _flan_re.fullmatch(r"\s*([0-9]+)(?:-([0-9]+))?:([0-9]+)\s*", part)
        if m is None:
            raise ValueError(
                f"{_FLAN_CONV1D_BLOCK_N_ENV}={text!r}: bad entry {part!r} (want lo-hi:B or n:B)"
            )
        lo, hi, block_n = int(m[1]), int(m[2] or m[1]), int(m[3])
        if not 1 <= lo <= hi:
            raise ValueError(
                f"{_FLAN_CONV1D_BLOCK_N_ENV}={text!r}: bad range in {part!r} (want 1 <= lo <= hi)"
            )
        if block_n not in _FLAN_CONV1D_BLOCK_N_CHOICES:
            raise ValueError(
                f"{_FLAN_CONV1D_BLOCK_N_ENV}={text!r}: BLOCK_N {block_n} in {part!r} is not one of "
                f"{_FLAN_CONV1D_BLOCK_N_CHOICES}"
            )
        entries.append((lo, hi, block_n))
    entries.sort()
    for (lo0, hi0, _), (lo1, hi1, _) in zip(entries, entries[1:]):
        if lo1 <= hi0:
            raise ValueError(
                f"{_FLAN_CONV1D_BLOCK_N_ENV}={text!r}: ranges {lo0}-{hi0} and {lo1}-{hi1} overlap"
            )
    return tuple(entries)


_FLAN_CONV1D_BLOCK_N = _flan_parse_conv1d_block_n(
    _flan_os.environ.get(_FLAN_CONV1D_BLOCK_N_ENV)
)
if _FLAN_CONV1D_BLOCK_N:
    from vllm.logger import init_logger as _flan_init_logger

    _flan_init_logger(__name__).info(
        "%s: causal_conv1d_update BLOCK_N %s, 256 at other batches",
        _FLAN_CONV1D_BLOCK_N_ENV,
        ", ".join(f"{lo}-{hi}:{b}" for lo, hi, b in _FLAN_CONV1D_BLOCK_N),
    )


def _flan_conv1d_block_n(batch):
    """causal_conv1d_update's BLOCK_N for a launch over `batch` sequences."""
    for lo, hi, block_n in _FLAN_CONV1D_BLOCK_N:
        if lo <= batch <= hi:
            return block_n
    return 256


'''


def render(src: bytes) -> str:
    """The overlay text from the image file's bytes (hash-pinned; anchors asserted)."""
    got = hashlib.sha256(src).hexdigest()
    assert got == IMAGE_SHA256, f"{REL}: sha256 {got} != pinned {IMAGE_SHA256}"
    text = src.decode()
    assert text.count(DEF_ANCHOR) == 1 and text.count(OLD) == 1 and text.count("BLOCK_N=256,") == 2, "anchors"
    d, o = text.index(DEF_ANCHOR), text.index(OLD)
    launcher = text[d:o]
    assert d < o and text[d - 3:d] == "\n\n\n", "the BLOCK_N anchor is not in causal_conv1d_update's launcher"
    assert "batch = conv_state_indices.size(0)" in launcher and "batch, dim, seqlen = x.shape" in launcher
    assert "\ndef " not in launcher, "another top-level function between the launcher and its BLOCK_N"
    return text[:d] + BLOCK + launcher + NEW + text[o + len(OLD):]


def write(a):
    out_text = render((Path(a.tree) / REL).read_bytes())
    compile(out_text, REL, "exec")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    data = out_text.encode()
    (out / "causal_conv1d.py").write_bytes(data)
    (out / "SHA256SUMS").write_text(f"{hashlib.sha256(data).hexdigest()}  {REL}\n")
    print(f"{REL}: +{BLOCK.count(chr(10))} lines (FLAN_CONV1D_BLOCK_N), update launcher BLOCK_N looked up; wrote {out}")


# ---- shared with conv1d_blockn_bench.py --selftest: load causal_conv1d.py without a GPU, recording launches ----

def install_stubs(calls, stub_torch):
    """Stand-ins for causal_conv1d.py's imports: vllm.platforms (a CUDA platform with PDL), vllm.triton_utils (a triton
    whose jitted kernels append each launch to `calls` instead of running), vllm.v1.attention.backends.utils (the
    image's NULL_BLOCK_ID 0, PAD_SLOT_ID -1) and vllm.logger; with stub_torch, torch and numpy too (classes on demand,
    enough for the annotations evaluated at def time). Returns the list the stub logger appends to."""
    def mod(name, **attrs):
        m = types.ModuleType(name)
        m.__dict__.update(attrs)
        sys.modules[name] = m
        return m

    class Kernel:
        def __init__(self, fn):
            self.fn = fn

        def __getitem__(self, grid):
            def launch(*args, **kw):
                calls.append({"kernel": self.fn.__name__, "args": args, "kw": kw,
                              "grid": tuple(grid(kw) if callable(grid) else grid)})
            return launch

    def jit(fn=None, **_):
        return Kernel(fn) if fn is not None else Kernel

    class Anything:
        def __getattr__(self, name):
            return self

        def __call__(self, *a, **k):
            return self

    triton = types.SimpleNamespace(jit=jit, cdiv=lambda n, d: -(-n // d),
                                   next_power_of_2=lambda n: 1 if n <= 1 else 1 << (n - 1).bit_length())
    numpy_missing = importlib.util.find_spec("numpy") is None
    for name in ("torch", "numpy") if stub_torch else ("numpy",) if numpy_missing else ():
        mod(name, __getattr__=lambda attr: type(attr, (), {}))
    for pkg in ("vllm", "vllm.v1", "vllm.v1.attention", "vllm.v1.attention.backends"):
        mod(pkg, __path__=[])
    platform = types.SimpleNamespace(is_cpu=lambda: False, is_arch_support_pdl=lambda: True)
    mod("vllm.platforms", current_platform=platform)
    mod("vllm.triton_utils", tl=Anything(), triton=triton)
    mod("vllm.v1.attention.backends.utils", NULL_BLOCK_ID=0, PAD_SLOT_ID=-1)
    logs = []
    mod("vllm.logger", init_logger=lambda name: types.SimpleNamespace(info=lambda msg, *a: logs.append(msg % a)))
    return logs


def load_module(path, name):
    """Import the file at `path` as module `name` (from its file, so Triton can read kernel sources)."""
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    try:
        spec.loader.exec_module(m)
    except BaseException:
        del sys.modules[name]
        raise
    return m


def served_call(m, inp):
    """causal_conv1d_update as qwen_gdn_linear_attn.py:2819 calls it (bias None, activation "silu", out=None)."""
    return m.causal_conv1d_update(
        inp["x"], inp["conv_state"], inp["weight"], None, "silu",
        conv_state_indices=inp["conv_state_indices"], num_accepted_tokens=inp["num_accepted_tokens"],
        query_start_loc=inp["query_start_loc"], max_query_len=inp["max_query_len"], validate_data=False,
        enable_pdl=True)


def launch_diff(ref, got):
    """Fields where two recorded launches differ: tensors by identity, everything else by value."""
    def key(v):
        return ("tensor", id(v)) if hasattr(v, "stride") else ("value", v)
    out = [] if ref["kernel"] == got["kernel"] else ["kernel"]
    if len(ref["args"]) != len(got["args"]) or any(key(x) != key(y) for x, y in zip(ref["args"], got["args"])):
        out.append("args")
    missing = object()
    out += [k for k in sorted(set(ref["kw"]) | set(got["kw"]))
            if key(ref["kw"].get(k, missing)) != key(got["kw"].get(k, missing))]
    return out


class FakeTensor:
    """What the launcher reads from a tensor: shape, strides, dtype, .to(); no data."""

    def __init__(self, name, shape, stride, dtype="bfloat16"):
        self.name, self.shape, self._stride, self.dtype, self.device = name, tuple(shape), tuple(stride), dtype, "cuda"

    def size(self, d=None):
        return self.shape if d is None else self.shape[d]

    def stride(self, d=None):
        return self._stride if d is None else self._stride[d]

    def dim(self):
        return len(self.shape)

    def to(self, dtype):
        return self if dtype == self.dtype else FakeTensor(f"{self.name}.to", self.shape, self._stride, dtype)


def fake_inputs(b, rows):
    s = SERVED
    state_len = s["width"] - 1 + s["num_spec"]
    return dict(
        x=FakeTensor("mixed_qkv", (b * rows, s["dim"]), (s["qkvz_row"], 1)),
        conv_state=FakeTensor("conv_state", (s["num_blocks"], s["dim"], state_len),
                              (s["page_bytes"] // 2, 1, s["dim"])),
        weight=FakeTensor("conv_weights", (s["dim"], s["width"]), (s["width"], 1)),
        conv_state_indices=FakeTensor("state_indices[:b, 0]", (b,), (s["num_spec"] + 1,), "int32"),
        num_accepted_tokens=FakeTensor("num_accepted_tokens", (b,), (1,), "int32"),
        query_start_loc=FakeTensor("query_start_loc", (b + 1,), (1,), "int32"),
        max_query_len=s["num_spec"] + 1)


LAUNCHES = ((1, 8), (2, 8), (3, 8), (4, 8), (5, 5), (16, 5), (17, 5))  # (sequences, rows each)
VALID = [  # flag value (None: unset) -> parsed table
    (None, ()),
    ("", ()),
    ("  ", ()),
    ("1-2:32", ((1, 2, 32),)),
    ("1:16,2:32,3-4:64,5-16:128", ((1, 1, 16), (2, 2, 32), (3, 4, 64), (5, 16, 128))),
    (" 5-16:256 , 1-4:64 ", ((1, 4, 64), (5, 16, 256))),
]
INVALID = ["yes", "32", "1-2", "1-2:", ":32", "1-2:48", "1-2:8", "1-2:512", "0-2:32", "3-2:32", "1-4:32,4-8:64",
           "1-2:32,", "1-2:32,,3-4:64", "a-b:32", "1-2:32:64", "-1-2:32", "1-2:3_2", "1-2:+32"]


def child(image_path, overlay_path):
    sys.dont_write_bytecode = True
    calls = []
    logs = install_stubs(calls, stub_torch=True)
    image = load_module(image_path, "flan_conv1d_image")
    try:
        overlay = load_module(overlay_path, "flan_conv1d_overlay")
    except ValueError as e:
        print(json.dumps({"error": "ValueError", "msg": str(e)}))
        return
    launches = []
    for b, rows in LAUNCHES:
        inp, rec = fake_inputs(b, rows), []
        for m in (image, overlay):
            del calls[:]
            served_call(m, inp)
            assert len(calls) == 1 and calls[0]["kernel"] == "_causal_conv1d_update_kernel", calls
            rec.append(calls[0])
        launches.append({"batch": b, "rows": rows, "image_block_n": rec[0]["kw"]["BLOCK_N"],
                         "image_grid": rec[0]["grid"], "block_n": rec[1]["kw"]["BLOCK_N"], "grid": rec[1]["grid"],
                         "diff": launch_diff(rec[0], rec[1])})
    print(json.dumps({"table": overlay._FLAN_CONV1D_BLOCK_N, "launches": launches, "logs": logs,
                      "lookup": {b: overlay._flan_conv1d_block_n(b) for b in range(1, 21)}}))


def run_child(image_path, overlay_path, flag):
    env = {k: v for k, v in os.environ.items() if k != ENV}
    if flag is not None:
        env[ENV] = flag
    r = subprocess.run([sys.executable, "-I", str(Path(__file__).resolve()), "--child", str(image_path),
                        str(overlay_path)], env=env, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def lookup(table, b):
    return next((bn for lo, hi, bn in table if lo <= b <= hi), 256)


def check(a):
    img_path = Path(a.check) / REL
    img = img_path.read_bytes()
    want = render(img)  # the pin and the anchors
    out = Path(a.out)
    gen_path = out / "causal_conv1d.py"
    got = gen_path.read_bytes()
    text = got.decode()
    res = [("image pinned, anchors once", True, IMAGE_SHA256[:12])]
    res.append(("written = render(image)", got == want.encode(), str(gen_path)))
    sums = (out / "SHA256SUMS").read_text()
    res.append(("SHA256SUMS", sums == f"{hashlib.sha256(got).hexdigest()}  {REL}\n", sums.strip()))
    try:
        compile(text, REL, "exec")
        res.append(("compiles", True, ""))
    except SyntaxError as e:
        res.append(("compiles", False, str(e)))
    restored = text.replace(BLOCK, "", 1).replace(NEW, OLD, 1)
    ops = difflib.SequenceMatcher(None, img.decode().splitlines(True), text.splitlines(True),
                                  autojunk=False).get_opcodes()
    a_lines, b_lines = img.decode().splitlines(True), text.splitlines(True)
    minus = [ln for tag, i1, i2, _, _ in ops if tag in ("replace", "delete") for ln in a_lines[i1:i2]]
    plus = [ln for tag, _, _, j1, j2 in ops if tag in ("replace", "insert") for ln in b_lines[j1:j2]]
    only = (text.count(BLOCK) == 1 and text.count(NEW) == 1 and restored == img.decode()
            and text.count("BLOCK_N=256,") == 1 and minus == ["        BLOCK_N=256,\n"]
            and len(plus) == BLOCK.count("\n") + 1 and "        BLOCK_N=_flan_conv1d_block_n(batch),\n" in plus)
    res.append(("diff vs image = BLOCK + the one launcher line", only, f"-{len(minus)} +{len(plus)} lines"))
    for flag, table in VALID:
        r = run_child(img_path, gen_path, flag)
        bad = []
        if r.get("error"):
            bad.append(r["msg"])
        else:
            if [tuple(e) for e in r["table"]] != list(table):
                bad.append(f"table {r['table']}")
            if any(r["lookup"][str(b)] != lookup(table, b) for b in range(1, 21)):
                bad.append(f"lookup {r['lookup']}")
            if bool(r["logs"]) != bool(table):
                bad.append(f"logs {r['logs']}")
            for ln in r["launches"]:
                b, bn = ln["batch"], lookup(table, ln["batch"])
                if (ln["image_block_n"], ln["image_grid"]) != (256, [b, SERVED["dim"] // 256]):
                    bad.append(f"image launch {ln}")
                if (ln["block_n"], ln["grid"]) != (bn, [b, -(-SERVED["dim"] // bn)]):
                    bad.append(f"overlay launch {ln}")
                if ln["diff"] != ([] if bn == 256 else ["BLOCK_N"]):
                    bad.append(f"launch differs from the image's in {ln['diff']} at batch {b}")
        res.append((f"{ENV}={flag!r}", not bad, "; ".join(bad) or
                    ", ".join(f"{ln['batch']}:{ln['block_n']}" for ln in r["launches"])))
    for flag in INVALID:
        r = run_child(img_path, gen_path, flag)
        ok = r.get("error") == "ValueError" and ENV in r.get("msg", "")
        res.append((f"{ENV}={flag!r} raises", ok, r.get("msg", json.dumps(r)[:200])))
    failed = [r for r in res if not r[1]]
    for name, ok, detail in res:
        if not ok or a.verbose:
            print(f"{'ok  ' if ok else 'FAIL'} {name}: {detail}")
    n = len(res)
    if failed:
        print(f"FAIL {len(failed)}/{n}")
        sys.exit(1)
    print(f"PASS {n}/{n}: written file = render of the pinned image ({IMAGE_SHA256[:12]}), only BLOCK and the update "
          f"launcher's BLOCK_N line differ; {len(VALID)} valid flag values parse and launch the image's arguments "
          f"except BLOCK_N and grid dim 1 at batches {[b for b, _ in LAUNCHES]}; {len(INVALID)} malformed values raise")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tree", nargs="?", help="the image's vllm package directory")
    ap.add_argument("--out", default="conv1d-blockn")
    ap.add_argument("--check", metavar="VLLM_TREE")
    ap.add_argument("--verbose", action="store_true", help="--check: print every test")
    ap.add_argument("--child", nargs=2, metavar=("IMAGE_FILE", "OVERLAY_FILE"), help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.child:
        child(*a.child)
    elif a.check:
        check(a)
    elif a.tree:
        write(a)
    else:
        ap.error("give the image's vllm tree, or --check <tree>")


if __name__ == "__main__":
    main()
