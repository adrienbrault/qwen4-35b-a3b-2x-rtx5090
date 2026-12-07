#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Write the humming-nosk overlay: the Humming MoE w13 GEMM without stream-K, behind FLAN_HUMMING_W13_NO_STREAM_K=1.

    python3 -I make_humming_nosk_overlay.py <image vllm tree> [--base <file>] [--out <out dir>, default ./humming-nosk]
    python3 -I make_humming_nosk_overlay.py --check <image vllm tree> [--base <file>] [--out <out dir>]

Humming's SM120 heuristic runs w13 (and w2) with stream-K: w13's K slices are rounded to bf16 and added in bf16 in
global memory, with unordered bf16 atomics above 3 slices. With
`use_stream_k=False` each output is rounded once from the fp32 accumulator: more exact and run-to-run deterministic,
a numerics change, taken because the step time held (within 0.6 % of r11 at every measured cell, 2026-12-07).
The image already does the same for Inkling2's MoE (models/inkling2/nvidia/ops/moe_sm90.py).
The image's experts/fused_humming_moe.py (sha256 pinned; no recipe stage overlays it) is written byte for byte except
two insertions, each on an anchor found exactly once: the flag, parsed once after `logger = init_logger(__name__)`;
and, in init_humming_moe before w2's tuning, `kernel_config["use_stream_k"] = False` on every w13 tuning entry when the
flag is 1. w2 keeps its heuristic. The `_str` copies are made after, so every w13 launch gets the change.
FLAN_HUMMING_W13_NO_STREAM_K unset, empty or 0 = the image's tuning; 1 = w13 without stream-K; anything else raises
ValueError at import (the boot fails). --base applies the same edit to another file holding the same anchors; its
sha256 is printed, not pinned.
--check: the written file equals a fresh render and SOURCES.sha256; it compiles; removing the two insertions gives back
the base bytes; the flag block, run in a child process per value, parses as above.
"""
import argparse
import hashlib
import os
import subprocess
import sys
from pathlib import Path

REL = "model_executor/layers/fused_moe/experts/fused_humming_moe.py"
IMAGE_SHA256 = "3c86971896436fcd36d0e980a612a70064aa97aa575819e8b62e72c857a2621f"  # vLLM 0.1.dev26393+gf247de72b
ENV = "FLAN_HUMMING_W13_NO_STREAM_K"
A1 = "logger = init_logger(__name__)\n"
FLAG = (
    "\n# flan overlay (humming-nosk, flan/qwen4-35b/tools/make_humming_nosk_overlay.py): FLAN_HUMMING_W13_NO_STREAM_K=1\n"
    "# runs the MoE w13 GEMM without stream-K (one fp32 -> bf16 rounding per output, no bf16 slice adds).\n"
    f'_FLAN_W13_NO_STREAM_K = __import__("os").environ.get("{ENV}", "")\n'
    'if _FLAN_W13_NO_STREAM_K not in ("", "0", "1"):\n'
    f'    raise ValueError(f"{ENV}={{_FLAN_W13_NO_STREAM_K!r}}: expected unset, 0 or 1")\n'
    '_FLAN_W13_NO_STREAM_K = _FLAN_W13_NO_STREAM_K == "1"\n')
A2 = "        self.w2_tuning_config = get_heuristics_config(\n"
EDIT = (
    "        if _FLAN_W13_NO_STREAM_K:  # flan overlay (humming-nosk)\n"
    '            logger.info_once("flan humming-nosk: MoE w13 without stream-K")\n'
    "            for _, _, kernel_config in self.w13_tuning_config:\n"
    '                kernel_config["use_stream_k"] = False\n')


def render(base_bytes):
    src = base_bytes.decode()
    for a in (A1, A2):
        assert src.count(a) == 1, f"anchor {a!r} found {src.count(a)} times"
    out = src.replace(A1, A1 + FLAG, 1).replace(A2, EDIT + A2, 1)
    compile(out, REL, "exec")
    return out


def base_bytes(a):
    if a.base:
        b = Path(a.base).read_bytes()
        print(f"base {a.base}: sha256 {hashlib.sha256(b).hexdigest()}")
        return b
    b = (Path(a.tree) / REL).read_bytes()
    got = hashlib.sha256(b).hexdigest()
    assert got == IMAGE_SHA256, f"{REL}: sha256 {got} != pinned {IMAGE_SHA256}"
    return b


def write(a):
    out = render(base_bytes(a))
    d = Path(a.out)
    (d / REL).parent.mkdir(parents=True, exist_ok=True)
    (d / REL).write_text(out)
    (d / "SOURCES.sha256").write_text(f"{hashlib.sha256(out.encode()).hexdigest()}  {REL}\n")
    print(f"wrote {d / REL} (+{out.count(chr(10)) - base_bytes_lines(a)} lines)")


def base_bytes_lines(a):
    return base_bytes(a).decode().count("\n")


def check(a):
    b = base_bytes(a)
    d = Path(a.out)
    got = (d / REL).read_text()
    assert got == render(b), "written file differs from a fresh render"
    sums = (d / "SOURCES.sha256").read_text().split()
    assert sums == [hashlib.sha256(got.encode()).hexdigest(), REL], sums
    assert got.replace(FLAG, "", 1).replace(EDIT, "", 1).encode() == b, "removing the insertions does not give the base"
    n = 0
    for val, want in ((None, "False"), ("", "False"), ("0", "False"), ("1", "True"), ("yes", "ValueError"),
                      ("2", "ValueError"), (" 1", "ValueError")):
        env = {k: v for k, v in os.environ.items() if k != ENV}
        if val is not None:
            env[ENV] = val
        code = FLAG + "print(_FLAN_W13_NO_STREAM_K)\n"
        r = subprocess.run([sys.executable, "-I", "-c", code], env=env, capture_output=True, text=True)
        res = r.stdout.strip() if r.returncode == 0 else ("ValueError" if "ValueError" in r.stderr else r.stderr[-300:])
        assert res == want, (val, res)
        n += 1
    # the edit sits inside init_humming_moe, after w13's tuning and before w2's
    i_fn, i_edit = got.index("    def init_humming_moe(self):"), got.index(EDIT)
    assert got.index("self.w13_tuning_config = get_heuristics_config(", i_fn) < i_edit < got.index(A2, i_fn)
    assert got.index("self.w13_tuning_config_str = json.dumps(self.w13_tuning_config)") > i_edit
    print(f"PASS: render, sums, inverse, placement; {n} flag values (unset/''/0 off, 1 on, 3 malformed raise)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("tree", nargs="?")
    ap.add_argument("--check", metavar="VLLM_TREE")
    ap.add_argument("--base")
    ap.add_argument("--out", default="humming-nosk")
    a = ap.parse_args()
    a.tree = a.check or a.tree
    assert a.tree or a.base, "give the image vllm tree (or --base)"
    check(a) if a.check else write(a)


if __name__ == "__main__":
    main()
