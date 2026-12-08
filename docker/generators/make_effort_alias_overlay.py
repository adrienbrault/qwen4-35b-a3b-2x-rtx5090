#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Write the effort-alias overlay: the Qwen4 renderer maps reasoning_effort minimal/medium/max onto low/high/xhigh,
behind FLAN_QWEN4_EFFORT_ALIASES=1.

    python3 -I make_effort_alias_overlay.py <image vllm tree> [--out <out dir>, default ./effort-alias]
    python3 -I make_effort_alias_overlay.py --check <image vllm tree> [--out <out dir>]

On vLLM's Python frontend the checkpoint's encoder (encoding_qwen4.py) accepts xhigh, high, low and off, and the request
model accepts none, minimal, low, medium, high, xhigh and max; the renderer (renderers/qwen4.py) already maps none onto
off, so minimal, medium and max reach the encoder and fail with a 400
(bench/results/20261207T232346Z-qwen4-frontend/efforts-r12py.jsonl). This overlay maps minimal -> low, medium -> high
and max -> xhigh, right after the existing none -> off line.
The image's renderers/qwen4.py (sha256 pinned; no recipe stage before r13 overlays it) is written byte for byte except
two insertions on anchors found exactly once: the flag and map after the imports' last line, and the alias lookup after
`kwargs["reasoning_effort"] = "off"`.
FLAN_QWEN4_EFFORT_ALIASES unset, empty or 0 = the image's renderer; 1 = aliases; anything else raises ValueError at
import (the boot fails).
--check: the written file equals a fresh render, compiles, and removing the insertions gives back the image's bytes;
the alias block, run alone with each flag value, maps minimal as above.
"""
import argparse
import hashlib
import sys
from pathlib import Path

REL = "renderers/qwen4.py"
IMAGE_SHA256 = "8339cd4926e53da414f9ffa7de714e9d49a2f8c1a80f69003cb3e26d3e4b4081"  # image r12 7a309260 (= the base image)
ENV = "FLAN_QWEN4_EFFORT_ALIASES"
A1 = "from .hf import BaseHfRenderer\n"
INS1 = (
    "\n# flan overlay (effort-alias, flan/qwen4-35b/tools/make_effort_alias_overlay.py): FLAN_QWEN4_EFFORT_ALIASES=1 maps\n"
    "# the request efforts the encoder does not know onto its own levels (pi's gateway mapping, plus max -> xhigh).\n"
    f'_FLAN_EFFORT_ALIASES = __import__("os").environ.get("{ENV}", "")\n'
    'if _FLAN_EFFORT_ALIASES not in ("", "0", "1"):\n'
    f'    raise ValueError(f"{ENV}={{_FLAN_EFFORT_ALIASES!r}}: expected unset, 0 or 1")\n'
    '_FLAN_EFFORT_ALIASES = _FLAN_EFFORT_ALIASES == "1"\n'
    '_FLAN_EFFORT_ALIAS_MAP = {"minimal": "low", "medium": "high", "max": "xhigh"}\n'
)
A2 = '            kwargs["reasoning_effort"] = "off"\n'
INS2 = (
    "        if _FLAN_EFFORT_ALIASES and kwargs.get(\"reasoning_effort\") in _FLAN_EFFORT_ALIAS_MAP:  # flan effort-alias\n"
    "            kwargs[\"reasoning_effort\"] = _FLAN_EFFORT_ALIAS_MAP[kwargs[\"reasoning_effort\"]]\n"
)


def render(base: bytes) -> bytes:
    s = base.decode()
    for a in (A1, A2):
        assert s.count(a) == 1, f"anchor {a!r} found {s.count(a)} times"
    return s.replace(A1, A1 + INS1).replace(A2, A2 + INS2).encode()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vllm")
    ap.add_argument("--out", default="effort-alias")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    base = (Path(a.vllm) / REL).read_bytes()
    got = hashlib.sha256(base).hexdigest()
    assert got == IMAGE_SHA256, f"{REL}: sha256 {got} != pinned {IMAGE_SHA256}"
    out = Path(a.out) / REL
    new = render(base)
    if a.check:
        assert out.read_bytes() == new, f"{out} differs from a fresh render"
        compile(new, str(out), "exec")
        assert new.decode().replace(INS1, "").replace(INS2, "").encode() == base, "insertions do not undo to the base"
        # the alias block, run alone with each flag value
        for v, want in (("", "minimal"), ("0", "minimal"), ("1", "low")):
            ns = {"__import__": __import__}
            code = INS1.replace(f'__import__("os").environ.get("{ENV}", "")', repr(v))
            exec(code, ns)
            kwargs = {"reasoning_effort": "minimal"}
            if ns["_FLAN_EFFORT_ALIASES"] and kwargs.get("reasoning_effort") in ns["_FLAN_EFFORT_ALIAS_MAP"]:
                kwargs["reasoning_effort"] = ns["_FLAN_EFFORT_ALIAS_MAP"][kwargs["reasoning_effort"]]
            assert kwargs["reasoning_effort"] == want, (v, kwargs)
        print("effort-alias check: render, compile, undo, flag values OK")
        return
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(new)
    (Path(a.out) / "SOURCES.sha256").write_text(f"{IMAGE_SHA256}  {REL} (image r12 7a309260)\n"
                                                f"{hashlib.sha256(new).hexdigest()}  {REL}\n")
    print(f"wrote {out} ({len(new)} bytes)")


if __name__ == "__main__":
    sys.exit(main())
