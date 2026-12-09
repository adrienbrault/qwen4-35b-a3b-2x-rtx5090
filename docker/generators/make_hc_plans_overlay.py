#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Write flan's hc-plans overlay: Qwen4's HC down+SiLU split-K plans per row range from FLAN_HC_SM120_PLANS, stacked
on the baked hc overlay (r5's hc_down_silu.py, tools/make_hc_table_overlay.py). Default unset = r5's dispatch exactly.

    python3 -I make_hc_plans_overlay.py [<baked hc_down_silu.py>, default ../overlay/hc/hc_down_silu.py] [--out DIR]
    python3 -I make_hc_plans_overlay.py --check [--out DIR]   (CPU only: torch and vllm are stubbed)

Why: vllm#72560 ("SM120 split-K plans for the fused HC down+SiLU kernel", merged 2026-12-08 as f3f8f016) selects
_SM120F_TUNED_SPLITK on capability family 120: (split_k, num_stages, tile_n) = (2, 5, 8) at 5-16 rows and (2, 4, 16) at
17-48, measured on an RTX PRO 6000 (M8 8.30 -> 4.93 us, M32 11.63 -> 6.19, M48 15.49 -> 6.70 against the SM100f table).
Same tuple order as r5's _FLAN_SM120_TUNED_SPLITK ((4, 2, 8) at 5-32, (3, 2, 8) at 33-48): both splat into the
image's CompileKey ("mma", split_k, stages, tile_n). r5's table came from a sweep that stopped after 6 of 307 configs
(qwen4-bench/bench-gpu0: split_k 2-7 at stages 2, tile_n 8 only), so the PR's plans were never timed on the 5090;
tools/hc_plans_bench.py times them, and this overlay lets a boot try any plan per row range without a rebuild.

FLAN_HC_SM120_PLANS = "lo-hi:split_k,stages,tile_n;..." (a single row "m:..." also works), e.g. vllm#72560's table:
    FLAN_HC_SM120_PLANS="5-16:2,5,8;17-48:2,4,16"
Read once at import. On compute capability 12.x the listed rows take the given plans, every other row keeps the table
r5 selects (_FLAN_SM120_TUNED_SPLITK, or _SM100F_TUNED_SPLITK under FLAN_HC_SM120_TABLE=0), and the first dispatch
logs the effective table at INFO. Unset, empty or blank: r5's dispatch exactly. Other GPUs: ignored. Malformed, a row
outside 5-48 (M <= 4 always runs the FMA kernel, M > 48 the unfused Linear), split_k outside 1-8 (one cluster), tile_n
not a multiple of 8, stages < 1 or a row listed twice: ValueError at import, so the boot fails. A plan the kernel
cannot build (shared memory) fails its CuTe compile at warmup, also failing the boot. Warmup compiles whatever
dispatch returns, so the CUDA-graph capture sizes get the new plans at boot. Only the fp32 split-K partition of the
accumulation changes (same kernel, same bf16 epilogue): the round-5 lossless class.

Input pinned by sha256 (the baked r5 file = recipe/overlay/r5/hc_down_silu.py = overlay/hc/hc_down_silu.py; no later
recipe stage copies this path). Two edits, each on an anchor found exactly once: `import os` after `import logging`,
and _flan_splitk_table replaced by a parser plus the same selection with the override applied. Writes
<out>/models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py and <out>/SOURCES.sha256.
--check: the written file equals a fresh render, compiles, and matches SOURCES.sha256; then, per case, a child (this
python, torch and vllm.platforms stubbed) imports the baked file and the overlay and compares
HcDownSiluGemm(256, 4, 8192).dispatch(m) for m = 1..48: unset/empty/blank equal r5 at capability 12 (table on and off)
and 10; vllm#72560's spec gives the PR's table at 5-48 and FMA below; a one-row spec changes that row only; a spec
under FLAN_HC_SM120_TABLE=0 stacks on the SM100f table; capability 10 ignores a spec; malformed specs raise.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys

Q = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAME = "hc-plans"
REL = "models/qwen4_exp/nvidia/ops/cute_dsl/hc_down_silu.py"
BAKED_SHA256 = "564a815491184f7d6019c17449bc017aef7684abf8a5c91bc22f4bd214d55b91"  # r5 (make_hc_table_overlay.py)
MARK = "flan overlay (flan/qwen4-35b/tools/make_hc_plans_overlay.py, vllm#72560)"
ENV = "FLAN_HC_SM120_PLANS"

OLD_TABLE_FN = '''@lru_cache(maxsize=1)
def _flan_splitk_table() -> dict[int, tuple[int, int, int]]:
    import os

    capability = current_platform.get_device_capability()
    if (
        capability is not None
        and capability.major == 12
        and os.environ.get("FLAN_HC_SM120_TABLE", "1") != "0"
    ):
        return _FLAN_SM120_TUNED_SPLITK
    return _SM100F_TUNED_SPLITK
'''

NEW_TABLE_FN = f'''# {MARK}:
# {ENV}="lo-hi:split_k,stages,tile_n;..." replaces the SM120 plans of those row
# counts, e.g. vllm#72560's table "5-16:2,5,8;17-48:2,4,16". Unset or blank: the
# table below as before. Malformed: ValueError at import, so the boot fails.
def _flan_parse_hc_plans(spec: str) -> dict[int, tuple[int, int, int]]:
    plans: dict[int, tuple[int, int, int]] = {{}}
    for item in filter(None, (part.strip() for part in spec.split(";"))):
        try:
            rows, plan = item.split(":")
            lo, _, hi = rows.partition("-")
            lo_m, hi_m = int(lo), int(hi or lo)
            split_k, stages, tile_n = (int(v) for v in plan.split(","))
        except ValueError as exc:
            raise ValueError(
                f"{ENV}: cannot parse {{item!r}}, want lo-hi:split_k,stages,tile_n"
            ) from exc
        if not 5 <= lo_m <= hi_m <= MAX_FUSED_M:
            raise ValueError(f"{ENV}: rows {{item!r}} outside 5-{{MAX_FUSED_M}}")
        if not (1 <= split_k <= 8 and stages >= 1 and tile_n >= 8 and tile_n % 8 == 0):
            raise ValueError(f"{ENV}: plan {{item!r}} not (1-8, >=1, 8k)")
        for m in range(lo_m, hi_m + 1):
            if m in plans:
                raise ValueError(f"{ENV}: row {{m}} given twice")
            plans[m] = (split_k, stages, tile_n)
    return plans


_FLAN_SM120_PLANS = _flan_parse_hc_plans(os.environ.get("{ENV}", ""))


@lru_cache(maxsize=1)
def _flan_splitk_table() -> dict[int, tuple[int, int, int]]:
    capability = current_platform.get_device_capability()
    if capability is None or capability.major != 12:
        return _SM100F_TUNED_SPLITK
    table = (
        _FLAN_SM120_TUNED_SPLITK
        if os.environ.get("FLAN_HC_SM120_TABLE", "1") != "0"
        else _SM100F_TUNED_SPLITK
    )
    if _FLAN_SM120_PLANS:  # {MARK}
        table = {{**table, **_FLAN_SM120_PLANS}}
        ranges: list[list] = []
        for m in sorted(table):
            if ranges and ranges[-1][2] == table[m] and ranges[-1][1] == m - 1:
                ranges[-1][1] = m
            else:
                ranges.append([m, m, table[m]])
        logger.info(
            "flan hc_down_silu SM120 split-K plans (%s=%r): %s",
            "{ENV}",
            os.environ.get("{ENV}"),
            " ".join(f"{{a}}-{{b}}:{{p}}" for a, b, p in ranges),
        )
    return table
'''

EDITS = [
    ("import logging\n", f"import logging\nimport os  # {MARK}\n"),
    (OLD_TABLE_FN, NEW_TABLE_FN),
]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def render(src_path):
    raw = open(src_path, "rb").read()
    assert sha(raw) == BAKED_SHA256, f"{src_path}: sha256 {sha(raw)}, expected the baked r5 file {BAKED_SHA256}"
    text = raw.decode()
    assert MARK not in text, "already patched"
    for old, new in EDITS:
        assert text.count(old) == 1, f"anchor found {text.count(old)} times: {old[:70]!r}"
        text = text.replace(old, new)
    compile(text, REL, "exec")
    return text


# The child: stub torch and vllm.platforms, import a hc_down_silu.py, print dispatch(m) for m = 1..48 or the error.
CHILD = r'''
import importlib.util, json, logging, sys, types
path, major = sys.argv[1], int(sys.argv[2])
torch = types.ModuleType("torch"); torch.Tensor = object; torch.bfloat16 = "bf16"
class Cap(tuple):
    major = property(lambda s: s[0]); minor = property(lambda s: s[1])
class Platform:
    def get_device_capability(self): return Cap((major, 0))
    def has_device_capability(self, c): return major * 10 >= c
    def is_device_capability_family(self, c): return major * 10 == c
vllm = types.ModuleType("vllm"); plat = types.ModuleType("vllm.platforms"); plat.current_platform = Platform()
vllm.platforms = plat
sys.modules.update({"torch": torch, "vllm": vllm, "vllm.platforms": plat})
logs = []
class H(logging.Handler):
    def emit(self, r): logs.append(r.getMessage())
logging.getLogger("hcmod").addHandler(H()); logging.getLogger("hcmod").setLevel(logging.INFO)
try:
    spec = importlib.util.spec_from_file_location("hcmod", path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    g = mod.HcDownSiluGemm(256, 4, 8192)
    out = {"dispatch": {m: list(g.dispatch(m)) for m in range(1, 49)}}
    g.dispatch(8)
except Exception as ex:
    out = {"error": f"{type(ex).__name__}: {ex}"}
out["logs"] = logs
print(json.dumps(out))
'''


def run_child(path, major, env):
    e = {k: v for k, v in os.environ.items() if k not in (ENV, "FLAN_HC_SM120_TABLE")}
    e.update(env)
    p = subprocess.run([sys.executable, "-I", "-c", CHILD, path, str(major)], env=e, capture_output=True, text=True)
    if p.returncode:
        raise SystemExit(f"check child failed: {p.stderr[-2000:]}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def check(src_path, out):
    dst = os.path.join(out, REL)
    text = render(src_path)
    assert open(dst).read() == text, f"{dst} differs from a fresh render"
    want = f"{BAKED_SHA256}  hc/{REL}\n{sha(text.encode())}  {NAME}/{REL}\n"
    assert open(os.path.join(out, "SOURCES.sha256")).read() == want, "SOURCES.sha256 stale"
    print(f"render, compile, SOURCES.sha256: ok ({len(EDITS)} edits)")

    def disp(path, major, env):
        r = run_child(path, major, env)
        assert "error" not in r, f"{path} {major} {env}: {r['error']}"
        return {int(m): tuple(v) for m, v in r["dispatch"].items()}, r["logs"]

    def table(spec_rows):
        return {m: (("fma", m, 8192, 128) if m <= 4 else ("mma", *spec_rows[m])) for m in range(1, 49)}

    pr = {**{m: (2, 5, 8) for m in range(5, 17)}, **{m: (2, 4, 16) for m in range(17, 49)}}
    for major in (12, 10):
        for tbl in (None, "0"):
            base_env = {} if tbl is None else {"FLAN_HC_SM120_TABLE": tbl}
            ref, _ = disp(src_path, major, base_env)
            for blank in (None, "", "  ", " ; "):
                env = dict(base_env, **({} if blank is None else {ENV: blank}))
                got, logs = disp(dst, major, env)
                assert got == ref and not logs, f"cap {major} table {tbl} {ENV}={blank!r}: differs from r5"
            # A spec: capability 12 stacks it on r5's selection; capability 10 ignores it.
            got, logs = disp(dst, major, dict(base_env, **{ENV: "5-16:2,5,8;17-48:2,4,16"}))
            if major == 12:
                assert got == table(pr), f"table {tbl}: PR spec not applied: {got}"
                assert len(logs) == 1 and "5-16:(2, 5, 8) 17-48:(2, 4, 16)" in logs[0], logs
            else:
                assert got == ref and not logs, "capability 10 must ignore the spec"
            got, _ = disp(dst, major, dict(base_env, **{ENV: "8:3,3,8"}))
            want = dict(ref)
            if major == 12:
                want[8] = ("mma", 3, 3, 8)
            assert got == want, f"cap {major} table {tbl}: one-row spec"
    print("dispatch: unset/blank = r5 (cap 12 and 10, table on/off); PR spec = vllm#72560 at 5-48 on cap 12, "
          "ignored on cap 10; one-row spec changes that row only; one INFO line")
    for bad in ("5-16:2,5", "4-8:2,5,8", "40-60:2,4,16", "5-16:2,5,12", "5-16:9,2,8", "5-16:2,0,8",
                "5-16:2,5,8;10-20:2,4,16", "abc", "5-16;2,5,8", "16-5:2,5,8"):
        r = run_child(dst, 12, {ENV: bad})
        assert r.get("error", "").startswith("ValueError"), f"{bad!r} accepted: {r}"
    print("malformed specs: ValueError at import (10 cases)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src", nargs="?", default=os.path.join(Q, "overlay", "hc", "hc_down_silu.py"))
    ap.add_argument("--out", default=os.path.join(Q, "overlay", NAME))
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        return check(a.src, a.out)
    text = render(a.src)
    dst = os.path.join(a.out, REL)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    open(dst, "w").write(text)
    open(os.path.join(a.out, "SOURCES.sha256"), "w").write(
        f"{BAKED_SHA256}  hc/{REL}\n{sha(text.encode())}  {NAME}/{REL}\n")
    print(f"wrote {dst} ({len(EDITS)} edits) and SOURCES.sha256")


if __name__ == "__main__":
    main()
