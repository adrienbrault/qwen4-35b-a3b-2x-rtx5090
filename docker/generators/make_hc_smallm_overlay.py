#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Write flan's hc-smallm overlay: vllm#71783 (the image's small-M fused HC up+gate+mix kernel on SM120 at <= 32 rows)
on the served r13 image, behind FLAN_HC_UP_SMALLM=1. Default unset = r13's dispatch exactly.

    python3 -I make_hc_smallm_overlay.py <image vllm package dir> [--out DIR, default ../overlay/hc-smallm]
    python3 -I make_hc_smallm_overlay.py --check <image vllm package dir> [--out DIR]   (CPU only: everything stubbed)

vllm#71783 ("[Perf][Qwen4Exp] Use the small-M HC up/gate/mix kernel on SM120", merged 2026-12-04 as 7c3d2cdb, one
file: models/qwen4_exp/nvidia/hyperconnection.py, blob f34e6180 -> a0a15d55) adds capability family 120 to the
small-M kernel's warmup registration and, in GatedResidual._up_gate_mix, an SM120 branch that returns
hc_up_gate_mix_small_m(lowrank, xn, w_up) at num_tokens <= 32 (no LoRA, kernel supported). The kernel file
(ops/cute_dsl/hc_up_gate_mix_small_m.py, blob f02b96b8) is the same before and after the PR and is the image's.

Inputs (sha256 pinned): the image's hyperconnection.py (blob f34e6180, the PR's parent: the PR applies verbatim) and,
unedited, its hc_up_gate_mix_small_m.py. No recipe stage r4-r13 COPYs either path (recipe/Dockerfile), so r13 runs
the image's copies; overlay/hcup/hyperconnection.py (tools/make_hc_up_overlay.py, arm hu, not baked) is another
overlay of the same path: do not mount both. overlay/hc-plans edits ops/cute_dsl/hc_down_silu.py only: the two stack
by mounting both, each generated from its own input.

Edits, each on an anchor found exactly once, each carrying the marker:
  1. `import logging` and `import os` before `import torch`;
  2. after the ops/hc imports: the flag, read once at import. Unset, empty or 0: off; 1: on, with one INFO line;
     anything else: ValueError at import (the boot fails);
  3. the warmup registration condition gains `or (_FLAN_HC_UP_SMALLM and is_device_capability_family(120))`
     (the PR: `or is_device_capability_family(120)`), so the row-group variants 1 and 2 (M <= 16, <= 32) compile at
     boot, before CUDA-graph capture;
  4. `sm120 = _FLAN_HC_UP_SMALLM and is_device_capability_family(120)` beside sm90 (the PR: without the flag);
  5. the PR's branch, verbatim, before the SM90 branch.
With the flag on, every line the PR adds runs as in the PR; with it off, sm120 is False and the registration term is
False, so every decision is the image's.

Where the path changes (flag on, SM120, the served Qwen4 shapes: hc_count 4, rank 256, width 8192, bf16): every
_up_gate_mix call (81 per target forward: 80 GatedResidual mixes + the final mixer) at 1-32 token rows, instead of
input_mix_weight_up (cuBLAS) + hc_gate_mix (Triton); rows >= 33 unchanged. Numerics change (round 6 excluded it as
lossy): the gate logits stay fp32 (r13 rounds them to bf16, F.linear's output), sigmoid = rcp.approx(1 + exp(-g)),
the four fp32 products added in stream order then * 0.25. tools/hc_smallm_check.py measures it on the GPU.

--check: render == the written file == SOURCES.sha256, it compiles; the PR applied to the image file reproduces
upstream's blob a0a15d55; then, per case, a child (this python, torch and vllm stubbed) imports a file and records
which kernels GatedResidual._up_gate_mix calls at M = 1..64 and what __init__ registers for warmup, on capabilities
12.0, 12.1, 10.0, 9.0, 8.9, with and without LoRA and kernel support. The overlay equals the image file with the flag
unset, empty or 0, equals the PR's file with 1, and runs the small-M kernel at exactly M <= 32 on 12.x; malformed
flag values raise at import.
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys

Q = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAME = "hc-smallm"
REL = "models/qwen4_exp/nvidia/hyperconnection.py"
KERNEL_REL = "models/qwen4_exp/nvidia/ops/cute_dsl/hc_up_gate_mix_small_m.py"
IMAGE_SHA256 = {
    REL: "32927826670ec210d6fd2c8ed055067cf47b705436ec13109ed238313a217ac9",  # git blob f34e6180, vllm#71783's parent
    KERNEL_REL: "c688d7a40468a44537fce54efa9f911bc16db87dd4446c9880bc50092de94ffe",  # blob f02b96b8, unedited
}
PR_BLOB_PREFIX = "a0a15d55f7"  # hyperconnection.py after vllm#71783 (its diff's index line)
MARK = "flan overlay (flan/qwen4-35b/tools/make_hc_smallm_overlay.py, vllm#71783)"
ENV = "FLAN_HC_UP_SMALLM"

PR_BRANCH = (
    "        if not lora and sm120 and self._use_hc_up_gate_mix_small_m and num_tokens <= 32:\n"
    "            from .ops.cute_dsl.hc_up_gate_mix_small_m import hc_up_gate_mix_small_m\n"
    "\n"
    "            return hc_up_gate_mix_small_m(lowrank, xn, w_up)\n"
    "\n"
)
# vllm#71783's three hunks as text replacements on the image file (--check: the result is upstream's blob).
PR_EDITS = [
    ("            or current_platform.is_device_capability(90)\n        ):\n",
     "            or current_platform.is_device_capability(90)\n"
     "            or current_platform.is_device_capability_family(120)\n        ):\n"),
    ("        sm90 = current_platform.is_device_capability(90)\n",
     "        sm90 = current_platform.is_device_capability(90)\n"
     "        sm120 = current_platform.is_device_capability_family(120)\n"),
    ("            return hc_up_gate_mix_tcgen05(lowrank, xn, w_up)\n\n",
     "            return hc_up_gate_mix_tcgen05(lowrank, xn, w_up)\n\n" + PR_BRANCH),
]
EDITS = [
    ("import torch\nfrom torch import nn\n",
     f"import logging\nimport os  # {MARK}\n\nimport torch\nfrom torch import nn\n"),
    ("    hc_up_gate_mix_triton_supported,\n)\n\n\n# ----",
     "    hc_up_gate_mix_triton_supported,\n)\n\n"
     f"# {MARK}:\n"
     f"# {ENV}=1 runs the fused small-M up+gate+mix kernel on SM120 at <= 32 rows,\n"
     "# as upstream does since vllm#71783 (gate logits kept in fp32). Unset, empty or\n"
     "# 0: this image's dispatch exactly. Anything else: ValueError at import.\n"
     f'_FLAN_HC_UP_SMALLM_ENV = os.environ.get("{ENV}", "")\n'
     'if _FLAN_HC_UP_SMALLM_ENV not in ("", "0", "1"):\n'
     f'    raise ValueError(f"{ENV}={{_FLAN_HC_UP_SMALLM_ENV!r}}: want unset, 0 or 1")\n'
     '_FLAN_HC_UP_SMALLM = _FLAN_HC_UP_SMALLM_ENV == "1"\n'
     "if _FLAN_HC_UP_SMALLM:\n"
     "    logging.getLogger(__name__).info(\n"
     f'        "flan {ENV}=1: HC up+gate+mix on the small-M kernel at <= 32 rows "\n'
     '        "on SM120 (vllm#71783)"\n'
     "    )\n\n\n# ----"),
    ("            or current_platform.is_device_capability(90)\n        ):\n",
     "            or current_platform.is_device_capability(90)\n"
     f"            # {MARK}\n"
     "            or (\n"
     "                _FLAN_HC_UP_SMALLM\n"
     "                and current_platform.is_device_capability_family(120)\n"
     "            )\n        ):\n"),
    ("        sm90 = current_platform.is_device_capability(90)\n",
     "        sm90 = current_platform.is_device_capability(90)\n"
     f"        # {MARK}\n"
     "        sm120 = _FLAN_HC_UP_SMALLM and current_platform.is_device_capability_family(120)\n"),
    ("            return hc_up_gate_mix_tcgen05(lowrank, xn, w_up)\n\n",
     "            return hc_up_gate_mix_tcgen05(lowrank, xn, w_up)\n\n"
     f"        # {MARK}: the PR's branch.\n" + PR_BRANCH),
]


def sha(b):
    return hashlib.sha256(b).hexdigest()


def git_blob(text):
    b = text.encode()
    return hashlib.sha1(b"blob %d\0" % len(b) + b).hexdigest()


def read_image(image, rel):
    raw = open(os.path.join(image, rel), "rb").read()
    assert sha(raw) == IMAGE_SHA256[rel], f"{rel}: sha256 {sha(raw)}, expected the image's {IMAGE_SHA256[rel]}"
    return raw.decode()


def apply(text, edits, what):
    assert MARK not in text, "already patched"
    for old, new in edits:
        assert text.count(old) == 1, f"{what}: anchor found {text.count(old)} times: {old[:70]!r}"
        text = text.replace(old, new)
    compile(text, REL, "exec")
    return text


def render(image):
    read_image(image, KERNEL_REL)  # pinned, not edited
    return apply(read_image(image, REL), EDITS, "overlay")


def sources(text):
    return (f"{IMAGE_SHA256[REL]}  image/{REL}\n{IMAGE_SHA256[KERNEL_REL]}  image/{KERNEL_REL} (unedited)\n"
            f"{sha(text.encode())}  {NAME}/{REL}\n")


# The child: stub torch and every vllm import of hyperconnection.py, import a copy of it as the real module name,
# and print, per case, the kernels _up_gate_mix calls at M = 1..64 and the warmup registrations of __init__.
CHILD = r'''
import importlib.util, json, sys, types
path, major, minor = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
CALLS = []

class FakeTensor:
    def __init__(self, shape, dtype="bf16"):
        self.shape, self.dtype = tuple(shape), dtype

def mod(name, **attrs):
    m = types.ModuleType(name)
    m.__path__ = []
    m.__dict__.update(attrs)
    sys.modules[name] = m
    return m

class Module:
    def __init__(self):
        pass

torch = mod("torch", Tensor=FakeTensor, bfloat16="bf16", float16="fp16", dtype=str,
            accelerator=types.SimpleNamespace(current_device_index=lambda: 0))
torch.nn = mod("torch.nn", Module=Module)

class Platform:
    def get_device_capability(self, device=None):
        return types.SimpleNamespace(major=major, minor=minor)
    def is_device_capability(self, c):
        return major * 10 + minor == c
    def is_device_capability_family(self, c):
        return major * 10 == c
    def has_device_capability(self, c):
        return major * 10 + minor >= c
plat = Platform()

class ReplicatedLinear:
    def __init__(self, in_f, out_f, **kw):
        self.weight = FakeTensor((out_f, in_f), kw.get("params_dtype", "bf16"))
    def __call__(self, x):
        CALLS.append("input_mix_weight_up")
        return FakeTensor((x.shape[0], self.weight.shape[0]))

class MergedColumnParallelLinear(ReplicatedLinear):
    def __init__(self, in_f, outs, padding_size=0, **kw):
        super().__init__(in_f, sum(outs) + padding_size, **kw)

class Lora:  # what a LoRA wrapper looks like to _up_gate_mix: not a ReplicatedLinear
    def __init__(self, base):
        self.weight = base.weight
    def __call__(self, x):
        CALLS.append("lora_up")
        return FakeTensor((x.shape[0], self.weight.shape[0]))

SUPPORT = {"small_m": True}
def rec(name, out=None):
    def f(*a, **k):
        CALLS.append(name)
        return out(*a) if out else FakeTensor((a[0].shape[0], 2048))
    return f

for n in ("vllm", "vllm.model_executor", "vllm.model_executor.layers", "vllm.model_executor.models", "vllm.models",
          "vllm.models.qwen4_exp", "vllm.models.qwen4_exp.common", "vllm.models.qwen4_exp.nvidia",
          "vllm.models.qwen4_exp.nvidia.ops", "vllm.models.qwen4_exp.nvidia.ops.cute_dsl"):
    mod(n)
mod("vllm.envs", VLLM_BATCH_INVARIANT=False)
sys.modules["vllm"].envs = sys.modules["vllm.envs"]
mod("vllm.platforms", current_platform=plat)
mod("vllm.model_executor.layers.linear", MergedColumnParallelLinear=MergedColumnParallelLinear,
    ReplicatedLinear=ReplicatedLinear)
mod("vllm.model_executor.models.utils", maybe_prefix=lambda p, n: f"{p}.{n}" if p else n)

class HyperConnectionConfig:
    def __init__(self, **kw):
        self.__dict__.update(kw)
mod("vllm.models.qwen4_exp.common.hyperconnection", GroupedGemmaRMSNorm=lambda *a, **k: types.SimpleNamespace(),
    HyperConnectionConfig=HyperConnectionConfig)
mod("vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_down_silu", MAX_FUSED_M=48, hc_down_silu=rec("hc_down_silu"))
mod("vllm.models.qwen4_exp.nvidia.ops.hc",
    SM100_DOWN_MIN_M={(2560, 320): 9, (2048, 256): 20}, BlockOutput=object, GatedSharedMoEOutput=object,
    grouped_gemma_rmsnorm=rec("grouped_gemma_rmsnorm"), hc_combine=rec("hc_combine"),
    hc_combine_norm=rec("hc_combine_norm"), hc_down_silu_sm100=rec("hc_down_silu_sm100"),
    hc_down_silu_sm100_supported=lambda w, r, h: plat.is_device_capability_family(100),
    hc_gate_mix=rec("hc_gate_mix"), hc_silu=rec("hc_silu"),
    hc_up_gate_mix_small_m_supported=lambda w, h: SUPPORT["small_m"] and plat.has_device_capability(80),
    hc_up_gate_mix_tcgen05=rec("hc_up_gate_mix_tcgen05"),
    hc_up_gate_mix_tcgen05_supported=lambda w, h: plat.is_device_capability_family(100),
    hc_up_gate_mix_triton=rec("hc_up_gate_mix_triton"),
    hc_up_gate_mix_triton_supported=lambda w, h: True)

class SmallM:
    def __call__(self, low, xn, w):
        CALLS.append("hc_up_gate_mix_small_m")
        return FakeTensor((xn.shape[0], 2048))
    def register_warmup(self, *a):
        CALLS.append(["register_warmup", *a])
mod("vllm.models.qwen4_exp.nvidia.ops.cute_dsl.hc_up_gate_mix_small_m", hc_up_gate_mix_small_m=SmallM())

out = {}
try:
    spec = importlib.util.spec_from_file_location("vllm.models.qwen4_exp.nvidia.hyperconnection", path)
    hcmod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = hcmod
    spec.loader.exec_module(hcmod)
    for support in (True, False):
        SUPPORT["small_m"] = support
        for use_combine in (True, False):
            cfg = HyperConnectionConfig(hc_lowrank=256, hc_count=4, hidden_size=2048, hc_per_branch_norm=True,
                                        rms_norm_eps=1e-6, params_dtype="bf16")
            CALLS.clear()
            g = hcmod.GatedResidual(cfg, use_combine=use_combine, prefix="x")
            init = list(CALLS)
            for lora in (False, True):
                if lora:
                    g.input_mix_weight_up = Lora(g.input_mix_weight_up)
                trace = {}
                for m in range(1, 65):
                    CALLS.clear()
                    g._up_gate_mix(FakeTensor((m, 256)), FakeTensor((m, 8192)))
                    trace[m] = list(CALLS)
                out[f"support={support} combine={use_combine} lora={lora}"] = {"init": init, "up": trace}
except Exception as ex:
    out = {"error": f"{type(ex).__name__}: {ex}"}
print(json.dumps(out))
'''

CAPS = ((12, 0), (12, 1), (10, 0), (9, 0), (8, 9))


def run_child(path, cap, env_value):
    e = {k: v for k, v in os.environ.items() if k != ENV}
    if env_value is not None:
        e[ENV] = env_value
    p = subprocess.run([sys.executable, "-I", "-c", CHILD, path, *map(str, cap)], env=e, capture_output=True,
                       text=True)
    if p.returncode:
        raise SystemExit(f"check child failed: {p.stderr[-2000:]}")
    return json.loads(p.stdout.strip().splitlines()[-1])


def check(image, out):
    import tempfile
    dst = os.path.join(out, REL)
    text = render(image)
    assert open(dst).read() == text, f"{dst} differs from a fresh render"
    assert open(os.path.join(out, "SOURCES.sha256")).read() == sources(text), "SOURCES.sha256 stale"
    pr = apply(read_image(image, REL), PR_EDITS, "vllm#71783")
    assert git_blob(pr).startswith(PR_BLOB_PREFIX), f"PR reconstruction is blob {git_blob(pr)}, not {PR_BLOB_PREFIX}"
    print(f"render, compile, SOURCES.sha256: ok ({len(EDITS)} edits); vllm#71783 applied to the image file = "
          f"upstream blob {git_blob(pr)[:10]}")
    with tempfile.TemporaryDirectory() as tmp:
        pr_path = os.path.join(tmp, "hyperconnection_pr71783.py")
        open(pr_path, "w").write(pr)
        img_path = os.path.join(image, REL)
        for cap in CAPS:
            img = run_child(img_path, cap, None)
            prr = run_child(pr_path, cap, None)
            assert "error" not in img and "error" not in prr, (img, prr)
            for v in (None, "", "0"):
                got = run_child(dst, cap, v)
                assert got == img, f"capability {cap}, {ENV}={v!r}: differs from the image file"
            got = run_child(dst, cap, "1")
            assert got == prr, f"capability {cap}, {ENV}=1: differs from vllm#71783"
            if cap[0] == 12:
                for case, r in got.items():
                    on = case.startswith("support=True")
                    want_init = [["register_warmup", 2048, 256, 32, "bf16", 0]] if on else []
                    assert r["init"] == want_init, (case, r["init"])
                    for m, calls in r["up"].items():
                        small = on and "lora=False" in case and int(m) <= 32
                        want = (["hc_up_gate_mix_small_m"] if small else
                                ["lora_up" if "lora=True" in case else "input_mix_weight_up", "hc_gate_mix"])
                        assert calls == want, (cap, case, m, calls)
                    assert img[case]["init"] == [] and all(c[-1] == "hc_gate_mix" for c in img[case]["up"].values())
    print(f"dispatch: {ENV} unset/empty/0 = the image's on {len(CAPS)} capabilities x 8 cases x M 1-64; {ENV}=1 = "
          "vllm#71783's; on 12.x the small-M kernel runs at M 1-32 exactly (no LoRA, kernel supported) and its "
          "warmup registers max_m 32")
    for bad in ("2", "true", "yes", " 1", "1 ", "on"):
        r = run_child(dst, (12, 0), bad)
        assert r.get("error", "").startswith("ValueError"), f"{ENV}={bad!r} accepted: {r}"
    print(f"malformed {ENV}: ValueError at import (6 values)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("image", help="the image's vllm package dir (…/dist-packages/vllm)")
    ap.add_argument("--out", default=os.path.join(Q, "overlay", NAME))
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    if a.check:
        return check(a.image, a.out)
    text = render(a.image)
    dst = os.path.join(a.out, REL)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    open(dst, "w").write(text)
    open(os.path.join(a.out, "SOURCES.sha256"), "w").write(sources(text))
    print(f"wrote {dst} ({len(EDITS)} edits) and SOURCES.sha256")


if __name__ == "__main__":
    main()
