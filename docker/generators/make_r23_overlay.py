#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate flan's r23 lossless speedup overlay on top of r22 + image 2926befc.

Produces a self-contained overlay directory (with SHA256SUMS) containing:
  1-5. Exact r22 files (qsa_indexer.py, model_runner.py, cand_exchange.py, low_latency_gemm.py, qwen3_dflash.py)
  6.   vllm/model_executor/models/qwen3_moe.py (adds FLAN_FUSED_SHARED_GATE=1: 1-launch bit-exact Triton kernel
       fusing F.sigmoid(self.expert_gate(x)[0]) * out across all 40 MoE layers, cutting 80 launches/step and
       ~115-119 us/step across c1-c16).
"""
import argparse
import ast
import hashlib
from pathlib import Path


FUSED_GATE_CODE = '''
# flan r23 overlay (make_r23_overlay.py): FLAN_FUSED_SHARED_GATE=1 fuses
# F.sigmoid(self.expert_gate(x)[0]) * out into one bit-exact Triton kernel.
import os as _flan_sg_os
from vllm.triton_utils import tl as _flan_sg_tl, triton as _flan_sg_triton

_FLAN_FUSED_SHARED_GATE = _flan_sg_os.environ.get("FLAN_FUSED_SHARED_GATE", "0")
if _FLAN_FUSED_SHARED_GATE not in ("0", "1"):
    raise ValueError(f"FLAN_FUSED_SHARED_GATE must be 0 or 1, not {_FLAN_FUSED_SHARED_GATE!r}")


@_flan_sg_triton.jit
def _flan_fused_expert_gate_mul_kernel(
    x_ptr, w_ptr, out_ptr,
    stride_xm, stride_om,
    K: _flan_sg_tl.constexpr,
):
    """Row m: g = bf16(sigmoid(bf16(sum_k(x[m,k]*w[k])))); out[m,:] *= g."""
    m = _flan_sg_tl.program_id(0)
    k = _flan_sg_tl.arange(0, K)
    x = _flan_sg_tl.load(x_ptr + m * stride_xm + k).to(_flan_sg_tl.float32)
    w = _flan_sg_tl.load(w_ptr + k).to(_flan_sg_tl.float32)
    dot = _flan_sg_tl.sum(x * w, axis=0).to(_flan_sg_tl.bfloat16)
    g = _flan_sg_tl.sigmoid(dot.to(_flan_sg_tl.float32)).to(_flan_sg_tl.bfloat16).to(_flan_sg_tl.float32)
    o_ptr = out_ptr + m * stride_om + k
    o = _flan_sg_tl.load(o_ptr).to(_flan_sg_tl.float32)
    _flan_sg_tl.store(o_ptr, (o * g).to(_flan_sg_tl.bfloat16))


def _flan_apply_shared_gate(expert_gate, x: torch.Tensor, out: torch.Tensor) -> torch.Tensor:
    if (
        _FLAN_FUSED_SHARED_GATE == "1"
        and x.dim() == 2
        and out.dim() == 2
        and x.shape == out.shape
        and x.shape[0] > 0
        and x.shape[1] in (2048, 4096)
        and x.dtype == torch.bfloat16
        and out.dtype == torch.bfloat16
        and x.stride(1) == 1
        and out.stride(1) == 1
        and isinstance(expert_gate, ReplicatedLinear)
        and expert_gate.bias is None
        and expert_gate.weight.shape == (1, x.shape[1])
        and expert_gate.weight.dtype == torch.bfloat16
        and expert_gate.weight.is_contiguous()
    ):
        M, K = x.shape
        nw = 8 if M <= 32 else 4
        _flan_fused_expert_gate_mul_kernel[(M,)](
            x, expert_gate.weight, out, x.stride(0), out.stride(0),
            K=K, num_warps=nw, launch_pdl=True,
        )
        return out
    return F.sigmoid(expert_gate(x)[0]) * out
'''


def patch_qwen3_moe(src: str) -> str:
    anchor_cls = "class Qwen3MoeMLP(nn.Module):"
    assert src.count(anchor_cls) == 1
    src = src.replace(anchor_cls, FUSED_GATE_CODE + "\n\n" + anchor_cls, 1)

    anchor_fwd = """        if self.expert_gate is not None:
            out = F.sigmoid(self.expert_gate(x)[0]) * out"""
    assert src.count(anchor_fwd) == 1
    repl_fwd = """        if self.expert_gate is not None:
            out = _flan_apply_shared_gate(self.expert_gate, x, out)"""
    src = src.replace(anchor_fwd, repl_fwd, 1)
    ast.parse(src, "qwen3_moe.py")
    return src


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r22-dir", required=True)
    ap.add_argument("--vllm-pkg", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    r22 = Path(args.r22_dir)
    vpkg = Path(args.vllm_pkg)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    files = {}
    for rel in (
        "vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py",
        "vllm/v1/worker/gpu/model_runner.py",
        "vllm/v1/worker/gpu/sample/cand_exchange.py",
        "vllm/models/qwen4_exp/nvidia/low_latency_gemm.py",
        "vllm/model_executor/models/qwen3_dflash.py",
    ):
        files[rel] = (r22 / rel).read_text()

    moe_rel = "vllm/model_executor/models/qwen3_moe.py"
    files[moe_rel] = patch_qwen3_moe((vpkg / "model_executor/models/qwen3_moe.py").read_text())

    sums = []
    for rel, content in sorted(files.items()):
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(content)
        h = hashlib.sha256(dst.read_bytes()).hexdigest()
        sums.append(f"{h}  {rel}")
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    ov_sha = hashlib.sha256((out / "SHA256SUMS").read_bytes()).hexdigest()[:16]
    print(f"r23 overlay built: {out} (sha16={ov_sha}, {len(files)} files)")


if __name__ == "__main__":
    main()
