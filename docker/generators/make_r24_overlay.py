#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate flan's r24 lossless speedup overlay on top of r23 + image 2926befc.

Produces a self-contained overlay directory (with SHA256SUMS) containing:
  1-5. Exact r23 files (qsa_indexer.py, model_runner.py, cand_exchange.py, qwen3_dflash.py, qwen3_moe.py)
  6.   vllm/models/qwen4_exp/nvidia/low_latency_gemm.py:
         - FLAN_R24_SPLITK_PDL=1: launch_pdl=True on _flan_splitk_mm and _flan_splitk_reduce
           (+8..+29 us/step bit-exact at M=32/40/80).
         - FLAN_R24_M8_TRITON=1: lifts M > 16 -> M >= 8 for Triton split-K, routing hc_up (8192x256)
           and sh_dn (2048x256) at M=8 (+115.2 us/step at c1) and all 10 shapes at M=16 (+235.3 us/step).
  7.   vllm/model_executor/layers/fused_moe/moe_align_block_size.py
       + _flan_moe_align_256.cu + _flan_moe_align_256.so:
         - FLAN_MOE_ALIGN_256=1: 1-CTA 256-thread SMEM warp-scan CUDA moe_align_block_size with PDL
           for num_experts=256, numel<=1024, expert_map=None (+64..+86 us/step across c1-c16).
"""
import argparse
import ast
import hashlib
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


MOE_ALIGN_CUDA_SRC = r"""// SPDX-License-Identifier: MIT
// flan r24 overlay (make_r24_overlay.py): 1-CTA 256-thread SMEM warp-scan CUDA
// moe_align_block_size with PDL for num_experts=256, numel<=1024, expert_map=None.
#include <c10/cuda/CUDAStream.h>
#include <cuda_runtime.h>
#include <cstdint>
#include <torch/extension.h>

template <typename scalar_t, bool UsePdl>
__global__ void flan_moe_align_256_kernel(
    const scalar_t* __restrict__ topk_ids,
    int32_t* __restrict__ sorted_token_ids,
    int32_t* __restrict__ expert_ids,
    int32_t* __restrict__ total_tokens_post_pad,
    int32_t numel,
    int32_t max_num_tokens_padded,
    int32_t block_size
) {
#if __CUDA_ARCH__ >= 900
    if constexpr (UsePdl) {
        asm volatile("griddepcontrol.wait;");
    }
#endif
    const int tid = threadIdx.x;  // 0..255 (1 thread per expert)
    __shared__ int32_t s_cnt[256];
    __shared__ int32_t s_off[257];
    __shared__ int32_t s_cur[256];
    __shared__ int32_t s_warp[8];

    s_cnt[tid] = 0;
    __syncthreads();

    for (int i = tid; i < numel; i += 256) {
        int32_t e = static_cast<int32_t>(topk_ids[i]);
        if (e >= 0 && e < 256) {
            atomicAdd(&s_cnt[e], 1);
        }
    }
    __syncthreads();

    int32_t c = s_cnt[tid];
    int32_t padded = (c + block_size - 1) / block_size * block_size;

    // 8-warp inclusive prefix sum in registers + 8-element warp-0 scan
    int32_t val = padded;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    #pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        int32_t n = __shfl_up_sync(0xffffffffu, val, offset);
        if (lane >= offset) val += n;
    }
    if (lane == 31) {
        s_warp[warp] = val;
    }
    __syncthreads();

    if (warp == 0) {
        int32_t wv = (lane < 8) ? s_warp[lane] : 0;
        #pragma unroll
        for (int offset = 1; offset < 8; offset <<= 1) {
            int32_t n = __shfl_up_sync(0xffffffffu, wv, offset);
            if (lane >= offset) wv += n;
        }
        if (lane < 8) {
            s_warp[lane] = wv;
        }
    }
    __syncthreads();

    int32_t warp_base = (warp == 0) ? 0 : s_warp[warp - 1];
    int32_t incl = warp_base + val;
    int32_t excl = incl - padded;
    s_off[tid] = excl;
    s_cur[tid] = excl;
    if (tid == 255) {
        s_off[256] = incl;
        total_tokens_post_pad[0] = incl;
    }
    __syncthreads();

    // Fill full sorted_token_ids buffer with numel sentinel (matches upstream)
    for (int j = tid; j < max_num_tokens_padded; j += 256) {
        sorted_token_ids[j] = numel;
    }
    int32_t b_start = excl / block_size;
    int32_t b_end = incl / block_size;
    for (int b = b_start; b < b_end; ++b) {
        expert_ids[b] = tid;
    }
    __syncthreads();

    for (int i = tid; i < numel; i += 256) {
        int32_t e = static_cast<int32_t>(topk_ids[i]);
        if (e >= 0 && e < 256) {
            int32_t pos = atomicAdd(&s_cur[e], 1);
            sorted_token_ids[pos] = i;
        }
    }

#if __CUDA_ARCH__ >= 900
    if constexpr (UsePdl) {
        __syncthreads();
        asm volatile("griddepcontrol.launch_dependents;");
    }
#endif
}

void flan_moe_align_256(
    torch::Tensor topk_ids,
    torch::Tensor sorted_token_ids,
    torch::Tensor expert_ids,
    torch::Tensor num_tokens_post_pad,
    int64_t block_size,
    bool enable_pdl
) {
    const int32_t numel = static_cast<int32_t>(topk_ids.numel());
    const int32_t max_pad = static_cast<int32_t>(sorted_token_ids.numel());
    cudaStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    auto launch = [&](auto dummy_t) {
        using scalar_t = decltype(dummy_t);
        const scalar_t* tk = topk_ids.data_ptr<scalar_t>();
        int32_t* st = sorted_token_ids.data_ptr<int32_t>();
        int32_t* ex = expert_ids.data_ptr<int32_t>();
        int32_t* nt = num_tokens_post_pad.data_ptr<int32_t>();
        if (enable_pdl) {
            cudaLaunchAttribute attr[1];
            attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
            attr[0].val.programmaticStreamSerializationAllowed = 1;
            cudaLaunchConfig_t cfg{};
            cfg.gridDim = dim3(1);
            cfg.blockDim = dim3(256);
            cfg.dynamicSmemBytes = 0;
            cfg.stream = stream;
            cfg.attrs = attr;
            cfg.numAttrs = 1;
            cudaLaunchKernelEx(&cfg, flan_moe_align_256_kernel<scalar_t, true>,
                tk, st, ex, nt, numel, max_pad, static_cast<int32_t>(block_size));
        } else {
            flan_moe_align_256_kernel<scalar_t, false><<<1, 256, 0, stream>>>(
                tk, st, ex, nt, numel, max_pad, static_cast<int32_t>(block_size));
        }
    };

    if (topk_ids.scalar_type() == torch::kInt32) {
        launch(int32_t{});
    } else if (topk_ids.scalar_type() == torch::kInt64) {
        launch(int64_t{});
    } else {
        TORCH_CHECK(false, "flan_moe_align_256: unsupported topk_ids dtype");
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("flan_moe_align_256", &flan_moe_align_256);
}
"""


MOE_ALIGN_PY_HEADER = '''
# flan r24 overlay (make_r24_overlay.py): FLAN_MOE_ALIGN_256=1 routes small-batch
# num_experts=256 alignments to a 1-CTA 256-thread SMEM warp-scan CUDA kernel with PDL.
import importlib.util as _flan_ma_ilu
import os as _flan_ma_os
from pathlib import Path as _flan_ma_Path

_FLAN_MOE_ALIGN_256 = _flan_ma_os.environ.get("FLAN_MOE_ALIGN_256", "0")
if _FLAN_MOE_ALIGN_256 not in ("0", "1"):
    raise ValueError(f"FLAN_MOE_ALIGN_256 must be 0 or 1, not {_FLAN_MOE_ALIGN_256!r}")
_FLAN_MOE_ALIGN_EXT = None


def _flan_get_moe_align_ext():
    global _FLAN_MOE_ALIGN_EXT
    if _FLAN_MOE_ALIGN_EXT is None:
        so_path = _flan_ma_Path(__file__).with_name("_flan_moe_align_256.so")
        spec = _flan_ma_ilu.spec_from_file_location("_flan_moe_align_256", str(so_path))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"flan r24: failed to load {so_path}")
        mod = _flan_ma_ilu.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _FLAN_MOE_ALIGN_EXT = mod
    return _FLAN_MOE_ALIGN_EXT
'''


R24_LLGEMM_PLANS = '''
# flan r24 overlay (make_r24_overlay.py): FLAN_R24_SPLITK_PDL=1 enables launch_pdl=True
# on _flan_splitk_mm/_flan_splitk_reduce; FLAN_R24_M8_TRITON=1 adds M=8 hc_up/sh_dn and
# M=16 target+drafter Triton split-K plans.
_FLAN_R24_SPLITK_PDL = os.environ.get("FLAN_R24_SPLITK_PDL", "0")
if _FLAN_R24_SPLITK_PDL not in ("0", "1"):
    raise ValueError(f"FLAN_R24_SPLITK_PDL must be 0 or 1, not {_FLAN_R24_SPLITK_PDL!r}")
_FLAN_R24_M8_TRITON = os.environ.get("FLAN_R24_M8_TRITON", "0")
if _FLAN_R24_M8_TRITON not in ("0", "1"):
    raise ValueError(f"FLAN_R24_M8_TRITON must be 0 or 1, not {_FLAN_R24_M8_TRITON!r}")
if _FLAN_R24_M8_TRITON == "1":
    # M=8 (c1): hc_up (8192x256, +68.9 us/step) and sh_dn (2048x256, +46.3 us/step)
    QWEN4_EXP_SM120_MIDM_TRITON_GEMM_PLANS.setdefault((8192, 256), {})[8] = _FlanTritonSplitK(
        BM=16, BN=32, BK=64, SPLIT_K=1, num_warps=4, num_stages=4
    )
    QWEN4_EXP_SM120_MIDM_TRITON_GEMM_PLANS.setdefault((2048, 256), {})[8] = _FlanTritonSplitK(
        BM=16, BN=32, BK=64, SPLIT_K=1, num_warps=4, num_stages=4
    )
    # M=16 (c2): all 10 shapes win over CuteSkinnyGemm/cuBLAS (+235.3 us/step total)
    QWEN4_EXP_SM120_MIDM_TRITON_GEMM_PLANS.setdefault((2048, 2048), {})[16] = _FlanTritonSplitK(
        BM=16, BN=64, BK=128, SPLIT_K=1, num_warps=4, num_stages=4
    )
    QWEN4_EXP_SM120_MIDM_TRITON_GEMM_PLANS.setdefault((6144, 2048), {})[16] = _FlanTritonSplitK(
        BM=16, BN=128, BK=64, SPLIT_K=1, num_warps=4, num_stages=3
    )
    QWEN4_EXP_SM120_MIDM_TRITON_GEMM_PLANS.setdefault((5248, 2048), {})[16] = _FlanTritonSplitK(
        BM=16, BN=32, BK=64, SPLIT_K=1, num_warps=4, num_stages=4
    )
    QWEN4_EXP_SM120_MIDM_TRITON_GEMM_PLANS.setdefault((8192, 256), {})[16] = _FlanTritonSplitK(
        BM=16, BN=32, BK=64, SPLIT_K=1, num_warps=4, num_stages=4
    )
    QWEN4_EXP_SM120_MIDM_TRITON_GEMM_PLANS.setdefault((2048, 256), {})[16] = _FlanTritonSplitK(
        BM=16, BN=32, BK=64, SPLIT_K=1, num_warps=4, num_stages=4
    )
    QWEN4_EXP_SM120_MIDM_TRITON_GEMM_PLANS.setdefault((512, 2048), {})[16] = _FlanTritonSplitK(
        BM=16, BN=32, BK=64, SPLIT_K=4, num_warps=4, num_stages=4
    )
    QWEN4_EXP_SM120_MIDM_TRITON_GEMM_PLANS.setdefault((2048, 10240), {})[16] = _FlanTritonSplitK(
        BM=16, BN=32, BK=128, SPLIT_K=4, num_warps=4, num_stages=3
    )
    QWEN4_EXP_SM120_MIDM_TRITON_GEMM_PLANS.setdefault((2048, 3072), {})[16] = _FlanTritonSplitK(
        BM=16, BN=32, BK=128, SPLIT_K=1, num_warps=4, num_stages=4
    )
    QWEN4_EXP_SM120_MIDM_TRITON_GEMM_PLANS.setdefault((2048, 1024), {})[16] = _FlanTritonSplitK(
        BM=16, BN=64, BK=128, SPLIT_K=1, num_warps=4, num_stages=4
    )
    QWEN4_EXP_SM120_MIDM_TRITON_GEMM_PLANS.setdefault((1280, 2048), {})[16] = _FlanTritonSplitK(
        BM=16, BN=32, BK=128, SPLIT_K=1, num_warps=4, num_stages=4
    )
'''


def patch_low_latency_gemm(src: str) -> str:
    # 1. Wire launch_pdl=True in _flan_triton_splitk when FLAN_R24_SPLITK_PDL=1
    anchor_sk = """    _flan_splitk_mm[grid](
        x, weight, out, part, part, m, n, k, BM=config.BM, BN=config.BN, BK=config.BK, SPLIT_K=config.SPLIT_K,
        SERIAL=False, num_warps=config.num_warps, num_stages=config.num_stages,
    )
    if config.SPLIT_K > 1:
        _flan_splitk_reduce[(triton.cdiv(m * n, 1024),)](
            part, out, m * n, SPLIT_K=config.SPLIT_K, BLOCK=1024, num_warps=4
        )"""
    assert src.count(anchor_sk) == 1, "anchor_sk not found"
    repl_sk = """    _pdl_kw = {"launch_pdl": True} if _FLAN_R24_SPLITK_PDL == "1" else {}
    _flan_splitk_mm[grid](
        x, weight, out, part, part, m, n, k, BM=config.BM, BN=config.BN, BK=config.BK, SPLIT_K=config.SPLIT_K,
        SERIAL=False, num_warps=config.num_warps, num_stages=config.num_stages, **_pdl_kw,
    )
    if config.SPLIT_K > 1:
        _flan_splitk_reduce[(triton.cdiv(m * n, 1024),)](
            part, out, m * n, SPLIT_K=config.SPLIT_K, BLOCK=1024, num_warps=4, **_pdl_kw,
        )"""
    src = src.replace(anchor_sk, repl_sk, 1)

    # 2. Insert R24 env/plans right before _FLAN_VERIFY
    anchor_ver = '_FLAN_VERIFY = os.environ.get("FLAN_MAIN_VERIFY_GEMM", "0")'
    assert src.count(anchor_ver) == 1, "anchor_ver not found"
    src = src.replace(anchor_ver, R24_LLGEMM_PLANS + "\n" + anchor_ver, 1)

    # 3. Lift M > 16 gate to M >= 8 when FLAN_R24_M8_TRITON=1
    anchor_gate = "        if x.shape[0] > 16:"
    assert src.count(anchor_gate) == 1, "anchor_gate not found"
    repl_gate = '        if x.shape[0] > 16 or (_FLAN_R24_M8_TRITON == "1" and x.shape[0] >= 8):'
    src = src.replace(anchor_gate, repl_gate, 1)

    ast.parse(src, "low_latency_gemm.py")
    return src


def patch_moe_align(src: str) -> str:
    anchor_def = "\n@overload\n"
    assert anchor_def in src, "anchor_def not found"
    src = src.replace(anchor_def, "\n" + MOE_ALIGN_PY_HEADER + anchor_def, 1)

    anchor_call = """    ops.moe_align_block_size(
        topk_ids,
        num_experts,
        block_size,
        sorted_ids,
        expert_ids,
        num_tokens_post_pad,
        expert_map if ignore_invalid_experts else None,
        scatter_idx,
    )"""
    assert src.count(anchor_call) == 1, "anchor_call not found"
    repl_call = """    if (
        _FLAN_MOE_ALIGN_256 == "1"
        and num_experts == 256
        and expert_map is None
        and scatter_idx is None
        and topk_ids.is_cuda
        and topk_ids.is_contiguous()
        and topk_ids.numel() <= 1024
        and topk_ids.dtype in (torch.int32, torch.int64)
        and block_size > 0
        and (block_size & (block_size - 1)) == 0
    ):
        _flan_get_moe_align_ext().flan_moe_align_256(
            topk_ids,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
            block_size,
            True,
        )
    else:
        ops.moe_align_block_size(
            topk_ids,
            num_experts,
            block_size,
            sorted_ids,
            expert_ids,
            num_tokens_post_pad,
            expert_map if ignore_invalid_experts else None,
            scatter_idx,
        )"""
    src = src.replace(anchor_call, repl_call, 1)

    ast.parse(src, "moe_align_block_size.py")
    return src


def compile_so(out_so: Path) -> None:
    """Compile _flan_moe_align_256.so inside the target container (SM120)."""
    from torch.utils.cpp_extension import load_inline
    with tempfile.TemporaryDirectory(prefix="flan_r24_build_") as d:
        mod = load_inline(
            name="_flan_moe_align_256",
            cpp_sources="",
            cuda_sources=MOE_ALIGN_CUDA_SRC,
            extra_cuda_cflags=["-O3", "-arch=sm_120"],
            build_directory=d,
            verbose=False,
        )
        built = Path(mod.__file__)
        out_so.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(built, out_so)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r23-dir", required=True)
    ap.add_argument("--vllm-pkg", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--compile-so", action="store_true")
    ap.add_argument("--so", default="")
    args = ap.parse_args()

    r23 = Path(args.r23_dir)
    vpkg = Path(args.vllm_pkg)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    text_files = {}
    for rel in (
        "vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py",
        "vllm/v1/worker/gpu/model_runner.py",
        "vllm/v1/worker/gpu/sample/cand_exchange.py",
        "vllm/model_executor/models/qwen3_dflash.py",
        "vllm/model_executor/models/qwen3_moe.py",
    ):
        text_files[rel] = (r23 / rel).read_text()

    ll_rel = "vllm/models/qwen4_exp/nvidia/low_latency_gemm.py"
    text_files[ll_rel] = patch_low_latency_gemm((r23 / ll_rel).read_text())

    ma_rel = "vllm/model_executor/layers/fused_moe/moe_align_block_size.py"
    text_files[ma_rel] = patch_moe_align((vpkg / "model_executor/layers/fused_moe/moe_align_block_size.py").read_text())

    cu_rel = "vllm/model_executor/layers/fused_moe/_flan_moe_align_256.cu"
    text_files[cu_rel] = MOE_ALIGN_CUDA_SRC

    for rel, content in sorted(text_files.items()):
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(content)

    so_rel = "vllm/model_executor/layers/fused_moe/_flan_moe_align_256.so"
    so_dst = out / so_rel
    if args.compile_so:
        compile_so(so_dst)
    elif args.so:
        so_dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.so, so_dst)
    else:
        raise SystemExit("Pass --compile-so or --so <path>")

    all_rels = sorted(list(text_files.keys()) + [so_rel])
    sums = []
    for rel in all_rels:
        h = hashlib.sha256((out / rel).read_bytes()).hexdigest()
        sums.append(f"{h}  {rel}\n")
    sums_text = "".join(sums)
    (out / "SHA256SUMS").write_text(sums_text)
    sums_hash = hashlib.sha256(sums_text.encode()).hexdigest()
    print(f"Wrote {len(all_rels)} files to {out}")
    print(f"SHA256SUMS sha256: {sums_hash}")


if __name__ == "__main__":
    main()
