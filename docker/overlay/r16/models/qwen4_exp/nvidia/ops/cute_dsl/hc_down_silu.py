# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Adapted from vllm/model_executor/kernels/linear/cute_dsl/ll_bf16.py.

Fused Qwen4Exp mHC down projection + SiLU epilogue, where
columns < lora_rank get `silu(bf16(acc) / hc_count)`, the hc_count
injection-logit columns pass through as `bf16(acc)`, and the pad columns
are never computed. Output is bf16 (ll_bf16's fp32-output bonus is given up
to preserve the production rounding boundary).

The GEMM uses an FMA backend for M <= 4 and a split-K MMA backend beyond,
both with PDL. Above M=48 the model runs the SM100 tcgen05 down+inject+SiLU
kernel (`hc_down_silu_sm100`); elsewhere it uses its Linear module.
"""

import logging
import os  # flan overlay (flan/qwen4-35b/tools/make_hc_plans_overlay.py, vllm#72560)
from collections.abc import Iterable
from functools import lru_cache, partial
from typing import Any, Literal

import torch

from vllm.platforms import current_platform

logger = logging.getLogger(__name__)

# The fused kernel stops winning past M ~ 64 on Qwen3.8-Next-Flash.
MAX_FUSED_M = 48

# Split-K configs tuned on SM100f for Qwen3.8-Flash-Next (K=10240, N=324).
_SM100F_TUNED_SPLITK: dict[int, tuple[int, int, int]] = {
    **{m: (6, 5, 8) for m in range(5, 17)},
    **{m: (6, 5, 16) for m in range(17, 33)},
    **{m: (6, 4, 16) for m in range(33, MAX_FUSED_M + 1)},
}

# flan overlay (flan/qwen4-35b/tools/make_hc_table_overlay.py): split-K configs measured on the RTX 5090 (SM120)
# for Qwen4-35B-A3B's merged down+inject weight (K=8192, 260 computed columns), tools/hc_down_bench.py.
_FLAN_SM120_TUNED_SPLITK: dict[int, tuple[int, int, int]] = {
    **{m: (4, 2, 8) for m in range(5, 33)},
    **{m: (3, 2, 8) for m in range(33, MAX_FUSED_M + 1)},
}


# flan overlay (flan/qwen4-35b/tools/make_hc_plans_overlay.py, vllm#72560):
# FLAN_HC_SM120_PLANS="lo-hi:split_k,stages,tile_n;..." replaces the SM120 plans of those row
# counts, e.g. vllm#72560's table "5-16:2,5,8;17-48:2,4,16". Unset or blank: the
# table below as before. Malformed: ValueError at import, so the boot fails.
def _flan_parse_hc_plans(spec: str) -> dict[int, tuple[int, int, int]]:
    plans: dict[int, tuple[int, int, int]] = {}
    for item in filter(None, (part.strip() for part in spec.split(";"))):
        try:
            rows, plan = item.split(":")
            lo, _, hi = rows.partition("-")
            lo_m, hi_m = int(lo), int(hi or lo)
            split_k, stages, tile_n = (int(v) for v in plan.split(","))
        except ValueError as exc:
            raise ValueError(
                f"FLAN_HC_SM120_PLANS: cannot parse {item!r}, want lo-hi:split_k,stages,tile_n"
            ) from exc
        if not 5 <= lo_m <= hi_m <= MAX_FUSED_M:
            raise ValueError(f"FLAN_HC_SM120_PLANS: rows {item!r} outside 5-{MAX_FUSED_M}")
        if not (1 <= split_k <= 8 and stages >= 1 and tile_n >= 8 and tile_n % 8 == 0):
            raise ValueError(f"FLAN_HC_SM120_PLANS: plan {item!r} not (1-8, >=1, 8k)")
        for m in range(lo_m, hi_m + 1):
            if m in plans:
                raise ValueError(f"FLAN_HC_SM120_PLANS: row {m} given twice")
            plans[m] = (split_k, stages, tile_n)
    return plans


_FLAN_SM120_PLANS = _flan_parse_hc_plans(os.environ.get("FLAN_HC_SM120_PLANS", ""))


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
    if _FLAN_SM120_PLANS:  # flan overlay (flan/qwen4-35b/tools/make_hc_plans_overlay.py, vllm#72560)
        table = {**table, **_FLAN_SM120_PLANS}
        ranges: list[list] = []
        for m in sorted(table):
            if ranges and ranges[-1][2] == table[m] and ranges[-1][1] == m - 1:
                ranges[-1][1] = m
            else:
                ranges.append([m, m, table[m]])
        logger.info(
            "flan hc_down_silu SM120 split-K plans (%s=%r): %s",
            "FLAN_HC_SM120_PLANS",
            os.environ.get("FLAN_HC_SM120_PLANS"),
            " ".join(f"{a}-{b}:{p}" for a, b, p in ranges),
        )
    return table


# FMA: (backend, M, K, threadblock_size); MMA: (backend, split_k, stages, tile_n).
CompileKey = tuple[Literal["fma", "mma"], int, int, int]


class HcDownSiluGemm:
    """Dispatch/compile cache for the fused mHC down+SiLU GEMM."""

    def __init__(
        self, rank: int, hc: int, k: int, *, prefetch_pdl_weights: bool = False
    ) -> None:
        self.rank = rank
        self.hc = hc
        self.k = k
        self._prefetch_pdl_weights = prefetch_pdl_weights
        self._compiled: dict[CompileKey, Any] = {}
        self._warmup_m: set[int] = set()
        self._warmup_registered = False

    def dispatch(self, m: int) -> CompileKey:
        if m <= 4 or self.k < 2048:
            return ("fma", m, self.k, 128)
        return ("mma", *_flan_splitk_table()[m])  # flan overlay: SM120 table

    def compile(self, compile_key: CompileKey) -> None:
        if compile_key in self._compiled:
            return

        import cutlass.cute as cute
        from cutlass import BFloat16
        from quack.compile_utils import make_fake_tensor

        N = cute.sym_int()
        gemm: Any
        extra_args: tuple[int, ...]
        if compile_key[0] == "mma":
            from ._hc_down_silu_mma import HcDownSiluMma

            _, split_k, num_stages, tile_n = compile_key
            M, K = cute.sym_int(), cute.sym_int()
            gemm = HcDownSiluMma(
                tile_n=tile_n,
                num_stages=num_stages,
                split_k=split_k,
                rank=self.rank,
                hc=self.hc,
            )
            extra_args = ()
            options = "--enable-tvm-ffi"
        else:
            from ._hc_down_silu_fma import HcDownSiluFma

            _, M, K, threadblock_size = compile_key
            gemm = HcDownSiluFma(
                k=K,
                threadblock_size=threadblock_size,
                prefetch_pdl_weights=self._prefetch_pdl_weights,
                rank=self.rank,
                hc=self.hc,
            )
            extra_args = (M, K, 1)  # runtime N placeholder
            options = "--enable-tvm-ffi --ptxas-options -maxrregcount=64"

        hidden_states = make_fake_tensor(BFloat16, (M, K), divisibility=8)
        router_weight = make_fake_tensor(BFloat16, (N, K), divisibility=8)
        output = make_fake_tensor(BFloat16, (M, N), divisibility=1)
        self._compiled[compile_key] = cute.compile(
            gemm,
            hidden_states,
            router_weight,
            output,
            *extra_args,
            cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
            options=options,
        )
        logger.debug("Compiled hc_down_silu: %s", compile_key)

    def request_warmup(self, m_values: Iterable[int]) -> None:
        m_values = set(m_values)
        if not m_values:
            return
        self._warmup_m.update(m_values)
        if self._warmup_registered:
            return
        from vllm.model_executor.warmup.cutedsl_warmup import (
            register_cutedsl_warmup_provider,
        )

        register_cutedsl_warmup_provider(self)
        self._warmup_registered = True

    def get_cutedsl_warmup_compile_units(self):
        from vllm.model_executor.warmup.cutedsl_warmup import CuTeDSLCompileUnit

        return tuple(
            CuTeDSLCompileUnit(
                name="Qwen4Exp HC down+SiLU GEMM",
                key=(
                    "qwen4-exp-hc-down-silu",
                    self.rank,
                    self.hc,
                    self.k,
                    self._prefetch_pdl_weights,
                    compile_key,
                ),
                compile=partial(self.compile, compile_key),
            )
            for compile_key in dict.fromkeys(
                self.dispatch(m) for m in sorted(self._warmup_m)
            )
        )

    def __call__(
        self,
        hidden_states: torch.Tensor,  # [M, K] bf16
        router_weight: torch.Tensor,  # [N, K] bf16
    ) -> torch.Tensor:  # [M, N] bf16
        M = hidden_states.shape[0]
        N = router_weight.shape[0]
        n_compute = self.rank + self.hc
        w_gemm = router_weight[:n_compute]
        compile_key = self.dispatch(M)
        self.compile(compile_key)
        kernel = self._compiled[compile_key]

        output = torch.empty(M, N, dtype=torch.bfloat16, device=hidden_states.device)
        out_gemm = output[:, :n_compute]
        if compile_key[0] == "mma":
            kernel(hidden_states, w_gemm, out_gemm)
        else:
            kernel(hidden_states, w_gemm, out_gemm, n_compute)
        return output


@lru_cache
def _get_kernel(
    rank: int, hc: int, k: int, prefetch_pdl_weights: bool = False
) -> HcDownSiluGemm:
    return HcDownSiluGemm(rank, hc, k, prefetch_pdl_weights=prefetch_pdl_weights)


def hc_down_silu(
    x: torch.Tensor,
    weight: torch.Tensor,
    rank: int,
    hc: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Qwen4Exp HC down projection + SiLU.

    Args:
        x: Normalized hyper-hidden input, [M, K].
        weight: Merged down+inject weight, [N, K].
        rank: Number of low-rank output columns.
        hc: Number of injection-logit output columns.

    Returns:
        LoRA activations [M, rank] and injection logits [M, hc].

    """
    kernel = _get_kernel(rank, hc, weight.shape[1], x.shape[0] == 1)
    output = kernel(x, weight)
    return output[:, :rank], output[:, rank : rank + hc]


def request_hc_down_silu_warmup(
    m_values: Iterable[int], rank: int, hc: int, k: int
) -> None:
    """Precompile the fused kernels for CUDA-graph capture token counts.

    Args:
        m_values: Token counts the model may capture CUDA graphs for; values
            outside the fused dispatch range are ignored.
        rank: Number of low-rank output columns.
        hc: Number of injection-logit output columns.
        k: Input feature size.

    """
    if not current_platform.has_device_capability(90) or k % 8 != 0:
        return
    m_set = {int(m) for m in m_values if 1 <= m <= MAX_FUSED_M}
    # M=1 dispatches to the weight-prefetching PDL variant.
    _get_kernel(rank, hc, k, True).request_warmup(m_set & {1})
    _get_kernel(rank, hc, k).request_warmup(m_set - {1})


__all__ = [
    "MAX_FUSED_M",
    "hc_down_silu",
    "request_hc_down_silu_warmup",
]
