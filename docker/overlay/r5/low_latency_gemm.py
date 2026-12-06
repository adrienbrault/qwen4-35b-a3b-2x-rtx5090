# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp decode GEMM selection on Hopper and Blackwell.

Dispatch follows Kimi-K3 and uses the local `(N, K)` shape and token count.
Plans contain measured CUDA graph capture sizes; other token counts use the
standard linear implementation.
"""

import torch
from torch import nn

import vllm.envs as envs
from vllm.model_executor.kernels.linear.cute_dsl.skinny_gemm import (
    SkinnyGemmConfig,
    row_stride_ok,
    shape_dynamic_skinny_gemm,
)
from vllm.model_executor.layers.linear import LinearBase, UnquantizedLinearMethod
from vllm.model_executor.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    UnquantizedEmbeddingMethod,
)
from vllm.platforms import current_platform
from vllm.logger import init_logger

_flan_logger = init_logger(__name__)
from vllm.utils.torch_utils import direct_register_custom_op

QWEN4_EXP_SM103_GEMM_PLANS: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = {
    # GDN fused QKVZ projection, TP=4.
    (4096, 2560): {
        1: SkinnyGemmConfig(1, 64, 4, k_unroll=4),
        2: SkinnyGemmConfig(2, 64, 4, k_unroll=4),
    },
    # GDN and QSA output projections, TP=4.
    (2560, 1536): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=2, vector_width=4),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=2, vector_width=4),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=2),
    },
    # GDN fused B/A projection, TP=4.
    (24, 2560): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=4, vector_width=4),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=4, vector_width=4),
        4: SkinnyGemmConfig(4, 128, 2, k_unroll=4, vector_width=4),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=4, vector_width=4),
        16: SkinnyGemmConfig(16, 128, 1, k_unroll=4, vector_width=4),
    },
    # QSA fused QKV/gate + replicated indexer Q/K, TP=4 (GB300).
    (4224, 2560): {
        1: SkinnyGemmConfig(1, 128, 4, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 2, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 64, 4, vector_width=4, static_k=2560),
    },
    # Shared-expert fused gate/up projection, TP=4.
    (320, 2560): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=4, vector_width=4),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=4, vector_width=4),
        4: SkinnyGemmConfig(4, 128, 2, k_unroll=4, vector_width=4),
        8: SkinnyGemmConfig(8, 64, 1, k_unroll=4),
        16: SkinnyGemmConfig(16, 128, 2, k_unroll=4, vector_width=4),
    },
    # LM head, TP=4.
    (62080, 2560): {
        1: SkinnyGemmConfig(1, 64, 4, k_unroll=2),
        2: SkinnyGemmConfig(2, 32, 4, k_unroll=2),
    },
    # GDN and QSA output projections, TP=1 (DGX Station GB300).
    (2560, 6144): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=2, vector_width=4, static_k=6144),
        2: SkinnyGemmConfig(2, 128, 2, static_k=6144),
    },
    # GDN fused B/A projection, TP=1.
    (96, 2560): {
        1: SkinnyGemmConfig(1, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 160, 1, k_unroll=2, static_k=2560),
    },
    # QSA fused QKV/gate + replicated indexer Q/K, TP=1.
    (13952, 2560): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=6, vector_width=2, static_k=2560),
    },
    # Shared-expert fused gate/up projection, TP=1.
    (1280, 2560): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=2, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=2, static_k=2560),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=4, vector_width=4, static_k=2560),
    },
    # Shared-expert down projection, TP=1.
    (2560, 640): {
        1: SkinnyGemmConfig(1, 160, 4, k_unroll=2, vector_width=4),
        2: SkinnyGemmConfig(2, 160, 4, vector_width=4),
    },
    # HC final down projection, TP=1.
    (320, 10240): {
        1: SkinnyGemmConfig(1, 256, 1, k_unroll=2, static_k=10240),
        2: SkinnyGemmConfig(2, 256, 1, k_unroll=2, static_k=10240),
        4: SkinnyGemmConfig(4, 256, 1, k_unroll=2),
    },
}

# H200 plans selected by exhaustive CUDA graph replay measurements over
# M={1, 2, 4, 8, 16}. Only points that beat the standard linear implementation
# in both hot-cache and L2-flush measurements are retained; other token counts
# keep the standard implementation and its GEMM heuristics.
QWEN4_EXP_SM90_GEMM_PLANS: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = {
    # GDN fused QKVZ projection, TP=4.
    (4096, 2560): {
        1: SkinnyGemmConfig(1, 128, 2, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 64, 4, vector_width=4, static_k=2560),
    },
    # QSA fused QKV/gate + replicated indexer Q/K, TP=4.
    (4224, 2560): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=6, vector_width=2, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=3, vector_width=2, static_k=2560),
        4: SkinnyGemmConfig(4, 64, 4, k_unroll=1, vector_width=8),
    },
    # GDN and QSA output projections, TP=4.
    (2560, 1536): {
        1: SkinnyGemmConfig(1, 128, 4, vector_width=2, static_k=1536),
        2: SkinnyGemmConfig(2, 128, 4, vector_width=4, static_k=1536),
        4: SkinnyGemmConfig(4, 64, 4, k_unroll=6, vector_width=4),
    },
    # GDN fused B/A projection, TP=4.
    (24, 2560): {
        1: SkinnyGemmConfig(1, 128, 3, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 64, 2, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 64, 1, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, vector_width=4, static_k=2560),
        16: SkinnyGemmConfig(16, 128, 1, vector_width=4, static_k=2560),
    },
    # Shared-expert fused gate/up projection, TP=4.
    (320, 2560): {
        1: SkinnyGemmConfig(1, 64, 2, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 4, k_unroll=5, vector_width=4),
        4: SkinnyGemmConfig(4, 160, 1, k_unroll=2),
        8: SkinnyGemmConfig(8, 128, 1, vector_width=4, static_k=2560),
        16: SkinnyGemmConfig(16, 128, 1, vector_width=4, static_k=2560),
    },
    # LM head, TP=4.
    (62080, 2560): {
        1: SkinnyGemmConfig(1, 64, 2, vector_width=2, static_k=2560),
        2: SkinnyGemmConfig(2, 64, 2, vector_width=2, static_k=2560),
    },
    # Final HC down projection, replicated in a TP=4 deployment.
    (320, 10240): {
        1: SkinnyGemmConfig(1, 256, 1, static_k=10240),
        2: SkinnyGemmConfig(2, 128, 1, k_unroll=10),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=10),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=10),
    },
}


# B200 plans for TP=4 and TP=1; the winning configs differ from the B300 table.
QWEN4_EXP_SM100_GEMM_PLANS: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = {
    # GDN fused B/A projection, TP=4.
    (24, 2560): {
        1: SkinnyGemmConfig(1, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=4, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        16: SkinnyGemmConfig(16, 128, 1, k_unroll=2, vector_width=4, static_k=2560),
    },
    # Shared-expert fused gate/up projection, TP=4.
    (320, 2560): {
        1: SkinnyGemmConfig(1, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 160, 1, k_unroll=2, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        16: SkinnyGemmConfig(16, 128, 1, vector_width=4, static_k=2560),
    },
    # Final HC down projection, replicated in a TP=4 deployment.
    (320, 10240): {
        1: SkinnyGemmConfig(1, 256, 1, k_unroll=4, static_k=10240),
        2: SkinnyGemmConfig(2, 256, 1, k_unroll=4, static_k=10240),
        4: SkinnyGemmConfig(4, 256, 1, k_unroll=2),
        8: SkinnyGemmConfig(8, 256, 1),
    },
    # GDN and QSA output projections, TP=4.
    (2560, 1536): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=2, vector_width=4, static_k=1536),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=2, static_k=1536),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=2, static_k=1536),
    },
    # QSA fused QKV/gate + replicated indexer Q/K, TP=4.
    (4224, 2560): {
        1: SkinnyGemmConfig(1, 128, 4, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 2, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 64, 4, vector_width=4, static_k=2560),
    },
    # GDN fused QKVZ projection, TP=4.
    (4096, 2560): {
        1: SkinnyGemmConfig(1, 128, 2, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=2, static_k=2560),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=4, vector_width=4, static_k=2560),
    },
    # LM head, TP=4.
    (62080, 2560): {
        1: SkinnyGemmConfig(1, 160, 2, k_unroll=4, vector_width=4),
        2: SkinnyGemmConfig(2, 160, 4, k_unroll=2),
    },
    # Router, replicated at every TP size.
    (512, 2560): {
        1: SkinnyGemmConfig(1, 256, 1, k_unroll=4, vector_width=2, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 2, vector_width=4, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, vector_width=4, static_k=2560),
    },
    # GDN fused B/A projection, TP=8.
    (12, 2560): {
        1: SkinnyGemmConfig(1, 128, 1, k_unroll=2, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 1, k_unroll=2, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=2, vector_width=4, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, vector_width=4, static_k=2560),
    },
    # Shared-expert fused gate/up projection, TP=8.
    (160, 2560): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=2, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 160, 2, k_unroll=2, static_k=2560),
        4: SkinnyGemmConfig(4, 160, 1, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, vector_width=4, static_k=2560),
    },
    # GDN fused QKVZ projection, TP=8.
    (2048, 2560): {
        1: SkinnyGemmConfig(1, 160, 2, static_k=2560),
        2: SkinnyGemmConfig(2, 160, 2, static_k=2560),
        4: SkinnyGemmConfig(4, 160, 2, static_k=2560),
    },
    # GDN and QSA output projections, TP=8.
    (2560, 768): {
        1: SkinnyGemmConfig(1, 32, 4, vector_width=4, static_k=768),
        2: SkinnyGemmConfig(2, 64, 4, k_unroll=2, vector_width=4, static_k=768),
        4: SkinnyGemmConfig(4, 32, 2, k_unroll=4, vector_width=4, static_k=768),
    },
    # QSA fused QKV/gate + replicated KV and indexer Q/K, TP=8.
    (2688, 2560): {
        1: SkinnyGemmConfig(1, 160, 2, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 160, 2, static_k=2560),
        4: SkinnyGemmConfig(4, 32, 2, static_k=2560),
    },
    # LM head, TP=8.
    (31040, 2560): {
        1: SkinnyGemmConfig(1, 160, 2, k_unroll=4, vector_width=4),
        2: SkinnyGemmConfig(2, 160, 4, k_unroll=2),
        4: SkinnyGemmConfig(4, 32, 2, k_unroll=4, vector_width=4),
    },
    # GDN fused B/A projection, TP=1.
    (96, 2560): {
        1: SkinnyGemmConfig(1, 128, 4, k_unroll=2, vector_width=2, static_k=2560),
    },
    # Shared-expert fused gate/up projection, TP=1.
    (1280, 2560): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=2, static_k=2560),
    },
    # Shared-expert down projection, TP=1.
    (2560, 640): {
        1: SkinnyGemmConfig(1, 160, 4, k_unroll=2, vector_width=4),
        2: SkinnyGemmConfig(2, 160, 4, vector_width=4),
    },
    # GDN and QSA output projections, TP=1.
    (2560, 6144): {
        1: SkinnyGemmConfig(1, 256, 2, k_unroll=2, static_k=6144),
        2: SkinnyGemmConfig(2, 128, 2, static_k=6144),
    },
    # GDN fused B/A projection, TP=2.
    (48, 2560): {
        1: SkinnyGemmConfig(1, 128, 1, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 1, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 160, 1, k_unroll=2, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, vector_width=4, static_k=2560),
    },
    # Shared-expert fused gate/up projection, TP=2.
    (640, 2560): {
        1: SkinnyGemmConfig(1, 128, 1, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 160, 2, k_unroll=2, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 160, 1, k_unroll=4, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, vector_width=4, static_k=2560),
    },
    # GDN fused QKVZ projection, TP=2.
    (8192, 2560): {
        1: SkinnyGemmConfig(1, 32, 4, k_unroll=4, vector_width=4),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=4, vector_width=4, static_k=2560),
    },
    # GDN and QSA output projections, TP=2.
    (2560, 3072): {
        1: SkinnyGemmConfig(1, 64, 1, k_unroll=4, static_k=3072),
        2: SkinnyGemmConfig(2, 128, 2, vector_width=4, static_k=3072),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=2),
    },
    # QSA fused QKV/gate + KV and replicated indexer Q/K, TP=2.
    (7296, 2560): {
        1: SkinnyGemmConfig(1, 160, 2, k_unroll=2),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=2, vector_width=4, static_k=2560),
    },
    # LM head, TP=2.
    (124160, 2560): {
        1: SkinnyGemmConfig(1, 160, 2, k_unroll=2),
        2: SkinnyGemmConfig(2, 160, 4, k_unroll=2),
    },
}


# DGX Spark (GB10) plans for TP=1 and TP=2 local shapes.
QWEN4_EXP_SM121_GEMM_PLANS: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = {
    # Shared-expert gate.
    (1, 2560): {
        1: SkinnyGemmConfig(1, 64, 1, k_unroll=2, static_k=2560),
        2: SkinnyGemmConfig(2, 64, 1, k_unroll=2, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 128, 1, vector_width=2, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        16: SkinnyGemmConfig(16, 128, 1, vector_width=4, static_k=2560),
    },
    # GDN fused B/A projection, TP=2.
    (48, 2560): {
        1: SkinnyGemmConfig(1, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=4, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=4, vector_width=4, static_k=2560),
        16: SkinnyGemmConfig(16, 128, 1, k_unroll=2, vector_width=4, static_k=2560),
    },
    # GDN fused B/A projection.
    (96, 2560): {
        1: SkinnyGemmConfig(1, 128, 4, k_unroll=2, vector_width=2, static_k=2560),
        2: SkinnyGemmConfig(2, 64, 4, vector_width=2, static_k=2560),
        4: SkinnyGemmConfig(4, 128, 4, vector_width=2, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 4, k_unroll=2, vector_width=4, static_k=2560),
        16: SkinnyGemmConfig(16, 64, 1),
    },
    # Router.
    (512, 2560): {
        1: SkinnyGemmConfig(1, 256, 1, k_unroll=4, vector_width=2, static_k=2560),
        2: SkinnyGemmConfig(2, 256, 1, k_unroll=4, vector_width=2, static_k=2560),
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=2, static_k=2560),
        8: SkinnyGemmConfig(8, 64, 2, static_k=2560),
        16: SkinnyGemmConfig(16, 64, 2, k_unroll=2, static_k=2560),
    },
    # Shared-expert fused gate/up, TP=2; retain after indexer fusion.
    (640, 2560): {
        1: SkinnyGemmConfig(1, 256, 1, vector_width=2, static_k=2560),
        2: SkinnyGemmConfig(2, 256, 1, vector_width=2, static_k=2560),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=2, vector_width=4, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, vector_width=4, static_k=2560),
        16: SkinnyGemmConfig(16, 64, 1, static_k=2560),
    },
    # Shared-expert fused gate/up projection.
    (1280, 2560): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=2, static_k=2560),
        2: SkinnyGemmConfig(2, 64, 1, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=4, vector_width=2, static_k=2560),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=2, vector_width=2, static_k=2560),
        16: SkinnyGemmConfig(16, 32, 1, k_unroll=2, static_k=2560),
    },
    # Shared-expert down projection.
    (2560, 640): {
        1: SkinnyGemmConfig(1, 64, 1, k_unroll=4, vector_width=2, static_k=640),
        2: SkinnyGemmConfig(2, 64, 1, vector_width=2, static_k=640),
        4: SkinnyGemmConfig(4, 64, 1, vector_width=2, static_k=640),
        8: SkinnyGemmConfig(8, 32, 1, k_unroll=4, vector_width=4, static_k=640),
        16: SkinnyGemmConfig(16, 32, 1, k_unroll=2, vector_width=4, static_k=640),
    },
    # GDN and QSA output projections, TP=2.
    (2560, 3072): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=2, vector_width=4, static_k=3072),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=2, static_k=3072),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=2, static_k=3072),
    },
    # GDN and QSA output projections.
    (2560, 6144): {
        1: SkinnyGemmConfig(1, 64, 2, vector_width=4, static_k=6144),
        2: SkinnyGemmConfig(2, 64, 1, k_unroll=4, vector_width=4, static_k=6144),
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=4, vector_width=4, static_k=6144),
        8: SkinnyGemmConfig(8, 128, 1, vector_width=2, static_k=6144),
        16: SkinnyGemmConfig(16, 32, 1, static_k=6144),
    },
    # QSA fused QKV/gate projection, TP=2 (LoRA keeps the indexer projection separate).
    (6656, 2560): {
        1: SkinnyGemmConfig(1, 128, 4, k_unroll=2, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 4, k_unroll=2, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=4, vector_width=4, static_k=2560),
    },
    # QSA fused QKV/gate + replicated indexer Q/K projection, TP=2.
    (7296, 2560): {
        1: SkinnyGemmConfig(1, 32, 1, vector_width=2, static_k=2560),
        2: SkinnyGemmConfig(2, 32, 1, vector_width=2, static_k=2560),
        4: SkinnyGemmConfig(4, 32, 1, vector_width=2, static_k=2560),
        8: SkinnyGemmConfig(8, 32, 1, vector_width=2, static_k=2560),
        16: SkinnyGemmConfig(16, 32, 4, vector_width=2, static_k=2560),
    },
    # GDN fused QKVZ projection, TP=2.
    (8192, 2560): {
        1: SkinnyGemmConfig(1, 128, 2, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=2, static_k=2560),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=4, vector_width=4, static_k=2560),
    },
    # HC up projection.
    (10240, 320): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=2, vector_width=2, static_k=320),
        2: SkinnyGemmConfig(2, 32, 1, vector_width=2, static_k=320),
        4: SkinnyGemmConfig(4, 32, 1, k_unroll=2, vector_width=2, static_k=320),
        8: SkinnyGemmConfig(8, 32, 1, vector_width=2, static_k=320),
    },
    # QSA fused QKV/gate + replicated indexer Q/K projection.
    (13952, 2560): {
        1: SkinnyGemmConfig(1, 32, 1, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 32, 1, k_unroll=2, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 32, 1, vector_width=4, static_k=2560),
        8: SkinnyGemmConfig(8, 64, 1, vector_width=2, static_k=2560),
        16: SkinnyGemmConfig(16, 32, 1, k_unroll=2, vector_width=4, static_k=2560),
    },
    # GDN fused QKVZ projection.
    (16384, 2560): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=4, vector_width=2, static_k=2560),
        2: SkinnyGemmConfig(2, 32, 1, vector_width=2, static_k=2560),
        4: SkinnyGemmConfig(4, 32, 1, k_unroll=2, vector_width=2, static_k=2560),
        8: SkinnyGemmConfig(8, 64, 1, vector_width=2, static_k=2560),
        16: SkinnyGemmConfig(16, 32, 1, k_unroll=2, vector_width=2, static_k=2560),
    },
    # LM head, TP=2.
    (124160, 2560): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=4, vector_width=4),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=2),
    },
    # LM head.
    (248320, 2560): {
        1: SkinnyGemmConfig(1, 128, 1, k_unroll=2, vector_width=4, static_k=2560),
        2: SkinnyGemmConfig(2, 128, 1, k_unroll=2, vector_width=4, static_k=2560),
        4: SkinnyGemmConfig(4, 32, 1, vector_width=4, static_k=2560),
        8: SkinnyGemmConfig(8, 64, 1, k_unroll=2, vector_width=4, static_k=2560),
        16: SkinnyGemmConfig(16, 128, 1, k_unroll=2, vector_width=4, static_k=2560),
    },
}


# flan overlay (flan/qwen4-35b/tools/make_llgemm_overlay.py, 2026-12-05): SM120 table of vLLM PR #71869
# (RTX PRO 6000), with flan's RTX 5090 cold-L2 microbench configs replacing or adding token counts where
# the skinny GEMM beat cuBLAS by more than 5 % (tools/skinny_plan_bench.py; marked 'flan').
QWEN4_EXP_SM120_GEMM_PLANS: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = {
    # GDN fused B/A projection (avoids SM80 cutlass_80_wmma grid=[4,1,1] fallback).
    (64, 2048): {
        2: SkinnyGemmConfig(2, 64, 1, k_unroll=4, vector_width=4, static_k=2048),  # PR #71869
        3: SkinnyGemmConfig(3, 64, 1, k_unroll=2, vector_width=4, static_k=2048),  # PR #71869
        4: SkinnyGemmConfig(4, 128, 2, k_unroll=2, vector_width=4, static_k=2048),  # PR #71869
        6: SkinnyGemmConfig(6, 64, 2, k_unroll=2, vector_width=4, static_k=2048),  # PR #71869
        8: SkinnyGemmConfig(8, 32, 4, k_unroll=2, vector_width=4, static_k=2048),  # PR #71869
        12: SkinnyGemmConfig(12, 64, 4, k_unroll=2, vector_width=4, static_k=2048),  # PR #71869
        16: SkinnyGemmConfig(16, 64, 4, k_unroll=2, vector_width=4, static_k=2048),  # PR #71869
    },
    # MoE router gate (avoids SM80 cutlass_80_wmma grid=[8,2,1] critical-path stall).
    (256, 2048): {
        1: SkinnyGemmConfig(num_rows=1, block_size=128, outputs_per_block=4, k_unroll=1, vector_width=2, static_k=2048),  # flan 1.57x cuBLAS
        2: SkinnyGemmConfig(num_rows=2, block_size=64, outputs_per_block=2, k_unroll=1, vector_width=2, static_k=2048),  # flan 6.85x cuBLAS
        3: SkinnyGemmConfig(3, 64, 4, k_unroll=2, vector_width=4, static_k=2048),  # PR #71869
        4: SkinnyGemmConfig(num_rows=4, block_size=128, outputs_per_block=4, k_unroll=2, vector_width=2, static_k=2048),  # flan 1.90x cuBLAS
        6: SkinnyGemmConfig(6, 64, 2, k_unroll=2, vector_width=4, static_k=2048),  # PR #71869
        8: SkinnyGemmConfig(8, 128, 2, k_unroll=4, vector_width=4, static_k=2048),  # PR #71869
        12: SkinnyGemmConfig(12, 128, 2, k_unroll=2, vector_width=4, static_k=2048),  # PR #71869
        16: SkinnyGemmConfig(16, 128, 2, k_unroll=2, vector_width=4, static_k=2048),  # PR #71869
    },
    # Shared-expert fused gate/up projection.
    (1024, 2048): {
        1: SkinnyGemmConfig(num_rows=1, block_size=32, outputs_per_block=1, k_unroll=1, vector_width=8, static_k=2048),  # flan 1.79x cuBLAS
        2: SkinnyGemmConfig(num_rows=2, block_size=32, outputs_per_block=2, k_unroll=4, vector_width=4, static_k=2048),  # flan 3.61x cuBLAS
        3: SkinnyGemmConfig(3, 128, 1, k_unroll=4, vector_width=4, static_k=2048),  # PR #71869
        4: SkinnyGemmConfig(num_rows=4, block_size=128, outputs_per_block=1, k_unroll=4, vector_width=2, static_k=2048),  # flan 3.48x cuBLAS
        6: SkinnyGemmConfig(6, 128, 1, k_unroll=4, vector_width=4, static_k=2048),  # PR #71869
        8: SkinnyGemmConfig(num_rows=8, block_size=32, outputs_per_block=1, k_unroll=2, vector_width=8, static_k=2048),  # flan 3.06x cuBLAS
        12: SkinnyGemmConfig(12, 64, 1, k_unroll=2, vector_width=4, static_k=2048),  # PR #71869
        16: SkinnyGemmConfig(num_rows=16, block_size=64, outputs_per_block=1, k_unroll=1, vector_width=8, static_k=2048),  # flan 1.91x cuBLAS
    },
    # GDN and QSA output projections.
    (2048, 4096): {
        1: SkinnyGemmConfig(1, 128, 1, k_unroll=4, vector_width=4, static_k=4096),  # PR #71869
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=2, vector_width=4, static_k=4096),  # PR #71869
        3: SkinnyGemmConfig(3, 64, 2, k_unroll=4, vector_width=4, static_k=4096),  # PR #71869
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=4, vector_width=4, static_k=4096),  # PR #71869
        6: SkinnyGemmConfig(6, 64, 2, k_unroll=4, vector_width=4, static_k=4096),  # PR #71869
        8: SkinnyGemmConfig(8, 64, 2, k_unroll=4, vector_width=4, static_k=4096),  # PR #71869
    },
    # QSA fused QKV/gate + indexer Q/K projection (8192 + 512 + 512 + 640 = 9856).
    (9856, 2048): {
        1: SkinnyGemmConfig(1, 64, 4, k_unroll=2, vector_width=4, static_k=2048),  # PR #71869
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=4, vector_width=4, static_k=2048),  # PR #71869
        3: SkinnyGemmConfig(3, 128, 2, k_unroll=4, vector_width=4, static_k=2048),  # PR #71869
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=4, vector_width=4, static_k=2048),  # PR #71869
    },
    # GDN fused QKVZ projection.
    (12288, 2048): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=4, vector_width=4, static_k=2048),  # PR #71869
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=2, vector_width=4, static_k=2048),  # PR #71869
        3: SkinnyGemmConfig(3, 128, 2, k_unroll=4, vector_width=4, static_k=2048),  # PR #71869
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=4, vector_width=4, static_k=2048),  # PR #71869
    },
    # LM head (TP1: 248320 x 2048).
    (248320, 2048): {
        1: SkinnyGemmConfig(1, 32, 2, k_unroll=2, vector_width=4, static_k=2048),  # PR #71869
        2: SkinnyGemmConfig(2, 32, 2, k_unroll=2, vector_width=4, static_k=2048),  # PR #71869
        3: SkinnyGemmConfig(3, 64, 1, k_unroll=4, vector_width=4, static_k=2048),  # PR #71869
        4: SkinnyGemmConfig(4, 32, 2, k_unroll=2, vector_width=4, static_k=2048),  # PR #71869
        6: SkinnyGemmConfig(6, 32, 2, k_unroll=2, vector_width=4, static_k=2048),  # PR #71869
        8: SkinnyGemmConfig(8, 32, 2, k_unroll=2, vector_width=4, static_k=2048),  # PR #71869
        12: SkinnyGemmConfig(12, 32, 2, k_unroll=2, vector_width=4, static_k=2048),  # PR #71869
        16: SkinnyGemmConfig(16, 32, 2, k_unroll=2, vector_width=4, static_k=2048),  # PR #71869
    },
    # GDN fused B/A projection (TP2: 64 / 2 = 32).
    (32, 2048): {
        2: SkinnyGemmConfig(2, 32, 2, k_unroll=2, vector_width=4, static_k=2048),  # PR #71869
        3: SkinnyGemmConfig(3, 32, 1, k_unroll=2, vector_width=4, static_k=2048),  # PR #71869
        4: SkinnyGemmConfig(4, 32, 2, k_unroll=2, vector_width=4, static_k=2048),  # PR #71869
        6: SkinnyGemmConfig(6, 32, 2, k_unroll=2, vector_width=4, static_k=2048),  # PR #71869
        8: SkinnyGemmConfig(8, 32, 2, k_unroll=4, vector_width=4, static_k=2048),  # PR #71869
        12: SkinnyGemmConfig(12, 32, 1, k_unroll=4, vector_width=4, static_k=2048),  # PR #71869
        16: SkinnyGemmConfig(16, 32, 2, k_unroll=4, vector_width=4, static_k=2048),  # PR #71869
    },
    # Shared-expert fused gate/up projection (TP2: 1024 / 2 = 512).
    (512, 2048): {
        1: SkinnyGemmConfig(num_rows=1, block_size=32, outputs_per_block=1, k_unroll=2, vector_width=8, static_k=2048),  # flan 1.36x cuBLAS
        2: SkinnyGemmConfig(num_rows=2, block_size=64, outputs_per_block=4, k_unroll=4, vector_width=4, static_k=2048),  # flan 1.89x cuBLAS
        3: SkinnyGemmConfig(3, 64, 2, k_unroll=2, vector_width=4, static_k=2048),  # PR #71869
        4: SkinnyGemmConfig(num_rows=4, block_size=128, outputs_per_block=1, k_unroll=1, vector_width=8, static_k=2048),  # flan 1.69x cuBLAS
        6: SkinnyGemmConfig(6, 64, 2, k_unroll=2, vector_width=4, static_k=2048),  # PR #71869
        8: SkinnyGemmConfig(num_rows=8, block_size=64, outputs_per_block=1, k_unroll=1, vector_width=2, static_k=2048),  # flan 1.33x cuBLAS
        12: SkinnyGemmConfig(12, 64, 1, k_unroll=2, vector_width=4, static_k=2048),  # PR #71869
        16: SkinnyGemmConfig(16, 64, 1, k_unroll=4, vector_width=4, static_k=2048),  # PR #71869
    },
    # GDN/QSA output projections (TP2: K = 4096 / 2 = 2048) and MTP fc layers.
    (2048, 2048): {
        1: SkinnyGemmConfig(num_rows=1, block_size=32, outputs_per_block=1, k_unroll=1, vector_width=8, static_k=2048),  # flan 1.46x cuBLAS
        2: SkinnyGemmConfig(num_rows=2, block_size=32, outputs_per_block=4, k_unroll=4, vector_width=8, static_k=2048),  # flan 2.29x cuBLAS
        3: SkinnyGemmConfig(3, 64, 2, k_unroll=4, vector_width=4, static_k=2048),  # PR #71869
        4: SkinnyGemmConfig(num_rows=4, block_size=128, outputs_per_block=1, k_unroll=4, vector_width=2, static_k=2048),  # flan 2.27x cuBLAS
        6: SkinnyGemmConfig(6, 64, 1, k_unroll=2, vector_width=4, static_k=2048),  # PR #71869
        8: SkinnyGemmConfig(num_rows=8, block_size=64, outputs_per_block=1, k_unroll=1, vector_width=4, static_k=2048),  # flan 2.09x cuBLAS
        12: SkinnyGemmConfig(12, 64, 4, k_unroll=4, vector_width=4, static_k=2048),  # PR #71869
        16: SkinnyGemmConfig(num_rows=16, block_size=32, outputs_per_block=2, k_unroll=4, vector_width=4, static_k=2048),  # flan 1.69x cuBLAS
    },
    # QSA fused QKV/gate + replicated indexer Q/K projection (TP2: 9216/2 + 640 = 5248).
    (5248, 2048): {
        1: SkinnyGemmConfig(num_rows=1, block_size=64, outputs_per_block=1, k_unroll=1, vector_width=4, static_k=2048),  # flan 1.36x cuBLAS
        2: SkinnyGemmConfig(num_rows=2, block_size=64, outputs_per_block=2, k_unroll=4, vector_width=4, static_k=2048),  # flan 1.32x cuBLAS
        3: SkinnyGemmConfig(3, 64, 2, k_unroll=2, vector_width=4, static_k=2048),  # PR #71869
        4: SkinnyGemmConfig(num_rows=4, block_size=128, outputs_per_block=1, k_unroll=1, vector_width=2, static_k=2048),  # flan 1.32x cuBLAS
        6: SkinnyGemmConfig(6, 64, 2, k_unroll=4, vector_width=4, static_k=2048),  # PR #71869
        8: SkinnyGemmConfig(num_rows=8, block_size=32, outputs_per_block=1, k_unroll=1, vector_width=8, static_k=2048),  # flan 1.28x cuBLAS
    },
    # GDN fused QKVZ projection (TP2: 12288 / 2 = 6144).
    (6144, 2048): {
        1: SkinnyGemmConfig(num_rows=1, block_size=64, outputs_per_block=1, k_unroll=2, vector_width=4, static_k=2048),  # flan 1.36x cuBLAS
        2: SkinnyGemmConfig(num_rows=2, block_size=128, outputs_per_block=1, k_unroll=1, vector_width=2, static_k=2048),  # flan 1.27x cuBLAS
        3: SkinnyGemmConfig(3, 64, 2, k_unroll=2, vector_width=4, static_k=2048),  # PR #71869
        4: SkinnyGemmConfig(num_rows=4, block_size=128, outputs_per_block=1, k_unroll=2, vector_width=2, static_k=2048),  # flan 1.30x cuBLAS
        8: SkinnyGemmConfig(num_rows=8, block_size=32, outputs_per_block=1, k_unroll=1, vector_width=8, static_k=2048),  # flan 1.23x cuBLAS
    },
    # LM head (TP2: 248320 / 2 = 124160).
    (124160, 2048): {
        1: SkinnyGemmConfig(1, 64, 1, k_unroll=4, vector_width=4, static_k=2048),  # PR #71869
        2: SkinnyGemmConfig(2, 64, 1, k_unroll=4, vector_width=4, static_k=2048),  # PR #71869
        3: SkinnyGemmConfig(3, 64, 1, k_unroll=4, vector_width=4, static_k=2048),  # PR #71869
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=2, vector_width=4, static_k=2048),  # PR #71869
        6: SkinnyGemmConfig(6, 64, 1, k_unroll=4, vector_width=4, static_k=2048),  # PR #71869
        8: SkinnyGemmConfig(8, 64, 1, k_unroll=4, vector_width=4, static_k=2048),  # PR #71869
        12: SkinnyGemmConfig(12, 64, 1, k_unroll=4, vector_width=4, static_k=2048),  # PR #71869
        16: SkinnyGemmConfig(16, 32, 2, k_unroll=2, vector_width=4, static_k=2048),  # PR #71869
    },
}

QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY: dict[
    tuple[int, int] | None, dict[tuple[int, int], dict[int, SkinnyGemmConfig]]
] = {
    (10, 3): QWEN4_EXP_SM103_GEMM_PLANS,
    (10, 0): QWEN4_EXP_SM100_GEMM_PLANS,
    (9, 0): QWEN4_EXP_SM90_GEMM_PLANS,
    (12, 1): QWEN4_EXP_SM121_GEMM_PLANS,
    (12, 0): QWEN4_EXP_SM120_GEMM_PLANS,  # flan overlay
}


def _is_packed_row_major(tensor: torch.Tensor) -> bool:
    return tensor.dim() == 2 and tensor.stride() == (tensor.shape[1], 1)


def _runtime_ok(
    x: torch.Tensor, weight: torch.Tensor, config: SkinnyGemmConfig
) -> bool:
    return (
        not envs.VLLM_BATCH_INVARIANT
        and x.dim() == 2
        and row_stride_ok(x, config)
        and _is_packed_row_major(weight)
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.is_cuda
        and weight.is_cuda
        and x.device == weight.device
        and x.shape[1] == weight.shape[1]
    )


class _Qwen4ExpLowLatencyApply:
    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if bias is None and not envs.VLLM_BATCH_INVARIANT:
            return torch.ops.vllm.qwen4_exp_low_latency_gemm(x, layer.weight)
        return super().apply(layer, x, bias)  # type: ignore[misc]


class Qwen4ExpLowLatencyLinearMethod(_Qwen4ExpLowLatencyApply, UnquantizedLinearMethod):
    pass


class Qwen4ExpLowLatencyEmbeddingMethod(
    _Qwen4ExpLowLatencyApply, UnquantizedEmbeddingMethod
):
    pass


# flan overlay (flan/qwen4-35b/tools/make_llgemm_midm_overlay.py): speculative-verify widths past the skinny GEMM's
# 16 rows (4x8 = 32, 8x5 = 40, 16x5 = 80 at 4, 8 and 16 requests) run vLLM's CuTe clustered split-K MMA kernel
# (cute_dsl/_ll_bf16_splitk.py: fp32 accumulation and split-K reduction, one bf16 rounding) instead of cuBLAS, on
# SM120 only and at exactly the listed (N, K, M); everything else keeps the dispatch above. Configs and per-launch
# times: tools/midm_gemm_bench.py on an RTX 5090, serve-kit-targets/results/2026-12-06/qwen4-bench/bench-gpu1.log.
# FLAN_LLGEMM_MIDM=0: the previous dispatch exactly (no extra compile); unset or 1: on.
import os
from functools import lru_cache, partial
from typing import NamedTuple

from vllm.model_executor.kernels.linear.cute_dsl._ll_router_common import (
    current_cuda_stream,
    cute_context,
    make_fake_gemm_tensors,
    use_pdl,
)


class _FlanLLSplitK(NamedTuple):
    split_k: int
    num_stages: int
    tile_n: int
    tile_k: int


QWEN4_EXP_SM120_MIDM_GEMM_PLANS: dict[tuple[int, int], dict[int, _FlanLLSplitK]] = {
    # GDN out_proj x30 + QSA o_proj x10, x40 per target forward.
    (2048, 2048): {
        32: _FlanLLSplitK(split_k=1, num_stages=4, tile_n=16, tile_k=128),  # cuBLAS 7.37 us -> 6.63 us
    },
    # shared-expert gate_up, x40 per target forward.
    (512, 2048): {
        32: _FlanLLSplitK(split_k=2, num_stages=4, tile_n=16, tile_k=128),  # cuBLAS 4.97 us -> 2.87 us
        40: _FlanLLSplitK(split_k=1, num_stages=4, tile_n=16, tile_k=256),  # cuBLAS 4.99 us -> 3.40 us
        80: _FlanLLSplitK(split_k=2, num_stages=2, tile_n=32, tile_k=256),  # cuBLAS 5.46 us -> 4.41 us
    },
    # MoE router gate (GateLinear tier 7 on SM120), x40 per target forward.
    (256, 2048): {
        32: _FlanLLSplitK(split_k=2, num_stages=4, tile_n=16, tile_k=256),  # cuBLAS 3.79 us -> 2.36 us
        40: _FlanLLSplitK(split_k=2, num_stages=4, tile_n=16, tile_k=256),  # cuBLAS 4.73 us -> 2.52 us
        80: _FlanLLSplitK(split_k=2, num_stages=4, tile_n=16, tile_k=128),  # cuBLAS 4.76 us -> 3.01 us
    },
    # GDN in_proj_ba (aux stream, overlaps in_proj_qkvz), x30 per target forward.
    (32, 2048): {
        32: _FlanLLSplitK(split_k=2, num_stages=4, tile_n=16, tile_k=256),  # cuBLAS 4.01 us -> 2.27 us
        40: _FlanLLSplitK(split_k=2, num_stages=4, tile_n=16, tile_k=256),  # cuBLAS 2.77 us -> 2.27 us
        80: _FlanLLSplitK(split_k=2, num_stages=4, tile_n=16, tile_k=256),  # cuBLAS 4.11 us -> 2.30 us
    },
}

_FLAN_MIDM_PLANS_BY_CAPABILITY: dict[tuple[int, int], dict[tuple[int, int], dict[int, _FlanLLSplitK]]] = {
    (12, 0): QWEN4_EXP_SM120_MIDM_GEMM_PLANS,
}
_FLAN_MIDM_COMPILED: dict[_FlanLLSplitK, object] = {}


@lru_cache(maxsize=1)
def _flan_midm_plans() -> dict[tuple[int, int], dict[int, _FlanLLSplitK]]:
    flag = os.environ.get("FLAN_LLGEMM_MIDM", "1")
    if flag not in ("0", "1"):
        raise ValueError(f"FLAN_LLGEMM_MIDM must be 0 or 1, not {flag!r}")
    if flag == "0":
        return {}
    return _FLAN_MIDM_PLANS_BY_CAPABILITY.get(current_platform.get_device_capability(), {})


def _flan_midm_compile(config: _FlanLLSplitK) -> None:
    """As ll_bf16.LLBf16Gemm._compile_splitk (shape-dynamic M, N, K; PDL as the platform allows) with bf16 output
    and tile_n / tile_k exposed: the invocation tools/midm_gemm_bench.py validated on SM120."""
    if config in _FLAN_MIDM_COMPILED:
        return
    cute, _ = cute_context()
    from cutlass import BFloat16

    from vllm.model_executor.kernels.linear.cute_dsl._ll_bf16_splitk import LLBf16SplitK

    a, b, c = make_fake_gemm_tensors(
        M=cute.sym_int(),
        K=cute.sym_int(),
        N=cute.sym_int(),
        a_dtype=torch.bfloat16,
        b_dtype=torch.bfloat16,
        divisibility=8,
        output_dtype=torch.bfloat16,
    )
    gemm = LLBf16SplitK(
        out_dtype=BFloat16,
        tile_n=config.tile_n,
        tile_k=config.tile_k,
        num_stages=config.num_stages,
        num_dma_warps=4,
        split_k=config.split_k,
        use_pdl=use_pdl(),
    )
    _FLAN_MIDM_COMPILED[config] = cute.compile(
        gemm, a, b, c, current_cuda_stream(), options="--enable-tvm-ffi"
    )


class _FlanMidmWarmup:
    """CuTe-DSL warmup provider (model_executor/warmup/cutedsl_warmup.py), as ShapeDynamicSkinnyGemm's: the
    configs compile in kernel_warmup, before CUDA-graph capture."""

    def __init__(self) -> None:
        self._configs: set[_FlanLLSplitK] = set()
        self._registered = False

    def request(self, configs: set[_FlanLLSplitK]) -> None:
        self._configs.update(configs)
        if self._registered:
            return
        from vllm.model_executor.warmup.cutedsl_warmup import (
            register_cutedsl_warmup_provider,
        )

        register_cutedsl_warmup_provider(self)
        self._registered = True

    def get_cutedsl_warmup_compile_units(self):
        from vllm.model_executor.warmup.cutedsl_warmup import CuTeDSLCompileUnit

        return tuple(
            CuTeDSLCompileUnit(
                name="flan ll_bf16 split-K GEMM (verify widths)",
                key=("flan-ll-bf16-splitk-midm", config),
                compile=partial(_flan_midm_compile, config),
            )
            for config in sorted(self._configs)
        )


_FLAN_MIDM_WARMUP = _FlanMidmWarmup()  # module-level: the warmup registry holds providers weakly


def _flan_midm_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
    """A listed (N, K, M) on the split-K kernel; None (the caller runs F.linear) for anything else."""
    plan = _flan_midm_plans().get((weight.shape[0], weight.shape[1]))
    config = None if plan is None else plan.get(x.shape[0])
    if config is None:
        return None
    shape = (weight.shape[0], weight.shape[1], x.shape[0])
    kernel = _FLAN_MIDM_COMPILED.get(config)
    if kernel is None:
        # Never compile here (this runs under CUDA-graph capture): the warmup provider compiles every routed config.
        _flan_logger.warning_once(
            "flan midm: (%d, %d) M=%d: split-K %s not compiled yet, F.linear for this call", *shape, str(config)
        )
        return None
    if not (
        not envs.VLLM_BATCH_INVARIANT
        and x.dim() == 2
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.is_cuda
        and x.device == weight.device
        and x.shape[1] == weight.shape[1]
        and x.is_contiguous()
        and _is_packed_row_major(weight)
        and x.data_ptr() % 16 == 0
        and weight.data_ptr() % 16 == 0
    ):
        _flan_logger.warning_once("flan midm: (%d, %d) M=%d: input layout unsupported, F.linear", *shape)
        return None
    _flan_logger.info_once("flan midm: (%d, %d) M=%d on ll_bf16 split-K %s", *shape, str(config))
    out = torch.empty((x.shape[0], weight.shape[0]), dtype=torch.bfloat16, device=x.device)
    kernel(x, weight, out, current_cuda_stream(), 1.0)
    return out


def _qwen4_exp_low_latency_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    plans = QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY.get(
        current_platform.get_device_capability(), {}
    )
    plan = plans.get((weight.shape[0], weight.shape[1]))
    config = None if plan is None else plan.get(x.shape[0])
    if (
        config is not None
        and _runtime_ok(x, weight, config)
        and shape_dynamic_skinny_gemm.is_available()
    ):
        return shape_dynamic_skinny_gemm(x, weight, config)
    # flan overlay (flan/qwen4-35b/tools/make_llgemm_midm_overlay.py): listed verify widths on the split-K kernel.
    out = _flan_midm_gemm(x, weight)
    if out is not None:
        return out
    return torch.nn.functional.linear(x, weight)


def _qwen4_exp_low_latency_gemm_fake(
    x: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


direct_register_custom_op(
    op_name="qwen4_exp_low_latency_gemm",
    op_func=_qwen4_exp_low_latency_gemm,
    fake_impl=_qwen4_exp_low_latency_gemm_fake,
)


def enable_qwen4_exp_low_latency_gemm(
    module: nn.Module,
    dtype: torch.dtype,
) -> None:
    plans = QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY.get(
        current_platform.get_device_capability(), {}
    )
    if dtype != torch.bfloat16 or not plans:
        return
    if not shape_dynamic_skinny_gemm.is_available():
        return

    warmup_configs: set[SkinnyGemmConfig] = set()
    midm_configs: set[_FlanLLSplitK] = set()  # flan overlay (flan/qwen4-35b/tools/make_llgemm_midm_overlay.py)
    for child in module.modules():
        is_linear = (
            isinstance(child, LinearBase)
            and type(child.quant_method) is UnquantizedLinearMethod
        )
        is_head = (
            isinstance(child, ParallelLMHead)
            and type(child.quant_method) is UnquantizedEmbeddingMethod
        )
        if not (is_linear or is_head):
            continue
        weight = getattr(child, "weight", None)
        if weight is None or weight.dim() != 2:
            continue
        plan = plans.get((weight.shape[0], weight.shape[1]))
        if plan is None:
            continue
        if is_linear:
            child.quant_method = Qwen4ExpLowLatencyLinearMethod()
        else:
            child.quant_method = Qwen4ExpLowLatencyEmbeddingMethod()
        warmup_configs.update(plan.values())
        # flan overlay (flan/qwen4-35b/tools/make_llgemm_midm_overlay.py): split-K configs of a routed shape.
        midm_plan = _flan_midm_plans().get((weight.shape[0], weight.shape[1]))
        if midm_plan:
            midm_configs.update(midm_plan.values())
            _flan_logger.info_once(
                "flan qwen4 midm split-K plan (%d, %d) rows %s", weight.shape[0], weight.shape[1],
                str(sorted(midm_plan)))
        _flan_logger.info_once(  # flan overlay: name every planned shape once
            "flan qwen4 low-latency plan (%d, %d) rows %s", weight.shape[0], weight.shape[1],
            str(sorted(plan)))

    if warmup_configs:
        shape_dynamic_skinny_gemm.request_warmup_configs(dtype, warmup_configs)
    if midm_configs:  # flan overlay (flan/qwen4-35b/tools/make_llgemm_midm_overlay.py)
        _FLAN_MIDM_WARMUP.request(midm_configs)
