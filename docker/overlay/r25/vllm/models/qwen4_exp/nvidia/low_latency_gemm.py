# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Qwen4Exp decode GEMM selection on Ampere, Ada, Hopper, and Blackwell.

Dispatch follows Kimi-K3 and uses the local `(N, K)` shape and token count.
Plans contain measured CUDA graph capture sizes; other token counts use the
standard linear implementation.
"""

import functools
import os

import torch
from torch import nn

import vllm.envs as envs
from vllm.distributed.parallel_state import get_tensor_model_parallel_world_size
from vllm.logger import init_logger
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
    # Qwen4-35B-A3B TP=1. Shared-expert GEMMs overlap the routed experts on the
    # aux stream, so they only win at small M (down_proj never does).
    # linear_attn.in_proj_ba.
    (64, 2048): {
        1: SkinnyGemmConfig(1, 256, 1),
        2: SkinnyGemmConfig(2, 256, 1),
        3: SkinnyGemmConfig(3, 256, 1),
        4: SkinnyGemmConfig(4, 256, 1, k_unroll=4),
        8: SkinnyGemmConfig(8, 256, 1),
        12: SkinnyGemmConfig(12, 128, 1, k_unroll=2),
        16: SkinnyGemmConfig(16, 128, 1, k_unroll=2),
    },
    # linear_attn.in_proj_qkvz.
    (12288, 2048): {
        1: SkinnyGemmConfig(1, 256, 2, k_unroll=6, vector_width=2, static_k=2048),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=6, vector_width=2, static_k=2048),
        3: SkinnyGemmConfig(3, 32, 8, k_unroll=6, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 32, 8, k_unroll=2, vector_width=4, static_k=2048),
    },
    # self_attn.qkv_proj + index_qk.
    (9856, 2048): {
        1: SkinnyGemmConfig(1, 256, 2),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=6, vector_width=2, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 8, vector_width=4),
    },
    # GDN and QSA out_proj.
    (2048, 4096): {
        1: SkinnyGemmConfig(1, 256, 4),
        2: SkinnyGemmConfig(2, 256, 4),
        3: SkinnyGemmConfig(3, 128, 2),
        4: SkinnyGemmConfig(4, 128, 2),
        8: SkinnyGemmConfig(8, 128, 4, vector_width=4, static_k=4096),
    },
    # mlp.gate router.
    (256, 2048): {
        1: SkinnyGemmConfig(1, 256, 1),
        2: SkinnyGemmConfig(2, 256, 1),
        3: SkinnyGemmConfig(3, 256, 2, k_unroll=6),
        4: SkinnyGemmConfig(4, 256, 2),
        8: SkinnyGemmConfig(8, 128, 2, k_unroll=4, vector_width=4),
        12: SkinnyGemmConfig(12, 128, 2, k_unroll=2),
    },
    # shared_expert.gate_up_proj.
    (1024, 2048): {
        1: SkinnyGemmConfig(1, 256, 4, k_unroll=4),
        2: SkinnyGemmConfig(2, 256, 2, k_unroll=2, vector_width=4),
        4: SkinnyGemmConfig(4, 256, 2, vector_width=4),
    },
    # mlp.shared_expert_gate.
    (1, 2048): {
        1: SkinnyGemmConfig(1, 64, 1, k_unroll=4),
        3: SkinnyGemmConfig(3, 128, 1, k_unroll=3, static_k=2048),
        4: SkinnyGemmConfig(4, 256, 1, k_unroll=6, vector_width=2, static_k=2048),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=4, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 128, 1, k_unroll=6, static_k=2048),
        16: SkinnyGemmConfig(16, 128, 1, k_unroll=2),
    },
    # ple.kv_proj.
    (10240, 2048): {
        1: SkinnyGemmConfig(1, 256, 2),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=3, vector_width=2, static_k=2048),
    },
    # hyper_connection_mixer.down.
    (256, 8192): {
        1: SkinnyGemmConfig(1, 256, 1, k_unroll=4),
        2: SkinnyGemmConfig(2, 256, 1, k_unroll=4),
        3: SkinnyGemmConfig(3, 256, 1, k_unroll=4),
        4: SkinnyGemmConfig(4, 256, 2, k_unroll=4),
        8: SkinnyGemmConfig(8, 256, 2, k_unroll=4),
        12: SkinnyGemmConfig(12, 256, 2, k_unroll=4),
        16: SkinnyGemmConfig(16, 256, 2, k_unroll=6, static_k=8192),
    },
    # mtp.fc.
    (2048, 2048): {
        1: SkinnyGemmConfig(1, 256, 4),
        2: SkinnyGemmConfig(2, 128, 4),
        3: SkinnyGemmConfig(3, 128, 4),
        4: SkinnyGemmConfig(4, 128, 2),
        8: SkinnyGemmConfig(8, 64, 4, k_unroll=3, vector_width=4, static_k=2048),
    },
    # lm_head.
    (248320, 2048): {
        1: SkinnyGemmConfig(1, 128, 4, k_unroll=2, vector_width=4),
        2: SkinnyGemmConfig(2, 64, 4, k_unroll=2),
        3: SkinnyGemmConfig(3, 32, 4, k_unroll=2),
        4: SkinnyGemmConfig(4, 32, 4, k_unroll=2, vector_width=4),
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
    # --- Qwen4-35B-A3B (hidden_size=2048) TP=1 and TP=2 shapes ---
    # shared_expert.down_proj (TP=2).
    (2048, 256): {
        1: SkinnyGemmConfig(1, 32, 1, vector_width=2, static_k=256),
        2: SkinnyGemmConfig(2, 64, 1, vector_width=2, static_k=256),
        3: SkinnyGemmConfig(3, 64, 1, vector_width=2, static_k=256),
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=2, vector_width=2),
        6: SkinnyGemmConfig(6, 32, 1, k_unroll=2, vector_width=4),
        8: SkinnyGemmConfig(8, 32, 1, k_unroll=2, vector_width=4),
        12: SkinnyGemmConfig(12, 32, 1, k_unroll=2, vector_width=4),
        16: SkinnyGemmConfig(16, 32, 1, k_unroll=2, vector_width=4),
    },
    # hyperconnection.up.
    (8192, 256): {
        1: SkinnyGemmConfig(1, 32, 1, vector_width=2, static_k=256),
        2: SkinnyGemmConfig(2, 64, 1, vector_width=2, static_k=256),
        3: SkinnyGemmConfig(3, 32, 1, vector_width=2, static_k=256),
        4: SkinnyGemmConfig(4, 64, 1, vector_width=2, static_k=256),
        6: SkinnyGemmConfig(6, 32, 1, vector_width=2, static_k=256),
        8: SkinnyGemmConfig(8, 32, 1, k_unroll=2, vector_width=4),
        12: SkinnyGemmConfig(12, 32, 1, k_unroll=2, vector_width=4),
    },
    # shared_expert.down_proj (TP=1).
    (2048, 512): {
        1: SkinnyGemmConfig(1, 32, 1, vector_width=2, static_k=512),
        2: SkinnyGemmConfig(2, 32, 1, vector_width=2, static_k=512),
        3: SkinnyGemmConfig(3, 32, 2, vector_width=2, static_k=512),
        4: SkinnyGemmConfig(4, 32, 1, vector_width=2, static_k=512),
        6: SkinnyGemmConfig(6, 32, 1, vector_width=2, static_k=512),
        8: SkinnyGemmConfig(8, 32, 1, vector_width=2, static_k=512),
        12: SkinnyGemmConfig(12, 32, 1, vector_width=2, static_k=512),
        16: SkinnyGemmConfig(16, 32, 1, k_unroll=2),
    },
    # mlp.shared_expert_gate.
    (1, 2048): {
        1: SkinnyGemmConfig(1, 128, 1, vector_width=2, static_k=2048),
        2: SkinnyGemmConfig(2, 256, 1, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 256, 1, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 128, 1, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 128, 1, vector_width=2, static_k=2048),
        8: SkinnyGemmConfig(8, 128, 1, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 128, 1, vector_width=4, static_k=2048),
    },
    # linear_attn.in_proj_ba (TP=2).
    (32, 2048): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=4, vector_width=4),
        2: SkinnyGemmConfig(2, 128, 2, vector_width=2, static_k=2048),
        3: SkinnyGemmConfig(3, 256, 1, k_unroll=2, vector_width=4),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=4, vector_width=4),
        6: SkinnyGemmConfig(6, 128, 1, k_unroll=2),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=2),
        12: SkinnyGemmConfig(12, 128, 1),
        16: SkinnyGemmConfig(16, 128, 1, k_unroll=4, vector_width=4),
    },
    # linear_attn.in_proj_ba (TP=1).
    (64, 2048): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=4, vector_width=4),
        2: SkinnyGemmConfig(2, 256, 1, k_unroll=2, vector_width=4),
        3: SkinnyGemmConfig(3, 256, 1, k_unroll=2, vector_width=4),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=4, vector_width=4),
        6: SkinnyGemmConfig(6, 64, 1, k_unroll=4),
        8: SkinnyGemmConfig(8, 64, 1, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 128, 1),
        16: SkinnyGemmConfig(16, 128, 1, k_unroll=4, vector_width=4),
    },
    # mlp.gate router.
    (256, 2048): {
        1: SkinnyGemmConfig(1, 128, 1, vector_width=2, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 1, vector_width=2, static_k=2048),
        3: SkinnyGemmConfig(3, 128, 1, vector_width=2, static_k=2048),
        4: SkinnyGemmConfig(4, 128, 1, vector_width=2, static_k=2048),
        6: SkinnyGemmConfig(6, 128, 1, vector_width=2, static_k=2048),
        8: SkinnyGemmConfig(8, 32, 1, static_k=2048),
        12: SkinnyGemmConfig(12, 32, 1, vector_width=4, static_k=2048),
        16: SkinnyGemmConfig(16, 32, 1, vector_width=4, static_k=2048),
    },
    # shared_expert.gate_up_proj (TP=2).
    (512, 2048): {
        1: SkinnyGemmConfig(1, 128, 1, vector_width=2, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 1, vector_width=2, static_k=2048),
        3: SkinnyGemmConfig(3, 128, 1, vector_width=2, static_k=2048),
        4: SkinnyGemmConfig(4, 128, 1, vector_width=2, static_k=2048),
        6: SkinnyGemmConfig(6, 128, 1, vector_width=2, static_k=2048),
        8: SkinnyGemmConfig(8, 128, 1, vector_width=2, static_k=2048),
        12: SkinnyGemmConfig(12, 32, 1, static_k=2048),
        16: SkinnyGemmConfig(16, 32, 1, static_k=2048),
    },
    # shared_expert.gate_up (TP=1) / mtp.fc (TP=2).
    (1024, 2048): {
        1: SkinnyGemmConfig(1, 128, 1, vector_width=2, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 1, vector_width=2, static_k=2048),
        3: SkinnyGemmConfig(3, 128, 1, vector_width=2, static_k=2048),
        4: SkinnyGemmConfig(4, 128, 1, vector_width=2, static_k=2048),
        6: SkinnyGemmConfig(6, 128, 1, vector_width=2, static_k=2048),
        8: SkinnyGemmConfig(8, 32, 1, static_k=2048),
        12: SkinnyGemmConfig(12, 32, 1, static_k=2048),
        16: SkinnyGemmConfig(16, 32, 1, static_k=2048),
    },
    # GDN+QSA out_proj + PLE kv_proj (TP=2) / mtp.fc (TP=1).
    (2048, 2048): {
        1: SkinnyGemmConfig(1, 128, 1, vector_width=2, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 1, vector_width=2, static_k=2048),
        3: SkinnyGemmConfig(3, 128, 1, vector_width=2, static_k=2048),
        4: SkinnyGemmConfig(4, 128, 1, vector_width=2, static_k=2048),
        6: SkinnyGemmConfig(6, 32, 1, static_k=2048),
        8: SkinnyGemmConfig(8, 32, 1, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 1, vector_width=4, static_k=2048),
        16: SkinnyGemmConfig(16, 32, 1, static_k=2048),
    },
    # ple.kv_proj (TP=1).
    (4096, 2048): {
        1: SkinnyGemmConfig(1, 128, 1, vector_width=2, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 1, vector_width=2, static_k=2048),
        3: SkinnyGemmConfig(3, 32, 1, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 32, 1, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 32, 1, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 32, 1, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 1, vector_width=4, static_k=2048),
        16: SkinnyGemmConfig(16, 32, 1, static_k=2048),
    },
    # self_attn.qkv_proj unmerged (TP=2).
    (4608, 2048): {
        1: SkinnyGemmConfig(1, 128, 1, vector_width=2, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 1, vector_width=2, static_k=2048),
        3: SkinnyGemmConfig(3, 128, 1, vector_width=2, static_k=2048),
        4: SkinnyGemmConfig(4, 128, 1, vector_width=2, static_k=2048),
        6: SkinnyGemmConfig(6, 32, 1, static_k=2048),
        8: SkinnyGemmConfig(8, 32, 1, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 1, vector_width=4, static_k=2048),
        16: SkinnyGemmConfig(16, 32, 1, static_k=2048),
    },
    # self_attn.qkv_proj + index_qk (TP=2).
    (5248, 2048): {
        1: SkinnyGemmConfig(1, 128, 1, vector_width=2, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 1, vector_width=2, static_k=2048),
        3: SkinnyGemmConfig(3, 128, 1, vector_width=2, static_k=2048),
        4: SkinnyGemmConfig(4, 128, 1, vector_width=2, static_k=2048),
        6: SkinnyGemmConfig(6, 32, 1, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 32, 1, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 1, vector_width=4, static_k=2048),
        16: SkinnyGemmConfig(16, 32, 1, static_k=2048),
    },
    # linear_attn.in_proj_qkvz (TP=2).
    (6144, 2048): {
        1: SkinnyGemmConfig(1, 32, 1, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 32, 1, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 32, 1, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 32, 1, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 32, 1, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 32, 1, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 1, vector_width=2, static_k=2048),
        16: SkinnyGemmConfig(16, 64, 1, vector_width=2, static_k=2048),
    },
    # self_attn.qkv_proj unmerged (TP=1).
    (9216, 2048): {
        1: SkinnyGemmConfig(1, 32, 1, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 32, 1, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 32, 1, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 32, 1, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 32, 1, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 32, 1, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 1, vector_width=2, static_k=2048),
        16: SkinnyGemmConfig(16, 64, 1, vector_width=2, static_k=2048),
    },
    # self_attn.qkv_proj + index_qk (TP=1).
    (9856, 2048): {
        1: SkinnyGemmConfig(1, 32, 1, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 32, 1, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 32, 1, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 32, 1, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 32, 1, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 32, 1, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 1, vector_width=2, static_k=2048),
        16: SkinnyGemmConfig(16, 64, 1, vector_width=2, static_k=2048),
    },
    # linear_attn.in_proj_qkvz (TP=1).
    (12288, 2048): {
        1: SkinnyGemmConfig(1, 32, 4, vector_width=2, static_k=2048),
        2: SkinnyGemmConfig(2, 32, 1, vector_width=2, static_k=2048),
        3: SkinnyGemmConfig(3, 32, 1, vector_width=2, static_k=2048),
        4: SkinnyGemmConfig(4, 32, 1, vector_width=2, static_k=2048),
        6: SkinnyGemmConfig(6, 32, 1, vector_width=2, static_k=2048),
        8: SkinnyGemmConfig(8, 32, 1, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 1, vector_width=2, static_k=2048),
        16: SkinnyGemmConfig(16, 64, 1, vector_width=2, static_k=2048),
    },
    # lm_head (TP=2).
    (124160, 2048): {
        1: SkinnyGemmConfig(1, 256, 1, vector_width=2, static_k=2048),
        8: SkinnyGemmConfig(8, 256, 1, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 1, vector_width=4, static_k=2048),
        16: SkinnyGemmConfig(16, 64, 1, vector_width=2, static_k=2048),
    },
    # lm_head (TP=1).
    (248320, 2048): {
        1: SkinnyGemmConfig(1, 256, 1, vector_width=2, static_k=2048),
        2: SkinnyGemmConfig(2, 256, 1, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 256, 1, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 256, 1, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 256, 1, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 1, static_k=2048),
        16: SkinnyGemmConfig(16, 128, 1, static_k=2048),
    },
    # GDN+QSA out_proj (TP=1).
    (2048, 4096): {
        1: SkinnyGemmConfig(1, 256, 1, vector_width=2, static_k=4096),
        2: SkinnyGemmConfig(2, 256, 1, vector_width=2, static_k=4096),
        3: SkinnyGemmConfig(3, 32, 1, static_k=4096),
        4: SkinnyGemmConfig(4, 256, 1, vector_width=2, static_k=4096),
        6: SkinnyGemmConfig(6, 64, 1, vector_width=4, static_k=4096),
        8: SkinnyGemmConfig(8, 64, 1, static_k=4096),
        12: SkinnyGemmConfig(12, 128, 1, vector_width=4, static_k=4096),
        16: SkinnyGemmConfig(16, 64, 2, static_k=4096),
    },
    # hyper_connection_mixer.down.
    (256, 8192): {
        1: SkinnyGemmConfig(1, 128, 2, static_k=8192),
        2: SkinnyGemmConfig(2, 256, 1, vector_width=4, static_k=8192),
        3: SkinnyGemmConfig(3, 256, 1, vector_width=4, static_k=8192),
        4: SkinnyGemmConfig(4, 256, 1, vector_width=4, static_k=8192),
        6: SkinnyGemmConfig(6, 256, 1, vector_width=4, static_k=8192),
        8: SkinnyGemmConfig(8, 128, 2, static_k=8192),
        12: SkinnyGemmConfig(12, 128, 2, static_k=8192),
        16: SkinnyGemmConfig(16, 128, 2, vector_width=4, static_k=8192),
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


QWEN4_EXP_SM120_GEMM_PLANS: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = {
    # --- TP=1 shapes on SM120 (RTX PRO 6000 Blackwell) ---
    # GDN fused B/A projection (avoids SM80 cutlass_80_wmma grid=[4,1,1] fallback).
    (64, 2048): {
        2: SkinnyGemmConfig(2, 64, 1, k_unroll=4, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 128, 2, k_unroll=2, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 64, 2, k_unroll=2, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 32, 4, k_unroll=2, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 4, k_unroll=2, vector_width=4, static_k=2048),
        16: SkinnyGemmConfig(16, 64, 4, k_unroll=2, vector_width=4, static_k=2048),
    },
    # MoE router gate (avoids SM80 cutlass_80_wmma grid=[8,2,1] critical-path stall).
    (256, 2048): {
        2: SkinnyGemmConfig(2, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 4, k_unroll=2, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 64, 2, k_unroll=2, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 128, 2, k_unroll=4, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 128, 2, k_unroll=2, vector_width=4, static_k=2048),
        16: SkinnyGemmConfig(16, 128, 2, k_unroll=2, vector_width=4, static_k=2048),
    },
    # Shared-expert fused gate/up projection.
    (1024, 2048): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=2, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 128, 1, k_unroll=4, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 128, 1, k_unroll=4, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=4, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        16: SkinnyGemmConfig(16, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
    },
    # GDN and QSA output projections.
    (2048, 4096): {
        1: SkinnyGemmConfig(1, 128, 1, k_unroll=4, vector_width=4, static_k=4096),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=2, vector_width=4, static_k=4096),
        3: SkinnyGemmConfig(3, 64, 2, k_unroll=4, vector_width=4, static_k=4096),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=4, vector_width=4, static_k=4096),
        6: SkinnyGemmConfig(6, 64, 2, k_unroll=4, vector_width=4, static_k=4096),
        8: SkinnyGemmConfig(8, 64, 2, k_unroll=4, vector_width=4, static_k=4096),
    },
    # QSA fused QKV/gate + indexer Q/K projection (8192 + 512 + 512 + 640 = 9856).
    (9856, 2048): {
        1: SkinnyGemmConfig(1, 64, 4, k_unroll=2, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=4, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 128, 2, k_unroll=4, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=4, vector_width=4, static_k=2048),
    },
    # GDN fused QKVZ projection.
    (12288, 2048): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=4, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 128, 2, k_unroll=4, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=4, vector_width=4, static_k=2048),
    },
    # LM head (TP1: 248320 x 2048).
    (248320, 2048): {
        1: SkinnyGemmConfig(1, 32, 2, k_unroll=2, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 32, 2, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 1, k_unroll=4, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 32, 2, k_unroll=2, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 32, 2, k_unroll=2, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 32, 2, k_unroll=2, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 32, 2, k_unroll=2, vector_width=4, static_k=2048),
        16: SkinnyGemmConfig(16, 32, 2, k_unroll=2, vector_width=4, static_k=2048),
    },
    # --- TP=2 sharded shapes on SM120 ---
    # GDN fused B/A projection (TP2: 64 / 2 = 32).
    (32, 2048): {
        2: SkinnyGemmConfig(2, 32, 2, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 32, 2, k_unroll=2, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 32, 2, k_unroll=2, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 32, 2, k_unroll=4, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 32, 1, k_unroll=4, vector_width=4, static_k=2048),
        16: SkinnyGemmConfig(16, 32, 2, k_unroll=4, vector_width=4, static_k=2048),
    },
    # Shared-expert fused gate/up projection (TP2: 1024 / 2 = 512).
    (512, 2048): {
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=4, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 2, k_unroll=2, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=4, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 64, 2, k_unroll=2, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        16: SkinnyGemmConfig(16, 64, 1, k_unroll=4, vector_width=4, static_k=2048),
    },
    # GDN/QSA output projections (TP2: K = 4096 / 2 = 2048) and MTP fc layers.
    (2048, 2048): {
        1: SkinnyGemmConfig(1, 64, 2, k_unroll=2, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 2, k_unroll=4, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 2, k_unroll=4, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=2, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 64, 4, k_unroll=2, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 4, k_unroll=4, vector_width=4, static_k=2048),
    },
    # QSA fused QKV/gate + replicated indexer Q/K projection (TP2: 9216/2 + 640 = 5248).
    (5248, 2048): {
        2: SkinnyGemmConfig(2, 128, 4, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 2, k_unroll=2, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=2, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 64, 2, k_unroll=4, vector_width=4, static_k=2048),
    },
    # GDN fused QKVZ projection (TP2: 12288 / 2 = 6144).
    (6144, 2048): {
        1: SkinnyGemmConfig(1, 32, 4, k_unroll=2, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 4, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 2, k_unroll=2, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 64, 2, k_unroll=4, vector_width=4, static_k=2048),
    },
    # LM head (TP2: 248320 / 2 = 124160).
    (124160, 2048): {
        1: SkinnyGemmConfig(1, 64, 1, k_unroll=4, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 64, 1, k_unroll=4, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 1, k_unroll=4, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 64, 1, k_unroll=4, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 64, 1, k_unroll=4, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 64, 1, k_unroll=4, vector_width=4, static_k=2048),
        16: SkinnyGemmConfig(16, 32, 2, k_unroll=2, vector_width=4, static_k=2048),
    },
}


# A800 (SM80) plans for Qwen4-35B-A3B TP=1, selected by CUDA graph replay
# measurements over M={1, 2, 3, 4, 6, 8, 12, 16}. Only points that beat
# F.linear in both hot-cache and L2-flush measurements without aux-stream
# contention against routed MoE experts are retained.
QWEN4_EXP_SM80_GEMM_PLANS: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = {
    # mlp.shared_expert_gate.
    (1, 2048): {
        1: SkinnyGemmConfig(1, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 128, 1, k_unroll=2, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=2, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=2, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 128, 1, k_unroll=2, vector_width=4, static_k=2048),
    },
    # linear_attn.in_proj_ba.
    (64, 2048): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 128, 1, k_unroll=2, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 128, 1, k_unroll=2, vector_width=4, static_k=2048),
    },
    # mlp.gate router.
    (256, 2048): {
        1: SkinnyGemmConfig(1, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=2, static_k=2048),
        6: SkinnyGemmConfig(6, 64, 1, k_unroll=2, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 128, 1, k_unroll=2, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 128, 1, k_unroll=2, vector_width=4, static_k=2048),
    },
    # shared_expert.gate_up_proj.
    (1024, 2048): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 32, 1, k_unroll=2, static_k=2048),
    },
    # shared_expert.down_proj (small M only to avoid aux-stream MoE contention).
    (2048, 512): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=2, vector_width=4, static_k=512),
        2: SkinnyGemmConfig(2, 32, 1, k_unroll=2, vector_width=4, static_k=512),
        3: SkinnyGemmConfig(3, 32, 1, k_unroll=2, vector_width=4, static_k=512),
        4: SkinnyGemmConfig(4, 32, 1, k_unroll=2, vector_width=4, static_k=512),
    },
    # mtp.fc.
    (2048, 2048): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 32, 2, k_unroll=2, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
    },
    # GDN and QSA out_proj.
    (2048, 4096): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=2, vector_width=4, static_k=4096),
        2: SkinnyGemmConfig(2, 32, 1, k_unroll=2, vector_width=4, static_k=4096),
    },
    # self_attn.qkv_proj + index_qk.
    (9856, 2048): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 32, 2, k_unroll=2, vector_width=4, static_k=2048),
    },
    # linear_attn.in_proj_qkvz.
    (12288, 2048): {
        1: SkinnyGemmConfig(1, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        3: SkinnyGemmConfig(3, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 32, 1, k_unroll=2, vector_width=4, static_k=2048),
        6: SkinnyGemmConfig(6, 32, 2, k_unroll=2, vector_width=4, static_k=2048),
    },
    # hyper_connection_mixer.down.
    (256, 8192): {
        1: SkinnyGemmConfig(1, 128, 2, k_unroll=2, static_k=8192),
        2: SkinnyGemmConfig(2, 128, 1, k_unroll=2, static_k=8192),
        3: SkinnyGemmConfig(3, 128, 1, k_unroll=2, static_k=8192),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=2, static_k=8192),
    },
    # lm_head.
    (248320, 2048): {
        1: SkinnyGemmConfig(1, 64, 1, k_unroll=2, static_k=2048),
        2: SkinnyGemmConfig(2, 64, 2, k_unroll=2, static_k=2048),
    },
}


# Ada (RTX 4090 / SM89) plans for Qwen4-35B-A3B TP=1. Shared-expert GEMMs
# overlap routed MoE on the aux stream and are omitted based on E2E ablation.
QWEN4_EXP_SM89_GEMM_PLANS: dict[tuple[int, int], dict[int, SkinnyGemmConfig]] = {
    # linear_attn.in_proj_ba.
    (64, 2048): {
        1: SkinnyGemmConfig(1, 128, 1, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 1, static_k=2048),
        3: SkinnyGemmConfig(3, 256, 1, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(4, 128, 1, static_k=2048),
        6: SkinnyGemmConfig(6, 256, 1, vector_width=4, static_k=2048),
        8: SkinnyGemmConfig(8, 128, 1, vector_width=4, static_k=2048),
        12: SkinnyGemmConfig(12, 128, 1, static_k=2048),
        16: SkinnyGemmConfig(16, 128, 1, k_unroll=2),
    },
    # linear_attn.in_proj_qkvz.
    (12288, 2048): {
        2: SkinnyGemmConfig(2, 256, 1, vector_width=4),
        3: SkinnyGemmConfig(3, 32, 2, k_unroll=6),
        4: SkinnyGemmConfig(4, 32, 1),
        6: SkinnyGemmConfig(6, 64, 1, k_unroll=4, vector_width=4),
        8: SkinnyGemmConfig(8, 32, 1),
        12: SkinnyGemmConfig(12, 32, 1),
        16: SkinnyGemmConfig(16, 32, 2, vector_width=4, static_k=2048),
    },
    # GDN and QSA out_proj.
    (2048, 4096): {
        1: SkinnyGemmConfig(1, 256, 1, k_unroll=3, vector_width=4),
        2: SkinnyGemmConfig(2, 256, 1, vector_width=4),
        3: SkinnyGemmConfig(3, 256, 1, k_unroll=3, vector_width=4),
        4: SkinnyGemmConfig(4, 64, 1, k_unroll=2),
        6: SkinnyGemmConfig(6, 128, 1, k_unroll=2, vector_width=4),
        8: SkinnyGemmConfig(8, 32, 1),
        12: SkinnyGemmConfig(12, 32, 2, k_unroll=4, vector_width=4),
        16: SkinnyGemmConfig(16, 32, 2, k_unroll=3),
    },
    # mlp.gate router.
    (256, 2048): {
        1: SkinnyGemmConfig(1, 256, 1, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(2, 128, 1, static_k=2048),
        3: SkinnyGemmConfig(3, 128, 1, k_unroll=2, vector_width=4),
        4: SkinnyGemmConfig(4, 128, 1, k_unroll=2, vector_width=4),
        6: SkinnyGemmConfig(6, 64, 1, k_unroll=4),
        8: SkinnyGemmConfig(8, 128, 4),
        12: SkinnyGemmConfig(12, 128, 1, static_k=2048),
    },
    # hyper_connection.input_mix_weight_up.
    (8192, 256): {
        1: SkinnyGemmConfig(1, 32, 1, vector_width=4, static_k=256),
        2: SkinnyGemmConfig(2, 32, 1, vector_width=4, static_k=256),
        3: SkinnyGemmConfig(3, 32, 1, vector_width=4, static_k=256),
        4: SkinnyGemmConfig(4, 32, 1, vector_width=2, static_k=256),
        6: SkinnyGemmConfig(6, 32, 1),
        8: SkinnyGemmConfig(8, 32, 1, vector_width=4, static_k=256),
    },
    # hyper_connection_mixer.down.
    (256, 8192): {
        1: SkinnyGemmConfig(1, 256, 1),
        2: SkinnyGemmConfig(2, 128, 1, static_k=8192),
        3: SkinnyGemmConfig(3, 256, 1),
        4: SkinnyGemmConfig(4, 256, 1, k_unroll=2),
        6: SkinnyGemmConfig(6, 128, 1, static_k=8192),
        8: SkinnyGemmConfig(8, 256, 4, static_k=8192),
    },
    # mtp.fc.
    (2048, 2048): {
        1: SkinnyGemmConfig(1, 128, 1, k_unroll=2, vector_width=4),
        2: SkinnyGemmConfig(2, 128, 1, k_unroll=3, vector_width=4),
        3: SkinnyGemmConfig(3, 32, 1, k_unroll=3),
        4: SkinnyGemmConfig(4, 32, 1, k_unroll=3),
        6: SkinnyGemmConfig(6, 32, 1, k_unroll=2, vector_width=4),
        8: SkinnyGemmConfig(8, 32, 1, k_unroll=2, vector_width=4),
        12: SkinnyGemmConfig(12, 32, 1, k_unroll=2, vector_width=4),
        16: SkinnyGemmConfig(16, 32, 2),
    },
}


QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY: dict[
    tuple[int, int] | None, dict[tuple[int, int], dict[int, SkinnyGemmConfig]]
] = {
    (10, 3): QWEN4_EXP_SM103_GEMM_PLANS,
    (10, 0): QWEN4_EXP_SM100_GEMM_PLANS,
    (9, 0): QWEN4_EXP_SM90_GEMM_PLANS,
    (8, 9): QWEN4_EXP_SM89_GEMM_PLANS,
    (8, 0): QWEN4_EXP_SM80_GEMM_PLANS,
    (12, 0): QWEN4_EXP_SM120_GEMM_PLANS,
    (12, 1): QWEN4_EXP_SM121_GEMM_PLANS,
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


@functools.cache
def _zero_bias(n: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.zeros(n, dtype=dtype, device=device)


from functools import partial
from typing import NamedTuple

from vllm.model_executor.kernels.linear.cute_dsl._ll_router_common import (
    current_cuda_stream,
    cute_context,
    make_fake_gemm_tensors,
    use_pdl,
)
from vllm.triton_utils import tl, triton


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
        24: _FlanLLSplitK(split_k=2, num_stages=4, tile_n=16, tile_k=128),  # cuBLAS 5.16 us -> 2.98 us
        25: _FlanLLSplitK(split_k=2, num_stages=4, tile_n=16, tile_k=128),  # cuBLAS 5.17 us -> 2.97 us
        30: _FlanLLSplitK(split_k=2, num_stages=4, tile_n=16, tile_k=128),  # cuBLAS 5.18 us -> 3.00 us
        32: _FlanLLSplitK(split_k=2, num_stages=4, tile_n=16, tile_k=128),  # cuBLAS 4.97 us -> 2.87 us
        35: _FlanLLSplitK(split_k=1, num_stages=4, tile_n=16, tile_k=256),  # cuBLAS 5.21 us -> 3.54 us
        40: _FlanLLSplitK(split_k=1, num_stages=4, tile_n=16, tile_k=256),  # cuBLAS 4.99 us -> 3.40 us
        45: _FlanLLSplitK(split_k=1, num_stages=4, tile_n=16, tile_k=256),  # cuBLAS 5.21 us -> 3.76 us
        50: _FlanLLSplitK(split_k=1, num_stages=4, tile_n=16, tile_k=256),  # cuBLAS 5.21 us -> 4.03 us
        55: _FlanLLSplitK(split_k=1, num_stages=4, tile_n=16, tile_k=256),  # cuBLAS 5.02 us -> 3.88 us
        60: _FlanLLSplitK(split_k=1, num_stages=4, tile_n=16, tile_k=256),  # cuBLAS 5.02 us -> 3.95 us
        65: _FlanLLSplitK(split_k=2, num_stages=2, tile_n=32, tile_k=256),  # cuBLAS 5.47 us -> 4.30 us
        70: _FlanLLSplitK(split_k=2, num_stages=2, tile_n=32, tile_k=256),  # cuBLAS 5.47 us -> 4.34 us
        75: _FlanLLSplitK(split_k=2, num_stages=2, tile_n=32, tile_k=256),  # cuBLAS 5.48 us -> 4.37 us
        80: _FlanLLSplitK(split_k=2, num_stages=2, tile_n=32, tile_k=256),  # cuBLAS 5.46 us -> 4.41 us
    },
    # MoE router gate (GateLinear tier 7 on SM120), x40 per target forward.
    (256, 2048): {
        24: _FlanLLSplitK(split_k=2, num_stages=4, tile_n=16, tile_k=256),  # cuBLAS 3.86 us -> 2.42 us
        25: _FlanLLSplitK(split_k=2, num_stages=4, tile_n=16, tile_k=256),  # cuBLAS 3.87 us -> 2.42 us
        30: _FlanLLSplitK(split_k=2, num_stages=4, tile_n=16, tile_k=256),  # cuBLAS 3.93 us -> 2.42 us
        32: _FlanLLSplitK(split_k=2, num_stages=4, tile_n=16, tile_k=256),  # cuBLAS 3.79 us -> 2.36 us
        35: _FlanLLSplitK(split_k=2, num_stages=4, tile_n=16, tile_k=256),  # cuBLAS 4.92 us -> 2.62 us
        40: _FlanLLSplitK(split_k=2, num_stages=4, tile_n=16, tile_k=256),  # cuBLAS 4.73 us -> 2.52 us
        45: _FlanLLSplitK(split_k=2, num_stages=4, tile_n=16, tile_k=256),  # cuBLAS 4.92 us -> 2.67 us
        50: _FlanLLSplitK(split_k=2, num_stages=4, tile_n=16, tile_k=128),  # cuBLAS 3.89 us -> 2.81 us
        55: _FlanLLSplitK(split_k=2, num_stages=4, tile_n=16, tile_k=128),  # cuBLAS 3.77 us -> 2.70 us
        60: _FlanLLSplitK(split_k=2, num_stages=4, tile_n=16, tile_k=128),  # cuBLAS 3.77 us -> 2.72 us
        65: _FlanLLSplitK(split_k=2, num_stages=4, tile_n=16, tile_k=128),  # cuBLAS 4.73 us -> 2.89 us
        70: _FlanLLSplitK(split_k=2, num_stages=4, tile_n=16, tile_k=128),  # cuBLAS 4.73 us -> 2.94 us
        75: _FlanLLSplitK(split_k=2, num_stages=4, tile_n=16, tile_k=128),  # cuBLAS 4.74 us -> 2.97 us
        80: _FlanLLSplitK(split_k=2, num_stages=4, tile_n=16, tile_k=128),  # cuBLAS 4.76 us -> 3.01 us
    },
    # GDN in_proj_ba (aux stream, overlaps in_proj_qkvz), x30 per target forward.
    (32, 2048): {
        24: _FlanLLSplitK(split_k=2, num_stages=4, tile_n=16, tile_k=256),  # cuBLAS 3.55 us -> 2.36 us
        25: _FlanLLSplitK(split_k=2, num_stages=4, tile_n=16, tile_k=256),  # cuBLAS 3.55 us -> 2.36 us
        30: _FlanLLSplitK(split_k=2, num_stages=4, tile_n=16, tile_k=256),  # cuBLAS 3.57 us -> 2.36 us
        32: _FlanLLSplitK(split_k=2, num_stages=4, tile_n=16, tile_k=256),  # cuBLAS 4.01 us -> 2.27 us
        35: _FlanLLSplitK(split_k=2, num_stages=4, tile_n=16, tile_k=128),  # cuBLAS 2.89 us -> 2.38 us
        40: _FlanLLSplitK(split_k=2, num_stages=4, tile_n=16, tile_k=256),  # cuBLAS 2.77 us -> 2.27 us
        45: _FlanLLSplitK(split_k=2, num_stages=4, tile_n=16, tile_k=256),  # cuBLAS 2.89 us -> 2.39 us
        50: _FlanLLSplitK(split_k=2, num_stages=4, tile_n=16, tile_k=256),  # cuBLAS 3.79 us -> 2.39 us
        55: _FlanLLSplitK(split_k=2, num_stages=4, tile_n=16, tile_k=256),  # cuBLAS 3.62 us -> 2.28 us
        60: _FlanLLSplitK(split_k=2, num_stages=4, tile_n=16, tile_k=256),  # cuBLAS 3.61 us -> 2.28 us
        65: _FlanLLSplitK(split_k=2, num_stages=4, tile_n=16, tile_k=256),  # cuBLAS 3.64 us -> 2.29 us
        70: _FlanLLSplitK(split_k=2, num_stages=4, tile_n=16, tile_k=256),  # cuBLAS 3.64 us -> 2.29 us
        75: _FlanLLSplitK(split_k=2, num_stages=4, tile_n=16, tile_k=256),  # cuBLAS 3.64 us -> 2.30 us
        80: _FlanLLSplitK(split_k=2, num_stages=4, tile_n=16, tile_k=256),  # cuBLAS 4.11 us -> 2.30 us
    },
}

_FLAN_MIDM_COMPILED: dict[_FlanLLSplitK, object] = {}


# _splitk_mm and _splitk_reduce from flan/qwen4-35b/tools/midm_gemm_bench.py (its triton_splitk variant), copied
# verbatim by the generator; only the names gain the _flan prefix.
@triton.jit
def _flan_splitk_mm(X, W, Y, P, LOCK, M, N, K,
               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SPLIT_K: tl.constexpr, SERIAL: tl.constexpr):
    """Y[M, N] = X[M, K] @ W[N, K]^T in bf16, fp32 accumulate. Program (m, n, k-split) with m fastest, so the CTAs
    that share a weight tile run back to back and the extra M tiles read it from L2."""
    pid_m, pid_n, pid_k = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    k_len = K // SPLIT_K  # the host guarantees K % (SPLIT_K * BK) == 0: no K masks, full-width loads
    rk = pid_k * k_len + tl.arange(0, BK)
    xp = X + rm[:, None] * K + rk[None, :]
    wp = W + rn[:, None] * K + rk[None, :]
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for _ in range(0, k_len, BK):
        a = tl.load(xp, mask=rm[:, None] < M, other=0.0)
        b = tl.load(wp, mask=rn[:, None] < N, other=0.0, eviction_policy="evict_first")  # read once per call
        acc = tl.dot(a, tl.trans(b), acc)
        xp += BK
        wp += BK
    mask = (rm[:, None] < M) & (rn[None, :] < N)
    offs = rm[:, None] * N + rn[None, :]
    if SPLIT_K == 1:
        tl.store(Y + offs, acc.to(tl.bfloat16), mask=mask)
    else:
        tl.store(P + pid_k * M * N + offs, acc, mask=mask)
        if SERIAL:
            # One launch, no atomics on data: the last CTA of the tile (counter) sums the partials in split order,
            # so the result is deterministic, then re-arms the counter for the next launch or graph replay.
            tl.debug_barrier()
            tile = pid_m * tl.num_programs(1) + pid_n
            seen = tl.atomic_add(LOCK + tile, 1, sem="acq_rel", scope="gpu")
            if seen == SPLIT_K - 1:
                tot = tl.zeros((BM, BN), dtype=tl.float32)
                for s in tl.static_range(SPLIT_K):
                    tot += tl.load(P + s * M * N + offs, mask=mask, other=0.0, cache_modifier=".cg")
                tl.store(Y + offs, tot.to(tl.bfloat16), mask=mask)
                tl.atomic_xchg(LOCK + tile, 0)


@triton.jit
def _flan_splitk_reduce(P, Y, MN, SPLIT_K: tl.constexpr, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < MN
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for s in tl.static_range(SPLIT_K):
        acc += tl.load(P + s * MN + offs, mask=mask, other=0.0)
    tl.store(Y + offs, acc.to(tl.bfloat16), mask=mask)


class _FlanTritonSplitK(NamedTuple):
    """midm_gemm_bench.py's triton_splitk config. SPLIT_K 1 is its 'direct' reduce (each tile rounded to bf16 once
    at its store); SPLIT_K > 1 its 'twopass' reduce (fp32 partials, summed in split order by _flan_splitk_reduce)."""

    BM: int
    BN: int
    BK: int
    SPLIT_K: int
    num_warps: int
    num_stages: int


_FlanTritonRoute = tuple[int, int, int, _FlanTritonSplitK]  # (N, K, M, config)

QWEN4_EXP_SM120_MIDM_TRITON_GEMM_PLANS: dict[tuple[int, int], dict[int, _FlanTritonSplitK]] = {
    # GDN out_proj x30 + QSA o_proj x10, x40 per target forward.
    (2048, 2048): {
        24: _FlanTritonSplitK(BM=16, BN=64, BK=128, SPLIT_K=1, num_warps=4, num_stages=4),  # cuBLAS 7.78 -> 6.61 us
        25: _FlanTritonSplitK(BM=16, BN=64, BK=128, SPLIT_K=1, num_warps=4, num_stages=4),  # cuBLAS 7.79 -> 6.61 us
        30: _FlanTritonSplitK(BM=16, BN=64, BK=128, SPLIT_K=1, num_warps=4, num_stages=4),  # cuBLAS 7.79 -> 6.60 us
        35: _FlanTritonSplitK(BM=32, BN=64, BK=128, SPLIT_K=2, num_warps=4, num_stages=3),  # cuBLAS 12.17 -> 7.76 us
        40: _FlanTritonSplitK(BM=32, BN=64, BK=128, SPLIT_K=2, num_warps=4, num_stages=3),  # cuBLAS 11.71 -> 7.33 us
        45: _FlanTritonSplitK(BM=32, BN=64, BK=128, SPLIT_K=2, num_warps=4, num_stages=3),  # cuBLAS 8.77 -> 7.83 us
        50: _FlanTritonSplitK(BM=32, BN=64, BK=128, SPLIT_K=2, num_warps=4, num_stages=3),  # cuBLAS 8.83 -> 7.85 us
        55: _FlanTritonSplitK(BM=32, BN=64, BK=128, SPLIT_K=2, num_warps=4, num_stages=3),  # cuBLAS 8.24 -> 7.42 us
        60: _FlanTritonSplitK(BM=32, BN=64, BK=128, SPLIT_K=2, num_warps=4, num_stages=3),  # cuBLAS 8.24 -> 7.48 us
        # M=65: sweep medians.
        65: _FlanTritonSplitK(BM=64, BN=64, BK=64, SPLIT_K=2, num_warps=4, num_stages=3),  # cuBLAS 12.73 -> 9.01 us
        # M=70: sweep medians.
        70: _FlanTritonSplitK(BM=64, BN=64, BK=64, SPLIT_K=2, num_warps=4, num_stages=3),  # cuBLAS 12.76 -> 9.05 us
        # M=75: sweep medians.
        75: _FlanTritonSplitK(BM=64, BN=64, BK=64, SPLIT_K=2, num_warps=4, num_stages=3),  # cuBLAS 12.81 -> 9.06 us
        # M=80: sweep medians; a cuBLASLt algo was faster still (8.98 us), out of reach from Python.
        80: _FlanTritonSplitK(BM=64, BN=64, BK=64, SPLIT_K=2, num_warps=4, num_stages=3),  # cuBLAS 12.84 -> 9.08 us
    },
    # GDN in_proj_qkvz (main stream; in_proj_ba overlaps it on the aux stream), x30 per target forward.
    (6144, 2048): {
        24: _FlanTritonSplitK(BM=32, BN=64, BK=64, SPLIT_K=1, num_warps=4, num_stages=4),  # cuBLAS 17.50 -> 16.02 us
        25: _FlanTritonSplitK(BM=32, BN=64, BK=64, SPLIT_K=1, num_warps=4, num_stages=4),  # cuBLAS 17.34 -> 16.07 us
        30: _FlanTritonSplitK(BM=32, BN=64, BK=64, SPLIT_K=1, num_warps=4, num_stages=3),  # cuBLAS 17.50 -> 16.06 us
        32: _FlanTritonSplitK(BM=32, BN=64, BK=64, SPLIT_K=1, num_warps=4, num_stages=4),  # cuBLAS 16.75 -> 15.24 us
        35: _FlanTritonSplitK(BM=64, BN=64, BK=64, SPLIT_K=1, num_warps=4, num_stages=4),  # cuBLAS 24.30 -> 16.65 us
        40: _FlanTritonSplitK(BM=64, BN=64, BK=64, SPLIT_K=1, num_warps=4, num_stages=4),  # cuBLAS 16.83 -> 15.61 us
        45: _FlanTritonSplitK(BM=64, BN=64, BK=64, SPLIT_K=1, num_warps=4, num_stages=4),  # cuBLAS 17.89 -> 16.64 us
        50: _FlanTritonSplitK(BM=64, BN=64, BK=64, SPLIT_K=1, num_warps=4, num_stages=4),  # cuBLAS 17.86 -> 16.66 us
        55: _FlanTritonSplitK(BM=64, BN=64, BK=64, SPLIT_K=1, num_warps=4, num_stages=4),  # cuBLAS 16.87 -> 15.57 us
        60: _FlanTritonSplitK(BM=64, BN=64, BK=64, SPLIT_K=1, num_warps=4, num_stages=4),  # cuBLAS 17.20 -> 15.55 us
        65: _FlanTritonSplitK(BM=64, BN=64, BK=64, SPLIT_K=2, num_warps=4, num_stages=3),  # cuBLAS 24.91 -> 21.14 us
        70: _FlanTritonSplitK(BM=64, BN=64, BK=64, SPLIT_K=2, num_warps=4, num_stages=3),  # cuBLAS 24.89 -> 21.17 us
        75: _FlanTritonSplitK(BM=64, BN=64, BK=64, SPLIT_K=2, num_warps=4, num_stages=3),  # cuBLAS 24.90 -> 21.36 us
        80: _FlanTritonSplitK(BM=64, BN=64, BK=64, SPLIT_K=4, num_warps=4, num_stages=3),  # cuBLAS 24.82 -> 22.02 us
    },
    # QSA q/gate/k/v + indexer q/k (merged), x10 per target forward.
    (5248, 2048): {
        24: _FlanTritonSplitK(BM=16, BN=64, BK=64, SPLIT_K=1, num_warps=4, num_stages=4),  # cuBLAS 14.76 -> 13.93 us
        25: _FlanTritonSplitK(BM=16, BN=64, BK=64, SPLIT_K=1, num_warps=4, num_stages=4),  # cuBLAS 14.83 -> 13.94 us
        30: _FlanTritonSplitK(BM=16, BN=64, BK=64, SPLIT_K=1, num_warps=4, num_stages=4),  # cuBLAS 14.85 -> 13.93 us
        32: _FlanTritonSplitK(BM=16, BN=64, BK=128, SPLIT_K=1, num_warps=4, num_stages=3),  # cuBLAS 14.01 -> 13.11 us
        35: _FlanTritonSplitK(BM=32, BN=64, BK=64, SPLIT_K=1, num_warps=4, num_stages=4),  # cuBLAS 16.68 -> 14.35 us
        40: _FlanTritonSplitK(BM=32, BN=64, BK=128, SPLIT_K=1, num_warps=8, num_stages=3),  # cuBLAS 15.84 -> 13.54 us
        45: _FlanTritonSplitK(BM=32, BN=64, BK=128, SPLIT_K=1, num_warps=8, num_stages=3),  # cuBLAS 17.22 -> 14.40 us
        50: _FlanTritonSplitK(BM=32, BN=64, BK=64, SPLIT_K=1, num_warps=4, num_stages=4),  # cuBLAS 17.28 -> 14.43 us
        55: _FlanTritonSplitK(BM=32, BN=64, BK=64, SPLIT_K=1, num_warps=8, num_stages=4),  # cuBLAS 16.48 -> 13.69 us
        60: _FlanTritonSplitK(BM=32, BN=64, BK=128, SPLIT_K=1, num_warps=8, num_stages=3),  # cuBLAS 16.65 -> 13.72 us
        # M=65: sweep medians.
        65: _FlanTritonSplitK(BM=64, BN=64, BK=128, SPLIT_K=1, num_warps=4, num_stages=3),  # cuBLAS 15.51 -> 14.73 us
    },
}

_FLAN_MIDM_TRITON_WARMED: set[_FlanTritonRoute] = set()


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


def _flan_triton_splitk(x: torch.Tensor, weight: torch.Tensor, config: _FlanTritonSplitK) -> torch.Tensor:
    """x @ weight.T as midm_gemm_bench.py's tri_cand launches it, reduce 'direct' (SPLIT_K 1) or 'twopass' (fp32
    partials in a buffer of this call, so concurrent streams share nothing), never 'serial'. The warmup runs this same
    function: its launches carry the argument kinds, constexprs and launch options serving's do."""
    m, k = x.shape
    n = weight.shape[0]
    out = torch.empty((m, n), dtype=torch.bfloat16, device=x.device)
    # SPLIT_K 1 never reads P and SERIAL=False never reads LOCK: they get a tensor of this call, unread.
    part = out if config.SPLIT_K == 1 else torch.empty(config.SPLIT_K * m * n, dtype=torch.float32, device=x.device)
    grid = (triton.cdiv(m, config.BM), triton.cdiv(n, config.BN), config.SPLIT_K)
    _pdl_kw = {"launch_pdl": True} if _FLAN_R24_SPLITK_PDL == "1" else {}
    _flan_splitk_mm[grid](
        x, weight, out, part, part, m, n, k, BM=config.BM, BN=config.BN, BK=config.BK, SPLIT_K=config.SPLIT_K,
        SERIAL=False, num_warps=config.num_warps, num_stages=config.num_stages, **_pdl_kw,
    )
    if config.SPLIT_K > 1:
        _flan_splitk_reduce[(triton.cdiv(m * n, 1024),)](
            part, out, m * n, SPLIT_K=config.SPLIT_K, BLOCK=1024, num_warps=4, **_pdl_kw,
        )
    return out


def _flan_midm_triton_warm(n: int, k: int, m: int, config: _FlanTritonSplitK) -> None:
    """One launch at the routed (N, K, M) on zero tensors, before CUDA-graph capture: Triton compiles and loads both
    kernels for the specialisation serving computes (same M, N, K ints, constexprs, launch options and dtypes; every
    pointer 16-byte aligned, as fresh allocations are and _flan_midm_layout_ok requires of x and the weight)."""
    route = (n, k, m, config)
    if route in _FLAN_MIDM_TRITON_WARMED:
        return
    x = torch.zeros((m, k), dtype=torch.bfloat16, device="cuda")
    weight = torch.zeros((n, k), dtype=torch.bfloat16, device="cuda")
    _flan_triton_splitk(x, weight, config)
    _FLAN_MIDM_TRITON_WARMED.add(route)


class _FlanMidmWarmup:
    """CuTe-DSL warmup provider (model_executor/warmup/cutedsl_warmup.py), as ShapeDynamicSkinnyGemm's: the
    configs compile, and the Triton routes run once, in kernel_warmup, before CUDA-graph capture."""

    def __init__(self) -> None:
        self._configs: set[_FlanLLSplitK] = set()
        self._triton_routes: set[_FlanTritonRoute] = set()
        self._registered = False

    def request(self, configs: set[_FlanLLSplitK], triton_routes: set[_FlanTritonRoute]) -> None:
        self._configs.update(configs)
        self._triton_routes.update(triton_routes)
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
        ) + tuple(
            CuTeDSLCompileUnit(
                name="flan Triton split-K GEMM (verify widths)",
                key=("flan-triton-splitk-midm", route),
                compile=partial(_flan_midm_triton_warm, *route),
            )
            for route in sorted(self._triton_routes)
        )


_FLAN_MIDM_WARMUP = _FlanMidmWarmup()  # module-level: the warmup registry holds providers weakly


def _flan_midm_layout_ok(x: torch.Tensor, weight: torch.Tensor) -> bool:
    """Both mid-M kernels: 2-D row-major bf16 operands on one GPU, 16-byte aligned bases."""
    return (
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
    )


def _flan_midm_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
    """A listed (N, K, M) on the split-K kernel; None (the caller tries the Triton table) for anything else."""
    plan = QWEN4_EXP_SM120_MIDM_GEMM_PLANS.get((weight.shape[0], weight.shape[1]))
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
    if not _flan_midm_layout_ok(x, weight):
        _flan_logger.warning_once("flan midm: (%d, %d) M=%d: input layout unsupported, F.linear", *shape)
        return None
    _flan_logger.info_once("flan midm: (%d, %d) M=%d on ll_bf16 split-K %s", *shape, str(config))
    out = torch.empty((x.shape[0], weight.shape[0]), dtype=torch.bfloat16, device=x.device)
    kernel(x, weight, out, current_cuda_stream(), 1.0)
    return out


def _flan_midm_triton_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor | None:
    """A listed (N, K, M) on the Triton split-K kernel; None (the caller runs F.linear) for anything else."""
    plan = QWEN4_EXP_SM120_MIDM_TRITON_GEMM_PLANS.get((weight.shape[0], weight.shape[1]))
    config = None if plan is None else plan.get(x.shape[0])
    if config is None:
        return None
    shape = (weight.shape[0], weight.shape[1], x.shape[0])
    if (*shape, config) not in _FLAN_MIDM_TRITON_WARMED:
        # Never JIT here (this runs under CUDA-graph capture): the warmup provider ran every routed (N, K, M) once.
        _flan_logger.warning_once(
            "flan midm: (%d, %d) M=%d: Triton split-K %s not warmed up, F.linear for this call", *shape, str(config)
        )
        return None
    if not _flan_midm_layout_ok(x, weight):
        _flan_logger.warning_once("flan midm: (%d, %d) M=%d: input layout unsupported, F.linear", *shape)
        return None
    _flan_logger.info_once("flan midm: (%d, %d) M=%d on Triton split-K %s", *shape, str(config))
    return _flan_triton_splitk(x, weight, config)


_FLAN_SKINNY = {
    (256, 2048): {
        1: SkinnyGemmConfig(num_rows=1, block_size=128, outputs_per_block=4, k_unroll=1, vector_width=2, static_k=2048),
        2: SkinnyGemmConfig(num_rows=2, block_size=64, outputs_per_block=2, k_unroll=1, vector_width=2, static_k=2048),
        4: SkinnyGemmConfig(num_rows=4, block_size=128, outputs_per_block=4, k_unroll=2, vector_width=2, static_k=2048),
    },
    (512, 2048): {
        1: SkinnyGemmConfig(num_rows=1, block_size=32, outputs_per_block=1, k_unroll=2, vector_width=8, static_k=2048),
        2: SkinnyGemmConfig(num_rows=2, block_size=64, outputs_per_block=4, k_unroll=4, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(num_rows=4, block_size=128, outputs_per_block=1, k_unroll=1, vector_width=8, static_k=2048),
        8: SkinnyGemmConfig(num_rows=8, block_size=64, outputs_per_block=1, k_unroll=1, vector_width=2, static_k=2048),
    },
    (1024, 2048): {
        1: SkinnyGemmConfig(num_rows=1, block_size=32, outputs_per_block=1, k_unroll=1, vector_width=8, static_k=2048),
        2: SkinnyGemmConfig(num_rows=2, block_size=32, outputs_per_block=2, k_unroll=4, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(num_rows=4, block_size=128, outputs_per_block=1, k_unroll=4, vector_width=2, static_k=2048),
        8: SkinnyGemmConfig(num_rows=8, block_size=32, outputs_per_block=1, k_unroll=2, vector_width=8, static_k=2048),
        16: SkinnyGemmConfig(num_rows=16, block_size=64, outputs_per_block=1, k_unroll=1, vector_width=8, static_k=2048),
    },
    (2048, 2048): {
        1: SkinnyGemmConfig(num_rows=1, block_size=32, outputs_per_block=1, k_unroll=1, vector_width=8, static_k=2048),
        2: SkinnyGemmConfig(num_rows=2, block_size=32, outputs_per_block=4, k_unroll=4, vector_width=8, static_k=2048),
        4: SkinnyGemmConfig(num_rows=4, block_size=128, outputs_per_block=1, k_unroll=4, vector_width=2, static_k=2048),
        8: SkinnyGemmConfig(num_rows=8, block_size=64, outputs_per_block=1, k_unroll=1, vector_width=4, static_k=2048),
        16: SkinnyGemmConfig(num_rows=16, block_size=32, outputs_per_block=2, k_unroll=4, vector_width=4, static_k=2048),
    },
    (5248, 2048): {
        1: SkinnyGemmConfig(num_rows=1, block_size=64, outputs_per_block=1, k_unroll=1, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(num_rows=2, block_size=64, outputs_per_block=2, k_unroll=4, vector_width=4, static_k=2048),
        4: SkinnyGemmConfig(num_rows=4, block_size=128, outputs_per_block=1, k_unroll=1, vector_width=2, static_k=2048),
        8: SkinnyGemmConfig(num_rows=8, block_size=32, outputs_per_block=1, k_unroll=1, vector_width=8, static_k=2048),
    },
    (6144, 2048): {
        1: SkinnyGemmConfig(num_rows=1, block_size=64, outputs_per_block=1, k_unroll=2, vector_width=4, static_k=2048),
        2: SkinnyGemmConfig(num_rows=2, block_size=128, outputs_per_block=1, k_unroll=1, vector_width=2, static_k=2048),
        4: SkinnyGemmConfig(num_rows=4, block_size=128, outputs_per_block=1, k_unroll=2, vector_width=2, static_k=2048),
        8: SkinnyGemmConfig(num_rows=8, block_size=32, outputs_per_block=1, k_unroll=1, vector_width=8, static_k=2048),
    },
}


# flan r22 overlay (make_r22_overlay.py): FLAN_R22_MIDM=1 adds SM120 CUDA-graph-measured
# mid-M Triton split-K plans for hc_up (8192x256), sh_dn (2048x256), upgraded gdn_qkvz/out_proj/
# qsa_qkv/sh_gu at M=32..80, and DFlash2 drafter linears (preserving M=8/16 skinny plans).
_FLAN_R22_MIDM = os.environ.get("FLAN_R22_MIDM", "0")
if _FLAN_R22_MIDM not in ("0", "1"):
    raise ValueError(f"FLAN_R22_MIDM must be 0 or 1, not {_FLAN_R22_MIDM!r}")
if _FLAN_R22_MIDM == "1":
    # Preserve DFlash2 drafter M=8, 16 skinny GEMM plans when drafter uses low_latency_gemm
    _FLAN_SKINNY.update({
        (1280, 2048): {
            8: SkinnyGemmConfig(num_rows=8, block_size=64, outputs_per_block=1, k_unroll=4, vector_width=4, static_k=2048),
            16: SkinnyGemmConfig(num_rows=16, block_size=32, outputs_per_block=1, k_unroll=4, vector_width=8, static_k=2048),
        },
        (2048, 1024): {
            8: SkinnyGemmConfig(num_rows=8, block_size=32, outputs_per_block=2, k_unroll=4, vector_width=4, static_k=1024),
            16: SkinnyGemmConfig(num_rows=16, block_size=32, outputs_per_block=2, k_unroll=1, vector_width=4, static_k=1024),
        },
        (2048, 3072): {
            8: SkinnyGemmConfig(num_rows=8, block_size=128, outputs_per_block=1, k_unroll=1, vector_width=4, static_k=3072),
            16: SkinnyGemmConfig(num_rows=16, block_size=32, outputs_per_block=2, k_unroll=2, vector_width=8, static_k=3072),
        },
        (2048, 10240): {
            8: SkinnyGemmConfig(num_rows=8, block_size=128, outputs_per_block=2, k_unroll=1, vector_width=8, static_k=10240),
            16: SkinnyGemmConfig(num_rows=16, block_size=64, outputs_per_block=4, k_unroll=1, vector_width=8, static_k=10240),
        },
    })
    # Remove CuTe entries beaten by Triton split-K at M=32 (out_proj) and M=80 (sh_gu)
    QWEN4_EXP_SM120_MIDM_GEMM_PLANS.get((2048, 2048), {}).pop(32, None)
    QWEN4_EXP_SM120_MIDM_GEMM_PLANS.get((512, 2048), {}).pop(80, None)
    # Upgrade existing target shapes
    QWEN4_EXP_SM120_MIDM_TRITON_GEMM_PLANS[(2048, 2048)].update({
        32: _FlanTritonSplitK(BM=16, BN=32, BK=128, SPLIT_K=1, num_warps=4, num_stages=4),
        40: _FlanTritonSplitK(BM=32, BN=32, BK=128, SPLIT_K=1, num_warps=4, num_stages=4),
        80: _FlanTritonSplitK(BM=32, BN=128, BK=64, SPLIT_K=2, num_warps=4, num_stages=4),
    })
    for _m in (65, 70, 75, 80):
        QWEN4_EXP_SM120_MIDM_TRITON_GEMM_PLANS[(6144, 2048)][_m] = _FlanTritonSplitK(
            BM=32, BN=128, BK=128, SPLIT_K=1, num_warps=4, num_stages=3
        )
    for _m in (70, 75, 80):
        QWEN4_EXP_SM120_MIDM_TRITON_GEMM_PLANS[(5248, 2048)][_m] = _FlanTritonSplitK(
            BM=64, BN=128, BK=64, SPLIT_K=2, num_warps=4, num_stages=3
        )
    QWEN4_EXP_SM120_MIDM_TRITON_GEMM_PLANS.setdefault((512, 2048), {})[80] = _FlanTritonSplitK(
        BM=16, BN=64, BK=64, SPLIT_K=4, num_warps=4, num_stages=3
    )
    # New target shapes: hc_up (8192x256, x80/step) and shared_expert down (2048x256, x40/step)
    QWEN4_EXP_SM120_MIDM_TRITON_GEMM_PLANS[(8192, 256)] = {
        **{_m: _FlanTritonSplitK(BM=32, BN=128, BK=64, SPLIT_K=1, num_warps=4, num_stages=3)
           for _m in (35, 40, 45, 50, 55, 60)},
        **{_m: _FlanTritonSplitK(BM=32, BN=64, BK=64, SPLIT_K=1, num_warps=8, num_stages=3)
           for _m in (65, 70, 75, 80)},
    }
    QWEN4_EXP_SM120_MIDM_TRITON_GEMM_PLANS[(2048, 256)] = {
        **{_m: _FlanTritonSplitK(BM=16, BN=32, BK=64, SPLIT_K=1, num_warps=4, num_stages=4)
           for _m in (24, 25, 30, 32)},
        **{_m: _FlanTritonSplitK(BM=32, BN=32, BK=64, SPLIT_K=1, num_warps=4, num_stages=4)
           for _m in (35, 40, 45, 50, 55, 60)},
        **{_m: _FlanTritonSplitK(BM=16, BN=64, BK=64, SPLIT_K=1, num_warps=4, num_stages=3)
           for _m in (65, 70, 75, 80)},
    }
    # DFlash2 drafter shapes at M=24..80
    QWEN4_EXP_SM120_MIDM_TRITON_GEMM_PLANS[(2048, 3072)] = {
        **{_m: _FlanTritonSplitK(BM=16, BN=32, BK=128, SPLIT_K=1, num_warps=4, num_stages=4)
           for _m in (24, 25, 30, 32)},
        **{_m: _FlanTritonSplitK(BM=16, BN=64, BK=128, SPLIT_K=1, num_warps=4, num_stages=4)
           for _m in (35, 40, 45, 50, 55, 60)},
        **{_m: _FlanTritonSplitK(BM=32, BN=128, BK=64, SPLIT_K=2, num_warps=4, num_stages=4)
           for _m in (65, 70, 75, 80)},
    }
    QWEN4_EXP_SM120_MIDM_TRITON_GEMM_PLANS[(1280, 2048)] = {
        **{_m: _FlanTritonSplitK(BM=32, BN=32, BK=64, SPLIT_K=4, num_warps=4, num_stages=4)
           for _m in (24, 25, 30, 32)},
        **{_m: _FlanTritonSplitK(BM=32, BN=64, BK=128, SPLIT_K=4, num_warps=4, num_stages=3)
           for _m in (35, 40, 45, 50, 55, 60)},
        **{_m: _FlanTritonSplitK(BM=32, BN=32, BK=128, SPLIT_K=1, num_warps=4, num_stages=4)
           for _m in (65, 70, 75, 80)},
    }
    QWEN4_EXP_SM120_MIDM_TRITON_GEMM_PLANS[(2048, 1024)] = {
        **{_m: _FlanTritonSplitK(BM=16, BN=32, BK=128, SPLIT_K=1, num_warps=4, num_stages=4)
           for _m in (24, 25, 30, 32)},
        **{_m: _FlanTritonSplitK(BM=32, BN=32, BK=64, SPLIT_K=1, num_warps=4, num_stages=4)
           for _m in (35, 40, 45, 50, 55, 60)},
        **{_m: _FlanTritonSplitK(BM=16, BN=64, BK=128, SPLIT_K=1, num_warps=4, num_stages=3)
           for _m in (65, 70, 75, 80)},
    }
    QWEN4_EXP_SM120_MIDM_TRITON_GEMM_PLANS[(2048, 10240)] = {
        _m: _FlanTritonSplitK(BM=32, BN=64, BK=128, SPLIT_K=4, num_warps=4, num_stages=3)
        for _m in (24, 25, 30, 32)
    }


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

_FLAN_VERIFY = os.environ.get("FLAN_MAIN_VERIFY_GEMM", "0")
if _FLAN_VERIFY not in ("0", "1"):
    raise ValueError("FLAN_MAIN_VERIFY_GEMM must be 0 or 1")
_flan_logger = init_logger(__name__)
if _FLAN_VERIFY == "1":
    _flan_logger.info("flan verify GEMM enabled (SM120 TP2)")

def _flan_verify_active() -> bool:
    return (_FLAN_VERIFY == "1"
            and not envs.VLLM_BATCH_INVARIANT
            and current_platform.get_device_capability() == (12, 0)
            and get_tensor_model_parallel_world_size() == 2)


def _qwen4_exp_low_latency_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    plans = QWEN4_EXP_GEMM_PLANS_BY_CAPABILITY.get(
        current_platform.get_device_capability(), {}
    )
    plan = plans.get((weight.shape[0], weight.shape[1]))
    config = None if plan is None else plan.get(x.shape[0])
    if _flan_verify_active():
        shape = (weight.shape[0], weight.shape[1])
        config = _FLAN_SKINNY.get(shape, {}).get(x.shape[0], config)
        if x.shape[0] > 16 or (_FLAN_R24_M8_TRITON == "1" and x.shape[0] >= 8):
            out = _flan_midm_gemm(x, weight)
            if out is None:
                out = _flan_midm_triton_gemm(x, weight)
            if out is not None:
                return out
    if (
        config is not None
        and _runtime_ok(x, weight, config)
        and shape_dynamic_skinny_gemm.is_available()
    ):
        return shape_dynamic_skinny_gemm(x, weight, config)
    # SM120 BF16 TP1 lm_head: at M=17..31 cuBLAS picks an nvjet kernel that takes
    # ~2 ms vs ~0.7 ms (still in cuBLAS 13.10). A 1-D bias routes F.linear through
    # cuBLASLt, which is faster up to M=127 and 3-7% slower from M=128 (cuBLAS 13.4).
    if (
        not envs.VLLM_BATCH_INVARIANT
        and current_platform.get_device_capability() == (12, 0)
        and x.dim() == 2
        and 17 <= x.shape[0] < 128
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.is_cuda
        and weight.is_cuda
        and weight.shape == (248320, 2048)
    ):
        bias = _zero_bias(weight.shape[0], weight.dtype, weight.device)
        return torch.nn.functional.linear(x, weight, bias)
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
    midm_triton: set[_FlanTritonRoute] = set()  # flan overlay (flan/qwen4-35b/tools/make_llgemm_midm_overlay.py)
    for child in module.modules():
        is_linear = (
            isinstance(child, LinearBase)
            and type(child.quant_method) is UnquantizedLinearMethod
        )
        # ModelOpt gives an excluded head UnquantizedLinearMethod.
        is_head = isinstance(child, ParallelLMHead) and type(child.quant_method) in (
            UnquantizedEmbeddingMethod,
            UnquantizedLinearMethod,
        )
        if not (is_linear or is_head):
            continue
        weight = getattr(child, "weight", None)
        if weight is None or weight.dim() != 2:
            continue
        plan = plans.get((weight.shape[0], weight.shape[1]))
        flan_shape = (weight.shape[0], weight.shape[1])
        flan = _flan_verify_active()
        if plan is None and not (flan and (flan_shape in _FLAN_SKINNY
                                  or flan_shape in QWEN4_EXP_SM120_MIDM_GEMM_PLANS
                                  or flan_shape in QWEN4_EXP_SM120_MIDM_TRITON_GEMM_PLANS)):
            continue
        if is_linear:
            child.quant_method = Qwen4ExpLowLatencyLinearMethod()
        else:
            child.quant_method = Qwen4ExpLowLatencyEmbeddingMethod()
        if plan:
            warmup_configs.update(plan.values())
        if flan:
            warmup_configs.update(_FLAN_SKINNY.get(flan_shape, {}).values())
            midm_configs.update(QWEN4_EXP_SM120_MIDM_GEMM_PLANS.get(flan_shape, {}).values())
            tri = QWEN4_EXP_SM120_MIDM_TRITON_GEMM_PLANS.get(flan_shape, {})
            midm_triton.update((*flan_shape, m, c) for m, c in tri.items())

    if warmup_configs:
        shape_dynamic_skinny_gemm.request_warmup_configs(dtype, warmup_configs)
    if midm_configs or midm_triton:  # flan overlay (flan/qwen4-35b/tools/make_llgemm_midm_overlay.py)
        _FLAN_MIDM_WARMUP.request(midm_configs, midm_triton)
