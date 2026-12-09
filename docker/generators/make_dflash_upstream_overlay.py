#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Write flan's dflash-upstream overlay: three upstream vLLM PRs on the DFlash2 drafter's path, ported onto image r13
(the r15 recipe's), each behind its own default-off flag.

    python3 -I make_dflash_upstream_overlay.py <image vllm package dir> [<out dir>, default ../overlay/dflash-upstream]

PRs (diffs read 2026-12-08 from https://github.com/vllm-project/vllm/pull/<N>.diff):
  #72146  open, head 01bd719ed1b8   TRITON_ATTN window segments for multi-query split-K   FLAN_TRITON_WINDOW_SEG=1
  #72422  open, head 63bee3c43e8d   one Triton launch for every draft layer's context K/V  FLAN_DFLASH_BATCH_KV=1
  #71874  merged 2026-12-07 (9141342719b7)   no draft KV slot past max_model_len            FLAN_DFLASH_MAXLEN_FIX=1
Each flag is read once, at import of its module: unset, empty or 0 is off, 1 is on, any other value raises there.

Inputs (sha256-pinned): the image's v1/attention/ops/triton_unified_attention.py, v1/attention/ops/
triton_attention_helpers.py and model_executor/models/qwen3_dflash.py (vLLM 0.1.dev26393+gf247de72b; no recipe stage
copies them, asserted on recipe/Dockerfile), and recipe/overlay/r7/speculator.py (the last stage that copies
dflash/speculator.py, asserted: r13 serves r7's file). Writes, at vllm-relative paths under <out>, plus SOURCES.sha256:

  v1/attention/ops/triton_attention_helpers.py    #72146  split_k_segment_layout takes the window span as a run-time
                                                          int (was the SLIDING_WINDOW constexpr)
  v1/attention/ops/triton_unified_attention.py    #72146  both kernels take window_segm_span (unspecialized int32);
                                                          the launcher lays the 3D segments over the window of every
                                                          query block up to MAX_3D_QUERY_LEN rows when the flag is on
  v1/attention/ops/batched_kv_cache.py            #72422  new: the PR's module verbatim (sha256-pinned) + 1 marker line
  model_executor/models/qwen3_dflash.py           #72422  DFlashQwen3Model.precompute_and_store_context_kv (DFlash2's
                                                          drafter inherits it) tries the one-launch write first
  v1/worker/gpu/spec_decode/dflash/speculator.py  #71874  _prepare_dflash_inputs_kernel: a query row at a position
                                                          >= max_model_len gets PAD_SLOT_ID (constexpr FLAN_MAXLEN_FIX)

Flag off, every decision is r13's:
  #72146  window segments still only at max_seqlen_q == 1, and window_segm_span then equals the SLIDING_WINDOW the
          image passed, so base_tile (the only use) is the same integer. The kernels' source changes (one run-time
          argument), so Triton compiles them once into the cache; nothing in r15 runs TRITON_ATTN unless an arm puts the
          drafter there ("attention_backend": "TRITON_ATTN" in the speculative config).
  #72422  the guarded block is skipped: the per-layer do_kv_cache_update loop runs as in the image.
  #71874  FLAN_MAXLEN_FIX=False is a constexpr: the compiled kernel is the image's.
Flag on:
  #72146  the drafter's 5- and 8-row query blocks split only the last sliding_window + max_seqlen_q - 1 keys into
          segments (every key any row of the block attends). Same keys and masks, a different fp32 split-K partition:
          not bitwise against the whole-sequence split, rounding only; drafter-side, the target verifies every token.
  #72422  bitwise: the same bf16 values land in the same slots (PAD slots skipped), one launch instead of one per
          layer. Only native float16/bfloat16 caches on FLASH_ATTN/FLASHINFER, unsharded, decoder; anything else
          (TRITON_ATTN included) returns False and keeps the per-layer writes. The first call of each outcome logs it.
  #71874  bitwise below the context limit. On flan the draft KV block is 2,240 tokens and 262,144 % 2,240 = 64, so the
          query rows past the limit (up to 8) land on slots 64-71 of the last block (positions >= max_model_len, unread):
          the fix is latent here; it bites when max_model_len is a multiple of the block size.
"""
import hashlib
import os
import re
import sys

MARK = "flan overlay (flan/qwen4-35b/tools/make_dflash_upstream_overlay.py, vllm#{})"
M46, M22, M74 = MARK.format(72146), MARK.format(72422), MARK.format(71874)
HELPERS = "v1/attention/ops/triton_attention_helpers.py"
UNIFIED = "v1/attention/ops/triton_unified_attention.py"
BATCHED = "v1/attention/ops/batched_kv_cache.py"
DFLASH = "model_executor/models/qwen3_dflash.py"
SPEC = "v1/worker/gpu/spec_decode/dflash/speculator.py"
IMAGE = {  # vLLM 0.1.dev26393+gf247de72b, the recipe's base image
    HELPERS: "329a61710b3397b4a94f6d9c3336251642effb692718e02771aef3154fd1ebcb",
    UNIFIED: "804f6414999a40053af64ed1a04113db97e1452b8c0b600d4c0067b83d4bbf8f",
    DFLASH: "f772e476f12f1c43ed3894c8519bf3aafc718b7c297c59330d743a080ffbc91c",
}
R7 = {SPEC: "98b7c6caf0c20abfcefb89c790e758347d1ebab641bb27dd2c60f5a83f3a32dc"}  # recipe/overlay/r7/speculator.py
PR72422_SHA = "adf1c23f82b410f163c1a13fb43d25decd3c744d40294c6cf741476617aa5f0c"  # vllm/v1/attention/ops/batched_kv_cache.py


def flag_block(var, env, mark, what):
    """Module-level parse of one flag: off unless exactly 1; anything but unset/empty/0/1 raises at import."""
    return (
        f"# {mark}:\n# {what}\n"
        f'{var} = os.environ.get("{env}", "").strip()\n'
        f'if {var} not in ("", "0", "1"):\n'
        f'    raise ValueError(f"{env}={{{var}!r}}: expected 1, 0 or unset")\n'
        f'{var} = {var} == "1"\n'
    )


EDITS = {
    HELPERS: [
        ("    NUM_SEGMENTS: tl.constexpr,\n    SLIDING_WINDOW: tl.constexpr,\n    TILE_SIZE: tl.constexpr,\n",
         "    NUM_SEGMENTS: tl.constexpr,\n"
         f"    # {M46}: the span\n"
         "    # (sliding_window + max_seqlen_q - 1) as a run-time int, no longer the SLIDING_WINDOW constexpr.\n"
         "    window_span,\n"
         "    TILE_SIZE: tl.constexpr,\n"),
        ("    sliding window of a single decode query at position `seq_len - 1` (as\n"
         "    pruned by `compute_tile_loop_bounds`). Shared by\n"
         "    `kernel_unified_attention` and `reduce_segments`, which must agree on\n"
         "    the layout.\n",
         "    last `window_span` tokens (`sliding_window + max_seqlen_q - 1`, matching\n"
         "    the union of query windows pruned by `compute_tile_loop_bounds`). Shared\n"
         "    by `kernel_unified_attention` and `reduce_segments`, which must agree on\n"
         f"    the layout. {M46}\n"),
        ("        base_tile = tl.maximum(seq_len - SLIDING_WINDOW, 0) // TILE_SIZE\n",
         f"        # {M46}\n"
         "        base_tile = tl.maximum(seq_len - window_span, 0) // TILE_SIZE\n"),
    ],
    UNIFIED: [
        ("import math\nfrom typing import Any\n", f"import math\nimport os  # {M46}\nfrom typing import Any\n"),
        ("# Longest per-request query (e.g. 1 + num_speculative_tokens) run by split-K.\nMAX_3D_QUERY_LEN = 8\n",
         "# Longest per-request query (e.g. 1 + num_speculative_tokens) run by split-K.\nMAX_3D_QUERY_LEN = 8\n"
         + flag_block(
             "_FLAN_TRITON_WINDOW_SEG", "FLAN_TRITON_WINDOW_SEG", M46,
             "FLAN_TRITON_WINDOW_SEG=1 lays the 3D segments over the window span of multi-query batches too\n"
             "# (max_seqlen_q <= MAX_3D_QUERY_LEN: the DFlash2 drafter's 5 or 8 query rows), not only over one-token\n"
             "# decode. Unset, empty or 0: window segments at max_seqlen_q == 1 only, as in the image.")),
        ("@triton.jit\ndef kernel_unified_attention(\n",
         f'@triton.jit(do_not_specialize=["window_segm_span"])  # {M46}\n'
         "def kernel_unified_attention(\n"),
        ("    # ``reduce_segments`` must be launched with the same value.\n"
         "    WINDOW_SEGMENTS: tl.constexpr = False,\n",
         "    # ``reduce_segments`` must be launched with the same ``WINDOW_SEGMENTS``\n"
         "    # and ``window_segm_span``. Passed as a runtime int (unspecialized) so\n"
         "    # varying ``max_seqlen_q`` in 1..MAX_3D_QUERY_LEN shares one compiled\n"
         "    # kernel; per-query masking still uses ``SLIDING_WINDOW``.\n"
         f"    # {M46}\n"
         "    WINDOW_SEGMENTS: tl.constexpr = False,\n"
         "    window_segm_span: tl.int32 = 0,\n"),
        ("        segm_base_tile, tiles_per_segment, num_active_segments = split_k_segment_layout(\n"
         "            seq_len, NUM_SEGMENTS_PER_SEQ, SLIDING_WINDOW, TILE_SIZE, WINDOW_SEGMENTS\n"
         "        )\n",
         f"        # {M46}\n"
         "        segm_base_tile, tiles_per_segment, num_active_segments = split_k_segment_layout(\n"
         "            seq_len,\n"
         "            NUM_SEGMENTS_PER_SEQ,\n"
         "            window_segm_span,\n"
         "            TILE_SIZE,\n"
         "            WINDOW_SEGMENTS,\n"
         "        )\n"),
        ("@triton.jit\ndef reduce_segments(\n",
         f'@triton.jit(do_not_specialize=["window_segm_span"])  # {M46}\n'
         "def reduce_segments(\n"),
        ("    # Must match the WINDOW_SEGMENTS / SLIDING_WINDOW the segments were\n"
         "    # produced with (see kernel_unified_attention).\n"
         "    WINDOW_SEGMENTS: tl.constexpr = False,\n"
         "    SLIDING_WINDOW: tl.constexpr = 0,\n",
         "    # Must match the WINDOW_SEGMENTS / window_segm_span the segments were\n"
         f"    # produced with (see kernel_unified_attention). {M46}\n"
         "    WINDOW_SEGMENTS: tl.constexpr = False,\n"
         "    window_segm_span: tl.int32 = 0,\n"),
        ("    _, _, act_num_segments = split_k_segment_layout(\n"
         "        seq_len, NUM_SEGMENTS_PER_SEQ, SLIDING_WINDOW, TILE_SIZE, WINDOW_SEGMENTS\n"
         "    )\n",
         f"    # {M46}\n"
         "    _, _, act_num_segments = split_k_segment_layout(\n"
         "        seq_len, NUM_SEGMENTS_PER_SEQ, window_segm_span, TILE_SIZE, WINDOW_SEGMENTS\n"
         "    )\n"),
        ("    # With a sliding window, splitting the whole sequence into segments leaves\n"
         "    # most of them outside the window once seq_len exceeds it. For a plain\n"
         "    # causal window and one query token per sequence (what\n"
         "    # split_k_segment_layout assumes), split only the window's tiles\n"
         "    # instead. Every other case keeps the whole-sequence split.\n"
         "    window_segments = (\n"
         "        use_3d\n"
         "        and window_aware_segments\n"
         "        and max_seqlen_q == 1\n",
         "    # With a sliding window, splitting the whole sequence into segments leaves\n"
         "    # most of them outside the window once seq_len exceeds it. For a plain\n"
         "    # causal window on the 3D split-K path (single-token decode or multi-query\n"
         "    # spec-decode verify with max_seqlen_q <= MAX_3D_QUERY_LEN), split only the\n"
         "    # union of the query block's window tiles instead. Every other case keeps\n"
         "    # the whole-sequence split.\n"
         f"    # {M46}: multi-query only with\n"
         "    # FLAN_TRITON_WINDOW_SEG=1; off, one-token decode only, as in the image.\n"
         "    window_segments = (\n"
         "        use_3d\n"
         "        and window_aware_segments\n"
         f"        and (  # {M46}\n"
         "            max_seqlen_q <= MAX_3D_QUERY_LEN\n"
         "            if _FLAN_TRITON_WINDOW_SEG\n"
         "            else max_seqlen_q == 1\n"
         "        )\n"),
        ("        and not use_mm_prefix\n"
         "        and not use_rswa\n"
         "    )\n\n"
         "    # The kernel signature is the same for 2D and 3D",
         "        and not use_mm_prefix\n"
         "        and not use_rswa\n"
         "    )\n"
         f"    # {M46}\n"
         "    window_segm_span = sliding_window_val + max_seqlen_q - 1 if window_segments else 0\n\n"
         "    # The kernel signature is the same for 2D and 3D"),
        ("        WINDOW_SEGMENTS=window_segments,\n        v_cache_delta=v_cache_delta,\n",
         "        WINDOW_SEGMENTS=window_segments,\n"
         f"        window_segm_span=window_segm_span,  # {M46}\n"
         "        v_cache_delta=v_cache_delta,\n"),
        ("            WINDOW_SEGMENTS=window_segments,\n"
         "            SLIDING_WINDOW=sliding_window_val if window_segments else 0,\n",
         "            WINDOW_SEGMENTS=window_segments,\n"
         f"            window_segm_span=window_segm_span,  # {M46}\n"),
    ],
    DFLASH: [
        ("import io\nfrom collections.abc import Iterable\n",
         f"import io\nimport os  # {M22}\nfrom collections.abc import Iterable\n"),
        ("logger = init_logger(__name__)\n",
         "logger = init_logger(__name__)\n\n"
         + flag_block(
             "_FLAN_DFLASH_BATCH_KV", "FLAN_DFLASH_BATCH_KV", M22,
             "FLAN_DFLASH_BATCH_KV=1 writes every draft layer's context K/V in one Triton launch\n"
             "# (v1/attention/ops/batched_kv_cache.py) when the caches allow it. Unset, empty or 0: one write per layer.")
         + "_FLAN_BATCH_KV_SEEN: set[bool] = set()\n\n\n"
         "def _flan_batch_kv_report(batched: bool, num_layers: int) -> None:\n"
         f'    """{M22}: log the first\n'
         '    batched and the first per-layer context K/V write under FLAN_DFLASH_BATCH_KV=1."""\n'
         "    if batched in _FLAN_BATCH_KV_SEEN:\n"
         "        return\n"
         "    _FLAN_BATCH_KV_SEEN.add(batched)\n"
         "    if batched:\n"
         '        logger.info("flan batched context K/V (vllm#72422): one launch for %d draft layers", num_layers)\n'
         "    else:\n"
         "        logger.info(\n"
         '            "flan batched context K/V (vllm#72422): unsupported cache or backend, one write per layer"\n'
         "        )\n"),
        ("        # --- Per-layer cache insert ---\n"
         "        all_k_final = all_k_normed.view(L, num_ctx, nkv, hd)\n"
         "        per_layer = isinstance(context_slot_mapping, (list, tuple))\n",
         "        # --- Per-layer cache insert ---\n"
         "        all_k_final = all_k_normed.view(L, num_ctx, nkv, hd)\n"
         f"        # {M22}: with\n"
         "        # FLAN_DFLASH_BATCH_KV=1, one launch writes native FP16/BF16 FLASH_ATTN/FLASHINFER caches of every layer;\n"
         "        # any other configuration returns False and keeps the per-layer writes below.\n"
         "        if _FLAN_DFLASH_BATCH_KV and current_platform.is_cuda():\n"
         "            from vllm.v1.attention.ops.batched_kv_cache import (\n"
         "                try_batched_kv_cache_update,\n"
         "            )\n\n"
         "            batched = try_batched_kv_cache_update(\n"
         "                self._attn_layers, all_k_final, all_v, context_slot_mapping\n"
         "            )\n"
         "            _flan_batch_kv_report(batched, L)\n"
         "            if batched:\n"
         "                return\n"
         "        per_layer = isinstance(context_slot_mapping, (list, tuple))\n"),
    ],
    SPEC: [
        ("import copy\nfrom typing import Any\n", f"import copy\nimport os  # {M74}\nfrom typing import Any\n"),
        ("logger = init_logger(__name__)\n\n\nclass DFlashSpeculator(DraftModelSpeculator):\n",
         "logger = init_logger(__name__)\n\n"
         + flag_block(
             "_FLAN_DFLASH_MAXLEN_FIX", "FLAN_DFLASH_MAXLEN_FIX", M74,
             "FLAN_DFLASH_MAXLEN_FIX=1 gives a draft query row past the context limit no KV slot. Unset, empty or\n"
             "# 0: the image's kernel (its constexpr FLAN_MAXLEN_FIX stays False).")
         + "\n\nclass DFlashSpeculator(DraftModelSpeculator):\n"),
        ("    BLOCK_SIZE: tl.constexpr,\n"
         "    NUM_PAD_PROGRAMS: tl.constexpr,\n"
         "):\n"
         "    req_idx = tl.program_id(0)\n",
         "    BLOCK_SIZE: tl.constexpr,\n"
         "    NUM_PAD_PROGRAMS: tl.constexpr,\n"
         f"    FLAN_MAXLEN_FIX: tl.constexpr = False,  # {M74}\n"
         "):\n"
         "    req_idx = tl.program_id(0)\n"),
        ("    q_resident = is_query & (q_block_id != 0)\n",
         "    q_resident = is_query & (q_block_id != 0)\n"
         "    if FLAN_MAXLEN_FIX:\n"
         f"        # {M74}: neither is a\n"
         "        # position past the context limit: its clamped block lookup would land on the slot of an earlier\n"
         "        # position.\n"
         "        q_resident = q_resident & (query_pos < max_model_len)\n"),
        ("        BLOCK_SIZE=BLOCK_SIZE,\n        NUM_PAD_PROGRAMS=_NUM_PAD_PROGRAMS,\n    )\n",
         "        BLOCK_SIZE=BLOCK_SIZE,\n"
         "        NUM_PAD_PROGRAMS=_NUM_PAD_PROGRAMS,\n"
         f"        FLAN_MAXLEN_FIX=_FLAN_DFLASH_MAXLEN_FIX,  # {M74}\n"
         "    )\n"),
    ],
}

# vllm/v1/attention/ops/batched_kv_cache.py as vllm#72422 adds it (head 63bee3c43e8d), verbatim.
PR72422_BATCHED_KV_CACHE = '''# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import TYPE_CHECKING

import torch

from vllm.triton_utils import tl, triton
from vllm.v1.attention.backend import AttentionType

if TYPE_CHECKING:
    from vllm.model_executor.layers.attention import Attention


@triton.jit(
    do_not_specialize=["num_tokens", "key_layer_stride", "value_layer_stride"],
    do_not_specialize_on_alignment=["slots"],
)
def _batched_kv_cache_kernel(
    key,
    value,
    caches,
    slots,
    num_tokens,
    key_layer_stride: tl.int64,
    value_layer_stride: tl.int64,
    key_token_stride: tl.int64,
    value_token_stride: tl.int64,
    key_head_stride: tl.constexpr,
    value_head_stride: tl.constexpr,
    cache_strides: tl.constexpr,
    block_sizes: tl.constexpr,
    layer_ids: tl.constexpr,
    num_heads: tl.constexpr,
    head_size: tl.constexpr,
    BLOCK_T: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    layer = tl.program_id(2)
    cache_address = tl.cast(caches[0], tl.int64)
    slot_address = tl.cast(slots[0], tl.int64)
    source_layer = tl.full((), layer_ids[0], tl.int64)
    block_size = tl.full((), block_sizes[0], tl.int64)
    block_stride = tl.full((), cache_strides[0][0], tl.int64)
    head_stride = tl.full((), cache_strides[0][1], tl.int64)
    token_stride = tl.full((), cache_strides[0][2], tl.int64)
    for i in tl.static_range(1, len(caches)):
        selected = layer == i
        cache_address = tl.where(selected, tl.cast(caches[i], tl.int64), cache_address)
        slot_address = tl.where(selected, tl.cast(slots[i], tl.int64), slot_address)
        source_layer = tl.where(selected, layer_ids[i], source_layer)
        block_size = tl.where(selected, block_sizes[i], block_size)
        block_stride = tl.where(selected, cache_strides[i][0], block_stride)
        head_stride = tl.where(selected, cache_strides[i][1], head_stride)
        token_stride = tl.where(selected, cache_strides[i][2], token_stride)
    cache = tl.cast(cache_address, caches[0].dtype)
    mapping = tl.cast(slot_address, slots[0].dtype)
    token = tl.program_id(0).to(tl.int64) * BLOCK_T + tl.arange(0, BLOCK_T)
    slot = tl.load(mapping + token, token < num_tokens, -1).to(tl.int64)
    dim = tl.program_id(1) * BLOCK_D + tl.arange(0, BLOCK_D)
    head, col = dim // head_size, dim % head_size
    mask = (token[:, None] < num_tokens) & (slot[:, None] >= 0)
    mask &= dim[None, :] < num_heads * head_size
    key_offset = (
        source_layer * key_layer_stride
        + token[:, None] * key_token_stride
        + head[None, :] * key_head_stride
        + col[None, :]
    )
    value_offset = (
        source_layer * value_layer_stride
        + token[:, None] * value_token_stride
        + head[None, :] * value_head_stride
        + col[None, :]
    )
    destination = (
        slot[:, None] // block_size * block_stride
        + slot[:, None] % block_size * token_stride
        + head[None, :] * head_stride
        + col[None, :]
    )
    k = tl.load(key + key_offset, mask, 0)
    v = tl.load(value + value_offset, mask, 0)
    tl.store(cache + destination, k, mask)
    tl.store(cache + destination + head_size, v, mask)


def try_batched_kv_cache_update(
    attn_layers: list["Attention"],
    key: torch.Tensor,
    value: torch.Tensor,
    slot_mapping: torch.Tensor | list[torch.Tensor | None],
) -> bool:
    """Scatter native context K/V for FlashAttention/FlashInfer draft layers.

    Cache and mapping pointers are kernel arguments, so rebinding needs no
    device pointer tables or host-to-device copies during graph capture.
    Unsupported configurations return False for the backend's cache writer.
    """
    shape = key.shape
    key_strides, value_strides = key.stride(), value.stride()
    if (
        not key.is_cuda
        or key.dtype not in (torch.float16, torch.bfloat16)
        or shape != value.shape
        or key.dtype != value.dtype
        or key.device != value.device
        or len(shape) != 4
        or key_strides[-1] != 1
        or value_strides[-1] != 1
        or shape[0] != len(attn_layers)
    ):
        return False
    mappings = (
        slot_mapping
        if isinstance(slot_mapping, (list, tuple))
        else [slot_mapping] * len(attn_layers)
    )
    if len(mappings) != len(attn_layers):
        return False
    layers, caches, slots = [], [], []
    cache_strides, block_sizes = [], []
    _, num_tokens, num_heads, head_size = shape
    for i, (attn, mapping) in enumerate(zip(attn_layers, mappings)):
        if mapping is None:
            continue
        cache = attn.kv_cache
        cache_shape, strides = cache.shape, cache.stride()
        if (
            attn.attn_backend.get_name() not in ("FLASH_ATTN", "FLASHINFER")
            or attn.attn_type
            not in (AttentionType.DECODER, AttentionType.ENCODER_DECODER)
            or attn.kv_cache_dtype not in ("auto", "float16", "bfloat16")
            or attn.kv_sharing_target_layer_name is not None
            or getattr(attn.impl, "dcp_world_size", 1) != 1
            or len(cache_shape) != 4
            or cache_shape[1] != num_heads
            or cache_shape[3] != 2 * head_size
            or strides[-1] != 1
            or cache.dtype != key.dtype
            or cache.device != key.device
            or mapping.shape != (num_tokens,)
            or mapping.stride(0) != 1
            or mapping.dtype != torch.int64
            or mapping.device != key.device
        ):
            return False
        layers.append(i)
        caches.append(cache)
        slots.append(mapping)
        cache_strides.append(strides)
        block_sizes.append(cache_shape[2])
    if not layers or num_tokens == 0:
        return True
    block_d = min(256, triton.next_power_of_2(num_heads * head_size))
    _batched_kv_cache_kernel[
        (
            triton.cdiv(num_tokens, 4),
            triton.cdiv(num_heads * head_size, block_d),
            len(layers),
        )
    ](
        key,
        value,
        tuple(caches),
        tuple(slots),
        num_tokens,
        key_strides[0],
        value_strides[0],
        key_strides[1],
        value_strides[1],
        key_strides[2],
        value_strides[2],
        tuple(cache_strides),
        tuple(block_sizes),
        tuple(layers),
        num_heads,
        head_size,
        4,
        block_d,
        num_warps=4,
    )
    return True
'''


def sha(b):
    return hashlib.sha256(b).hexdigest()


def check_recipe(dockerfile):
    """No recipe stage copies the image inputs; recipe/overlay/r7 is the last stage to copy the speculator."""
    targets = re.findall(r"^COPY\s+(\S+)\s+\$\{V\}/(\S+)", open(dockerfile).read(), re.M)
    for src, dst in targets:
        assert dst not in IMAGE, f"{dockerfile}: a stage copies {dst} ({src}); pin that file instead of the image's"
    spec = [src for src, dst in targets if dst == SPEC]
    assert spec and spec[-1] == "overlay/r7/speculator.py", f"{dockerfile}: last speculator.py COPY is {spec[-1:]}"


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    image = sys.argv[1]
    q = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    out = sys.argv[2] if len(sys.argv) == 3 else os.path.join(q, "overlay", "dflash-upstream")
    check_recipe(os.path.join(q, "recipe", "Dockerfile"))
    sources = []
    for rel, want in list(IMAGE.items()) + list(R7.items()):
        path = os.path.join(image, rel) if rel in IMAGE else os.path.join(q, "recipe", "overlay", "r7", "speculator.py")
        raw = open(path, "rb").read()
        assert sha(raw) == want, f"{path}: sha256 {sha(raw)}, expected {want}"
        text = raw.decode()
        assert "make_dflash_upstream_overlay.py" not in text, f"{path}: already patched"
        for old, new in EDITS[rel]:
            assert text.count(old) == 1, f"{rel}: anchor found {text.count(old)} times: {old[:70]!r}"
            text = text.replace(old, new)
        compile(text, rel, "exec")
        dst = os.path.join(out, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        open(dst, "w").write(text)
        sources.append(f"{want}  {'image' if rel in IMAGE else 'r7'}/{rel}\n")
        print(f"wrote {dst} ({len(EDITS[rel])} edits)")
    assert sha(PR72422_BATCHED_KV_CACHE.encode()) == PR72422_SHA, "the embedded vllm#72422 module changed"
    head, _, body = PR72422_BATCHED_KV_CACHE.partition("\n\n")
    text = f"{head}\n# {M22}: a new module, absent\n# from the image; the PR's file verbatim but for this comment.\n\n{body}"
    compile(text, BATCHED, "exec")
    dst = os.path.join(out, BATCHED)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    open(dst, "w").write(text)
    sources.append(f"{PR72422_SHA}  vllm#72422/{BATCHED}\n")
    print(f"wrote {dst} (new)")
    open(os.path.join(out, "SOURCES.sha256"), "w").write("".join(sources))


if __name__ == "__main__":
    main()
