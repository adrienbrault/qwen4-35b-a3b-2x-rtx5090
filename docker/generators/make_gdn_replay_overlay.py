#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Write flan's gdn-replay overlay: Qwen4's Gated-DeltaNet spec-decode steps store one fp32 state per request instead
of one per drafted token, and the next step replays the accepted tokens.

    python3 -I make_gdn_replay_overlay.py <image vllm package dir> [<out dir>, default ./gdn-replay]

Design decisions: a marker in the log, an eager window around Mamba block boundaries, one decider per step, and a
canary mode. The author's microbenchmark (results under bench/results/, qwen4-gdn-replay-v2 and -v2b) imports KERNEL
from this file. Writes, under <out dir> (docker/overlay/r8/ holds the same three files flat):
  * third_party/flash_linear_attention/ops/fused_gdn_decode_post_conv_replay.py: new (KERNEL below). The lazy kernel
    starts from the image's Triton port of the fused op (fused_gdn_decode_post_conv_mtp.py :24-99, statement for
    statement; its gated-RMSNorm epilogue kernel is imported, not copied; per-size tiles from FLAN_GDN_REPLAY_TILES;
    a log private to each 8-row sub-tile, so no program reads rows another one writes), plus `materialize_all` and
    its layer registry.
  * model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py: with FLAN_GDN_REPLAY=lo-hi, a pure spec-decode step of
    lo..hi requests (attn_metadata.num_spec_decodes: the captured count under a CUDA graph) runs the lazy kernel;
    in every other forward that reaches upstream's fused op or its generic Triton spec path, the first registered
    GDN layer materializes every layer's lazy rows first (materialize_all: one launch for all KV-cache groups).
  * v1/attention/backends/gdn_attn.py: needed, because nothing on the spec path carries a row's position: a pure
    spec-decode build also fills the ReplaySSM fields replayssm_seq_lens_d (m.seq_lens, the runner's persistent
    buffer) and replayssm_align_block_size (this Mamba group's spec block size, 2,240 here, not cache_config's 16).
    Their only reader, _replayssm_decode, runs under use_replayssm, which refuses speculative decoding.
  * SOURCES.sha256: the three inputs.
FLAN_GDN_REPLAY unset or empty: no edit changes a branch and the new module is not imported. Each input must hash to
the image file read for this design (SOURCES); each edit is asserted against it and carries a flan marker.
"""
import hashlib
import os
import sys

MARK = "flan overlay (flan/qwen4-35b/tools/make_gdn_replay_overlay.py)"
KERNEL_REL = "third_party/flash_linear_attention/ops/fused_gdn_decode_post_conv_replay.py"
LAYER_REL = "model_executor/layers/mamba/gdn/qwen_gdn_linear_attn.py"
BUILDER_REL = "v1/attention/backends/gdn_attn.py"
PORT_REL = "third_party/flash_linear_attention/ops/fused_gdn_decode_post_conv_mtp.py"
SOURCES = {  # vLLM 0.1.dev26393+gf247de72b, the qwen4 image 63a160da (r4-r6 leave these files alone)
    LAYER_REL: "5aab050494a828908c24b2da186a29ab8dbd7d721fdbc2f185dad0d036a99c9e",
    BUILDER_REL: "308613a7817329218665a7a46a100e0c5df4fa8a6e50707d723566ea18223e25",
    PORT_REL: "a0eea46a16487e6534171ddb2af738c0c49b898e76a4274686cebec75131b2a0",
}

KERNEL = r'''# SPDX-License-Identifier: Apache-2.0
# flan overlay (flan/qwen4-35b/tools/make_gdn_replay_overlay.py): a new file.
"""Lazy-state GDN spec decode, from the Triton port fused_gdn_decode_post_conv_mtp.py.

Upstream stores the fp32 state after every token t of a spec-decode step in block-table
column t, so the next step can start from column a - 1 (a = num_accepted_tokens). A lazy
row stores only the state after token 0 (column 0, as upstream) and logs each later
token's update terms (decay g, k_hat as the bf16 key and its rsqrt scale r, d) in its
column-1 slot, inside the state bytes of the 8 value rows (a sub-tile) they update; the
next step replays the a - 1 accepted entries from column 0 before its own tokens, when
a >= 2 and the sub-tile carries the marker.

Bit for bit: every path updates with S = S * g, then S = fma(d, k_hat, S) (tl.fma: the
contraction NVPTX gives the port's `b_h += b_v[:, None] * b_k[None, :]`), on the same
fp32 values, so a replayed state is the state the same kernel forced eager stores, and
materialize stores it too, whatever the tile or the compiler does around those two
operations (no reduction touches a replay).

A row runs eager (every column written as upstream) when a Mamba block boundary lies in
[P - W, P + 2W] (P = seq_len - T, W = table width): only after such a step can the
align-mode pre-copy or post-copy read a column >= 1. Also eager: force_eager, or a NULL
column 0 or 1. MARKER is a signalling-NaN bit pattern, read and written as int32: IEEE
arithmetic only produces quiet NaNs, so no state the engine computes or copies carries
it, and a >= 2 means the request's previous step ran >= 2 tokens on these blocks, which
rewrote that word on every path (marker, column-1 state, or materialize's clear).

Sub-tile layout (floats from its first row): head (marker) at 0, g[8] at 8, r[8] at 16,
d[8][8] at 24, the bf16 key k[8][128] at 128 (rows 0..4). Every tile is whole sub-tiles
and keeps its own copy of g, r and k in each, so a program reads and writes only rows it
owns: tiles of 8 or 16 rows never race another program of the same 32 rows, whatever the
tile of the step that wrote the log. k_hat = k * r, as the token loop computes it.

FLAN_GDN_REPLAY_TILES="N=BV/warps/stages,...": the lazy kernel's tile for N running
requests and up (the bench's sweep); below the smallest N, or unset: the port's rule.
materialize_all: the first registered layer replays every registered layer's lazy rows,
all GDN KV-cache groups in one launch; the layer runs it before upstream's kernels.
FLAN_GDN_REPLAY_CANARY=1: a lazy row also fills the rest of its column-1 slot and its
columns 2..T-1 (blocks upstream writes in that step) with NaN.
"""

import os
import re

import torch

from vllm.third_party.flash_linear_attention.ops.fused_gdn_decode_post_conv_mtp import (
    _gdn_mtp_gated_rmsnorm_kernel,
)
from vllm.triton_utils import tl, triton
from vllm.utils.platform_utils import num_compute_units

MAX_WIDTH = 9  # columns = 1 + drafted tokens: 8 log entries per sub-tile
MAX_GROUPS = 8  # GDN KV-cache groups (block tables) one materialize_all launch serves
_SUB = tl.constexpr(8)  # value rows per log sub-tile, the smallest tile
_G = tl.constexpr(8)  # sub-tile offsets (floats) of g[8], r[8], d[8][8], bf16 k[8][128]
_R = tl.constexpr(16)
_D = tl.constexpr(24)
_KB = tl.constexpr(128)
_LOG_ROWS = tl.constexpr(5)  # sub-tile rows the log reaches: (128 + 8 * 64) / 128
_MARKER = tl.constexpr(0x7F9F1A2E)  # exponent all ones, quiet bit clear: signalling NaN


def _range(value):
    if not value:
        return None
    m = re.fullmatch(r"([0-9]+)-([0-9]+)", value)
    if m is None or not 1 <= int(m[1]) <= int(m[2]):
        raise ValueError(
            "FLAN_GDN_REPLAY must be empty or lo-hi running requests "
            f"(1 <= lo <= hi), not {value!r}"
        )
    return int(m[1]), int(m[2])


def _tiles(value):
    tiles = {}
    for item in filter(None, value.split(",")):
        m = re.fullmatch(r"([0-9]+)=(8|16|32|64|128)/(1|2|4|8|16)/([1-4])", item)
        if m is None or int(m[1]) < 1:
            raise ValueError(
                f"FLAN_GDN_REPLAY_TILES items are N=BV/warps/stages, not {item!r}"
            )
        tiles[int(m[1])] = (int(m[2]), int(m[3]), int(m[4]))
    return tiles


RANGE = _range(os.environ.get("FLAN_GDN_REPLAY", ""))
TILES = _tiles(os.environ.get("FLAN_GDN_REPLAY_TILES", ""))
_CANARY_FLAG = os.environ.get("FLAN_GDN_REPLAY_CANARY", "")
if _CANARY_FLAG not in ("", "0", "1"):
    raise ValueError(f"FLAN_GDN_REPLAY_CANARY must be 0 or 1, not {_CANARY_FLAG!r}")
CANARY = _CANARY_FLAG == "1"


def unsupported_reason(state_dtype, head_k_dim, head_v_dim, width):
    if state_dtype != torch.float32:
        return f"state dtype {state_dtype}: fp32 only"
    if head_k_dim != 128 or head_v_dim != 128:
        return f"K = {head_k_dim}, V = {head_v_dim}: 128 only"
    if not 2 <= width <= MAX_WIDTH:
        return f"block-table width {width}: 2..{MAX_WIDTH} only"
    return None


def takes(num_requests):
    return RANGE is not None and RANGE[0] <= num_requests <= RANGE[1]


@triton.jit
def _replay(state, stride_state_slot, start, p_log, s0, o_d, n_rep, p_state,
            BV: tl.constexpr, K: tl.constexpr):
    """State slot `start`, then the logged tokens 0 .. n_rep - 1 (sub-tile s0's g, r, k)."""
    o_k = tl.arange(0, K)
    b_h = tl.load(state + start * stride_state_slot + p_state).to(tl.float32)
    for e in range(n_rep):
        p_k = (p_log + s0 + _KB + e * (K // 2)).to(tl.pointer_type(tl.bfloat16))
        b_k = tl.load(p_k + o_k).to(tl.float32) * tl.load(p_log + s0 + _R + e)
        decay = tl.load(p_log + s0 + _G + e)
        b_d = tl.load(p_log + o_d + e * _SUB)
        b_h *= decay
        b_h = tl.fma(
            tl.broadcast_to(b_d[:, None], (BV, K)),
            tl.broadcast_to(b_k[None, :], (BV, K)),
            b_h,
        )
    return b_h


@triton.jit(do_not_specialize=["block_size", "force_eager", "canary"])
def _gdn_replay_kernel(
    mixed_qkv, b, a, A_log, dt_bias, state, state_indices, cu_seqlens,
    num_accepted_tokens, seq_lens, out, sum_sq,
    stride_qkv_row, stride_b_row, stride_a_row, stride_state_slot,
    stride_indices_row, num_indices_per_row, scale, block_size, force_eager, canary,
    H: tl.constexpr, HV: tl.constexpr, K: tl.constexpr, V: tl.constexpr,
    BV: tl.constexpr,
):
    i_v, i_n, i_hv = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    NV: tl.constexpr = V // BV
    i_h = i_hv // (HV // H)
    bos = tl.load(cu_seqlens + i_n).to(tl.int64)
    num_tokens = tl.load(cu_seqlens + i_n + 1).to(tl.int64) - bos
    if num_tokens <= 0:
        return

    o_k = tl.arange(0, K)
    o_v = i_v * BV + tl.arange(0, BV)
    p_out = out + (bos * HV + i_hv) * V + o_v
    p_sum_sq = sum_sq + (bos * HV + i_hv) * NV + i_v
    p_state = i_hv * V * K + o_v[:, None] * K + o_k[None, :]
    # This tile's log sub-tiles in the column-1 slot: the first, all NS, each row's d entry 0.
    NS: tl.constexpr = BV // _SUB
    s0 = (i_hv * V + i_v * BV) * K
    o_s = s0 + tl.arange(0, NS) * _SUB * K
    o_d = (i_hv * V + o_v - o_v % _SUB) * K + _D + o_v % _SUB
    accepted = tl.load(num_accepted_tokens + i_n).to(tl.int64)
    p_idx = state_indices + i_n * stride_indices_row
    has_src = (accepted > 0) & (accepted <= num_indices_per_row)
    src = tl.load(p_idx + accepted - 1, mask=has_src, other=0).to(tl.int64)
    idx0 = tl.load(p_idx).to(tl.int64)
    idx1 = tl.load(p_idx + 1).to(tl.int64)
    p_log = state + idx1 * stride_state_slot
    can = (accepted >= 2) & has_src & (idx0 > 0) & (idx1 > 0)
    mark = tl.load(p_log + s0, mask=can, other=0.0).to(tl.int32, bitcast=True)
    rep = can & (mark == _MARKER)
    n_rep = tl.where(rep, accepted - 1, 0)
    start = tl.where(rep, idx0, src)
    if start <= 0:
        for t in range(num_tokens):
            tl.store(p_out + t * HV * V, tl.zeros([BV], dtype=out.dtype.element_ty))
            tl.store(p_sum_sq + t * HV * NV, 0.0)
        return

    b_h = _replay(state, stride_state_slot, start, p_log, s0, o_d, n_rep, p_state, BV, K)
    # Every thread has read the marker and the old log before any thread rewrites them.
    tl.debug_barrier()

    first = tl.load(seq_lens + i_n).to(tl.int64) - num_tokens  # P: tokens before this step
    bs = tl.maximum(block_size, 1).to(tl.int64)
    lo = tl.maximum(first - num_indices_per_row, 1)
    hi = first + 2 * num_indices_per_row
    near = (block_size <= 0) | (hi // bs >= (lo + bs - 1) // bs)
    lazy = (force_eager == 0) & (near == 0) & (idx0 > 0) & (idx1 > 0)

    neg_A = -tl.exp(tl.load(A_log + i_hv).to(tl.float32))
    bias = tl.load(dt_bias + i_hv).to(tl.float32)
    for t in range(num_tokens):
        row = bos + t
        p_qkv = mixed_qkv + row * stride_qkv_row
        b_q = tl.load(p_qkv + i_h * K + o_k).to(tl.float32)
        k_raw = tl.load(p_qkv + (H + i_h) * K + o_k)
        b_k = k_raw.to(tl.float32)
        b_v = tl.load(p_qkv + 2 * H * K + i_hv * V + o_v).to(tl.float32)
        x = tl.load(a + row * stride_a_row + i_hv).to(tl.float32) + bias
        decay = tl.exp(neg_A * tl.where(x <= 20.0, tl.log(1 + tl.exp(x)), x))
        beta = tl.sigmoid(tl.load(b + row * stride_b_row + i_hv).to(tl.float32))

        b_q = b_q * tl.rsqrt(tl.sum(b_q * b_q) + 1e-6) * scale
        r_k = tl.rsqrt(tl.sum(b_k * b_k) + 1e-6)
        b_k = b_k * r_k
        b_h *= decay
        b_v = (b_v - tl.sum(b_h * b_k[None, :], 1)) * beta
        b_h = tl.fma(
            tl.broadcast_to(b_v[:, None], (BV, K)),
            tl.broadcast_to(b_k[None, :], (BV, K)),
            b_h,
        )
        # Rounded like the unfused path, whose recurrent kernel stores it first.
        b_o = tl.sum(b_h * b_q[None, :], 1).to(out.dtype.element_ty)
        tl.store(p_out + t * HV * V, b_o)
        b_o = b_o.to(tl.float32)
        tl.store(p_sum_sq + t * HV * NV, tl.sum(b_o * b_o))

        if (lazy == 0) | (t == 0):
            dst = tl.load(p_idx + t).to(tl.int64)
            if dst > 0:
                p_dst = state + dst * stride_state_slot + p_state
                tl.store(p_dst, b_h.to(state.dtype.element_ty))
        else:  # entry t - 1: d per row; g, r and k in each sub-tile
            tl.store(p_log + o_d + (t - 1) * _SUB, b_v)
            zs = tl.zeros([NS], dtype=tl.float32)
            tl.store(p_log + o_s + _G + (t - 1), zs + decay)
            tl.store(p_log + o_s + _R + (t - 1), zs + r_k)
            p_k = (p_log + o_s[:, None] + _KB + (t - 1) * (K // 2)).to(tl.pointer_type(tl.bfloat16))
            tl.store(p_k + o_k[None, :], tl.broadcast_to(k_raw[None, :], (NS, K)))
    if lazy & (num_tokens >= 2):
        tl.store(p_log + o_s, tl.full([NS], _MARKER, tl.int32).to(tl.float32, bitcast=True))
        if canary != 0:
            nan = tl.full([BV, K], float("nan"), tl.float32)
            tl.store(p_log + p_state, nan, mask=(o_v % _SUB >= _LOG_ROWS)[:, None])
            for jj in range(2, num_tokens):
                dj = tl.load(p_idx + jj).to(tl.int64)
                if dj > 0:
                    tl.store(state + dj * stride_state_slot + p_state, nan)


@triton.jit(do_not_specialize=[f"{p}{g}" for p in "ir" for g in range(8)])
def _gdn_materialize_kernel(
    layers, cu_seqlens, num_accepted_tokens,
    i0, i1, i2, i3, i4, i5, i6, i7, r0, r1, r2, r3, r4, r5, r6, r7,
    num_indices_per_row, HV: tl.constexpr, V: tl.constexpr, K: tl.constexpr,
):
    """Program (row, layer * HV + head): for each 32-row tile with a marker, replay the
    row's logged tokens from column 0 into column a - 1, then clear its 4 sub-tile heads.
    layers[l] = (state address, slot stride, group); i<g>/r<g>: group g's indices, row stride."""
    i_n, i_lh = tl.program_id(0), tl.program_id(1)
    i_l, i_hv = i_lh // HV, i_lh % HV
    bos = tl.load(cu_seqlens + i_n)
    if tl.load(cu_seqlens + i_n + 1) - bos <= 0:
        return
    grp = tl.load(layers + i_l * 3 + 2)
    p_idx, stride = i0, r0
    p_idx, stride = tl.where(grp == 1, i1, p_idx), tl.where(grp == 1, r1, stride)
    p_idx, stride = tl.where(grp == 2, i2, p_idx), tl.where(grp == 2, r2, stride)
    p_idx, stride = tl.where(grp == 3, i3, p_idx), tl.where(grp == 3, r3, stride)
    p_idx, stride = tl.where(grp == 4, i4, p_idx), tl.where(grp == 4, r4, stride)
    p_idx, stride = tl.where(grp == 5, i5, p_idx), tl.where(grp == 5, r5, stride)
    p_idx, stride = tl.where(grp == 6, i6, p_idx), tl.where(grp == 6, r6, stride)
    p_idx, stride = tl.where(grp == 7, i7, p_idx), tl.where(grp == 7, r7, stride)
    p_idx += i_n * stride
    accepted = tl.load(num_accepted_tokens + i_n).to(tl.int64)
    has_src = (accepted > 0) & (accepted <= num_indices_per_row)
    src = tl.load(p_idx + accepted - 1, mask=has_src, other=0).to(tl.int64)
    idx0 = tl.load(p_idx).to(tl.int64)
    idx1 = tl.load(p_idx + 1).to(tl.int64)
    if (accepted < 2) | (has_src == 0) | (idx0 <= 0) | (idx1 <= 0):
        return
    state = tl.load(layers + i_l * 3).to(tl.pointer_type(tl.float32))
    stride_state_slot = tl.load(layers + i_l * 3 + 1)
    p_log = state + idx1 * stride_state_slot
    o_k = tl.arange(0, K)
    o_r = tl.arange(0, 4 * _SUB)
    for i_v in range(V // (4 * _SUB)):
        s0 = (i_hv * V + i_v * 4 * _SUB) * K
        mark = tl.load(p_log + s0).to(tl.int32, bitcast=True)
        if mark == _MARKER:
            o_v = o_r + i_v * 4 * _SUB
            p_state = i_hv * V * K + o_v[:, None] * K + o_k[None, :]
            o_d = (i_hv * V + o_v - o_v % _SUB) * K + _D + o_v % _SUB
            b_h = _replay(state, stride_state_slot, idx0, p_log, s0, o_d, accepted - 1,
                          p_state, 4 * _SUB, K)
            tl.debug_barrier()
            if src > 0:
                tl.store(state + src * stride_state_slot + p_state, b_h)
            if src != idx1:
                tl.store(p_log + s0 + tl.arange(0, 4) * _SUB * K, tl.zeros([4], dtype=tl.float32))


def _config(num_requests, HV, V, device):
    """(BV, num_warps, num_stages): TILES' entry for the largest N <= num_requests, else
    the port's (tile V while there are fewer (request, head) programs than CUs)."""
    keys = [n for n in TILES if n <= num_requests]
    if keys:
        return TILES[max(keys)]
    heads, num_cus = num_requests * HV, num_compute_units(device.index)
    return 32 if heads < num_cus else 64 if heads <= 4 * num_cus else V, 4, 3


def fused_gdn_decode_post_conv_replay(
    mixed_qkv, a, b, A_log, dt_bias, state_indices, cu_seqlens, num_accepted_tokens,
    state, output_gate, norm_weight, out, scale, norm_eps, output_gate_activation,
    seq_lens, block_size, force_eager=False, canary=None, config=None,
):
    """The port's arguments and result, plus each row's seq_len and the Mamba block size
    that place the eager window. force_eager: every row eager (the bench's world U);
    config: (BV, num_warps, num_stages) instead of _config's."""
    HV, V = out.shape[-2:]
    K = state.shape[-1]
    H = (mixed_qkv.shape[-1] - HV * V) // (2 * K)
    num_tokens = mixed_qkv.shape[0]
    num_requests = cu_seqlens.numel() - 1
    W = state_indices.shape[1]
    assert unsupported_reason(state.dtype, K, V, W) is None
    assert H > 0 and HV % H == 0 and mixed_qkv.shape[-1] == 2 * H * K + HV * V
    assert mixed_qkv.dim() == 2 and mixed_qkv.stride(1) == 1
    assert mixed_qkv.dtype == torch.bfloat16  # the log keeps k as bf16
    assert a.shape == b.shape == (num_tokens, HV) and a.stride(1) == b.stride(1) == 1
    assert A_log.is_contiguous() and dt_bias.is_contiguous()
    assert state.dim() == 4 and state.shape[1:3] == (HV, V)
    assert state.stride(1) == V * K and state.stride(2) == K and state.stride(3) == 1
    assert state_indices.shape[0] == num_requests and state_indices.stride(1) == 1
    assert num_accepted_tokens.is_contiguous() and num_accepted_tokens.numel() == num_requests
    assert seq_lens.is_contiguous() and seq_lens.numel() >= num_requests
    assert output_gate.shape == out.shape == (num_tokens, HV, V) and out.is_contiguous()
    assert output_gate.stride(2) == 1 and output_gate.stride(1) == V
    assert norm_weight.is_contiguous() and norm_weight.numel() == V
    assert output_gate_activation in ("silu", "sigmoid")
    BV, warps, stages = config or _config(num_requests, HV, V, out.device)
    sum_sq = torch.empty((num_tokens, HV, V // BV), dtype=torch.float32, device=out.device)
    _gdn_replay_kernel[(V // BV, num_requests, HV)](
        mixed_qkv, b, a, A_log, dt_bias, state, state_indices, cu_seqlens,
        num_accepted_tokens, seq_lens, out, sum_sq,
        mixed_qkv.stride(0), b.stride(0), a.stride(0), state.stride(0),
        state_indices.stride(0), W, scale, int(block_size), int(bool(force_eager)),
        int(CANARY if canary is None else bool(canary)),
        H=H, HV=HV, K=K, V=V, BV=BV,
        num_warps=warps, num_stages=stages,
    )
    _gdn_mtp_gated_rmsnorm_kernel[(num_requests, HV, W)](
        out, sum_sq, output_gate, norm_weight, cu_seqlens, output_gate.stride(0),
        norm_eps, HV=HV, V=V, NV=V // BV,
        SIGMOID_GATE=output_gate_activation == "sigmoid", num_warps=2,
    )
    return out


def layer_table(states, groups):
    """materialize_layers' table: per layer, its state's address, slot stride and group."""
    for s in states:
        assert s.dtype == torch.float32 and s.dim() == 4 and s.shape[1:] == states[0].shape[1:]
        assert s.stride(1) == s.shape[2] * s.shape[3] and s.stride(2) == s.shape[3]
        assert s.stride(3) == 1 and unsupported_reason(s.dtype, s.shape[3], s.shape[2], 2) is None
    rows = [[s.data_ptr(), s.stride(0), g] for s, g in zip(states, groups)]
    return torch.tensor(rows, dtype=torch.int64).to(states[0].device)


def materialize_layers(table, shape, indices, cu_seqlens, num_accepted_tokens):
    """Replay every lazy row of every layer in `table` into its column a - 1 and clear its
    markers (no new tokens). indices[g]: group g's block table [requests, W]."""
    num_requests, W = indices[0].shape
    assert 1 <= len(indices) <= MAX_GROUPS and 2 <= W <= MAX_WIDTH
    assert all(t.shape == (num_requests, W) and t.stride(1) == 1 for t in indices)
    assert num_accepted_tokens.is_contiguous()
    if num_requests == 0:
        return
    HV, V, K = shape
    ptrs = list(indices) + [indices[0]] * (MAX_GROUPS - len(indices))
    _gdn_materialize_kernel[(num_requests, table.shape[0] * HV)](
        table, cu_seqlens, num_accepted_tokens, *ptrs, *(t.stride(0) for t in ptrs),
        W, HV=HV, V=V, K=K, num_warps=4,
    )


_LAYERS = []  # registered layers in construction order: the model's forward order
_PLAN = {}


def register(layer):
    _LAYERS.append(layer)


def materialize_all(layer, metadata):
    """Before any upstream reader of spec rows' states, with the forward context's
    layer-name -> metadata dict: the first registered layer replays every registered
    layer's lazy rows (each layer's own state, log and group indices: nothing this step
    writes before that layer runs), the others check it ran in this forward."""
    if layer is not _LAYERS[0]:
        if _PLAN.get("metadata") is not metadata:
            raise RuntimeError(
                "FLAN_GDN_REPLAY: a GDN layer reached an upstream spec-decode "
                "path before the first GDN layer materialized this forward"
            )
        return
    _PLAN["metadata"] = metadata
    state = layer.kv_cache[1]
    if _PLAN.get("key") != state.data_ptr():  # KV caches (re)bound
        if state.is_cuda and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("FLAN_GDN_REPLAY: no layer table before graph capture")
        ids = [id(metadata[x.prefix]) for x in _LAYERS]
        firsts = list(dict.fromkeys(ids))  # one metadata object per GDN KV-cache group
        if len(firsts) > MAX_GROUPS:
            raise RuntimeError(f"FLAN_GDN_REPLAY: {len(firsts)} GDN groups > {MAX_GROUPS}")
        table = layer_table([x.kv_cache[1] for x in _LAYERS], [firsts.index(i) for i in ids])
        if _PLAN.get("table") is not None and _PLAN["table"].shape == table.shape:
            table = _PLAN["table"].copy_(table)  # captured graphs keep its address
        _PLAN.update(key=state.data_ptr(), table=table, shape=tuple(state.shape[1:]),
                     groups=[_LAYERS[ids.index(i)].prefix for i in firsts])
    lead = metadata[layer.prefix]
    n = lead.num_spec_decodes
    indices = [metadata[p].spec_state_indices_tensor[:n] for p in _PLAN["groups"]]
    materialize_layers(_PLAN["table"], _PLAN["shape"], indices,
                       lead.spec_query_start_loc[: n + 1], lead.num_accepted_tokens[:n])
'''

IMPORT_ANCHOR = "AITER_GDN_STATE_DTYPES = (torch.float32, torch.bfloat16)\n"
IMPORT_BLOCK = f"""
# {MARK}:
# FLAN_GDN_REPLAY=lo-hi runs pure spec-decode steps of lo..hi requests through the
# lazy-state kernel (ops/fused_gdn_decode_post_conv_replay.py); in every other forward
# that reaches a spec-decode kernel, the first GDN layer materializes all of them first.
# Unset or empty: upstream exactly.
if os.environ.get("FLAN_GDN_REPLAY", ""):
    from vllm.third_party.flash_linear_attention.ops import (
        fused_gdn_decode_post_conv_replay as _flan_gdn_replay,
    )
else:
    _flan_gdn_replay = None
"""
INIT_ANCHOR = """\
        if self.speculative_config is not None:
            logger.info_once("GDN spec decode kernel: %s", self.gdn_decode_kernel)
"""
INIT_BLOCK = f"""\
        # {MARK}: this layer's
        # lazy-state switch; None = upstream's path, with no extra launch.
        self._flan_gdn_replay = None
        if _flan_gdn_replay is not None:
            reason = (
                _flan_gdn_replay.unsupported_reason(
                    self.get_state_dtype()[1],
                    self.head_k_dim,
                    self.head_v_dim,
                    self.num_spec + 1,
                )
                if self.enable_fused_gdn_spec_decode
                else "the fused GDN spec-decode path is off"
            )
            if reason is None:
                self._flan_gdn_replay = _flan_gdn_replay
                _flan_gdn_replay.register(self)
            logger.info_once(
                "FLAN_GDN_REPLAY %s: %s",
                _flan_gdn_replay.RANGE,
                "lazy GDN states" if reason is None else f"upstream path ({{reason}})",
            )
"""
FUSED_ANCHOR = """\
        num_requests = attn_metadata.num_spec_decodes
        pdl_kwargs = (
"""
FUSED_BLOCK = f"""\
        num_requests = attn_metadata.num_spec_decodes
        # {MARK}: the one
        # decider. lo..hi requests (the captured count under a CUDA graph) run the lazy
        # kernel; otherwise every layer's lazy rows are replayed into column a - 1 (by
        # the forward's first GDN layer, one launch), then upstream's kernel.
        replay = getattr(self, "_flan_gdn_replay", None)
        if replay is not None:
            if (
                replay.takes(num_requests)
                and attn_metadata.replayssm_seq_lens_d is not None
            ):
                replay.fused_gdn_decode_post_conv_replay(
                    mixed_qkv=mixed_qkv,
                    a=a,
                    b=b,
                    A_log=self.A_log,
                    dt_bias=self.dt_bias,
                    state_indices=state_indices[:num_requests],
                    cu_seqlens=cu_seqlens[: num_requests + 1],
                    num_accepted_tokens=num_accepted_tokens[:num_requests],
                    state=self.kv_cache[1],
                    output_gate=output_gate,
                    norm_weight=self.norm.weight,
                    out=core_attn_out,
                    scale=self.head_k_dim**-0.5,
                    norm_eps=self.layer_norm_epsilon,
                    output_gate_activation=self.norm.activation,
                    seq_lens=attn_metadata.replayssm_seq_lens_d,
                    block_size=attn_metadata.replayssm_align_block_size,
                )
                return
            replay.materialize_all(self, get_forward_context().attn_metadata)
        pdl_kwargs = (
"""
GENERIC_ANCHOR = """\
        # 2.1: Process the multi-query part
        if spec_sequence_masks is not None:
"""
GENERIC_BLOCK = GENERIC_ANCHOR + f"""\
            # {MARK}: the generic
            # spec kernel reads column a - 1: the forward's first GDN layer replays every
            # layer's lazy rows into it first.
            replay = getattr(self, "_flan_gdn_replay", None)
            if replay is not None:
                replay.materialize_all(self, forward_context.attn_metadata)
"""
BUILDER_IMPORT_ANCHOR = "from vllm.v1.kv_cache_interface import KVCacheSpec, MambaSpec\n"
BUILDER_IMPORT_BLOCK = BUILDER_IMPORT_ANCHOR + f"""
# {MARK}: FLAN_GDN_REPLAY
# (parsed in ops/fused_gdn_decode_post_conv_replay.py) needs each spec row's position.
import os  # noqa: E402

_FLAN_GDN_REPLAY = bool(os.environ.get("FLAN_GDN_REPLAY", ""))
"""
BUILDER_ANCHOR = """\
                replayssm_align_block_size = get_replayssm_align_block_size(
                    cache_config, self.kv_cache_spec.block_size
                )
"""
BUILDER_BLOCK = BUILDER_ANCHOR + f"""\
        # {MARK}: a pure
        # spec-decode step hands the GDN layer each row's seq_len and this Mamba group's
        # block size, which place the lazy kernel's eager window. ReplaySSM, the fields'
        # owner, refuses speculative decoding, so nothing else reads them on this path.
        if (
            _FLAN_GDN_REPLAY
            and spec_sequence_masks is not None
            and num_prefills == 0
            and num_decodes == 0
        ):
            replayssm_seq_lens_d = m.seq_lens[: m.num_reqs]
            replayssm_align_block_size = self.kv_cache_spec.block_size
"""
EDITS = {
    LAYER_REL: [(IMPORT_ANCHOR, IMPORT_ANCHOR + IMPORT_BLOCK), (INIT_ANCHOR, INIT_ANCHOR + INIT_BLOCK),
                (FUSED_ANCHOR, FUSED_BLOCK), (GENERIC_ANCHOR, GENERIC_BLOCK)],
    BUILDER_REL: [(BUILDER_IMPORT_ANCHOR, BUILDER_IMPORT_BLOCK), (BUILDER_ANCHOR, BUILDER_BLOCK)],
}


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    root = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) == 3 else "gdn-replay"
    texts = {}
    for rel, want in SOURCES.items():
        data = open(os.path.join(root, rel), "rb").read()
        got = hashlib.sha256(data).hexdigest()
        assert got == want, f"{rel}: sha256 {got}, not the image file this overlay is written for ({want})"
        texts[rel] = data.decode()
        assert "make_gdn_replay_overlay.py" not in texts[rel], f"{rel}: already patched"
    assert "\ndef _gdn_mtp_gated_rmsnorm_kernel(\n" in texts[PORT_REL], "the port's norm epilogue moved"
    outputs = {KERNEL_REL: KERNEL}
    for rel, edits in EDITS.items():
        s = texts[rel]
        for old, new in edits:
            assert s.count(old) == 1, f"{rel}: upstream changed: {old[:70]!r}"
            s = s.replace(old, new)
        outputs[rel] = s
    for rel, s in outputs.items():
        compile(s, rel, "exec")
        path = os.path.join(out, rel)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path + ".new", "w") as f:
            f.write(s)
        os.replace(path + ".new", path)
    with open(os.path.join(out, "SOURCES.sha256"), "w") as f:
        f.writelines(f"{sha}  {rel}\n" for rel, sha in SOURCES.items())


if __name__ == "__main__":
    main()
