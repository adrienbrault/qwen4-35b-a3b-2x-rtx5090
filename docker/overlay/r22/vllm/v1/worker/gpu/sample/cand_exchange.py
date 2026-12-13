# SPDX-License-Identifier: Apache-2.0
"""flan overlay (flan/qwen4-35b/overlay/cand/cand_exchange.py), mounted at vllm/v1/worker/gpu/sample/cand_exchange.py
beside the model_runner.py and topk_topp_sampler.py that tools/make_cand_overlay.py generates.

cand-sample. On an eligible batch-sharded step at TP2, each rank sends its peer the top-K keys (the Triton filter's
int64 _key: logit descending, then local id) of its vocab shard for the rows the peer owns, one padded all-gather of
[rows, K] instead of all_to_all_vocab_shards' [rows, 124,160] bf16. The owner rebuilds its rows: its own half as is,
the peer half -inf except the peer's candidates at their exact values. The image's Sampler / RejectionSampler then run
on them unchanged, except the top-k / top-p cut (topk_topp_sampler.apply_top_k_top_p, hooked by the overlay): it is
taken from the candidates of both halves, the exact top-k by _key, then the top-p cut by _tier's fp32 formula, and P
is written as the filter's tier writes it (folded values at the kept ids, -inf elsewhere). Greedy rows keep their
argmax, ties included; top-k rows get the filter's P bit for bit, so the random draws are the batch-sharded path's.
Top-p rows differ only by fp32 summation order, except where upstream's own full row leaves the tier for its fp64
histogram path (the residual, counted by verify mode and the bench).

FLAN_CAND_SAMPLE: unset or 0, upstream's path (from_env returns None); 1, the fast path on eligible steps; verify,
both paths on eligible steps, upstream's served, mismatches counted. Anything else raises here, at import.
FLAN_CAND_SAMPLE_TOPP: 1 (default) or 0 (rows with top_p < 1 make the step ineligible).
"""
import os
from collections import Counter

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, tldevice, triton
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax, tl_rand32
from vllm.v1.sample.ops import topk_topp_sampler as _tts
from vllm.v1.sample.ops import topk_topp_triton as _ttt
from vllm.v1.sample.ops.topk_topp_triton import _key, _key_value, _row_params

logger = init_logger(__name__)
MODE = os.environ.get("FLAN_CAND_SAMPLE") or "0"
if MODE not in ("0", "1", "verify"):
    raise ValueError(f"FLAN_CAND_SAMPLE must be 0, 1 or verify, not {MODE!r}")
TOPP = os.environ.get("FLAN_CAND_SAMPLE_TOPP", "1")
COMPACT_VERIFY = os.environ.get("FLAN_COMPACT_VERIFY") or "0"
if COMPACT_VERIFY not in ("0", "1"):
    raise ValueError(f"FLAN_COMPACT_VERIFY must be 0 or 1, not {COMPACT_VERIFY!r}")
if TOPP not in ("0", "1"):
    raise ValueError(f"FLAN_CAND_SAMPLE_TOPP must be 0 or 1, not {TOPP!r}")
BUCKETS = (32, 64, 128, 256)  # K of a step: the smallest >= max(k + m) over its rows (greedy: k = 1)
MAX_SPLITS, BLOCK, LOG_EVERY = 32, 2048, 1000
H = 513  # per-row select scratch: 256 high-byte bins, 256 low-byte bins, the slot counter


@triton.jit
def _desc(x):
    """bf16 -> 16-bit rank, 0 = largest, -0 folded into +0: the order of _key on the fp32 value."""
    u = x.to(tl.int16, bitcast=True).to(tl.int32) & 0xFFFF
    u = tl.where(u == 0x8000, 0, u)
    return tl.where(u >= 0x8000, u, 0x7FFF - u)


@triton.jit(do_not_specialize=["stride", "n_valid", "chunk"])
def _hist1_kernel(x_ptr, stride, n_valid, chunk, h_ptr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    lo = tl.program_id(1) * chunk
    hi = tl.minimum(lo + chunk, n_valid)
    acc = tl.zeros([256], tl.int32)
    for start in range(lo, hi, BLOCK):
        idx = start + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + row.to(tl.int64) * stride + idx, mask=idx < hi, other=0.0)
        acc += tl.histogram(_desc(x) >> 8, 256, mask=idx < hi)
    tl.atomic_add(h_ptr + row * 513 + tl.arange(0, 256), acc, sem="relaxed")


@triton.jit(do_not_specialize=["stride", "n_valid", "chunk", "K"])
def _hist2_kernel(x_ptr, stride, n_valid, chunk, h_ptr, hs_ptr, K, MAX_S: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    split = tl.program_id(1)
    j = tl.arange(0, 256)
    b1 = tl.min(tl.where(tl.cumsum(tl.load(h_ptr + row * 513 + j), 0) >= K, j, 255))
    lo = split * chunk
    hi = tl.minimum(lo + chunk, n_valid)
    acc = tl.zeros([256], tl.int32)
    for start in range(lo, hi, BLOCK):
        idx = start + tl.arange(0, BLOCK)
        d = _desc(tl.load(x_ptr + row.to(tl.int64) * stride + idx, mask=idx < hi, other=0.0))
        acc += tl.histogram(d & 255, 256, mask=(idx < hi) & ((d >> 8) == b1))
    tl.store(hs_ptr + (row * MAX_S + split) * 256 + j, acc)
    tl.atomic_add(h_ptr + row * 513 + 256 + j, acc, sem="relaxed")


@triton.jit(do_not_specialize=["stride", "n_valid", "chunk", "K", "peer_start", "n_peer", "own_start", "M"])
def _compact_kernel(x_ptr, stride, n_valid, chunk, h_ptr, hs_ptr, out_ptr, K, peer_start, n_peer, own_start, M,
                    MAX_S: tl.constexpr, BLOCK: tl.constexpr):
    """Keys below the threshold key t (the K-th's 16-bit rank) at slots [0, above) in any order; ties at t by
    ascending id at [above, K) (the splits before this one hold the lower ids)."""
    row = tl.program_id(0)
    split = tl.program_id(1)
    j = tl.arange(0, 256)
    h1 = tl.load(h_ptr + row * 513 + j)
    b1 = tl.min(tl.where(tl.cumsum(h1, 0) >= K, j, 255))
    above = tl.sum(tl.where(j < b1, h1, 0))
    h2 = tl.load(h_ptr + row * 513 + 256 + j)
    b2 = tl.min(tl.where(above + tl.cumsum(h2, 0) >= K, j, 255))
    above += tl.sum(tl.where(j < b2, h2, 0))
    t = b1 * 256 + b2
    s = tl.arange(0, MAX_S)
    ties = tl.sum(tl.load(hs_ptr + (row * MAX_S + s) * 256 + b2, mask=s < split, other=0))
    dst = tl.where((row >= peer_start) & (row < peer_start + n_peer), row - peer_start, M + row - own_start)
    out_row = out_ptr + dst.to(tl.int64) * K
    lo = split * chunk
    hi = tl.minimum(lo + chunk, n_valid)
    for start in range(lo, hi, BLOCK):
        idx = start + tl.arange(0, BLOCK)
        x = tl.load(x_ptr + row.to(tl.int64) * stride + idx, mask=idx < hi, other=0.0)
        d = _desc(x)
        lt = (idx < hi) & (d < t)
        eq = (idx < hi) & (d == t)
        key = _key(x.to(tl.float32), idx)
        base = tl.atomic_add(h_ptr + row * 513 + 512, tl.sum(lt.to(tl.int32)), sem="relaxed")
        tl.store(out_row + base + tl.cumsum(lt.to(tl.int32), 0) - 1, key, mask=lt)
        rank = ties + tl.cumsum(eq.to(tl.int32), 0) - 1
        tl.store(out_row + above + rank, key, mask=eq & (rank < K - above))
        ties += tl.sum(eq.to(tl.int32))


@triton.jit(do_not_specialize=["lstride", "own_start", "ostride", "W", "own_off", "peer_off", "chunk"])
def _rebuild_kernel(l_ptr, lstride, own_start, own_ptr, peer_ptr, out_ptr, ostride, cand_ptr, W, own_off, peer_off,
                    chunk, K: tl.constexpr, BLOCK: tl.constexpr):
    """Row j: its own half copied, the peer half -inf, then the peer's candidates; split 0 writes the global ids of
    both candidate lists."""
    j = tl.program_id(0)
    split = tl.program_id(1)
    lo = split * chunk
    hi = tl.minimum(lo + chunk, 2 * W)
    src = l_ptr + (own_start + j).to(tl.int64) * lstride
    dst = out_ptr + j.to(tl.int64) * ostride
    for start in range(lo, hi, BLOCK):
        col = start + tl.arange(0, BLOCK)
        own = (col >= own_off) & (col < own_off + W)
        tl.store(dst + col, tl.load(src + col - own_off, mask=(col < hi) & own, other=float("-inf")), mask=col < hi)
    tl.debug_barrier()
    r = tl.arange(0, K)
    pk = tl.load(peer_ptr + j * K + r)
    pid = peer_off + (pk & 0xFFFFFFFF).to(tl.int32)
    tl.store(dst + pid, _key_value(pk).to(tl.bfloat16), mask=(pid >= lo) & (pid < hi))
    if split == 0:
        ok = tl.load(own_ptr + j * K + r)
        tl.store(cand_ptr + j * 2 * K + r, own_off + (ok & 0xFFFFFFFF).to(tl.int32))
        tl.store(cand_ptr + j * 2 * K + K + r, pid)


@triton.jit(do_not_specialize=["stride", "has_k", "has_p", "vocab", "peer_lo", "peer_hi"])
def _cut_kernel(x_ptr, stride, k_ptr, p_ptr, has_k, has_p, cand_ptr, kept_ptr, count_ptr, vocab, peer_lo, peer_hi,
                KK: tl.constexpr):
    """A top-k row: the exact top-k of its candidates by _key, then _tier's fp32 top-p cut over it
    (topk_topp_triton.py _tier with use_k); the kept keys for _fill_kernel, the peer candidates' final values."""
    row = tl.program_id(0)
    k, p = _row_params(k_ptr, p_ptr, row, vocab, has_k, has_p)
    if k >= vocab:  # greedy rows (eligible steps have no top-p-only row)
        tl.store(count_ptr + row, -1)
        return
    rank = tl.arange(0, KK)
    ids = tl.load(cand_ptr + row * KK + rank)
    row_ptr = x_ptr + row.to(tl.int64) * stride
    x = tl.load(row_ptr + ids, mask=ids < vocab, other=float("-inf"))
    key = tl.sort(tl.where(ids < vocab, _key(x, ids), 0x7FFFFFFFFFFFFFFF))
    value = _key_value(key)
    valid = key != 0x7FFFFFFFFFFFFFFF
    keep = valid & (rank < k)
    if p < 1.0:
        best = tl.max(tl.where(valid, value, -float("inf")))
        weight = tl.where(keep, tl.exp(value - best), 0.0)
        keep = keep & (tl.cumsum(weight, 0) - weight < p * tl.sum(weight))
    tl.store(kept_ptr + row * KK + rank, key, mask=keep)
    tl.store(count_ptr + row, tl.sum(keep.to(tl.int32)))
    sid = (key & 0xFFFFFFFF).to(tl.int32)
    tl.store(row_ptr + sid, tl.where(keep, value, -float("inf")), mask=valid & (sid >= peer_lo) & (sid < peer_hi))


@triton.jit(do_not_specialize=["stride", "own_lo", "own_hi", "chunk"])
def _fill_kernel(x_ptr, stride, kept_ptr, count_ptr, own_lo, own_hi, chunk, KK: tl.constexpr, BLOCK: tl.constexpr):
    """The filter's _fill over the own half: -inf, then the kept keys' values (the peer half is -inf already but for
    its candidates, which _cut_kernel wrote)."""
    row = tl.program_id(0)
    n = tl.load(count_ptr + row)
    if n >= 0:
        row_ptr = x_ptr + row.to(tl.int64) * stride
        lo = own_lo + tl.program_id(1) * chunk
        hi = tl.minimum(lo + chunk, own_hi)
        for start in range(lo, hi, BLOCK):
            idx = start + tl.arange(0, BLOCK)
            tl.store(row_ptr + idx, -float("inf"), mask=idx < hi)
        tl.debug_barrier()
        r = tl.arange(0, KK)
        key = tl.load(kept_ptr + row * KK + r, mask=r < n, other=0)
        idx = (key & 0xFFFFFFFF).to(tl.int32)
        tl.store(row_ptr + idx, _key_value(key), mask=(r < n) & (idx >= lo) & (idx < hi))


def _grid(rows: int, width: int, device) -> tuple[int, int]:
    """Splits per row (about 4 programs per SM, as the filter's levels) and their chunk."""
    splits = min(MAX_SPLITS, triton.next_power_of_2(triton.cdiv(4 * _ttt.num_sms(device), max(rows, 1))))
    return splits, triton.cdiv(triton.cdiv(width, splits), BLOCK) * BLOCK


def select(local, K: int, n_per_rank: list[int], rank: int, n_valid: int):
    """Top-K keys (local ids) of every row of this rank's [rows, W] bf16 shard: the rows the peer owns first, padded
    to the largest rank's row count (the all-gather block), then this rank's own rows. Returns (send, own)."""
    rows, peer = local.shape[0], 1 - rank
    M = max(n_per_rank)
    out = torch.empty(M + n_per_rank[rank], K, dtype=torch.int64, device=local.device)
    h = torch.zeros(rows, H, dtype=torch.int32, device=local.device)
    hs = torch.empty(rows, MAX_SPLITS, 256, dtype=torch.int32, device=local.device)
    splits, chunk = _grid(rows, n_valid, local.device)
    args = (local, local.stride(0), n_valid, chunk, h)
    _hist1_kernel[(rows, splits)](*args, BLOCK=BLOCK)
    _hist2_kernel[(rows, splits)](*args, hs, K, MAX_S=MAX_SPLITS, BLOCK=BLOCK)
    _compact_kernel[(rows, splits)](*args, hs, out, K, sum(n_per_rank[:peer]), n_per_rank[peer],
                                    sum(n_per_rank[:rank]), M, MAX_S=MAX_SPLITS, BLOCK=BLOCK)
    return out[:M], out[M:]


def rebuild(local, own, gathered, n_per_rank: list[int], rank: int, K: int):
    """[own rows, 2W] bf16 (today's all-to-all layout) and the [own rows, 2K] int32 global candidate ids."""
    W, n_own, peer, M = local.shape[1], n_per_rank[rank], 1 - rank, max(n_per_rank)
    out = local.new_empty(n_own, 2 * W)
    cand = torch.empty(n_own, 2 * K, dtype=torch.int32, device=local.device)
    if n_own:
        splits, chunk = _grid(n_own, 2 * W, local.device)
        _rebuild_kernel[(n_own, splits)](local, local.stride(0), sum(n_per_rank[:rank]), own, gathered[peer * M:],
                                         out, out.stride(0), cand, W, rank * W, peer * W, chunk, K=K, BLOCK=BLOCK)
    return out, cand


def cut(logits, k, p, cand, rank: int, W: int):
    """apply_top_k_top_p of a rebuilt step, in place: top-k rows cut from their candidates, other rows untouched."""
    rows, vocab = logits.shape
    assert k is not None and logits.dtype == torch.float32 and logits.stride(1) == 1 and rows == cand.shape[0]
    kk, peer = cand.shape[1], 1 - rank
    kept = torch.empty(rows, kk, dtype=torch.int64, device=logits.device)
    count = torch.empty(rows, dtype=torch.int32, device=logits.device)
    p_arg = torch.empty(0, dtype=torch.float32, device=logits.device) if p is None else p.float().contiguous()
    _cut_kernel[(rows,)](logits, logits.stride(0), k.to(torch.int32).contiguous(), p_arg, 1, int(p is not None),
                         cand, kept, count, vocab, peer * W, min(peer * W + W, vocab), KK=kk)
    own_lo, own_hi = rank * W, min(rank * W + W, vocab)
    splits, chunk = _grid(rows, own_hi - own_lo, logits.device)
    _fill_kernel[(rows, splits)](logits, logits.stride(0), kept, count, own_lo, own_hi, chunk, KK=kk, BLOCK=BLOCK)
    return logits




@triton.jit
def _compact_prep_kernel(
    own_ptr,
    peer_ptr,
    out_ids_ptr,
    out_val_ptr,
    exp_idx_ptr,
    pos_ptr,
    temp_ptr,
    min_p_ptr,
    k_ptr,
    p_ptr,
    min_lens_ptr,
    num_stop_ptr,
    stop_ids_ptr,
    stop_ids_stride,
    own_off,
    peer_off,
    vocab,
    K: tl.constexpr,
    KK: tl.constexpr,
):
    """Merge own+peer top-K keys, apply min_tokens stop mask, temp, min_p, top_k, top_p purely in [KK]."""
    row = tl.program_id(0)
    req_state = tl.load(exp_idx_ptr + row)
    pos = tl.load(pos_ptr + row)
    temp = tl.load(temp_ptr + req_state).to(tl.float32)
    min_p = tl.load(min_p_ptr + req_state).to(tl.float32)
    k = tl.load(k_ptr + req_state).to(tl.int32)
    p = tl.load(p_ptr + req_state).to(tl.float32)

    r = tl.arange(0, KK)
    is_own = r < K
    local_r = tl.where(is_own, r, r - K)
    key_in = tl.where(
        is_own,
        tl.load(own_ptr + row * K + local_r),
        tl.load(peer_ptr + row * K + local_r),
    )
    gid = tl.where(is_own, own_off, peer_off) + (key_in & 0xFFFFFFFF).to(tl.int32)
    valid = (gid >= 0) & (gid < vocab)
    val = tl.where(valid, _key_value(key_in), float("-inf"))

    # min_tokens stop masking (matches LogitBiasState: pos + 1 < min_len)
    n_stop = tl.load(num_stop_ptr + req_state)
    min_len = tl.load(min_lens_ptr + req_state)
    if n_stop > 0 and pos + 1 < min_len:
        stop_row = stop_ids_ptr + req_state.to(tl.int64) * stop_ids_stride
        for si in range(n_stop):
            sid = tl.load(stop_row + si)
            is_stop = gid == sid
            val = tl.where(is_stop, float("-inf"), val)
            valid = valid & ~is_stop

    if temp != 0.0 and temp != 1.0:
        val = val / temp

    if min_p != 0.0:
        max_val = tl.max(tl.where(valid, val, float("-inf")), axis=0)
        thresh = max_val + tl.log(min_p)
        keep_minp = valid & (val >= thresh)
        val = tl.where(keep_minp, val, float("-inf"))
        valid = keep_minp

    sort_key = tl.where(valid, _key(val, gid), 0x7FFFFFFFFFFFFFFF)
    sorted_key = tl.sort(sort_key)
    s_val = _key_value(sorted_key)
    s_id = (sorted_key & 0xFFFFFFFF).to(tl.int32)
    s_valid = sorted_key != 0x7FFFFFFFFFFFFFFF

    if temp == 0.0:
        keep = s_valid & (r == 0)
    else:
        keep = s_valid & (r < k)
        if p < 1.0:
            best = tl.max(tl.where(s_valid, s_val, float("-inf")), axis=0)
            weight = tl.where(keep, tl.exp(s_val - best), 0.0)
            keep = keep & (tl.cumsum(weight, 0) - weight < p * tl.sum(weight, 0))

    tl.store(out_ids_ptr + row * KK + r, tl.where(keep, s_id, -1))
    tl.store(out_val_ptr + row * KK + r, tl.where(keep, s_val, float("-inf")))


@triton.jit
def _compact_verify_kernel(
    cand_ids_ptr,
    cand_val_ptr,
    draft_sampled_ptr,
    pos_ptr,
    cu_num_logits_ptr,
    idx_mapping_ptr,
    temp_ptr,
    seed_ptr,
    sq_scores_ptr,
    sq_ids_ptr,
    sq_temp_ptr,
    sq_stats_ptr,
    sampled_out_ptr,
    num_sampled_ptr,
    sampled_stride,
    KK: tl.constexpr,
    SPARSE_Q: tl.constexpr,
    SPARSE_STRIDE: tl.constexpr,
    SPARSE_TOPK: tl.constexpr,
    SPARSE_TOPM: tl.constexpr,
    SPARSE_BLOCK: tl.constexpr,
):
    """Exact rejection + sparse-q residual + Gumbel resample + bonus over [KK] candidates."""
    req_idx = tl.program_id(0)
    req_state = tl.load(idx_mapping_ptr + req_idx)
    start_idx = tl.load(cu_num_logits_ptr + req_idx)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)
    num_rows = end_idx - start_idx
    if num_rows <= 0:
        tl.store(num_sampled_ptr + req_idx, 0)
        return
    num_drafts = num_rows - 1

    temp = tl.load(temp_ptr + req_state).to(tl.float32)
    seed = tl.load(seed_ptr + req_state)
    is_greedy = temp == 0.0
    r = tl.arange(0, KK)

    rejected = False
    for i in range(num_drafts):
        if not rejected:
            logit_idx = start_idx + i
            draft_tok = tl.load(draft_sampled_ptr + logit_idx + 1)
            is_valid_draft = draft_tok >= 0
            ids = tl.load(cand_ids_ptr + logit_idx * KK + r)
            vals = tl.load(cand_val_ptr + logit_idx * KK + r)
            keep = ids >= 0
            pos = tl.load(pos_ptr + logit_idx)

            if is_greedy:
                target_argmax = tl.load(cand_ids_ptr + logit_idx * KK).to(tl.int64)
                acc = is_valid_draft & (draft_tok == target_argmax)
                if acc:
                    tl.store(sampled_out_ptr + req_idx * sampled_stride + i, draft_tok)
                else:
                    tl.store(sampled_out_ptr + req_idx * sampled_stride + i, target_argmax)
                    tl.store(num_sampled_ptr + req_idx, i + 1)
                    rejected = True
            else:
                u = tl_rand32(seed, pos, includes_zero=False)
                m = tl.max(tl.where(keep, vals, float("-inf")), axis=0)
                lse = m + tl.log(tl.sum(tl.where(keep, tl.exp(vals - m), 0.0), axis=0))
                hit = keep & (ids.to(tl.int64) == draft_tok)
                t_logit = tl.max(tl.where(hit, vals, float("-inf")), axis=0)
                t_logp = t_logit - lse

                if SPARSE_Q:
                    soffs = tl.arange(0, SPARSE_BLOCK)
                    smask = soffs < SPARSE_TOPK
                    sbase = (req_state.to(tl.int64) * SPARSE_STRIDE + i) * SPARSE_TOPK
                    sscores = tl.load(sq_scores_ptr + sbase + soffs, mask=smask, other=float("-inf"))
                    sids = tl.load(sq_ids_ptr + sbase + soffs, mask=smask, other=-1)
                    stemp = tl.load(sq_temp_ptr + req_state).to(tl.float32)
                    a = sscores[:, None]
                    b = sscores[None, :]
                    beats = ((a > b) | ((a == b) & (soffs[:, None] < soffs[None, :]))) & smask[:, None]
                    srank = tl.sum(beats.to(tl.int32), axis=0)
                    skeep = smask & (srank < SPARSE_TOPM)
                    slogits = tl.where(skeep, sscores / tl.where(stemp != 0.0, stemp, 1.0), float("-inf"))
                    stop = tl.max(tl.where(skeep, slogits, float("-inf")), axis=0)
                    slse = stop + tl.log(tl.sum(tl.where(skeep, tl.exp(slogits - stop), 0.0), axis=0))
                    shit = skeep & (sids == draft_tok)
                    sfound = tl.max(shit.to(tl.int32), axis=0)
                    tl.atomic_add(sq_stats_ptr + tl.where(stemp != 0.0, tl.where(sfound > 0, 0, 2), 1), 1)
                    q_logp = tl.where(
                        stemp != 0.0,
                        tl.max(tl.where(shit, slogits, float("-inf")), axis=0) - slse,
                        0.0,
                    )
                else:
                    q_logp = 0.0

                acc = is_valid_draft & (t_logp > tl.log(u) + q_logp)
                if acc:
                    tl.store(sampled_out_ptr + req_idx * sampled_stride + i, draft_tok)
                else:
                    one_hot = tl.where(keep & (ids.to(tl.int64) != draft_tok), vals, float("-inf"))
                    if SPARSE_Q:
                        log_q = tl.full([KK], float("-inf"), dtype=tl.float32)
                        for j in tl.static_range(SPARSE_TOPK):
                            sel = skeep & (soffs == j)
                            tok_j = tl.max(tl.where(sel, sids, -1), axis=0)
                            lq_j = tl.max(tl.where(sel, slogits, float("-inf")), axis=0) - slse
                            log_q = tl.where(ids.to(tl.int64) == tok_j, lq_j, log_q)
                        log_p = vals - lse
                        ratio = tl.exp(log_q - log_p)
                        sparse_res = tl.where(
                            keep & (ratio < 1.0),
                            log_p + tldevice.log1p(-ratio),
                            float("-inf"),
                        ).to(tl.float32)
                        resid = tl.where((stemp != 0.0) & is_valid_draft, sparse_res, one_hot)
                    else:
                        resid = one_hot

                    _, win_slot = gumbel_noised_argmax(
                        resid, ids.to(tl.uint32), keep, seed, pos, temp,
                        IS_DRAFTING=False, USE_FP64=False, APPLY_TEMPERATURE=False,
                    )
                    win_tok = tl.sum(tl.where(r == win_slot, ids, 0), axis=0).to(tl.int64)
                    tl.store(sampled_out_ptr + req_idx * sampled_stride + i, win_tok)
                    tl.store(num_sampled_ptr + req_idx, i + 1)
                    rejected = True

    if not rejected:
        logit_idx = start_idx + num_drafts
        ids = tl.load(cand_ids_ptr + logit_idx * KK + r)
        vals = tl.load(cand_val_ptr + logit_idx * KK + r)
        keep = ids >= 0
        pos = tl.load(pos_ptr + logit_idx)
        if is_greedy:
            win_tok = tl.load(cand_ids_ptr + logit_idx * KK).to(tl.int64)
        else:
            _, win_slot = gumbel_noised_argmax(
                vals, ids.to(tl.uint32), keep, seed, pos, temp,
                IS_DRAFTING=False, USE_FP64=False, APPLY_TEMPERATURE=False,
            )
            win_tok = tl.sum(tl.where(r == win_slot, ids, 0), axis=0).to(tl.int64)
        tl.store(sampled_out_ptr + req_idx * sampled_stride + num_drafts, win_tok)
        tl.store(num_sampled_ptr + req_idx, num_drafts + 1)



COMPACT_FUSED = os.environ.get("FLAN_COMPACT_FUSED", "1")
if COMPACT_FUSED not in ("0", "1"):
    raise ValueError(f"FLAN_COMPACT_FUSED must be 0 or 1, not {COMPACT_FUSED!r}")


@triton.jit
def _compact_prep_fused_kernel(
    own_ptr,
    peer_ptr,
    out_ids_ptr,
    out_val_ptr,
    exp_idx_ptr,
    logits_indices_ptr,
    positions_ptr,
    temp_ptr,
    min_p_ptr,
    k_ptr,
    p_ptr,
    min_lens_ptr,
    num_stop_ptr,
    stop_ids_ptr,
    stop_ids_stride,
    own_off,
    peer_off,
    vocab,
    K: tl.constexpr,
    KK: tl.constexpr,
):
    """Fused compact prep: reads positions[logits_indices[row]] directly (no gather_draft_sampled)."""
    row = tl.program_id(0)
    req_state = tl.load(exp_idx_ptr + row)
    tok_idx = tl.load(logits_indices_ptr + row)
    pos = tl.load(positions_ptr + tok_idx)
    temp = tl.load(temp_ptr + req_state).to(tl.float32)
    min_p = tl.load(min_p_ptr + req_state).to(tl.float32)
    k = tl.load(k_ptr + req_state).to(tl.int32)
    p = tl.load(p_ptr + req_state).to(tl.float32)

    r = tl.arange(0, KK)
    is_own = r < K
    local_r = tl.where(is_own, r, r - K)
    key_in = tl.where(
        is_own,
        tl.load(own_ptr + row * K + local_r),
        tl.load(peer_ptr + row * K + local_r),
    )
    gid = tl.where(is_own, own_off, peer_off) + (key_in & 0xFFFFFFFF).to(tl.int32)
    valid = (gid >= 0) & (gid < vocab)
    val = tl.where(valid, _key_value(key_in), float("-inf"))

    n_stop = tl.load(num_stop_ptr + req_state)
    min_len = tl.load(min_lens_ptr + req_state)
    if n_stop > 0 and pos + 1 < min_len:
        stop_row = stop_ids_ptr + req_state.to(tl.int64) * stop_ids_stride
        for si in range(n_stop):
            sid = tl.load(stop_row + si)
            is_stop = gid == sid
            val = tl.where(is_stop, float("-inf"), val)
            valid = valid & ~is_stop

    if temp != 0.0 and temp != 1.0:
        val = val / temp

    if min_p != 0.0:
        max_val = tl.max(tl.where(valid, val, float("-inf")), axis=0)
        thresh = max_val + tl.log(min_p)
        keep_minp = valid & (val >= thresh)
        val = tl.where(keep_minp, val, float("-inf"))
        valid = keep_minp

    sort_key = tl.where(valid, _key(val, gid), 0x7FFFFFFFFFFFFFFF)
    sorted_key = tl.sort(sort_key)
    s_val = _key_value(sorted_key)
    s_id = (sorted_key & 0xFFFFFFFF).to(tl.int32)
    s_valid = sorted_key != 0x7FFFFFFFFFFFFFFF

    if temp == 0.0:
        keep = s_valid & (r == 0)
    else:
        keep = s_valid & (r < k)
        if p < 1.0:
            best = tl.max(tl.where(s_valid, s_val, float("-inf")), axis=0)
            weight = tl.where(keep, tl.exp(s_val - best), 0.0)
            keep = keep & (tl.cumsum(weight, 0) - weight < p * tl.sum(weight, 0))

    tl.store(out_ids_ptr + row * KK + r, tl.where(keep, s_id, -1))
    tl.store(out_val_ptr + row * KK + r, tl.where(keep, s_val, float("-inf")))


@triton.jit
def _compact_verify_fused_kernel(
    cand_ids_ptr,
    cand_val_ptr,
    input_ids_ptr,
    positions_ptr,
    logits_indices_ptr,
    expanded_local_pos_ptr,
    prefill_len_ptr,
    seq_lens_ptr,
    cu_num_logits_ptr,
    idx_mapping_ptr,
    temp_ptr,
    seed_ptr,
    sq_scores_ptr,
    sq_ids_ptr,
    sq_temp_ptr,
    sq_stats_ptr,
    sampled_out_ptr,
    num_sampled_ptr,
    num_rejected_ptr,
    sampled_stride,
    MAX_OUT: tl.constexpr,
    KK: tl.constexpr,
    SPARSE_Q: tl.constexpr,
    SPARSE_STRIDE: tl.constexpr,
    SPARSE_TOPK: tl.constexpr,
    SPARSE_TOPM: tl.constexpr,
    SPARSE_BLOCK: tl.constexpr,
):
    """Fused verify + inline gather_draft_sampled + tail -1 fill + get_num_sampled_and_rejected."""
    req_idx = tl.program_id(0)
    req_state = tl.load(idx_mapping_ptr + req_idx)
    start_idx = tl.load(cu_num_logits_ptr + req_idx)
    end_idx = tl.load(cu_num_logits_ptr + req_idx + 1)
    num_rows = end_idx - start_idx
    prefill_len = tl.load(prefill_len_ptr + req_state)
    seq_len = tl.load(seq_lens_ptr + req_idx)
    out_row = sampled_out_ptr + req_idx * sampled_stride

    if num_rows <= 0:
        for k in tl.static_range(MAX_OUT):
            tl.store(out_row + k, -1)
        tl.store(num_sampled_ptr + req_idx, 0)
        tl.store(num_rejected_ptr + req_idx, 0)
        return

    num_drafts = num_rows - 1
    temp = tl.load(temp_ptr + req_state).to(tl.float32)
    seed = tl.load(seed_ptr + req_state)
    is_greedy = temp == 0.0
    r = tl.arange(0, KK)

    rejected = False
    n_out = num_rows
    for i in range(num_drafts):
        if not rejected:
            logit_idx = start_idx + i
            tok_i = tl.load(logits_indices_ptr + logit_idx)
            pos = tl.load(positions_ptr + tok_i)
            tok_next = tl.load(logits_indices_ptr + logit_idx + 1)
            next_pos = tl.load(positions_ptr + tok_next)
            next_local_pos = tl.load(expanded_local_pos_ptr + logit_idx + 1)
            raw_draft = tl.load(input_ids_ptr + tok_next)
            is_placeholder = (next_local_pos > 0) & (next_pos - next_local_pos < prefill_len)
            draft_tok = tl.where(is_placeholder, -1, raw_draft)
            is_valid_draft = draft_tok >= 0

            ids = tl.load(cand_ids_ptr + logit_idx * KK + r)
            vals = tl.load(cand_val_ptr + logit_idx * KK + r)
            keep = ids >= 0

            if is_greedy:
                target_argmax = tl.load(cand_ids_ptr + logit_idx * KK).to(tl.int64)
                acc = is_valid_draft & (draft_tok == target_argmax)
                if acc:
                    tl.store(out_row + i, draft_tok)
                else:
                    tl.store(out_row + i, target_argmax)
                    n_out = i + 1
                    rejected = True
            else:
                u = tl_rand32(seed, pos, includes_zero=False)
                m = tl.max(tl.where(keep, vals, float("-inf")), axis=0)
                lse = m + tl.log(tl.sum(tl.where(keep, tl.exp(vals - m), 0.0), axis=0))
                hit = keep & (ids.to(tl.int64) == draft_tok)
                t_logit = tl.max(tl.where(hit, vals, float("-inf")), axis=0)
                t_logp = t_logit - lse

                if SPARSE_Q:
                    soffs = tl.arange(0, SPARSE_BLOCK)
                    smask = soffs < SPARSE_TOPK
                    sbase = (req_state.to(tl.int64) * SPARSE_STRIDE + i) * SPARSE_TOPK
                    sscores = tl.load(sq_scores_ptr + sbase + soffs, mask=smask, other=float("-inf"))
                    sids = tl.load(sq_ids_ptr + sbase + soffs, mask=smask, other=-1)
                    stemp = tl.load(sq_temp_ptr + req_state).to(tl.float32)
                    a = sscores[:, None]
                    b = sscores[None, :]
                    beats = ((a > b) | ((a == b) & (soffs[:, None] < soffs[None, :]))) & smask[:, None]
                    srank = tl.sum(beats.to(tl.int32), axis=0)
                    skeep = smask & (srank < SPARSE_TOPM)
                    slogits = tl.where(skeep, sscores / tl.where(stemp != 0.0, stemp, 1.0), float("-inf"))
                    stop = tl.max(tl.where(skeep, slogits, float("-inf")), axis=0)
                    slse = stop + tl.log(tl.sum(tl.where(skeep, tl.exp(slogits - stop), 0.0), axis=0))
                    shit = skeep & (sids == draft_tok)
                    sfound = tl.max(shit.to(tl.int32), axis=0)
                    tl.atomic_add(sq_stats_ptr + tl.where(stemp != 0.0, tl.where(sfound > 0, 0, 2), 1), 1)
                    q_logp = tl.where(
                        stemp != 0.0,
                        tl.max(tl.where(shit, slogits, float("-inf")), axis=0) - slse,
                        0.0,
                    )
                else:
                    q_logp = 0.0

                acc = is_valid_draft & (t_logp > tl.log(u) + q_logp)
                if acc:
                    tl.store(out_row + i, draft_tok)
                else:
                    one_hot = tl.where(keep & (ids.to(tl.int64) != draft_tok), vals, float("-inf"))
                    if SPARSE_Q:
                        log_q = tl.full([KK], float("-inf"), dtype=tl.float32)
                        for j in tl.static_range(SPARSE_TOPK):
                            sel = skeep & (soffs == j)
                            tok_j = tl.max(tl.where(sel, sids, -1), axis=0)
                            lq_j = tl.max(tl.where(sel, slogits, float("-inf")), axis=0) - slse
                            log_q = tl.where(ids.to(tl.int64) == tok_j, lq_j, log_q)
                        log_p = vals - lse
                        ratio = tl.exp(log_q - log_p)
                        sparse_res = tl.where(
                            keep & (ratio < 1.0),
                            log_p + tldevice.log1p(-ratio),
                            float("-inf"),
                        ).to(tl.float32)
                        resid = tl.where((stemp != 0.0) & is_valid_draft, sparse_res, one_hot)
                    else:
                        resid = one_hot

                    _, win_slot = gumbel_noised_argmax(
                        resid, ids.to(tl.uint32), keep, seed, pos, temp,
                        IS_DRAFTING=False, USE_FP64=False, APPLY_TEMPERATURE=False,
                    )
                    win_tok = tl.sum(tl.where(r == win_slot, ids, 0), axis=0).to(tl.int64)
                    tl.store(out_row + i, win_tok)
                    n_out = i + 1
                    rejected = True

    if not rejected:
        logit_idx = start_idx + num_drafts
        tok_i = tl.load(logits_indices_ptr + logit_idx)
        pos = tl.load(positions_ptr + tok_i)
        ids = tl.load(cand_ids_ptr + logit_idx * KK + r)
        vals = tl.load(cand_val_ptr + logit_idx * KK + r)
        keep = ids >= 0
        if is_greedy:
            win_tok = tl.load(cand_ids_ptr + logit_idx * KK).to(tl.int64)
        else:
            _, win_slot = gumbel_noised_argmax(
                vals, ids.to(tl.uint32), keep, seed, pos, temp,
                IS_DRAFTING=False, USE_FP64=False, APPLY_TEMPERATURE=False,
            )
            win_tok = tl.sum(tl.where(r == win_slot, ids, 0), axis=0).to(tl.int64)
        tl.store(out_row + num_drafts, win_tok)
        n_out = num_rows

    for k in tl.static_range(MAX_OUT):
        if k >= n_out:
            tl.store(out_row + k, -1)

    is_prefill_incomplete = seq_len < prefill_len
    final_sampled = tl.where(is_prefill_incomplete, 0, n_out)
    final_rejected = tl.where(is_prefill_incomplete, 0, num_rows - n_out)
    tl.store(num_sampled_ptr + req_idx, final_sampled)
    tl.store(num_rejected_ptr + req_idx, final_rejected)


class CandExchange:
    def __init__(self, runner, rank: int, verify: bool, topp: bool):
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler import get_max_chunk_logits

        self.runner, self.rank, self.verify, self.topp = runner, rank, verify, topp
        self.vocab = runner.vocab_size
        self.num_masked = 0 if runner.masked_token_ids is None else int(runner.masked_token_ids.numel())
        self.max_rows = get_max_chunk_logits(self.vocab)  # one verify chunk
        self.reasons: Counter = Counter()
        self.counts = None  # verify: [greedy, top-k, top-p tier, top-p residual] x [requests, mismatches]
        self.armed = self.fast_logits = self.ref = self.fast_p = None
        self.cuts = 0

    def _plan(self, b, grammar_output) -> tuple[int | None, str]:
        """K for this step, or None and why. Reads only replicated host state: the global batch's host arrays, the
        global grammar output, the per-request sampler and processor flags (never seeds.np, device data or the
        rank-local shard plan); the Sampler / FlashInfer rule is evaluated for both owners."""
        s = self.runner.sampler
        st, (lb, pen, bw), tb = s.sampling_states, s.logits_processors, s.thinking_budget_state
        idx = b.idx_mapping_np
        if idx.shape[0] == 0 or grammar_output is not None:
            return None, "grammar"
        if not 0 < int(b.cu_num_logits_np[-1]) <= self.max_rows or b.num_admitted_draft_tokens is not None:
            return None, "rows"
        if s.get_logprobs_dims(idx) is not None:
            return None, "logprobs"
        if (pen.use_penalty[idx].any() or bw.num_bad_words.np[idx].any() or lb.num_allowed_token_ids.np[idx].any()
                or lb.num_logit_bias.np[idx].any() or lb.restore_when_all_masked.np[idx].any()
                or (tb.enabled and tb.use_thinking_budget[idx].any())):
            return None, "processor"
        greedy, k, p = st.temperature.np[idx] == 0.0, st.top_k.np[idx], st.top_p.np[idx]
        if not np.all(greedy | (k < self.vocab)) or not (self.topp or np.all(greedy | (p >= 1.0))):
            return None, "class"
        need = int(np.max(np.where(greedy, 1, k) + lb.num_stop_token_ids.np[idx])) + self.num_masked
        if need > BUCKETS[-1]:
            return None, "cap"
        owner = np.arange(idx.shape[0]) % 2  # batch_shard.shard_owners (no draft-logits cache)
        fused_capable = s.use_flashinfer or s.use_xpu_sampler
        for o in (0, 1):
            mine = owner == o
            drafts = 0
            if b.num_draft_tokens_per_req is not None and b.num_draft_tokens > 0:
                drafts = int(b.num_draft_tokens_per_req[mine].sum())
            no_draft = drafts == 0 or self.runner.rejection_sampler is None
            if (mine.any() and no_draft and fused_capable and not greedy[mine].any()
                    and not st.seeds_set[idx[mine]].any()):
                return None, "fused"  # Sampler.sample would draw with FlashInfer's fused sampler
        return next(x for x in BUCKETS if x >= need), "fast"

    def plan(self, b, grammar_output) -> int | None:
        K, why = self._plan(b, grammar_output)
        if self.verify:  # both ranks must take the same path: check, and fall back on disagreement
            from vllm.distributed.communication_op import tensor_model_parallel_all_gather

            got = tensor_model_parallel_all_gather(torch.tensor([K or 0], device=self.runner.device), 0).tolist()
            if got[0] != got[1]:
                logger.error("flan cand-sample verify: ranks disagree on the step (%s); falling back", got)
                K, why = None, "desync"
        self.reasons[why] += 1
        if sum(self.reasons.values()) % LOG_EVERY == 0:
            counts = None if self.counts is None else self.counts.view(4, 2).tolist()
            logger.info("flan cand-sample: steps %s; verify [requests, mismatches] greedy/top-k/top-p tier/top-p "
                        "residual %s", dict(self.reasons), counts)
        return K

    def can_compact_verify(self, global_batch) -> bool:
        """True when FLAN_COMPACT_VERIFY=1 and global_batch can bypass dense rebuild + RejectionSampler."""
        if COMPACT_VERIFY != "1" or self.verify:
            return False
        r = self.runner
        if r.masked_token_ids is not None or r.rejection_sampler is None:
            return False
        if global_batch.num_draft_tokens <= 0:
            return False
        s = r.sampler
        if s.use_fp64_gumbel or s.trace_replay_state is not None:
            return False
        rs = r.rejection_sampler
        if rs.flan_sq is not None and rs.flan_sq.shadow is not None:
            return False
        return True

    def _ensure_scratch(self, rows: int, out_rows: int, K: int, n_own: int, dev):
        s = getattr(self, "_r22_scratch", None)
        if s is None or s["rows"] < rows or s["out_rows"] < out_rows or s["K"] < K or s["n_own"] < n_own:
            rmax = max(rows, 256)
            omax = max(out_rows, 256)
            kmax = max(K, BUCKETS[-1])
            nmax = max(n_own, 128)
            self._r22_scratch = {
                "rows": rmax,
                "out_rows": omax,
                "K": kmax,
                "n_own": nmax,
                "out": torch.empty(omax, kmax, dtype=torch.int64, device=dev),
                "h": torch.empty(rmax, H, dtype=torch.int32, device=dev),
                "hs": torch.empty(rmax, MAX_SPLITS, 256, dtype=torch.int32, device=dev),
                "cand_ids": torch.empty(nmax, 2 * kmax, dtype=torch.int32, device=dev),
                "cand_val": torch.empty(nmax, 2 * kmax, dtype=torch.float32, device=dev),
            }
        return self._r22_scratch

    def _select_scratch(self, local, K: int, n_per_rank: list[int], rank: int, n_valid: int, sc):
        rows, peer = local.shape[0], 1 - rank
        M = max(n_per_rank)
        out = sc["out"][: M + n_per_rank[rank], :K].contiguous() if K == sc["K"] else torch.empty(
            M + n_per_rank[rank], K, dtype=torch.int64, device=local.device
        )
        # Keep contiguous [M + n_own, K] view from flat scratch buffer
        out = sc["out"].view(-1)[: (M + n_per_rank[rank]) * K].view(M + n_per_rank[rank], K)
        h = sc["h"][:rows]
        h.zero_()
        hs = sc["hs"][:rows]
        splits, chunk = _grid(rows, n_valid, local.device)
        args = (local, local.stride(0), n_valid, chunk, h)
        _hist1_kernel[(rows, splits)](*args, BLOCK=BLOCK, launch_pdl=True)
        _hist2_kernel[(rows, splits)](*args, hs, K, MAX_S=MAX_SPLITS, BLOCK=BLOCK, launch_pdl=True)
        _compact_kernel[(rows, splits)](
            *args, hs, out, K, sum(n_per_rank[:peer]), n_per_rank[peer],
            sum(n_per_rank[:rank]), M, MAX_S=MAX_SPLITS, BLOCK=BLOCK, launch_pdl=True,
        )
        return out[:M], out[M:]

    def exchange_and_verify(self, local, md, K: int, input_batch):
        """Compact select + all_gather + fused prep/verify (zero dense rebuild, zero internal allocs)."""
        if COMPACT_FUSED != "1":
            return self._exchange_and_verify_r21(local, md, K, input_batch)
        from vllm.distributed.communication_op import tensor_model_parallel_all_gather
        from vllm.v1.worker.gpu.sample.output import SamplerOutput

        n, W = md.num_logits_per_rank, local.shape[1]
        assert local.dtype == torch.bfloat16 and len(n) == 2 and W + BUCKETS[-1] <= self.vocab <= 2 * W
        local = local.contiguous()
        dev = local.device
        n_own = n[self.rank]
        peer, M = 1 - self.rank, max(n)
        sc = self._ensure_scratch(local.shape[0], M + n_own, K, max(n_own, 1), dev)
        send, own = self._select_scratch(local, K, n, self.rank, min(W, self.vocab - self.rank * W), sc)
        gathered = tensor_model_parallel_all_gather(send, 0)
        if input_batch.num_reqs == 0:
            return None

        r = self.runner
        s, rs = r.sampler, r.rejection_sampler
        st = s.sampling_states
        peer_keys = gathered[peer * M : peer * M + n_own]
        KK = 2 * K
        lb = s.logits_processors[0]
        cand_ids = sc["cand_ids"].view(-1)[: n_own * KK].view(n_own, KK)
        cand_val = sc["cand_val"].view(-1)[: n_own * KK].view(n_own, KK)
        _compact_prep_fused_kernel[(n_own,)](
            own,
            peer_keys,
            cand_ids,
            cand_val,
            input_batch.expanded_idx_mapping,
            input_batch.logits_indices,
            input_batch.positions,
            st.temperature.gpu,
            st.min_p.gpu,
            st.top_k.gpu,
            st.top_p.gpu,
            lb.min_lens.gpu,
            lb.num_stop_token_ids.gpu,
            lb.stop_token_ids.gpu,
            lb.stop_token_ids.gpu.stride(0),
            self.rank * W,
            peer * W,
            self.vocab,
            K=K,
            KK=KK,
            launch_pdl=True,
        )

        n_reqs = input_batch.num_reqs
        max_out = rs.num_speculative_steps + 1
        sampled = torch.empty((n_reqs, max_out), dtype=torch.int64, device=dev)
        num_sampled = torch.empty((n_reqs,), dtype=torch.int32, device=dev)
        num_rejected = torch.empty((n_reqs,), dtype=torch.int32, device=dev)
        sq = rs.flan_sq
        _compact_verify_fused_kernel[(n_reqs,)](
            cand_ids,
            cand_val,
            input_batch.input_ids,
            input_batch.positions,
            input_batch.logits_indices,
            input_batch.expanded_local_pos,
            s.req_states.prefill_len.gpu,
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            st.temperature.gpu,
            st.seeds.gpu,
            sq.q_scores if sq is not None else cand_val,
            sq.q_ids if sq is not None else cand_ids,
            sq.temp if sq is not None else st.temperature.gpu,
            sq.stats if sq is not None else num_sampled,
            sampled,
            num_sampled,
            num_rejected,
            sampled.stride(0),
            MAX_OUT=max_out,
            KK=KK,
            SPARSE_Q=sq is not None,
            SPARSE_STRIDE=sq.q_stride if sq is not None else 1,
            SPARSE_TOPK=sq.top_k if sq is not None else 1,
            SPARSE_TOPM=sq.top_m if sq is not None else 1,
            SPARSE_BLOCK=sq.block if sq is not None else 1,
            launch_pdl=True,
        )
        return SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
            sampling_mask_tensors=None,
        )

    def _exchange_and_verify_r21(self, local, md, K: int, input_batch):
        """Compact select + all_gather + _compact_prep_kernel + _compact_verify_kernel (zero dense rebuild)."""
        from vllm.distributed.communication_op import tensor_model_parallel_all_gather
        from vllm.v1.worker.gpu.input_batch import get_num_sampled_and_rejected
        from vllm.v1.worker.gpu.sample.output import SamplerOutput
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler import gather_draft_sampled

        n, W = md.num_logits_per_rank, local.shape[1]
        assert local.dtype == torch.bfloat16 and len(n) == 2 and W + BUCKETS[-1] <= self.vocab <= 2 * W
        local = local.contiguous()
        send, own = select(local, K, n, self.rank, min(W, self.vocab - self.rank * W))
        gathered = tensor_model_parallel_all_gather(send, 0)
        if input_batch.num_reqs == 0:
            return None

        r = self.runner
        s, rs = r.sampler, r.rejection_sampler
        st = s.sampling_states
        dev = local.device
        n_own = n[self.rank]
        peer, M = 1 - self.rank, max(n)
        peer_keys = gathered[peer * M : peer * M + n_own]
        KK = 2 * K

        draft_sampled, pos = gather_draft_sampled(
            input_batch.input_ids,
            input_batch.positions,
            input_batch.logits_indices,
            input_batch.expanded_idx_mapping,
            input_batch.expanded_local_pos,
            s.req_states.prefill_len.gpu,
        )

        lb = s.logits_processors[0]
        cand_ids = torch.empty((n_own, KK), dtype=torch.int32, device=dev)
        cand_val = torch.empty((n_own, KK), dtype=torch.float32, device=dev)
        _compact_prep_kernel[(n_own,)](
            own,
            peer_keys,
            cand_ids,
            cand_val,
            input_batch.expanded_idx_mapping,
            pos,
            st.temperature.gpu,
            st.min_p.gpu,
            st.top_k.gpu,
            st.top_p.gpu,
            lb.min_lens.gpu,
            lb.num_stop_token_ids.gpu,
            lb.stop_token_ids.gpu,
            lb.stop_token_ids.gpu.stride(0),
            self.rank * W,
            peer * W,
            self.vocab,
            K=K,
            KK=KK,
        )

        n_reqs = input_batch.num_reqs
        sampled = torch.full((n_reqs, rs.num_speculative_steps + 1), -1, dtype=torch.int64, device=dev)
        num_sampled = torch.empty((n_reqs,), dtype=torch.int32, device=dev)
        sq = rs.flan_sq
        _compact_verify_kernel[(n_reqs,)](
            cand_ids,
            cand_val,
            draft_sampled,
            pos,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            st.temperature.gpu,
            st.seeds.gpu,
            sq.q_scores if sq is not None else cand_val,
            sq.q_ids if sq is not None else cand_ids,
            sq.temp if sq is not None else st.temperature.gpu,
            sq.stats if sq is not None else num_sampled,
            sampled,
            num_sampled,
            sampled.stride(0),
            KK=KK,
            SPARSE_Q=sq is not None,
            SPARSE_STRIDE=sq.q_stride if sq is not None else 1,
            SPARSE_TOPK=sq.top_k if sq is not None else 1,
            SPARSE_TOPM=sq.top_m if sq is not None else 1,
            SPARSE_BLOCK=sq.block if sq is not None else 1,
        )

        num_sampled, num_rejected = get_num_sampled_and_rejected(
            num_sampled,
            input_batch.seq_lens,
            input_batch.cu_num_logits,
            input_batch.idx_mapping,
            s.req_states.prefill_len.gpu,
        )
        return SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
            sampling_mask_tensors=None,
        )

    def exchange(self, local, md, K: int):
        """Replaces all_to_all_vocab_shards on a planned step; verify mode also returns upstream's result."""
        from vllm.distributed.communication_op import tensor_model_parallel_all_gather

        n, W = md.num_logits_per_rank, local.shape[1]
        assert local.dtype == torch.bfloat16 and len(n) == 2 and W + BUCKETS[-1] <= self.vocab <= 2 * W
        local = local.contiguous()
        send, own = select(local, K, n, self.rank, min(W, self.vocab - self.rank * W))
        out, cand = rebuild(local, own, tensor_model_parallel_all_gather(send, 0), n, self.rank, K)
        self.armed = (cand, W)
        if not self.verify:
            _tts._FLAN_CAND_CUT = self._cut
            return out
        from vllm.v1.worker.gpu.sample.batch_shard import all_to_all_vocab_shards

        self.fast_logits = out
        _tts._FLAN_CAND_CUT = self._record
        return all_to_all_vocab_shards(local, n, md.num_local_logits)

    def _cut(self, logits, k, p):
        cut(logits, k, p, self.armed[0], self.rank, self.armed[1])
        self.cuts += 1
        if self.verify:
            self.fast_p = logits.clone()
        return logits

    def _record(self, logits, k, p):
        """Verify mode, upstream's call: the image's filter (apply_top_k_top_p's dispatch here), its P and its
        per-row path (`state`: >= 0 a tier, < -1 the histogram / radix path)."""
        out = _ttt.apply_top_k_top_p_triton(logits, k, p)
        state = _ttt.buffers(out.device, out.shape[0], out.shape[1])["state"][: out.shape[0]]
        self.ref = (out.clone(), state.clone())
        return out

    def after_sample(self, logits, batch, ref_out):
        """Disarm; in verify mode run the owner's sampler on the rebuilt rows and count mismatches by class."""
        _tts._FLAN_CAND_CUT = None
        if not self.verify:
            self.armed = None
            return None
        r, fast = self.runner, self.fast_logits[:, : self.vocab]
        if r.masked_token_ids is not None:
            fast.index_fill_(-1, r.masked_token_ids, float("-inf"))
        _tts._FLAN_CAND_CUT = self._cut
        if batch.num_reqs == 0:
            out = None
        elif batch.num_draft_tokens == 0 or r.rejection_sampler is None:
            out = r.sampler(fast, batch)
        else:
            out = r.rejection_sampler(fast, batch, r.speculator.draft_logits)
        _tts._FLAN_CAND_CUT = None
        step = None if out is None else self._compare(batch, ref_out, out)
        if step is not None:
            self.counts = step if self.counts is None else self.counts + step
        self.armed = self.fast_logits = self.ref = self.fast_p = None
        return step

    def _compare(self, batch, ref, out):
        st = self.runner.sampler.sampling_states
        idx, dev = batch.idx_mapping_np, ref.sampled_token_ids.device
        greedy = st.temperature.np[idx] == 0.0
        cls = np.where(greedy, 0, np.where(st.top_p.np[idx] >= 1.0, 1, 2))
        nrow, n = np.diff(batch.cu_num_logits_np), idx.shape[0]
        req = torch.from_numpy(np.repeat(np.arange(n), nrow)).to(dev)
        cols = torch.arange(ref.sampled_token_ids.shape[1], device=dev)
        bad = (ref.num_sampled != out.num_sampled) | ((ref.sampled_token_ids != out.sampled_token_ids)
                                                      & (cols < ref.num_sampled[:, None])).any(1)
        resid = torch.zeros_like(bad)
        if self.ref is not None and self.fast_p is not None:  # a top-k step: compare P (greedy rows: argmax)
            (p_ref, state), p_fast = self.ref, self.fast_p
            g = torch.from_numpy(np.repeat(greedy, nrow)).to(dev)
            row_bad = torch.where(g, p_ref.argmax(1) != p_fast.argmax(1), (p_ref != p_fast).any(1))
            per_req = torch.zeros(n, dtype=torch.int64, device=dev)
            bad |= per_req.index_add(0, req, row_bad.long()) > 0
            resid = per_req.index_add(0, req, (state < -1).long()) > 0
        c = torch.from_numpy(cls).to(dev)
        slot = c + ((c == 2) & resid).long()
        step = torch.zeros(8, dtype=torch.int64, device=dev)
        step.index_add_(0, 2 * slot, torch.ones_like(slot)).index_add_(0, 2 * slot + 1, bad.long())
        return step


def from_env(runner) -> CandExchange | None:
    """None unless FLAN_CAND_SAMPLE is 1 or verify and both TP ranks meet the preconditions (one boot all-gather)."""
    if MODE == "0":
        return None
    import torch.distributed as dist

    from vllm.distributed.parallel_state import get_tp_group
    from vllm.v1.worker.gpu.sample.bad_words import BadWordsState
    from vllm.v1.worker.gpu.sample.logit_bias import LogitBiasState
    from vllm.v1.worker.gpu.sample.penalties import PenaltiesState
    from vllm.v1.worker.gpu.sample.sampler import Sampler
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler

    s, rs, bs, pc = runner.sampler, runner.rejection_sampler, runner.batch_sharder, runner.parallel_config
    checks = {
        "tp2_pp1_no_cp": (pc.tensor_parallel_size, pc.pipeline_parallel_size, pc.decode_context_parallel_size,
                          pc.prefill_context_parallel_size) == (2, 1, 1, 1),
        "sharder": bs is not None and bs.draft_logits is None and not bs.adaptive_verification_enabled,
        "sampler": type(s) is Sampler and not s.compute_nans and s.trace_replay_state is None
        and not s.return_sampling_mask and [type(x) for x in s.logits_processors]
        == [LogitBiasState, PenaltiesState, BadWordsState],
        "rejection": rs is None or (type(rs) is RejectionSampler and rs.sampler is s and rs.watermark_key is None
                                    and not rs.use_block_verification and rs.fly_window_size == 0
                                    and rs.synthetic_conditional_rates is None
                                    and not rs.enable_adaptive_verification),
        "draft_logits": getattr(runner.speculator, "draft_logits", None) is None,
        "bf16": runner.model_config.dtype == torch.bfloat16,
        "hook": hasattr(_tts, "_FLAN_CAND_CUT"),  # the generated topk_topp_sampler.py is mounted
        "filter": _ttt.is_supported(runner.vocab_size),
    }
    tp = get_tp_group()
    mine = (MODE, TOPP, BUCKETS, sorted(k for k, v in checks.items() if not v), runner.vocab_size,
            bool(s.use_flashinfer or s.use_xpu_sampler))
    every = [None] * tp.world_size
    dist.all_gather_object(every, mine, group=tp.cpu_group)
    if mine[3] or any(x != mine for x in every):
        logger.warning("flan cand-sample: off (per rank: switch, top-p, K buckets, failed preconditions, vocab, "
                       "fused sampler): %s", every)
        return None
    logger.info("flan cand-sample: on, mode %s, top-p rows %s, K buckets %s", MODE, TOPP == "1", BUCKETS)
    return CandExchange(runner, tp.rank_in_group, MODE == "verify", TOPP == "1")
