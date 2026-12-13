#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate flan's r21 lossless speedup overlay for image 2926befc + sparse-q.

Produces a self-contained overlay directory (with SHA256SUMS) containing:
  1. vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py
     - Adds FLAN_QSA_PERSISTENT_PROGS (int, default 0): SM-bounded persistent grid + PDL
       for _qsa_mqa_paged_uniform_kernel (FULL-CUDA-graph safe across 1..524,288 tokens).
     - Preserves image's baked FLAN_QSA_BOUNDED_TOPK hook (flan_bounded_topk.so).
  2. vllm/v1/worker/gpu/sample/cand_exchange.py
     - Adds FLAN_COMPACT_VERIFY (0 | 1 | verify, default 0): bypasses dense [n_own, 248320]
       rebuild, fp32 copy, top-k/top-p fill, and O(V) rejection/residual scan by running
       _compact_prep_kernel + _compact_verify_kernel directly on the 2K <= 512 exchanged
       candidates (with exact flan_sparse_q + murmur3 Gumbel parity).
  3. vllm/v1/worker/gpu/model_runner.py (based on sparse-q's model_runner.py)
     - Routes eligible steps to cand_exchange.exchange_and_verify when FLAN_COMPACT_VERIFY
       is enabled.

Usage:
    python3 -I make_r21_overlay.py <qsa_indexer.py> <cand_exchange.py> <sparse_q_model_runner.py> <out_dir>
"""
import hashlib
import py_compile
import sys
from pathlib import Path

QSA_SHA256 = "b6667d447c23177b0719e11f5642404132329f4468cce68ef795ce6b8e61a8eb"
CAND_SHA256 = "05d7fa3f519aa29a6e0629acae68cf5c49f31dcef7a3596cb81f35f9bd7d2c59"

QSA_REL = "vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py"
CAND_REL = "vllm/v1/worker/gpu/sample/cand_exchange.py"
MR_REL = "vllm/v1/worker/gpu/model_runner.py"

# --- 1. qsa_indexer.py patches ---
QSA_ENV_ANCHOR = "_TOPK_WORKSPACE_BYTES = 1024 * 1024\n_DECODE_BLOCK_N = 64\n"
QSA_ENV_REPL = '''_TOPK_WORKSPACE_BYTES = 1024 * 1024
_DECODE_BLOCK_N = 64
import os as _flan_p_os
_FLAN_QSA_PERSISTENT_PROGS = int(_flan_p_os.environ.get("FLAN_QSA_PERSISTENT_PROGS", "0") or "0")
if _FLAN_QSA_PERSISTENT_PROGS < 0:
    raise ValueError(f"FLAN_QSA_PERSISTENT_PROGS must be >= 0, got {_FLAN_QSA_PERSISTENT_PROGS}")
'''

QSA_KERN_ANCHOR = "@triton.jit\ndef _qsa_mqa_paged_uniform_kernel(\n"
QSA_KERN_REPL = '''@triton.jit
def _flan_qsa_mqa_paged_persistent_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    visible_blocks_ptr,
    logits_ptr,
    stride_q_row,
    stride_q_head,
    stride_cache_block,
    stride_cache_token,
    stride_table_req,
    stride_logits_row,
    PAGE_SIZE: tl.constexpr,
    PAGE_TABLE_WIDTH: tl.constexpr,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    DECODE_QUERY_LEN: tl.constexpr,
    BLOCK_N: tl.constexpr,
    GRID_Y: tl.constexpr,
    STAGES: tl.constexpr,
    launch_pdl: tl.constexpr = False,
) -> None:
    if launch_pdl:
        tl.extra.cuda.gdc_launch_dependents()
    NUM_COLUMNS: tl.constexpr = PAGE_TABLE_WIDTH * PAGE_SIZE
    DECODE_QUERY_LEN_PADDED: tl.constexpr = triton.next_power_of_2(DECODE_QUERY_LEN)
    NUM_HEADS_PADDED: tl.constexpr = triton.next_power_of_2(NUM_HEADS)
    BLOCK_D: tl.constexpr = max(16, triton.next_power_of_2(HEAD_DIM))
    request = tl.program_id(0)
    pid_y = tl.program_id(1)
    query_offsets = tl.arange(0, DECODE_QUERY_LEN_PADDED)
    valid_query_offsets = query_offsets < DECODE_QUERY_LEN
    rows = request * DECODE_QUERY_LEN + query_offsets
    visible = tl.load(
        visible_blocks_ptr + rows,
        mask=valid_query_offsets,
        other=0,
    )
    max_visible = tl.max(visible, axis=0)
    num_live_tiles = tl.minimum(
        tl.cdiv(max_visible, BLOCK_N),
        tl.cdiv(NUM_COLUMNS, BLOCK_N),
    )
    if pid_y >= num_live_tiles:
        return
    dims = tl.arange(0, BLOCK_D)
    n = tl.arange(0, DECODE_QUERY_LEN_PADDED * NUM_HEADS_PADDED)
    query_offset = n // NUM_HEADS_PADDED
    head = n % NUM_HEADS_PADDED
    valid_query = (query_offset < DECODE_QUERY_LEN) & (head < NUM_HEADS)
    if launch_pdl:
        tl.extra.cuda.gdc_wait()
    query = tl.load(
        q_ptr
        + (request * DECODE_QUERY_LEN + query_offset)[None, :] * stride_q_row
        + head[None, :] * stride_q_head
        + dims[:, None],
        mask=valid_query[None, :] & (dims[:, None] < HEAD_DIM),
        other=0.0,
    )
    column_offsets = tl.arange(0, BLOCK_N)
    for tile in tl.range(pid_y, num_live_tiles, GRID_Y, num_stages=STAGES):
        columns = tile * BLOCK_N + column_offsets
        live = columns < max_visible
        logical_page = tl.minimum(columns // PAGE_SIZE, PAGE_TABLE_WIDTH - 1)
        page_offset = columns % PAGE_SIZE
        physical_page = tl.load(
            page_table_ptr + request * stride_table_req + logical_page,
            mask=live,
            other=0,
        )
        keys = tl.load(
            k_cache_ptr
            + physical_page[:, None].to(tl.int64) * stride_cache_block
            + page_offset[:, None] * stride_cache_token
            + dims[None, :],
            mask=live[:, None] & (dims[None, :] < HEAD_DIM),
            other=0.0,
            eviction_policy="evict_first",
        )
        scores = tl.dot(keys, query, out_dtype=tl.float32)
        scores = tl.where(valid_query[None, :], tl.maximum(scores, 0.0), 0.0)
        scores = tl.reshape(
            scores,
            (BLOCK_N, DECODE_QUERY_LEN_PADDED, NUM_HEADS_PADDED),
        )
        score = tl.sum(scores, axis=2)
        tl.store(
            logits_ptr + rows[None, :] * stride_logits_row + columns[:, None],
            score,
            mask=valid_query_offsets[None, :]
            & (columns[:, None] < NUM_COLUMNS)
            & (columns[:, None] < visible[None, :]),
        )


@triton.jit
def _qsa_mqa_paged_uniform_kernel(
'''

QSA_CALL_ANCHOR = '''    tiles_per_program = _decode_tiles_per_program(num_requests, columns)
    use_pdl = _use_decode_pdl(num_requests, columns, tiles_per_program)
    grid = (
        num_requests,
        triton.cdiv(columns, _DECODE_BLOCK_N * tiles_per_program),
    )
    _qsa_mqa_paged_uniform_kernel[grid](
        q,
        k_cache,
        page_table,
        visible_blocks,
        logits,
        *q.stride()[:-1],
        *k_cache.stride()[:2],
        *page_table.stride()[:-1],
        *logits.stride()[:-1],
        PAGE_SIZE=k_cache.shape[1],
        PAGE_TABLE_WIDTH=page_table.shape[1],
        NUM_HEADS=q.shape[1],
        HEAD_DIM=q.shape[2],
        DECODE_QUERY_LEN=decode_query_len,
        BLOCK_N=_DECODE_BLOCK_N,
        TILES_PER_PROG=tiles_per_program,
        STAGES=2,
        launch_pdl=use_pdl,
        # tuned on GB300
        num_warps=1 if k_cache.dtype == torch.float8_e4m3fn else 2,
    )'''

QSA_CALL_REPL = '''    if _FLAN_QSA_PERSISTENT_PROGS > 0:
        grid_y = min(
            triton.cdiv(columns, _DECODE_BLOCK_N),
            max(1, _FLAN_QSA_PERSISTENT_PROGS // num_requests),
        )
        use_pdl = current_platform.is_arch_support_pdl() and (num_requests * grid_y <= 8192)
        _flan_qsa_mqa_paged_persistent_kernel[(num_requests, grid_y)](
            q,
            k_cache,
            page_table,
            visible_blocks,
            logits,
            *q.stride()[:-1],
            *k_cache.stride()[:2],
            *page_table.stride()[:-1],
            *logits.stride()[:-1],
            PAGE_SIZE=k_cache.shape[1],
            PAGE_TABLE_WIDTH=page_table.shape[1],
            NUM_HEADS=q.shape[1],
            HEAD_DIM=q.shape[2],
            DECODE_QUERY_LEN=decode_query_len,
            BLOCK_N=_DECODE_BLOCK_N,
            GRID_Y=grid_y,
            STAGES=2,
            launch_pdl=use_pdl,
            num_warps=1 if k_cache.dtype == torch.float8_e4m3fn else 2,
        )
    else:
        tiles_per_program = _decode_tiles_per_program(num_requests, columns)
        use_pdl = _use_decode_pdl(num_requests, columns, tiles_per_program)
        grid = (
            num_requests,
            triton.cdiv(columns, _DECODE_BLOCK_N * tiles_per_program),
        )
        _qsa_mqa_paged_uniform_kernel[grid](
            q,
            k_cache,
            page_table,
            visible_blocks,
            logits,
            *q.stride()[:-1],
            *k_cache.stride()[:2],
            *page_table.stride()[:-1],
            *logits.stride()[:-1],
            PAGE_SIZE=k_cache.shape[1],
            PAGE_TABLE_WIDTH=page_table.shape[1],
            NUM_HEADS=q.shape[1],
            HEAD_DIM=q.shape[2],
            DECODE_QUERY_LEN=decode_query_len,
            BLOCK_N=_DECODE_BLOCK_N,
            TILES_PER_PROG=tiles_per_program,
            STAGES=2,
            launch_pdl=use_pdl,
            # tuned on GB300
            num_warps=1 if k_cache.dtype == torch.float8_e4m3fn else 2,
        )'''

# --- 2. cand_exchange.py patches ---
CAND_ENV_ANCHOR = 'from vllm.triton_utils import tl, triton\n'
CAND_ENV_REPL = '''from vllm.triton_utils import tl, tldevice, triton
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax, tl_rand32
'''

CAND_MODE_ANCHOR = 'TOPP = os.environ.get("FLAN_CAND_SAMPLE_TOPP", "1")\n'
CAND_MODE_REPL = '''TOPP = os.environ.get("FLAN_CAND_SAMPLE_TOPP", "1")
COMPACT_VERIFY = os.environ.get("FLAN_COMPACT_VERIFY") or "0"
if COMPACT_VERIFY not in ("0", "1"):
    raise ValueError(f"FLAN_COMPACT_VERIFY must be 0 or 1, not {COMPACT_VERIFY!r}")
'''

CAND_KERNELS = '''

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
'''

CAND_METHODS_ANCHOR = "    def exchange(self, local, md, K: int):\n"
CAND_METHODS_REPL = '''    def can_compact_verify(self, global_batch) -> bool:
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

    def exchange_and_verify(self, local, md, K: int, input_batch):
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
'''

# --- 3. model_runner.py patch ---
MR_ANCHOR = '''            if flan_cand_k is not None:  # flan overlay (flan/qwen4-35b/tools/make_cand_overlay.py)
                logits = self.cand_exchange.exchange(
                    local_logits, shard_metadata, flan_cand_k
                )
            else:
                logits = all_to_all_vocab_shards(
                    local_logits,
                    shard_metadata.num_logits_per_rank,
                    shard_metadata.num_local_logits,
                )
            logits = logits[:, : self.vocab_size]'''

MR_REPL = '''            if flan_cand_k is not None and self.cand_exchange.can_compact_verify(global_input_batch):
                sampler_output = self.cand_exchange.exchange_and_verify(
                    local_logits, shard_metadata, flan_cand_k, input_batch
                )
                assert self.sampler is not None
                sampler_output = gather_sampler_output(
                    sampler_output,
                    shard_metadata,
                    device=self.device,
                    global_batch=global_input_batch,
                    local_batch=input_batch,
                    gather_num_nans=self.sampler.compute_nans,
                    logprobs_dims=None,
                )
                assert sampler_output is not None
                return sampler_output, sampler_output.num_sampled, sampler_output.num_rejected
            if flan_cand_k is not None:  # flan overlay (flan/qwen4-35b/tools/make_cand_overlay.py)
                logits = self.cand_exchange.exchange(
                    local_logits, shard_metadata, flan_cand_k
                )
            else:
                logits = all_to_all_vocab_shards(
                    local_logits,
                    shard_metadata.num_logits_per_rank,
                    shard_metadata.num_local_logits,
                )
            logits = logits[:, : self.vocab_size]'''


def patch_once(text: str, name: str, anchor: str, repl: str) -> str:
    n = text.count(anchor)
    assert n == 1, f"{name}: anchor count={n}"
    return text.replace(anchor, repl, 1)


def main() -> int:
    if len(sys.argv) != 5:
        raise SystemExit(f"usage: {sys.argv[0]} <qsa_indexer.py> <cand_exchange.py> <sq_model_runner.py> <out_dir>")
    qsa_src, cand_src, mr_src, out_dir = [Path(x) for x in sys.argv[1:]]

    # 1. qsa_indexer.py
    qsa_raw = qsa_src.read_bytes()
    assert hashlib.sha256(qsa_raw).hexdigest() == QSA_SHA256, "qsa_indexer.py sha256 mismatch"
    qsa_txt = qsa_raw.decode("utf-8")
    qsa_txt = patch_once(qsa_txt, "qsa_env", QSA_ENV_ANCHOR, QSA_ENV_REPL)
    qsa_txt = patch_once(qsa_txt, "qsa_kern", QSA_KERN_ANCHOR, QSA_KERN_REPL)
    qsa_txt = patch_once(qsa_txt, "qsa_call", QSA_CALL_ANCHOR, QSA_CALL_REPL)

    # 2. cand_exchange.py
    cand_raw = cand_src.read_bytes()
    assert hashlib.sha256(cand_raw).hexdigest() == CAND_SHA256, "cand_exchange.py sha256 mismatch"
    cand_txt = cand_raw.decode("utf-8")
    cand_txt = patch_once(cand_txt, "cand_env", CAND_ENV_ANCHOR, CAND_ENV_REPL)
    cand_txt = patch_once(cand_txt, "cand_mode", CAND_MODE_ANCHOR, CAND_MODE_REPL)
    cand_txt = patch_once(cand_txt, "cand_methods", CAND_METHODS_ANCHOR, CAND_METHODS_REPL)
    cand_txt = cand_txt.replace("class CandExchange:\n", CAND_KERNELS + "\n\nclass CandExchange:\n", 1)

    # 3. model_runner.py
    mr_txt = mr_src.read_text(encoding="utf-8")
    mr_txt = patch_once(mr_txt, "mr_sample", MR_ANCHOR, MR_REPL)

    sums = []
    for rel, txt in [(QSA_REL, qsa_txt), (CAND_REL, cand_txt), (MR_REL, mr_txt)]:
        dst = out_dir / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(txt, encoding="utf-8")
        py_compile.compile(str(dst), doraise=True)
        h = hashlib.sha256(dst.read_bytes()).hexdigest()
        sums.append(f"{h}  {rel}\n")
        print(f"Wrote {rel} ({h[:12]})")

    sums_path = out_dir / "SHA256SUMS"
    sums_path.write_text("".join(sums), encoding="utf-8")
    sums_h = hashlib.sha256(sums_path.read_bytes()).hexdigest()
    print(f"SHA256SUMS={sums_h}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
