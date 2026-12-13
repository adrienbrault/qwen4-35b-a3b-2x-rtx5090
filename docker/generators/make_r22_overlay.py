#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Generate flan's r22 lossless speedup overlay on top of r21 + image 2926befc.

Produces a self-contained overlay directory (with SHA256SUMS) containing:
  1. vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py       (exact r21)
  2. vllm/v1/worker/gpu/model_runner.py                    (exact r21)
  3. vllm/v1/worker/gpu/sample/cand_exchange.py            (r21 + zero-alloc scratch + fused gather_draft_sampled
                                                            + tail -1 fill + inline get_num_sampled_and_rejected + PDL)
  4. vllm/models/qwen4_exp/nvidia/low_latency_gemm.py      (r17 verify-gemm + r22 target & drafter mid-M Triton plans)
  5. vllm/model_executor/models/qwen3_dflash.py            (hooks enable_qwen4_exp_low_latency_gemm when FLAN_R22_MIDM=1)

All r22 additions are gated behind FLAN_COMPACT_FUSED=1 (default 1 when FLAN_COMPACT_VERIFY=1) and
FLAN_R22_MIDM=1 (default 0 unless set in serve.sh).
"""
import argparse
import ast
import hashlib
import shutil
import sys
from pathlib import Path


FUSED_KERNELS = '''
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
'''


FUSED_EXCHANGE = '''    def _ensure_scratch(self, rows: int, out_rows: int, K: int, n_own: int, dev):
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

    def _exchange_and_verify_r21(self, local, md, K: int, input_batch):'''


R22_MIDM_PATCH = '''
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
'''


def patch_cand_exchange(src: str) -> str:
    anchor1 = "class CandExchange:"
    assert src.count(anchor1) == 1
    src = src.replace(anchor1, FUSED_KERNELS + "\n\n" + anchor1, 1)

    anchor2 = "    def exchange_and_verify(self, local, md, K: int, input_batch):"
    assert src.count(anchor2) == 1
    src = src.replace(anchor2, FUSED_EXCHANGE, 1)
    ast.parse(src, "cand_exchange.py")
    return src


def patch_low_latency_gemm(src: str) -> str:
    anchor = '_FLAN_VERIFY = os.environ.get("FLAN_MAIN_VERIFY_GEMM", "0")'
    assert src.count(anchor) == 1
    src = src.replace(anchor, R22_MIDM_PATCH + "\n" + anchor, 1)
    ast.parse(src, "low_latency_gemm.py")
    return src


def patch_qwen3_dflash(src: str) -> str:
    anchor = """        self.model = self.model_cls(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "model"),
            start_layer_id=target_layer_num,
        )"""
    assert src.count(anchor) == 1
    repl = anchor + """
        if __import__("os").environ.get("FLAN_R22_MIDM", "0") == "1":
            from vllm.models.qwen4_exp.nvidia.low_latency_gemm import (
                enable_qwen4_exp_low_latency_gemm,
            )
            enable_qwen4_exp_low_latency_gemm(self.model, self.draft_model_config.dtype)"""
    src = src.replace(anchor, repl, 1)
    ast.parse(src, "qwen3_dflash.py")
    return src


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--r21-dir", required=True)
    ap.add_argument("--vllm-pkg", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    r21 = Path(args.r21_dir)
    vpkg = Path(args.vllm_pkg)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    files = {}
    # 1 & 2: exact r21 qsa_indexer.py and model_runner.py
    for rel in (
        "vllm/models/qwen4_exp/nvidia/ops/qsa_indexer.py",
        "vllm/v1/worker/gpu/model_runner.py",
    ):
        files[rel] = (r21 / rel).read_text()

    # 3: patched cand_exchange.py
    ce_rel = "vllm/v1/worker/gpu/sample/cand_exchange.py"
    files[ce_rel] = patch_cand_exchange((r21 / ce_rel).read_text())

    # 4: patched low_latency_gemm.py
    llg_rel = "vllm/models/qwen4_exp/nvidia/low_latency_gemm.py"
    files[llg_rel] = patch_low_latency_gemm((vpkg / "models/qwen4_exp/nvidia/low_latency_gemm.py").read_text())

    # 5: patched qwen3_dflash.py
    df_rel = "vllm/model_executor/models/qwen3_dflash.py"
    files[df_rel] = patch_qwen3_dflash((vpkg / "model_executor/models/qwen3_dflash.py").read_text())

    sums = []
    for rel, content in sorted(files.items()):
        dst = out / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(content)
        h = hashlib.sha256(dst.read_bytes()).hexdigest()
        sums.append(f"{h}  {rel}")
    (out / "SHA256SUMS").write_text("\n".join(sums) + "\n")
    ov_sha = hashlib.sha256((out / "SHA256SUMS").read_bytes()).hexdigest()[:16]
    print(f"r22 overlay built: {out} (sha16={ov_sha}, {len(files)} files)")


if __name__ == "__main__":
    main()
