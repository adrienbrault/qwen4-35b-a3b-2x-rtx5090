# SPDX-License-Identifier: Apache-2.0
# flan overlay (sparse-q, flan/qwen4-35b/tools/make_sparse_q_overlay.py): a new file, for image 2926befc only.
"""Sampled DFlash2 proposals verified against the walk's own sparse q ("draft_sample_method": "sparse").

Walk (dflash2/speculator.py calls SparseDraftQ.walk instead of CandidateSampler.sample): draft i of a request is
sampled from q_i = softmax(top-m(selector row i) / T_q), T_q = the speculator's own temperature[req_state] (written per
request of the step by the DFlash prepare kernel from the runner's draft_temperature = tau * T, 0 for greedy requests).
T_q == 0 is the image's argmax walk, bit for bit. The realized row (16 fp32 scores, 16 candidate ids) is stored at
(req_state * 7 + i) * 16, whatever K this step drafts (qrows swaps the loop count, not this stride).
Verify (rejection_sampler_utils.py, SPARSE_Q): the image's own rejection_sample reads that row for log q(draft) in the
ratio test and for q in the residual (p - q)+; T_q == 0 keeps today's one-hot q, per row. u, the Gumbel draw, the
bonus token, -1 placeholders, the insert, processors, logprobs, cand and batch sharding are the image's code. The
temperature buffer is the mode record: it is only written when the request is proposed again, which is after its
drafts are verified, so a request that skips a step is verified at the temperature its drafts were walked at.
One top-m/q helper (flan_sparse_q_logits) serves the walk and the verifier: rank on the raw fp32 scores by
(-score, index), keep rank < m, then divide by T_q.

FLAN_SPARSE_Q_SHADOW=1 (debug, off by default): scatter the same masked rows into a dense [max_reqs, 7, V] fp32
DraftLogitsCache-shaped tensor (about 111 MB at 16 x 248,320, allocated at model load, so the KV pool shrinks) and
rerun the image's dense HAS_DRAFT_LOGITS path on every verify, counting requests whose num_sampled or final token
differ; before each propose, all-gather the previous drafts and count rows equal across TP ranks.
FLAN_SPARSE_Q_LOG_EVERY=N (default 1000): the counter line every N propose steps.
"""
import os

import numpy as np
import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, tldevice, triton
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax, spec_step_seed

logger = init_logger(__name__)

SHADOW = os.environ.get("FLAN_SPARSE_Q_SHADOW", "").strip()
if SHADOW not in ("", "0", "1"):
    raise ValueError(f"FLAN_SPARSE_Q_SHADOW must be 0 or 1, not {SHADOW!r}")
_EVERY = os.environ.get("FLAN_SPARSE_Q_LOG_EVERY", "").strip() or "1000"
if not _EVERY.isdecimal() or int(_EVERY) < 1:
    raise ValueError(f"FLAN_SPARSE_Q_LOG_EVERY must be a positive integer, not {_EVERY!r}")
LOG_EVERY = int(_EVERY)
# Device counters (int64): drafts verified with a sparse q, drafts of a sampled request verified one-hot (walked at
# T_q 0; expected 0), q misses (a draft outside its row's top-m; expected 0), shadow requests compared, shadow
# num_sampled mismatches, shadow final-token mismatches, draft rows equal / unequal across TP ranks.
SPARSE, ONE_HOT, Q_MISS, SH_REQS, SH_ACCEPT, SH_TOKEN, RANK_EQ, RANK_NE = range(8)


@triton.jit
def flan_sparse_q_logits(scores, offsets, mask, temp, TOPM: tl.constexpr):
    """The q law's logits and support: the top TOPM of the raw fp32 scores by (-score, index) (the lower index wins a
    tie), divided by temp, -inf elsewhere. temp == 0: the raw scores, unmasked (the image's argmax walk)."""
    a = scores[:, None]
    b = scores[None, :]
    beats = ((a > b) | ((a == b) & (offsets[:, None] < offsets[None, :]))) & mask[:, None]
    rank = tl.sum(beats.to(tl.int32), axis=0)
    keep = mask & (rank < TOPM)
    logits = tl.where(keep, scores / tl.where(temp != 0.0, temp, 1.0), float("-inf"))
    return tl.where(temp != 0.0, logits, scores), keep


@triton.jit
def _flan_sparse_q_row(req_state, step, scores_ptr, ids_ptr, temp_ptr, STRIDE: tl.constexpr, TOPK: tl.constexpr,
                       TOPM: tl.constexpr, BLOCK: tl.constexpr):
    """Row (req_state, step) of the walk's buffer: lane offsets, candidate ids, q logits, support, log-sum-exp, T_q."""
    offs = tl.arange(0, BLOCK)
    mask = offs < TOPK
    base = (req_state.to(tl.int64) * STRIDE + step) * TOPK
    scores = tl.load(scores_ptr + base + offs, mask=mask, other=float("-inf"))
    ids = tl.load(ids_ptr + base + offs, mask=mask, other=-1)
    temp = tl.load(temp_ptr + req_state).to(tl.float32)
    logits, keep = flan_sparse_q_logits(scores, offs, mask, temp, TOPM)
    top = tl.max(tl.where(keep, logits, float("-inf")), axis=0)
    lse = top + tl.log(tl.sum(tl.where(keep, tl.exp(logits - top), 0.0), axis=0))
    return offs, ids, logits, keep, lse, temp


@triton.jit
def flan_sparse_q_logprob(token, req_state, step, scores_ptr, ids_ptr, temp_ptr, stats_ptr, STRIDE: tl.constexpr,
                          TOPK: tl.constexpr, TOPM: tl.constexpr, BLOCK: tl.constexpr):
    """log q(token) for draft `step` of the request (-inf outside the row's top-m); T_q == 0: 0.0, the one-hot q of
    today. Counts the draft as SPARSE, ONE_HOT or Q_MISS."""
    offs, ids, logits, keep, lse, temp = _flan_sparse_q_row(req_state, step, scores_ptr, ids_ptr, temp_ptr, STRIDE,
                                                            TOPK, TOPM, BLOCK)
    hit = keep & (ids == token)
    found = tl.max(hit.to(tl.int32), axis=0)
    log_q = tl.max(tl.where(hit, logits, float("-inf")), axis=0) - lse
    tl.atomic_add(stats_ptr + tl.where(temp != 0.0, tl.where(found > 0, 0, 2), 1), 1)
    return tl.where(temp != 0.0, log_q, 0.0)


@triton.jit
def flan_sparse_q_residual(one_hot, target_logits, target_lse, block, req_state, step, scores_ptr, ids_ptr, temp_ptr,
                           STRIDE: tl.constexpr, TOPK: tl.constexpr, TOPM: tl.constexpr, BLOCK: tl.constexpr):
    """The rejected draft's residual log (p - q)+ over this vocab block, q from the row's top-m (the image's formula
    for a dense q: log p + log1p(-q / p) where q < p); T_q == 0: `one_hot`, the image's one-hot residual."""
    offs, ids, logits, keep, lse, temp = _flan_sparse_q_row(req_state, step, scores_ptr, ids_ptr, temp_ptr, STRIDE,
                                                            TOPK, TOPM, BLOCK)
    log_q = tl.zeros_like(target_logits) + float("-inf")
    for j in tl.static_range(TOPK):
        sel = keep & (offs == j)
        token = tl.max(tl.where(sel, ids, -1), axis=0)
        log_q = tl.where(block == token, tl.max(tl.where(sel, logits, float("-inf")), axis=0) - lse, log_q)
    log_p = target_logits - target_lse
    ratio = tl.exp(log_q - log_p)
    sparse = tl.where(ratio < 1.0, log_p + tldevice.log1p(-ratio), float("-inf")).to(tl.float32)
    return tl.where(temp != 0.0, sparse, one_hot)


@triton.jit
def _flan_sparse_walk_kernel(scores_ptr, candidate_ptr, sample_pos_ptr, req_state_ptr, temperature_ptr, seeds_ptr,
                             tokens_ptr, realized_scores_ptr, q_scores_ptr, q_ids_ptr, num_steps: tl.constexpr,
                             top_k: tl.constexpr, BLOCK_K: tl.constexpr, Q_STRIDE: tl.constexpr, TOPM: tl.constexpr):
    """dflash2/speculator.py _selector_walk_kernel with the sparse q: the same rows, chain, seed mix and draft-noise
    salt; the Gumbel draw runs over flan_sparse_q_logits (APPLY_TEMPERATURE=False: the helper divided). Each step's
    realized row is also stored at the request state's fixed-stride q address."""
    row = tl.program_id(0)
    offsets = tl.arange(0, BLOCK_K)
    mask = offsets < top_k
    req_state = tl.load(req_state_ptr + row * num_steps)
    valid = req_state >= 0
    temperature = tl.load(temperature_ptr + req_state, mask=valid, other=0.0)
    seed = tl.load(seeds_ptr + req_state, mask=valid, other=0)
    previous = 0
    for step in range(num_steps):
        flat = row * num_steps + step
        score_base = (flat * top_k + previous) * top_k
        scores = tl.load(scores_ptr + score_base + offsets, mask=mask & valid, other=float("-inf")).to(tl.float32)
        candidate_base = flat * top_k
        candidates = tl.load(candidate_ptr + candidate_base + offsets, mask=mask & valid, other=0)
        # sample_pos is the predicted token's position P; the draw is keyed by P-1 (as the image's walk).
        sample_pos = tl.load(sample_pos_ptr + flat) - 1
        logits, keep = flan_sparse_q_logits(scores, offsets, mask, temperature, TOPM)
        _, index = gumbel_noised_argmax(
            logits,
            candidates,
            keep & valid,
            spec_step_seed(seed, step),
            sample_pos,
            temperature,
            IS_DRAFTING=True,
            USE_FP64=False,
            APPLY_TEMPERATURE=False,
        )
        tl.store(realized_scores_ptr + candidate_base + offsets, scores, mask=mask & valid)
        q_base = (req_state.to(tl.int64) * Q_STRIDE + step) * top_k
        tl.store(q_scores_ptr + q_base + offsets, scores, mask=mask & valid)
        tl.store(q_ids_ptr + q_base + offsets, candidates.to(tl.int32), mask=mask & valid)
        token = tl.load(candidate_ptr + candidate_base + index, mask=valid, other=0)
        tl.store(tokens_ptr + flat, token, mask=valid)
        previous = index


def flan_sparse_q_kernel_args(sq) -> dict:
    """The sparse-q keyword arguments of _rejection_kernel / _resample_kernel; None: SPARSE_Q off (compiled out)."""
    if sq is None:
        return dict(sparse_scores_ptr=None, sparse_ids_ptr=None, sparse_temp_ptr=None, sparse_stats_ptr=None,
                    SPARSE_Q=False, SPARSE_STRIDE=1, SPARSE_TOPK=1, SPARSE_TOPM=1, SPARSE_BLOCK=1)
    return dict(sparse_scores_ptr=sq.q_scores, sparse_ids_ptr=sq.q_ids, sparse_temp_ptr=sq.temp,
                sparse_stats_ptr=sq.stats, SPARSE_Q=True, SPARSE_STRIDE=sq.q_stride, SPARSE_TOPK=sq.top_k,
                SPARSE_TOPM=sq.top_m, SPARSE_BLOCK=sq.block)


def topm_keep(scores: torch.Tensor, top_m: int) -> torch.Tensor:
    """flan_sparse_q_logits' support in torch, over the last dim: rank by (-score, index) < top_m."""
    idx = torch.arange(scores.shape[-1], device=scores.device)
    a, b = scores.unsqueeze(-1), scores.unsqueeze(-2)
    beats = (a > b) | ((a == b) & (idx.view(-1, 1) < idx.view(1, -1)))
    return beats.sum(-2) < top_m


class SparseDraftQ:
    """The walk's sparse q of one DFlash2 speculator: [max_reqs, 7, 16] scores and ids keyed by request state."""

    def __init__(self, spec, device):
        cfg = spec.speculative_config
        self.candidate_sampler = spec.candidate_sampler
        self.temp = spec.temperature  # T_q: the walk's and the verifier's one temperature tensor
        self.top_k = int(spec.top_k)
        self.q_stride = int(spec.num_speculative_steps)  # the configured K (7), never qrows' swapped K
        self.top_m = int(cfg.draft_top_m or self.top_k)
        if not 1 <= self.top_m <= self.top_k:
            raise ValueError(f"draft_top_m={self.top_m} must be in [1, {self.top_k}] (the selector's candidates)")
        self.block = triton.next_power_of_2(self.top_k)
        shape = (spec.max_num_reqs, self.q_stride, self.top_k)
        self.q_scores = torch.zeros(shape, dtype=torch.float32, device=device)
        self.q_ids = torch.full(shape, -1, dtype=torch.int32, device=device)
        self.stats = torch.zeros(8, dtype=torch.int64, device=device)
        self.max_num_reqs, self.device, self.shadow = spec.max_num_reqs, device, None
        self.steps, self.prev_reqs = 0, 0
        tau = cfg.draft_temperature_scale
        logger.info(
            "flan sparse-q: on: draft_sample_method sparse, tau %s (T_q = max(tau T, 0.01), 0 for greedy), "
            "draft_top_m %d of %d candidates; q rows %s at (req_state * %d + step) * %d; shadow %s",
            1.0 if tau is None else tau, self.top_m, self.top_k, list(shape), self.q_stride, self.top_k,
            "on" if SHADOW == "1" else "off")

    def walk(self, candidate_ids, scores, num_reqs, sample_pos, idx_mapping, temperature, seeds, draft_tokens,
             draft_logits, use_fp64, draft_watermarker=None):
        assert draft_watermarker is None, "sparse q does not support draft watermarking" 
        """CandidateSampler.sample's signature; runs inside the captured draft graphs."""
        cs = self.candidate_sampler
        assert draft_logits is None and not use_fp64, "sparse q needs draft_logits None and fp32 Gumbel"
        assert temperature is self.temp, "the walk and the verifier must read one temperature tensor"
        assert cs.num_steps <= self.q_stride and cs.top_k == self.top_k
        _flan_sparse_walk_kernel[(num_reqs,)](
            scores.contiguous(),
            candidate_ids.contiguous(),
            sample_pos.contiguous(),
            idx_mapping.contiguous(),
            temperature,
            seeds,
            draft_tokens,
            cs.scores,
            self.q_scores,
            self.q_ids,
            num_steps=cs.num_steps,
            top_k=cs.top_k,
            BLOCK_K=self.block,
            Q_STRIDE=self.q_stride,
            TOPM=self.top_m,
            num_warps=1,
        )

    def link(self, runner) -> None:
        """At model load (model_runner, after the samplers): refuse what the sparse verify does not cover, then hand
        this q to the rejection sampler."""
        rs, s = runner.rejection_sampler, runner.sampler
        bad = []
        if rs is None or type(rs).__name__ != "RejectionSampler":
            bad.append("a custom or missing rejection sampler")
        else:
            if rs.watermark_key is not None:
                bad.append("watermarking")
            if rs.use_block_verification or rs.fly_window_size or rs.synthetic_conditional_rates is not None:
                bad.append("block/fly/synthetic rejection")
            if rs.enable_adaptive_verification:
                bad.append("adaptive verification")
        if s is None or s.use_fp64_gumbel:
            bad.append("use_fp64_gumbel")
        if s is not None and s.trace_replay_state is not None:
            bad.append("trace replay")
        if getattr(runner, "pcp_manager", None) is not None:
            bad.append("prefill context parallelism")
        if getattr(getattr(runner, "parallel_config", None), "data_parallel_size", 1) > 1:
            bad.append("data parallelism (a DP dummy batch would rewrite q rows of live request states)")
        if os.environ.get("FLAN_DFLASH_QROWS_CHECK", "").strip():
            bad.append("FLAN_DFLASH_QROWS_CHECK (its shadow walk would overwrite the q rows)")
        if bad:
            raise ValueError("flan sparse-q: draft_sample_method='sparse' does not support " + ", ".join(bad))
        rs.flan_sq = self
        if SHADOW == "1":
            self.shadow = _Shadow(self, runner.vocab_size)
        logger.info("flan sparse-q: the rejection sampler verifies sampled drafts against the walk's q (standard "
                    "rejection, fp32 Gumbel; greedy rows argmax/one-hot as before); shadow %s",
                    "on (dense HAS_DRAFT_LOGITS rerun, rank draft check)" if self.shadow else "off")

    def log_qrows(self, spec) -> None:
        st = getattr(spec, "_flan_qrows", None)
        if st is not None:
            reqs = sorted(st.reqs)
            logger.info("flan sparse-q: qrows on with sparse q: K + 1 query rows at %d-%d requests; q rows keep "
                        "the fixed stride %d", reqs[0], reqs[-1], self.q_stride)
        else:
            logger.info("flan sparse-q: qrows off with sparse q (the drafter's served 8-row path); q rows keep the "
                        "fixed stride %d", self.q_stride)

    def before_propose(self, spec, input_batch) -> None:
        """DFlash2Speculator.prepare_propose: the debug rank check, then the counter line every LOG_EVERY steps."""
        if self.shadow is not None and self.prev_reqs:
            self.shadow.rank_check(spec.draft_tokens[: self.prev_reqs])
        self.prev_reqs = input_batch.num_reqs
        self.steps += 1
        if self.steps % LOG_EVERY == 0 and not (self.stats.is_cuda and torch.cuda.is_current_stream_capturing()):
            c = self.stats.tolist()   # one host sync per counter line
            logger.info(
                "flan sparse-q: %d propose steps; drafts verified with sparse q %d, one-hot at T_q 0 %d, q misses "
                "%d; shadow requests %d, num_sampled mismatches %d, token mismatches %d; draft rows across TP ranks "
                "equal %d, unequal %d (device counters at this step)",
                self.steps, *c)


class _Shadow:
    """Debug: the image's dense probabilistic verifier on a scattered copy of the same q, and a TP rank draft check."""

    def __init__(self, sq: SparseDraftQ, vocab_size: int):
        self.sq = sq
        self.values = torch.full((sq.max_num_reqs, sq.q_stride, vocab_size), float("-inf"), dtype=torch.float32,
                                 device=sq.device)

        class _Cache:  # the two DraftLogitsCache fields rejection_sample reads
            values, row_mapping = self.values, None

        self.cache = _Cache

    def check(self, rs, logits, draft_sampled, cu_num_logits, pos, idx_mapping, idx_mapping_np, expanded_idx_mapping,
              expanded_local_pos, sampled, num_sampled) -> None:
        from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample

        sq, st = self.sq, rs.sampler.sampling_states
        rows = idx_mapping.long()
        scores = sq.q_scores.index_select(0, rows)
        ids = sq.q_ids.index_select(0, rows).long().clamp_(min=0)
        dense = torch.where(topm_keep(scores, sq.top_m), scores, float("-inf"))
        steps = torch.arange(sq.q_stride, device=rows.device).view(1, -1, 1).expand_as(ids)
        self.values.index_fill_(0, rows, float("-inf"))
        self.values.index_put_((rows.view(-1, 1, 1).expand_as(ids), steps, ids), dense)
        ref_sampled, ref_num = rejection_sample(
            logits, self.cache, draft_sampled, cu_num_logits, pos, idx_mapping, expanded_idx_mapping,
            expanded_local_pos, st.temperature.gpu, st.seeds.gpu, rs.num_speculative_steps, None,
            use_fp64=rs.sampler.use_fp64_gumbel,
            skip_masked_vocab_blocks=bool(np.any(rs.sampler.may_mask_logits[idx_mapping_np])),
            draft_temperature=sq.temp)
        last = (num_sampled.long() - 1).clamp(min=0).view(-1, 1)
        accept = ref_num != num_sampled
        token = ~accept & (sampled.gather(1, last) != ref_sampled.gather(1, last)).view(-1)
        sq.stats[SH_REQS] += rows.shape[0]
        sq.stats[SH_ACCEPT] += accept.sum()
        sq.stats[SH_TOKEN] += token.sum()

    def rank_check(self, drafts: torch.Tensor) -> None:
        from vllm.distributed.communication_op import tensor_model_parallel_all_gather
        from vllm.distributed.parallel_state import get_tensor_model_parallel_world_size

        world = get_tensor_model_parallel_world_size()
        if world < 2:
            return
        every = tensor_model_parallel_all_gather(drafts.contiguous(), 0).view(world, *drafts.shape)
        same = (every == every[:1]).flatten(2).all(-1).all(0)
        self.sq.stats[RANK_EQ] += same.sum()
        self.sq.stats[RANK_NE] += (~same).sum()
