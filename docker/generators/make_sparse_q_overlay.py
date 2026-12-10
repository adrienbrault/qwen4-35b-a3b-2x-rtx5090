#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Render the sparse-q overlay (docker/overlay/r17-sparse-q): sampled DFlash2 proposals verified against the walk's
sparse q, default off, for the r17 image's files.

    python3 -I make_sparse_q_overlay.py --src <image vllm tree> [--out <out dir>, default ./sparse-q]
    python3 -I make_sparse_q_overlay.py --src <image vllm tree> --check --out ../overlay/r17-sparse-q

Design: the DFlash2 walk samples each draft from q = softmax(top-m(selector row) / T_q), T_q the speculator's own
per-request temperature, and the image's rejection sampler verifies it against that q (README below). One switch, in
the speculative config: "draft_sample_method":"sparse" (+ "draft_temperature_scale" = tau, "draft_top_m").

--src is a tree of the image's installed vllm package (the r17 stage before these files, or the wheel's vllm/ with
the r17 groups installed in the Dockerfile's order); every one of the 26 files in --expected (default
../overlay/r17-sparse-q/IMAGE.sha256) must match, and every anchor below must occur exactly once, or nothing is
written. Writes, under --out:
  vllm/<rel> for the 7 patched image files and the new vllm/v1/worker/gpu/spec_decode/flan_sparse_q.py,
  SHA256SUMS (those 8 files), IMAGE.sha256 (the 26 pinned image files, for sha256sum -c from the image's
  dist-packages directory) and README.md. The output is a pure function of the inputs (two runs, same bytes).
--check: the tree under --out equals a fresh render, every rendered file byte-compiles, and each patched file with its
edits undone is the image's bytes.
"""
import argparse
import hashlib
import py_compile
import sys
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve()
EXPECTED = HERE.parents[1] / "overlay/r17-sparse-q/IMAGE.sha256"
IMAGE_ID = "sha256:2926befc5e73365794ea20cd7288942fc8ba09117b001264ca2ec9b0c43d6ed1"
EXPECTED_SHA = None  # the expected list itself is not pinned here; its 26 entries are checked against the tree

CFG = "config/speculative.py"
D2CFG = "v1/worker/gpu/spec_decode/dflash2/config.py"
BASE = "v1/worker/gpu/spec_decode/speculator.py"
D2 = "v1/worker/gpu/spec_decode/dflash2/speculator.py"
RS = "v1/worker/gpu/spec_decode/rejection_sampler.py"
RSU = "v1/worker/gpu/spec_decode/rejection_sampler_utils.py"
MR = "v1/worker/gpu/model_runner.py"
MOD = "v1/worker/gpu/spec_decode/flan_sparse_q.py"
TAG = "flan overlay (sparse-q, flan/qwen4-35b/tools/make_sparse_q_overlay.py)"

# Read-only anchors: image code the overlay relies on without editing it (asserted exactly once).
CONTEXT = {
    "v1/worker/gpu/spec_decode/dflash/speculator.py": [
        # the prepare kernel writes the speculator's temperature per request of the step (the mode record)
        "        draft_temp = tl.load(temperature_ptr + req_state_idx)\n        tl.store(\n"
        "            out_temperature_ptr + req_state_idx,\n            draft_temp,\n        )\n",
        # qrows swaps the walk's loop count, not the q buffer's stride
        '        (self.candidate_sampler, "num_steps", k),',
        # the qrows guard passes while draft_logits stays None
        "            self.draft_logits is None\n            and self.draft_watermarker is None\n",
        "def _flan_qrows_ineligible(self, convs) -> str | None:\n",
    ],
    "v1/worker/gpu/sample/gumbel.py": [
        "def gumbel_noised_argmax(\n", "    APPLY_TEMPERATURE: tl.constexpr = True,\n",
        "def spec_step_seed(seed, step):\n", "            pos = pos + _DRAFT_NOISE_SALT\n",
    ],
    "v1/worker/gpu/sample/cand_exchange.py": [
        '        "draft_logits": getattr(runner.speculator, "draft_logits", None) is None,\n',
        "            out = r.rejection_sampler(fast, batch, r.speculator.draft_logits)\n",
    ],
    "v1/worker/gpu/sample/states.py": [
        "                max(temperature * self.draft_temperature_scale, _MAX_TEMP)\n",
    ],
    MR: [
        "                self.speculator.prepare_propose(\n",
        "                    self.sampler.sampling_states.draft_temperature.gpu,\n",
    ],
    D2: [
        "            SAMPLE_PROBABILISTIC=draft_logits is not None,\n",
        "            self.temperature,\n            self.seeds,\n            self.draft_tokens,\n"
        "            self.draft_logits,\n            self.use_fp64_gumbel,\n",
    ],
}

# Edits: (anchor, replacement), each anchor exactly once in the file as it stands when the edit is applied.
EDITS = {
    CFG: [
        ('DraftSampleMethod = Literal["greedy", "probabilistic"]\n',
         f"# {TAG}: \"sparse\" samples DFlash2\n"
         "# drafts from the selector rows' top-m and verifies them against that sparse q (spec_decode/flan_sparse_q.py).\n"
         'DraftSampleMethod = Literal["greedy", "probabilistic", "sparse"]\n'),
        ("    dspark_draft_topk: int | None = Field(default=None, ge=1)\n",
         "    draft_top_m: int | None = Field(default=None, ge=1, le=16)\n"
         '    """flan overlay (sparse-q): with draft_sample_method=\'sparse\', each draft is sampled from the top\n'
         "    draft_top_m of its selector candidates (ranked by score, the lower index first on a tie) at\n"
         "    T_draft = draft_temperature_scale * T_target, and verified against that same q. Unset: all of them.\n"
         '    Only valid with draft_sample_method=\'sparse\'."""\n\n'
         "    dspark_draft_topk: int | None = Field(default=None, ge=1)\n"),
        ('            "draft_temperature_scale",\n            "dspark_draft_topk",\n',
         '            "draft_temperature_scale",\n            "draft_top_m",\n            "dspark_draft_topk",\n'),
        ('            and self.draft_sample_method != "probabilistic"\n        ):\n            raise ValueError(\n'
         '                "A positive draft_temperature_scale requires "\n'
         "                \"draft_sample_method='probabilistic'.\"\n            )\n",
         '            and self.draft_sample_method not in ("probabilistic", "sparse")\n        ):\n'
         "            raise ValueError(\n"
         '                "A positive draft_temperature_scale requires "\n'
         "                \"draft_sample_method='probabilistic' (or the flan overlay's 'sparse').\"\n            )\n"),
        ("        self.verify_equal_vocab_size_if_draft_model()\n        return self\n",
         f"        # {TAG}.\n"
         '        if self.draft_sample_method == "sparse":\n'
         '            if self.method != "dflash":\n'
         "                raise ValueError(\n"
         "                    \"draft_sample_method='sparse' needs the DFlash2 speculator (method 'dflash').\"\n"
         "                )\n"
         '            if self.rejection_sample_method != "standard" or self.enable_adaptive_verification:\n'
         "                raise ValueError(\n"
         "                    \"draft_sample_method='sparse' needs rejection_sample_method='standard' and no \"\n"
         '                    "adaptive verification."\n'
         "                )\n"
         "        elif self.draft_top_m is not None:\n"
         "            raise ValueError(\"draft_top_m is only valid with draft_sample_method='sparse'.\")\n\n"
         "        self.verify_equal_vocab_size_if_draft_model()\n        return self\n"),
    ],
    D2CFG: [
        ("    supports_watermarking = False\n",
         "    supports_watermarking = False\n"
         f"    # {TAG}: draft_temperature_scale\n"
         "    # sets the sparse walk's q temperature (tau * T); DFlash's r6 option set lists only draft_lm_head_quantization.\n"
         '    supported_options = DFlashSpeculatorConfig.supported_options | frozenset({"draft_temperature_scale"})\n'),
    ],
    BASE: [
        ("    can_reuse_target_attn_metadata: bool = True\n",
         "    can_reuse_target_attn_metadata: bool = True\n"
         f"    # {TAG}: only a speculator\n"
         "    # that walks and keeps the sparse q (DFlash2) may run draft_sample_method='sparse'; the rest refuse at init.\n"
         "    supports_sparse_draft_q: bool = False\n"),
        ('        self.use_draft_logits = (\n            self.speculative_config.draft_sample_method == "probabilistic"\n'
         "        )\n",
         '        self.use_draft_logits = (\n            self.speculative_config.draft_sample_method == "probabilistic"\n'
         "        )\n"
         '        if self.speculative_config.draft_sample_method == "sparse" and not self.supports_sparse_draft_q:\n'
         "            raise ValueError(  # flan overlay (sparse-q)\n"
         "                f\"draft_sample_method='sparse' is not supported by {type(self).__name__}.\"\n"
         "            )\n"),
        ('        if self.speculative_config.draft_sample_method == "probabilistic":\n            raise ValueError(\n'
         '                "use_local_argmax_reduction is not compatible with "\n'
         "                \"draft_sample_method='probabilistic'.\"\n            )\n",
         '        if self.speculative_config.draft_sample_method in ("probabilistic", "sparse"):\n'
         "            raise ValueError(\n"
         '                "use_local_argmax_reduction is not compatible with "\n'
         "                \"draft_sample_method='probabilistic' or 'sparse'.\"\n            )\n"),
    ],
    D2: [
        ('    _candidate_top_k_key = "selector_top_k"\n',
         '    _candidate_top_k_key = "selector_top_k"\n'
         "    supports_sparse_draft_q = True  # flan overlay (sparse-q): the walk below keeps the sparse q\n"),
        ("        self.candidate_sampler = CandidateSampler(\n"
         "            self.max_num_reqs, self.num_speculative_steps, self.top_k, device\n        )\n",
         "        self.candidate_sampler = CandidateSampler(\n"
         "            self.max_num_reqs, self.num_speculative_steps, self.top_k, device\n        )\n"
         f"        # {TAG}: None unless\n"
         "        # draft_sample_method == \"sparse\"; then the walk samples the selector rows' top-m and keeps q per request.\n"
         "        self.flan_sq = None\n"
         '        if self.speculative_config.draft_sample_method == "sparse":\n'
         "            from vllm.v1.worker.gpu.spec_decode.flan_sparse_q import SparseDraftQ\n\n"
         "            self.flan_sq = SparseDraftQ(self, device)\n"
         "        else:\n"
         "            from vllm.logger import init_logger\n\n"
         "            init_logger(__name__).info(\n"
         '                "flan sparse-q: overlay mounted, inert (draft_sample_method=%r)",\n'
         "                self.speculative_config.draft_sample_method,\n"
         "            )\n"),
        ("        self.candidate_sampler.sample(\n",
         "        (self.candidate_sampler.sample if self.flan_sq is None else self.flan_sq.walk)(  # flan overlay (sparse-q)\n"),
        ("    def draft_logits_spec(self, vllm_config: VllmConfig) -> tuple[torch.dtype, float]:\n",
         "    def init_cudagraph_manager(self, cudagraph_mode: CUDAGraphMode) -> None:\n"
         "        super().init_cudagraph_manager(cudagraph_mode)\n"
         "        if self.flan_sq is not None:  # flan overlay (sparse-q): qrows on/off with the sparse q\n"
         "            self.flan_sq.log_qrows(self)\n\n"
         "    def prepare_propose(self, input_batch, num_sampled, num_rejected, sampler) -> None:\n"
         "        super().prepare_propose(input_batch, num_sampled, num_rejected, sampler)\n"
         "        if self.flan_sq is not None:  # flan overlay (sparse-q): counters, debug shadow\n"
         "            self.flan_sq.before_propose(self, input_batch)\n\n"
         "    def draft_logits_spec(self, vllm_config: VllmConfig) -> tuple[torch.dtype, float]:\n"),
    ],
    RS: [
        ("class RejectionSampler:\n",
         "class RejectionSampler:\n"
         f"    # {TAG}: the DFlash2\n"
         "    # speculator's SparseDraftQ, set by SparseDraftQ.link at model load; None: the image's path, unchanged.\n"
         "    flan_sq = None\n\n"),
        ("            draft_temperature=self.sampler.sampling_states.draft_temperature.gpu,\n",
         "            draft_temperature=self.sampler.sampling_states.draft_temperature.gpu,\n"
         "            sparse_q=self.flan_sq,  # flan overlay (sparse-q)\n"),
        ("        if self.sampler.trace_replay_state is not None:\n"
         "            self.sampler.trace_replay_state.apply_trace_to_verified(\n",
         "        if self.flan_sq is not None and self.flan_sq.shadow is not None:  # flan overlay (sparse-q): debug\n"
         "            self.flan_sq.shadow.check(\n"
         "                self, processed_logits, draft_sampled, cu_num_logits, pos, idx_mapping, idx_mapping_np,\n"
         "                expanded_idx_mapping, expanded_local_pos, sampled, num_sampled,\n"
         "            )\n"
         "        if self.sampler.trace_replay_state is not None:\n"
         "            self.sampler.trace_replay_state.apply_trace_to_verified(\n"),
    ],
    RSU: [
        ("from vllm.v1.worker.gpu.spec_decode.fly import compute_fly_entropy\n",
         "from vllm.v1.worker.gpu.spec_decode.fly import compute_fly_entropy\n"
         "from vllm.v1.worker.gpu.spec_decode.flan_sparse_q import (  # flan overlay (sparse-q)\n"
         "    flan_sparse_q_kernel_args,\n    flan_sparse_q_logprob,\n    flan_sparse_q_residual,\n)\n"),
        ("    FLY_WINDOW_SIZE: tl.constexpr,\n    draft_temp_ptr,\n):\n",
         "    FLY_WINDOW_SIZE: tl.constexpr,\n    draft_temp_ptr,\n"
         "    # flan overlay (sparse-q): the walk's q rows; SPARSE_Q False compiles them out.\n"
         "    sparse_scores_ptr,\n    sparse_ids_ptr,\n    sparse_temp_ptr,\n    sparse_stats_ptr,\n"
         "    SPARSE_Q: tl.constexpr,\n    SPARSE_STRIDE: tl.constexpr,\n    SPARSE_TOPK: tl.constexpr,\n"
         "    SPARSE_TOPM: tl.constexpr,\n    SPARSE_BLOCK: tl.constexpr,\n):\n"),
        ("    SKIP_MASKED_BLOCKS: tl.constexpr,\n    draft_temp_ptr,\n):\n",
         "    SKIP_MASKED_BLOCKS: tl.constexpr,\n    draft_temp_ptr,\n"
         "    # flan overlay (sparse-q): the walk's q rows; SPARSE_Q False compiles them out.\n"
         "    sparse_scores_ptr,\n    sparse_ids_ptr,\n    sparse_temp_ptr,\n    sparse_stats_ptr,\n"
         "    SPARSE_Q: tl.constexpr,\n    SPARSE_STRIDE: tl.constexpr,\n    SPARSE_TOPK: tl.constexpr,\n"
         "    SPARSE_TOPM: tl.constexpr,\n    SPARSE_BLOCK: tl.constexpr,\n):\n"),
        ("                if FLY_WINDOW_SIZE == 0 or pending_rejection < 0:\n"
         "                    target_lse = step_target_lse\n",
         "                if SPARSE_Q:  # flan overlay (sparse-q): log q(draft) from the walk's top-m row (T 0: one-hot)\n"
         "                    draft_logprob = flan_sparse_q_logprob(\n"
         "                        draft_sampled, req_state_idx, i, sparse_scores_ptr, sparse_ids_ptr,\n"
         "                        sparse_temp_ptr, sparse_stats_ptr, SPARSE_STRIDE, SPARSE_TOPK, SPARSE_TOPM,\n"
         "                        SPARSE_BLOCK,\n"
         "                    )\n"
         "                if FLY_WINDOW_SIZE == 0 or pending_rejection < 0:\n"
         "                    target_lse = step_target_lse\n"),
        ("        residual_logits = tl.where(\n            block != rejected_draft_token,\n            target_logits,\n"
         '            float("-inf"),\n        ).to(tl.float32)\n',
         "        residual_logits = tl.where(\n            block != rejected_draft_token,\n            target_logits,\n"
         '            float("-inf"),\n        ).to(tl.float32)\n'
         "        if SPARSE_Q:  # flan overlay (sparse-q): (p - q)+ with q from the walk's top-m row (T 0: one-hot)\n"
         "            residual_logits = flan_sparse_q_residual(\n"
         "                residual_logits, target_logits, tl.load(target_rejected_logsumexp_ptr + req_idx), block,\n"
         "                req_state_idx, resample_idx, sparse_scores_ptr, sparse_ids_ptr, sparse_temp_ptr,\n"
         "                SPARSE_STRIDE, SPARSE_TOPK, SPARSE_TOPM, SPARSE_BLOCK,\n"
         "            )\n"),
        ("    draft_temperature: torch.Tensor | None = None,\n) -> tuple[torch.Tensor, torch.Tensor]:\n",
         "    draft_temperature: torch.Tensor | None = None,\n"
         "    sparse_q=None,  # flan overlay (sparse-q): flan_sparse_q.SparseDraftQ, or None (the image's path)\n"
         ") -> tuple[torch.Tensor, torch.Tensor]:\n"),
        ("    num_reqs = cu_num_logits.shape[0] - 1\n    num_logits, vocab_size = target_logits.shape\n",
         "    num_reqs = cu_num_logits.shape[0] - 1\n    num_logits, vocab_size = target_logits.shape\n"
         "    if sparse_q is not None:  # flan overlay (sparse-q): the standard per-token path only\n"
         "        assert draft_logits is None and not use_block_verification and fly_window_size == 0\n"
         "        assert synthetic_conditional_rates is None\n"),
        ("        num_warps=1,\n        draft_temp_ptr=draft_temperature,\n    )\n",
         "        num_warps=1,\n        draft_temp_ptr=draft_temperature,\n"
         "        **flan_sparse_q_kernel_args(sparse_q),  # flan overlay (sparse-q)\n    )\n"),
        ("        SKIP_MASKED_BLOCKS=skip_masked_vocab_blocks,\n        draft_temp_ptr=draft_temperature,\n    )\n",
         "        SKIP_MASKED_BLOCKS=skip_masked_vocab_blocks,\n        draft_temp_ptr=draft_temperature,\n"
         "        **flan_sparse_q_kernel_args(sparse_q),  # flan overlay (sparse-q)\n    )\n"),
    ],
    MR: [
        ("            self.cand_exchange = _flan_cand.from_env(self)\n",
         "            self.cand_exchange = _flan_cand.from_env(self)\n"
         f"            # {TAG}: hand the\n"
         "            # DFlash2 sparse q to the rejection sampler; every other config keeps the image's path.\n"
         '            if getattr(self.speculator, "flan_sq", None) is not None:\n'
         "                self.speculator.flan_sq.link(self)\n"),
    ],
}

MODULE_SRC = r'''# SPDX-License-Identifier: Apache-2.0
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
             draft_logits, use_fp64):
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
'''

README = r"""# sparse-q overlay (image 2926befc only)

Rendered by `flan/qwen4-35b/tools/make_sparse_q_overlay.py` from the Gate 0 extraction of image
`sha256:2926befc5e73365794ea20cd7288942fc8ba09117b001264ca2ec9b0c43d6ed1` (label `main-168833ef85`). Do not edit
these files by hand: change the generator and re-render. `SHA256SUMS` lists the 8 mounted files; `IMAGE.sha256` lists
the 26 image files the generator checked (run `sha256sum -c` on it from the image's `dist-packages` directory).

## What it does

Sampled DFlash2 proposals with an exact verifier ("lever 3", `flan/qwen4-35b/rebase-main/SAMPLED-PROPOSALS-PORT.md`,
as changed by `flan/serve-kit-targets/results/2026-12-10/qwen4-sparse-q/DESIGN-REVIEW-PORT.md` section 1):

- The DFlash2 walk samples each draft from `q = softmax(top-m(selector row) / T_q)`, `T_q` = the speculator's own
  per-request temperature (`tau * T`, at least 0.01; 0 for greedy requests, which keep the image's argmax walk bit for
  bit). Each realized row (16 fp32 scores, 16 candidate ids) is stored at `(req_state * 7 + step) * 16`, independent
  of qrows' K = 4/7 swap.
- The image's own `rejection_sample` reads that row (`SPARSE_Q` constexpr): `log q(draft)` in the ratio test and `q`
  in the residual `(p - q)+`; `T_q == 0` keeps today's one-hot `q`, per row. `u`, the Gumbel draw, the bonus token,
  `-1` placeholders, the insert, processors, min_p, penalties, logprobs, cand-sample and batch sharding are unchanged
  image code, so mixed greedy/sampled batches and requests that skip a step need no fallback.
- One top-m/q helper (`flan_sparse_q_logits`: rank on the raw scores by (-score, index), keep rank < m, then divide by
  `T_q`) is used by both the walk and the verifier; both read the same `temperature` tensor and `draft_top_m`.
- `speculator.draft_logits` stays `None`: no dense cache, and the cand / qrows `draft_logits` guards keep passing.

## Switch (default off)

In the starter's DFlash2 speculative config: `"draft_sample_method":"sparse","draft_temperature_scale":0.5,
"draft_top_m":8` (arm `flan/day0/qwen4-35b-sq`). Without those fields every patched path takes the image's branch
(arm `flan/day0/qwen4-35b-sq0`: mounted, inert; its boot log says `flan sparse-q: overlay mounted, inert`). The first
boot of either arm recompiles the image's `_rejection_kernel` / `_resample_kernel` (their source changed), once per
Triton cache. Rollback: drop the three fields (or the mounts) and restart; no image change.

Refused at config validation: method other than `dflash`, `rejection_sample_method` other than `standard`, adaptive
verification, `draft_top_m` without `sparse`. Refused at init: any speculator without `supports_sparse_draft_q`
(only DFlash2 has it). Refused at model load: watermarking, block/fly/synthetic rejection, `use_fp64_gumbel`, trace
replay, prefill context parallelism, data parallelism, `FLAN_DFLASH_QROWS_CHECK`. DFlash2 also accepts `draft_temperature_scale` again
(the image's DFlash option set had dropped it).

min_p: the build brief's deviation (refuse sparse on min_p requests instead of adding min_p to cand's plan) is moot in
this design: cand's `_plan` is untouched and min_p requests are verified like any other sampled request (the review
shows min_p is exact on cand's rebuilt row).

## Boot log lines

- `flan sparse-q: on: draft_sample_method sparse, tau 0.5 ..., draft_top_m 8 of 16 candidates; q rows [16, 7, 16] ...`
- `flan sparse-q: the rejection sampler verifies sampled drafts against the walk's q ...`
- `flan sparse-q: qrows on with sparse q: K + 1 query rows at 5-16 requests; q rows keep the fixed stride 7`
- every `FLAN_SPARSE_Q_LOG_EVERY` (default 1000) propose steps: drafts verified with sparse q / one-hot at `T_q` 0
  (expected 0) / q misses (expected 0), shadow mismatches, TP-rank draft equality; the counters as of that step (one
  host sync per line).

## Image behaviour kept on purpose

- RNG: `u` (the image's `tl_rand32`), the walk's Gumbel draw (`gumbel_noised_argmax` with `IS_DRAFTING=True`: the
  2**30 draft salt and the step-mixed seed) and the residual draw (`gumbel_block_argmax`) are the image's functions,
  called unchanged.
- An all -inf residual (zero residual mass, unreachable in exact arithmetic) draws token 0, as the image's dense path
  does; the shared kernel gets no fallback.
- cand's verify-mode rerun (`cand_exchange.py:356`) calls the same rejection sampler, so it also verifies against the
  sparse q; its drafts are counted again in the counter line.
- The walk's padding rows (request state -1) write nothing, as in the image's walk; a request that skips a step keeps
  its q rows and its `temperature` entry until it is proposed again.

## Debug

`FLAN_SPARSE_Q_SHADOW=1`: reruns the image's dense `HAS_DRAFT_LOGITS` verifier on a scattered copy of the same q
(about 111 MB, allocated at model load) and counts num_sampled / final-token mismatches (fp32 near-ties only), and
all-gathers each step's drafts to count rows equal across TP ranks. Gate 3 runs with it on; the screen with it off.
"""


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def expected(path: Path) -> dict:
    out = {}
    for line in path.read_text().splitlines():
        digest, rel = line.split()
        out[rel.removeprefix("vllm/")] = digest
    assert len(out) == 26, f"{path}: {len(out)} entries, expected the 26 Gate 0 files"
    return out


def inputs(src: Path, exp: dict) -> dict:
    """Every Gate 0 file, hash-checked, plus the anchor checks; raises before anything is written."""
    files = {}
    for rel, digest in sorted(exp.items()):
        b = (src / rel).read_bytes()
        assert sha(b) == digest, f"{rel}: sha256 {sha(b)} != Gate 0 {digest} (not image 2926befc's bytes)"
        files[rel] = b
    for rel in EDITS:
        assert rel in files, f"{rel} is patched but not pinned"
    for rel, anchors in CONTEXT.items():
        text = files[rel].decode()
        for a in anchors:
            assert text.count(a) == 1, f"{rel}: context anchor {a!r} found {text.count(a)} times"
    return files


def patch(rel: str, text: str) -> str:
    for old, new in EDITS[rel]:
        n = text.count(old)
        assert n == 1, f"{rel}: anchor {old!r} found {n} times"
        text = text.replace(old, new, 1)
    return text


def unpatch(rel: str, text: str) -> str:
    for old, new in reversed(EDITS[rel]):
        assert text.count(new) == 1, f"{rel}: edit {new[:60]!r} not found exactly once"
        text = text.replace(new, old, 1)
    return text


def render(src: Path, exp: dict) -> dict:
    """{relative output path: bytes}; the overlay files under vllm/, then the manifests and the README."""
    files = inputs(src, exp)
    out = {f"vllm/{rel}": patch(rel, files[rel].decode()).encode() for rel in EDITS}
    out[f"vllm/{MOD}"] = MODULE_SRC.encode()
    for rel, b in out.items():
        compile(b, rel, "exec", dont_inherit=True)
    mounted = sorted(out)
    out["SHA256SUMS"] = "".join(f"{sha(out[r])}  {r}\n" for r in mounted).encode()
    out["IMAGE.sha256"] = "".join(f"{exp[r]}  vllm/{r}\n" for r in sorted(exp)).encode()
    out["README.md"] = README.encode()
    return out


def byte_compile(root: Path, rels) -> None:
    with tempfile.TemporaryDirectory() as t:
        for i, rel in enumerate(sorted(rels)):
            py_compile.compile(str(root / rel), cfile=str(Path(t) / f"{i}.pyc"), doraise=True)


def write(out_dir: Path, files: dict) -> None:
    if out_dir.exists():
        extra = sorted(str(p.relative_to(out_dir)) for p in out_dir.rglob("*") if p.is_file()
                       and str(p.relative_to(out_dir)) not in files)
        assert not extra, f"{out_dir} holds files this render does not write: {extra}"
    for rel, b in sorted(files.items()):
        p = out_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b)
    byte_compile(out_dir, [r for r in files if r.endswith(".py")])
    print(f"wrote {len(files)} files under {out_dir} (8 mounted + SHA256SUMS + IMAGE.sha256 + README.md); "
          f"SHA256SUMS {sha(files['SHA256SUMS'])[:16]}")


def check(out_dir: Path, files: dict, src: Path, exp: dict) -> None:
    for rel, b in files.items():
        assert (out_dir / rel).read_bytes() == b, f"{rel}: differs from a fresh render"
    byte_compile(out_dir, [r for r in files if r.endswith(".py")])
    for rel in EDITS:
        back = unpatch(rel, (out_dir / "vllm" / rel).read_text())
        assert sha(back.encode()) == exp[rel], f"{rel}: undoing the edits does not give the image's bytes"
    print(f"PASS: {len(files)} files equal a fresh render, {sum(r.endswith('.py') for r in files)} byte-compile, "
          f"{len(EDITS)} patched files undo to the image's bytes")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--src", required=True, type=Path, help="the image's installed vllm tree")
    ap.add_argument("--out", type=Path, default=Path("sparse-q"))
    ap.add_argument("--expected", type=Path, default=EXPECTED)
    ap.add_argument("--check", action="store_true", help="verify --out against a fresh render instead of writing")
    a = ap.parse_args()
    exp = expected(a.expected)
    files = render(a.src, exp)
    check(a.out, files, a.src, exp) if a.check else write(a.out, files)


if __name__ == "__main__":
    main()
