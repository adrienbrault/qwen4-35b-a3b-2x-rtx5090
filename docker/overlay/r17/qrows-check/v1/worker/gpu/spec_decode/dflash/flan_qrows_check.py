# SPDX-License-Identifier: Apache-2.0
# flan overlay (flan/qwen4-35b/tools/make_dflash_qrows_overlay.py): a new file, mounted by the qrc arm only, at
# vllm/v1/worker/gpu/spec_decode/dflash/flan_qrows_check.py beside the dflash-qrows speculator.py.
"""FLAN_DFLASH_QROWS_CHECK=N[:M]: does the K + 1-row drafter (FLAN_DFLASH_QROWS) propose the 8-row path's first K
drafts on real traffic?

Every Nth K-row step first runs the served 8-row propose on the same inputs as a shadow, keeps that path's first K
drafts, then runs the K-row step that serves. With the check on, the drafter keeps its 8-row FULL graphs at every
request count, so the shadow is the served graph. On the device, per running-request count: steps checked, draft
positions compared, and mismatches at each draft index 1..K. Every M checked steps (default 256), one log line per
request count, from a snapshot M checks old.

Running the shadow first is safe: propose only reads its inputs (target hidden states, sampled tokens, block tables);
the K-row step rewrites every drafter buffer its replay reads (prep and pad kernels), its context step rewrites the
same context K/V rows with the same values, and the shadow's query K/V above the K-row step's rows is never read
(causal; every later step writes its own rows before attention). The K-row step's copy then overwrites columns :K of
the shadow's drafts, so the drafts returned are the K-row path's.

Blind spot (drafter-q5 REVIEW-design.md P2-3): both paths read the same drafter K/V history, so a bug that corrupts
state across steps passes this check. The screen's tokens-per-step bound covers that.

No CUDA-event timing: the screen's Kineto trace measures the saving.

The one host read (in _flush, every M checked steps, on the worker's host thread inside propose): the counters go to
pinned host memory by a non-blocking copy that follows their updates on the stream, and a CUDA event is recorded after
it. The next log point reads that pinned snapshot only once event.query() reports the copy done; query() never waits,
and reading finished pinned memory is a plain memory read. The host never waits on the GPU, so async scheduling keeps
its overlap; if a copy were still in flight, that log point is skipped rather than waited for.
"""
import os

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)


def parse(value: str) -> tuple[int, int]:
    every, _, log_every = value.strip().partition(":")
    try:
        every, log_every = int(every), int(log_every or 256)
        ok = every >= 1 and log_every >= 1
    except ValueError:
        ok = False
    if not ok:
        raise ValueError(f"FLAN_DFLASH_QROWS_CHECK={value!r}: expected N or N:M, positive integers")
    return every, log_every


EVERY, LOG_EVERY = parse(os.environ.get("FLAN_DFLASH_QROWS_CHECK", ""))


class QrowsCheck:
    def __init__(self, draft_tokens: torch.Tensor, every: int = EVERY, log_every: int = LOG_EVERY):
        self.every, self.log_every = every, log_every
        max_reqs, steps = draft_tokens.shape
        device = draft_tokens.device
        # Row n (running requests): [steps checked, draft positions compared, mismatches at draft 1..steps].
        self.counts = torch.zeros(max_reqs + 1, 2 + steps, dtype=torch.int64, device=device)
        self.ref = torch.zeros(max_reqs, steps, dtype=draft_tokens.dtype, device=device)
        self.host = torch.zeros(self.counts.shape, dtype=torch.int64, pin_memory=device.type == "cuda")
        self.event = None
        self.max_k: dict[int, int] = {}
        self.seen = self.checked = 0

    def step(self, spec, num_reqs: int, k: int, run_served, run_k) -> torch.Tensor:
        """One K-row step of propose: run_served() is the served 8-row propose, run_k() the K-row one."""
        self.seen += 1
        if self.seen % self.every:
            return run_k()
        run_served()
        ref = self.ref[:num_reqs, :k]
        ref.copy_(spec.draft_tokens[:num_reqs, :k])  # the real buffer: no swap is active here
        out = run_k()
        row = self.counts[num_reqs]
        row[0:1].add_(1)
        row[1:2].add_(num_reqs * k)
        row[2 : 2 + k].add_((out[:, :k] != ref).sum(0))
        self.max_k[num_reqs] = max(k, self.max_k.get(num_reqs, 0))
        self.checked += 1
        if self.checked % self.log_every == 0:
            self._flush()
        return out

    def _flush(self) -> None:
        if self.event is not None:
            if not self.event.query():
                return
            self._log()
        self.host.copy_(self.counts, non_blocking=True)
        if self.counts.is_cuda:
            self.event = torch.cuda.Event()
            self.event.record()
        else:  # CPU (tests): the copy has landed
            self._log()

    def _log(self) -> None:
        for n, row in enumerate(self.host.tolist()):
            if row[0]:
                mismatches = row[2 : 2 + self.max_k.get(n, 0)]
                logger.info(
                    "flan qrows check: %d running requests, K up to %d: %d steps checked, %d drafts compared, "
                    "%.3f %% identical; mismatches at draft 1..K: %s",
                    n,
                    len(mismatches),
                    row[0],
                    row[1],
                    100.0 * (1 - sum(row[2:]) / row[1]),
                    mismatches,
                )
