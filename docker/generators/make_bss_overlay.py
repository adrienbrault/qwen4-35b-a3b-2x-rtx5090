#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Add `compute_logits_local` to flan's Qwen4 model.py overlay, so vLLM's batch-sharded sampling can run on Qwen4.

    python3 -I make_bss_overlay.py <flan overlay/model.py (make_dflash_overlay.py's output)> <out.py>

Why: at TP2 every rank all-gathers the target's full verify logits ([rows x 124,160] bf16 per rank over PCIe, an NCCL
ring AllGather) and samples the whole batch: 0.10 / 0.38 / 0.47 / 0.93 ms of a c1 / c4 / c8 / c16 step (round-5
profile). `--enable-batch-sharded-sampling` (ParallelConfig.enable_batch_sharded_sampling) has each rank sample half
of the requests from vocab shards exchanged with an all-to-all (v1/worker/gpu/sample/batch_shard.py), about half the
bytes. A model opts in with `compute_logits_local`; the served class Qwen4ExpForConditionalGeneration inherits
Qwen3.5's VL one, which calls `self.language_model.compute_logits_local`, and Qwen4ExpForCausalLM does not define it
(the model runner would see the attribute and fail on the call). The method added here is Qwen3.5's: the head without
the gather. Sampling stays exact (each request's distribution is the same; which rank draws it changes).
"""
import sys

OLD = (
    "    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor | None:\n"
    "        return self.logits_processor(self.lm_head, hidden_states)\n"
)
NEW = OLD + (
    "\n"
    "    # flan overlay (flan/qwen4-35b/tools/make_bss_overlay.py): batch-sharded sampling reads the local vocab shard.\n"
    "    def compute_logits_local(self, hidden_states: torch.Tensor) -> torch.Tensor:\n"
    "        return self.logits_processor(self.lm_head, hidden_states, skip_gather=True)\n"
)


def main():
    src, out = sys.argv[1:3]
    s = open(src).read()
    assert "make_dflash_overlay.py" in s, "expected flan's DFlash2 model.py overlay as input"
    assert "def compute_logits_local" not in s, "already has compute_logits_local"
    assert s.count(OLD) == 1, "upstream compute_logits changed"
    open(out, "w").write(s.replace(OLD, NEW))


if __name__ == "__main__":
    main()
