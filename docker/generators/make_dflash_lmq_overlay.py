#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Write flan's overlays that let the DFlash2 drafter run its top-k candidate pass on a quantized copy of the target's
lm_head (vLLM's `draft_lm_head_quantization`, which the image honours for EAGLE, MTP and DSpark drafters only).

    python3 -I make_dflash_lmq_overlay.py --config <upstream v1/worker/gpu/spec_decode/dflash/config.py> <out.py>
    python3 -I make_dflash_lmq_overlay.py --utils <upstream v1/worker/gpu/spec_decode/dflash/utils.py> <out.py>

Why: the drafter shares the target's BF16 lm_head (248,320 x 2,048, 0.5 GB per card at TP2) and reads all of it once
per step to pick 16 candidates per drafted position (DFlash2Qwen3ForCausalLM.compute_candidates ->
LogitsProcessor.get_top_k_tokens): 298 us of a 6.15 ms c1 step and 338 us at c16 (round-5 profile, PROFILE.md).
A quantized copy (fp8: per-row weight and per-token activation scales; nvfp4: weight-only on the W4A16 kernel) reads
a half or a quarter of that. Only the drafter's candidates can change; the target verifies every drafted token with its
own BF16 head, so the output is the target's (acceptance may move). Costs the copy's memory (fp8 0.25 GB, nvfp4 about
0.14 GB per card) off the KV pool.

Edits, each asserted against the upstream text:
  - DFlashSpeculatorConfig lists draft_lm_head_quantization among its supported options and checks it as EAGLE does
    (eagle/config.py check_draft_lm_head_quantization: the head must run in the model dtype);
  - load_dflash_model installs the head through eagle/utils.py share_target_lm_head, which makes the quantized copy
    when the option is set and installs the target's head itself otherwise (unchanged behaviour without the option).
"""
import sys

CONFIG_EDITS = [
    (
        "from vllm.v1.worker.gpu.spec_decode.eagle.config import wrap_eagle_hf_config\n",
        "from vllm.v1.worker.gpu.spec_decode.eagle.config import (\n"
        "    check_draft_lm_head_quantization,\n"
        "    wrap_eagle_hf_config,\n"
        ")\n",
    ),
    (
        "    uses_target_hidden_states = True\n    parallel_drafting = True\n",
        "    # flan overlay (flan/qwen4-35b/tools/make_dflash_lmq_overlay.py): the drafter's candidate pass may use a\n"
        "    # quantized copy of the shared target lm_head.\n"
        "    supported_options = frozenset({\"draft_lm_head_quantization\"})\n"
        "    uses_target_hidden_states = True\n    parallel_drafting = True\n",
    ),
    (
        "    @classmethod\n    def supports_draft_eplb(cls, draft_model_config: \"ModelConfig\") -> bool:\n",
        "    @classmethod\n    def apply_options(cls, spec: \"SpeculativeConfig\") -> None:\n"
        "        check_draft_lm_head_quantization(spec)\n\n"
        "    @classmethod\n    def supports_draft_eplb(cls, draft_model_config: \"ModelConfig\") -> bool:\n",
    ),
]

UTILS_EDITS = [
    (
        "from vllm.v1.worker.gpu.spec_decode.eagle.utils import (\n    _should_share,\n    get_target_lm_head,\n"
        "    maybe_share_target_embed,\n)\n",
        "from vllm.v1.worker.gpu.spec_decode.eagle.utils import (\n    _should_share,\n    get_target_lm_head,\n"
        "    maybe_share_target_embed,\n    share_target_lm_head,\n)\n",
    ),
    (
        "        if draft_lm_head is not None:\n            del dflash_model.lm_head\n"
        "        dflash_model.lm_head = target_lm_head\n",
        "        # flan overlay (flan/qwen4-35b/tools/make_dflash_lmq_overlay.py): the shared head, or its quantized copy\n"
        "        # when draft_lm_head_quantization is set (the target keeps its own head for verification).\n"
        "        share_target_lm_head(\n"
        "            dflash_model, target_lm_head, speculative_config.draft_lm_head_quantization\n"
        "        )\n",
    ),
]


def apply(src, out, edits):
    s = open(src).read()
    assert "flan overlay (flan/qwen4-35b/tools/make_dflash_lmq_overlay.py)" not in s, "already patched"
    for old, new in edits:
        assert s.count(old) == 1, f"upstream changed: {old[:70]!r}"
        s = s.replace(old, new)
    open(out, "w").write(s)


def main():
    form, src, out = sys.argv[1:4]
    apply(src, out, {"--config": CONFIG_EDITS, "--utils": UTILS_EDITS}[form])


if __name__ == "__main__":
    main()
