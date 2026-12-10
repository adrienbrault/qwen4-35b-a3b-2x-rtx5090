# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig


class DFlash2SpeculatorConfig(DFlashSpeculatorConfig):
    speculator_class = (
        "vllm.v1.worker.gpu.spec_decode.dflash2.speculator.DFlash2Speculator"
    )
    # Draft-side watermarking doesn't cover candidate-head drafting yet.
    supports_watermarking = False
    # flan overlay (sparse-q, flan/qwen4-35b/tools/make_sparse_q_overlay.py): draft_temperature_scale
    # sets the sparse walk's q temperature (tau * T); DFlash's r6 option set lists only draft_lm_head_quantization.
    supported_options = DFlashSpeculatorConfig.supported_options | frozenset({"draft_temperature_scale"})
