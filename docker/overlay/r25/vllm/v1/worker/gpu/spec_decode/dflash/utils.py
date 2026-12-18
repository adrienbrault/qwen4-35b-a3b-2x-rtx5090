# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import copy
import os

import torch
import torch.nn as nn

from vllm.config import VllmConfig, replace
from vllm.logger import init_logger
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.model_loader import get_model
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.v1.worker.gpu.spec_decode.eagle.utils import (
    _should_share,
    get_target_lm_head,
    maybe_share_target_embed,
    share_target_lm_head,
)

logger = init_logger(__name__)


# flan overlay (flan/qwen4-35b/tools/make_dflash_hotvocab_overlay.py, sglang#55374):
# FLAN_DFLASH_HOTVOCAB=<map: .npy, or .pt of a 1-D tensor or list of token ids> restricts the DFlash2 drafter's top-k
# candidate pass to the map's rows of the target lm_head, copied at load onto every TP rank. Codebooks, walk and the
# target's verification keep the full vocabulary: only drafts change. Unset or empty: r6's path.
def _flan_load_hot_ids(path: str):
    if path.endswith(".npy"):
        import numpy as np

        return torch.from_numpy(np.load(path, allow_pickle=False))
    ids = torch.load(path, map_location="cpu", weights_only=True)
    return torch.tensor(ids) if isinstance(ids, (list, tuple)) else ids


def _flan_check_hot_ids(ids, vocab_size: int, top_k: int) -> torch.Tensor:
    """The map as sorted int64 ids: ties then resolve toward the lower id, as on the full head."""
    if (
        not isinstance(ids, torch.Tensor)
        or ids.ndim != 1
        or ids.dtype.is_floating_point
        or ids.dtype.is_complex
        or ids.dtype == torch.bool
    ):
        raise ValueError("FLAN_DFLASH_HOTVOCAB: the map must be a 1-D integer tensor of token ids")
    ids = ids.to(torch.int64)
    if ids.numel() < top_k:
        raise ValueError(f"FLAN_DFLASH_HOTVOCAB: {ids.numel()} ids; the selector draws {top_k}")
    lo, hi = int(ids.min()), int(ids.max())
    if lo < 0 or hi >= vocab_size:
        raise ValueError(f"FLAN_DFLASH_HOTVOCAB: ids must lie in [0, {vocab_size}), got [{lo}, {hi}]")
    ids = torch.sort(ids).values
    if bool((ids[1:] == ids[:-1]).any()):
        raise ValueError("FLAN_DFLASH_HOTVOCAB: repeated ids")
    return ids


def _flan_all_reduce_sum(rows: torch.Tensor) -> None:
    from vllm.distributed.parallel_state import get_tp_group

    torch.distributed.all_reduce(rows, group=get_tp_group().device_group)


@torch.no_grad()
def _flan_hot_rows(target_lm_head: nn.Module, ids: torch.Tensor) -> torch.Tensor:
    """The target head's rows of ids on every rank: each rank fills its vocab shard's rows into zeros and one sum over
    the TP group assembles the rest (exact: one non-zero term per row)."""
    weight, shard = target_lm_head.weight, target_lm_head.shard_indices
    ids = ids.to(weight.device)
    rows = torch.zeros(ids.numel(), weight.shape[1], dtype=weight.dtype, device=weight.device)
    local = (ids >= shard.org_vocab_start_index) & (ids < shard.org_vocab_end_index)
    rows[local] = weight[ids[local] - shard.org_vocab_start_index]
    if target_lm_head.tp_size > 1:
        _flan_all_reduce_sum(rows)
    return rows


def _flan_hot_compute_candidates(self, hidden_states: torch.Tensor):
    """compute_candidates over the hot head: local top-k (tp_size 1, padding masked), then the map's global ids."""
    ids, values = self.candidate_logits_processor.get_top_k_tokens(
        self.flan_hot_lm_head, hidden_states, self.model.candidate_selector.top_k
    )
    return self.flan_hot_ids[ids], values


def _flan_bind_hot_vocab(dflash_model: nn.Module, target_lm_head: nn.Module, path: str, quantization) -> None:
    import types

    from vllm.model_executor.layers.quantization.online.lm_head import _quantize_copy
    from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
    from vllm.utils.torch_utils import set_default_torch_dtype

    if not hasattr(dflash_model, "candidate_logits_processor"):
        raise ValueError("FLAN_DFLASH_HOTVOCAB needs a DFlash2 drafter (a top-k candidate pass)")
    processor = dflash_model.candidate_logits_processor
    ids = _flan_check_hot_ids(
        _flan_load_hot_ids(path), processor.vocab_size, dflash_model.model.candidate_selector.top_k
    )
    rows = _flan_hot_rows(target_lm_head, ids)
    with set_default_torch_dtype(rows.dtype), torch.device(rows.device):
        head = ParallelLMHead(
            ids.numel(), rows.shape[1], params_dtype=rows.dtype, prefix="flan_hot_lm_head", disable_tp=True
        )
    head.weight.data.zero_()
    head.weight.data[: ids.numel()].copy_(rows)
    del rows
    if quantization is not None:
        head = _quantize_copy(head, quantization)
    dflash_model.flan_hot_ids = ids.to(head.weight.device)
    dflash_model.flan_hot_lm_head = head
    dflash_model.compute_candidates = types.MethodType(_flan_hot_compute_candidates, dflash_model)
    nbytes = sum(t.numel() * t.element_size() for t in [*head.parameters(), *head.buffers()])
    logger.info(
        "DFlash2 candidates restricted to %d hot tokens from %s (%s copy, %.1f MiB per rank).",
        ids.numel(), path, quantization or "bf16", nbytes / 2**20,
    )


def with_draft_dtype(vllm_config: VllmConfig, dtype: torch.dtype) -> VllmConfig:
    """A shallow copy of `vllm_config` whose model_config reports `dtype`.

    The draft also reads target facts (layer count, vocab size) from this
    model_config, so only its dtype is swapped."""
    if vllm_config.model_config.dtype == dtype:
        return vllm_config
    model_config = copy.copy(vllm_config.model_config)
    model_config.dtype = dtype
    vllm_config = copy.copy(vllm_config)
    vllm_config.model_config = model_config
    return vllm_config


def load_dflash_model(target_model: nn.Module, vllm_config: VllmConfig) -> nn.Module:
    from vllm.compilation.backends import set_model_tag
    from vllm.model_executor.models.qwen3_dflash import (
        dflash_has_any_non_causal,
    )

    speculative_config = vllm_config.speculative_config
    assert speculative_config is not None
    draft_model_config = speculative_config.draft_model_config
    # Select an attention backend that supports the drafter's attention: mixing
    # a non-causal layer onto a causal-only backend would fail.
    draft_vllm_config = replace(
        vllm_config,
        attention_config=replace(
            vllm_config.attention_config,
            use_non_causal=dflash_has_any_non_causal(draft_model_config.hf_config),
            backend=speculative_config.attention_backend,
        ),
        cache_config=(
            replace(
                vllm_config.cache_config,
                cache_dtype=speculative_config.kv_cache_dtype,
            )
            if speculative_config.kv_cache_dtype is not None
            else vllm_config.cache_config
        ),
        load_config=get_draft_load_config(vllm_config),
    )
    draft_vllm_config = speculative_config.apply_draft_eplb_overrides(draft_vllm_config)
    # Build the draft's weights and KV cache in its own dtype (see
    # DFlashSpeculatorConfig.resolve_draft_dtype); a no-op when it matches the
    # target's.
    draft_vllm_config = with_draft_dtype(draft_vllm_config, draft_model_config.dtype)
    with set_model_tag("dflash_head"):
        dflash_model = get_model(
            vllm_config=draft_vllm_config, model_config=draft_model_config
        )

    target_language_model = (
        target_model.get_language_model()
        if hasattr(target_model, "get_language_model")
        else target_model
    )
    # MuseGlimmerForCausalLM marks its inner MuseGlimmerModel as the language
    # model, so get_language_model() already returns the inner module and has
    # no .model of its own.
    target_inner = getattr(target_language_model, "model", target_language_model)
    draft_inner = dflash_model.model

    maybe_share_target_embed(dflash_model, draft_inner, target_inner)

    target_lm_head = get_target_lm_head(target_model, target_language_model)
    draft_lm_head = getattr(dflash_model, "lm_head", None)
    if (
        target_lm_head is not None
        and not getattr(dflash_model.config, "has_own_lm_head", False)
        and _should_share(
            dflash_model, "has_own_lm_head", draft_lm_head, target_lm_head
        )
    ):
        # flan overlay: shared head or quantized copy when draft_lm_head_quantization is set
        hot_vocab = os.environ.get("FLAN_DFLASH_HOTVOCAB", "")
        share_target_lm_head(
            dflash_model,
            target_lm_head,
            None if hot_vocab else speculative_config.draft_lm_head_quantization,
        )
        if hot_vocab:
            _flan_bind_hot_vocab(
                dflash_model, target_lm_head, hot_vocab, speculative_config.draft_lm_head_quantization
            )
        for module in dflash_model.modules():
            if isinstance(module, LogitsProcessor):
                module.head_dtype = vllm_config.model_config.head_dtype
    elif os.environ.get("FLAN_DFLASH_HOTVOCAB", ""):
        raise ValueError("FLAN_DFLASH_HOTVOCAB needs a drafter that shares the target lm_head")

    return dflash_model
