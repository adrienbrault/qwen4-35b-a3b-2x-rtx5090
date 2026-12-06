#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Write the flan overlay of vLLM's Qwen4 model (models/qwen4_exp/nvidia/model.py) that feeds a DFlash2 drafter.

    python3 -I make_dflash_overlay.py <upstream model.py> <out.py>
    python3 -I make_dflash_overlay.py --config <upstream model_executor/models/config.py> <out.py>
    python3 -I make_dflash_overlay.py --qsa-ring <upstream models/qwen4_exp/common/qsa_indexer.py> <out.py>

RadixArk's DFlash2 drafter for Qwen4-35B-A3B (huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) reads five target
hidden states, `dflash_config.target_layer_ids` [19, 23, 27, 31, 35]. The image's DFlash2 speculator and drafter
(model_executor/models/qwen3_dflash2.py) are there, but the Qwen4 decoder exposes no aux hidden states: the
multimodal class inherits SupportsEagle3 from Qwen3-VL, and its set_aux_hidden_state_layers() then asserts, because
Qwen4ExpModel is not an EagleModelMixin.

Which tensor: Qwen4 carries four hyper-connection streams between layers, so there is no single residual stream to
tap. qwengine (github.com/satellitedown/qwengine, src/model/forward.cpp Forward::layer, kernels/dflash/dflash.h)
captures "the attn_gr mix at layers target_layer_ids[s] + 1": the 2,048-wide input of that layer's token mixer,
which the hyper-connection read produces (`block_input` of attn_hyper_connection here). vLLM adds the same 1 to
DFlash ids (spec_decode/eagle/eagle3_utils.py), so the overlay appends `block_input` of layers 20/24/28/32/36. The
tap only feeds the drafter: the target's own computation is unchanged, and verification keeps the output exact.

The second form lets Qwen4ExpForConditionalGenerationConfig accept `dflash` beside mtp/ngram/ngram_gpu. Its guard
dates from a Qwen4 without aux hidden states; the model's speculative state (PLE conv-state capacity, QSA decode query
length, the GDN state shapes) is sized from num_speculative_tokens for any proposer, and the n-gram proposers it
already admits verify as many tokens. The QSA indexer still bounds the drafted tokens: its key ring holds
4 + num_speculative_tokens rows rounded up to whole groups of 4 and must divide the attention block size (2,240 on
flan), so 1-4 drafted tokens fit (ring 8) and 5-8 do not (ring 12; first d7 boot, 2026-12-06). The third form
(user 2026-12-06: round the ring up to the next divisor, 16 divides 2,240) takes the smallest multiple of the group
size that covers the span and divides the block size. A wider ring only keeps more raw keys: every ring row is
addressed through the spec's block size (circular_qsa_slot_mapping, storage_block_size = num_states). The vLLM nightly
f8d35134 (index 962500db) fixed this upstream the same way (QSARawKeyCache.get_block_size_alignment: the next power of
two of 4 + num_speculative_tokens, joined into the attention block-size LCM; 8 rows for 1-4 drafted tokens and 16 for
5-12, as here), so that image needs only the first two forms; their edits apply to its model.py and config.py as is.

Edits, each asserted against the upstream text:
  - Qwen4ExpModel becomes an EagleModelMixin (aux_hidden_state_layers, set by the runner from the drafter config);
  - Qwen4ExpDecoderLayer.forward takes `aux_hidden_states` and appends its attention-branch block input;
  - Qwen4ExpModel.forward collects them and returns (hidden_states, aux_hidden_states) when any layer is tapped.
"""
import sys

EDITS = [
    (  # the mixin import
        "from vllm.model_executor.models.interfaces import (\n    HasInnerState,\n",
        "from vllm.model_executor.models.interfaces import (\n    EagleModelMixin,\n    HasInnerState,\n",
    ),
    (  # the layer takes the list to append to
        "        ngram_context: torch.Tensor | None,\n    ) -> tuple[torch.Tensor, BlockOutput, torch.Tensor]:\n",
        "        ngram_context: torch.Tensor | None,\n"
        "        aux_hidden_states: list[torch.Tensor] | None = None,\n"
        "    ) -> tuple[torch.Tensor, BlockOutput, torch.Tensor]:\n",
    ),
    (  # the tap: the token mixer's input, after the sequence-parallel gather (all tokens on every rank)
        "            block_input = sp_all_gather(block_input)[: positions.shape[-1]]\n"
        "        if self.layer_type == \"linear_attention\":\n",
        "            block_input = sp_all_gather(block_input)[: positions.shape[-1]]\n"
        "        if aux_hidden_states is not None:\n"
        "            # flan overlay (flan/qwen4-35b/tools/make_dflash_overlay.py): the DFlash2 tap, this layer's\n"
        "            # attention-branch hyper-connection mix, copied out of storage later layers may reuse.\n"
        "            aux_hidden_states.append(block_input.clone())\n"
        "        if self.layer_type == \"linear_attention\":\n",
    ),
    (
        "class Qwen4ExpModel(nn.Module):\n",
        "class Qwen4ExpModel(nn.Module, EagleModelMixin):\n",
    ),
    (  # collect over the layer loop
        "        for layer_idx, layer in islice(\n            enumerate(self.layers), self.start_layer, self.end_layer\n        ):\n",
        "        aux_hidden_states: list[torch.Tensor] = []\n"
        "        for layer_idx, layer in islice(\n            enumerate(self.layers), self.start_layer, self.end_layer\n        ):\n",
    ),
    (
        "                ngram_context=ngram_context,\n            )\n            if deepstack_input_embeds is not None",
        "                ngram_context=ngram_context,\n"
        "                aux_hidden_states=(\n"
        "                    aux_hidden_states\n"
        "                    if layer_idx in self.aux_hidden_state_layers\n"
        "                    else None\n"
        "                ),\n"
        "            )\n            if deepstack_input_embeds is not None",
    ),
    (  # return them beside the sampled hidden states
        "            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)\n        return sample_hidden_states\n",
        "            self._mtp_hidden_buffer[:num_tokens].copy_(multi_hidden)\n"
        "        if aux_hidden_states:\n"
        "            return sample_hidden_states, aux_hidden_states\n"
        "        return sample_hidden_states\n",
    ),
]


CONFIG_EDIT = (
    '        if spec_config is not None and spec_config.method not in {\n'
    '            "mtp",\n            "ngram",\n            "ngram_gpu",\n        }:\n',
    '        if spec_config is not None and spec_config.method not in {\n'
    '            "mtp",\n            "ngram",\n            "ngram_gpu",\n'
    '            # flan overlay (flan/qwen4-35b/tools/make_dflash_overlay.py): DFlash2 reads the aux hidden\n'
    '            # states the flan model.py overlay adds.\n'
    '            "dflash",\n        }:\n',
)


QSA_RING_EDIT = (
    "        capacity = round_up(span, self.compress_ratio)\n"
    "        assert self.cache_config.block_size % capacity == 0, (\n",
    "        capacity = round_up(span, self.compress_ratio)\n"
    "        # flan overlay (flan/qwen4-35b/tools/make_dflash_overlay.py): widen to the next group multiple that\n"
    "        # divides the block size (16 rows for 5-12 drafted tokens at block size 2,240).\n"
    "        while self.cache_config.block_size % capacity and capacity < self.cache_config.block_size:\n"
    "            capacity += self.compress_ratio\n"
    "        assert self.cache_config.block_size % capacity == 0, (\n",
)


def main():
    if sys.argv[1] == "--qsa-ring":
        src, out = sys.argv[2:4]
        s = open(src).read()
        old, new = QSA_RING_EDIT
        assert s.count(old) == 1, "upstream QSA ring capacity changed"
        open(out, "w").write(s.replace(old, new))
        return
    if sys.argv[1] == "--config":
        src, out = sys.argv[2:4]
        s = open(src).read()
        old, new = CONFIG_EDIT
        assert s.count(old) == 1, "upstream Qwen4Exp speculative-method guard changed"
        open(out, "w").write(s.replace(old, new))
        return
    src, out = sys.argv[1:3]
    s = open(src).read()
    assert "EagleModelMixin" not in s, "upstream Qwen4 already has EAGLE aux hidden states: drop the overlay"
    for old, new in EDITS:
        assert s.count(old) == 1, f"upstream changed: {old[:70]!r}"
        s = s.replace(old, new)
    # PP would need the aux states relayed between stages (pack_local_aux_hidden_states); flan runs TP only.
    open(out, "w").write(s)


if __name__ == "__main__":
    main()
