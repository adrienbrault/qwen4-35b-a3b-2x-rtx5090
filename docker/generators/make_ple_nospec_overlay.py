#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Write flan's ple-nospec overlay: vLLM PR #72629 ("Qwen4Exp: reserve no speculative state blocks for the PLE short
conv", open, read 2026-12-08 at its diff of that day) on image r13, behind FLAN_PLE_NOSPEC=1.

    python3 -I make_ple_nospec_overlay.py <image vllm package dir> <r11 overlay dir> [<out dir>, default ../overlay/ple-nospec]

With speculative decoding every Mamba-type group reserves get_mamba_num_speculative_blocks() draft-state blocks per
request (7 upstream for DFlash2's 7 drafts, 1 under FLAN_GDN_SLOTS=1). The PLE short conv never uses them: its draft
rows live in a widened conv window of the running block (short_conv_attn.py: spec_state_indices_tensor =
block_table_tensor[:, 0]). The PR lets a layer opt out of the reservation while keeping the block-table width, so
every Mamba group keeps one row stride. On r15 (gdn-slots) that frees 1 block per running request (reserved per
request at 262,144: 149 -> 148 blocks, reported pool 2,823,765 -> about 2,842,845).

Inputs (hash-pinned): the image's models/qwen4_exp/nvidia/ple_layer.py and v1/core/single_type_kv_cache_manager.py
(vLLM 0.1.dev26393+gf247de72b, unchanged by r4-r13), and r11's baked abstract.py and mamba_utils.py (gdn-slots).
Writes those four files with the PR's edits, each carrying a flan marker, plus SOURCES.sha256:
  * abstract.py: MambaBase.uses_speculative_state_blocks (default True); get_kv_cache_config reserves 0 draft blocks
    for a layer that sets it False, only when FLAN_PLE_NOSPEC=1, and always passes the table width.
  * ple_layer.py (nvidia): Qwen4ExpPLELayer.uses_speculative_state_blocks = False.
  * single_type_kv_cache_manager.py: MambaManager.Params.num_block_table_speculative_blocks; max_num_blocks_per_req
    sizes the row with max(reserved, table) draft columns.
  * mamba_utils.py: get_mamba_group_params compares and returns that table width.
FLAN_PLE_NOSPEC unset, empty or 0: every Mamba layer passes reserved == table width, so max() is the reserved count
and every decision is r13's.
"""
import hashlib
import os
import sys

MARK = "flan overlay (flan/qwen4-35b/tools/make_ple_nospec_overlay.py, vllm#72629)"
ABSTRACT = "model_executor/layers/mamba/abstract.py"
UTILS = "v1/worker/mamba_utils.py"
PLE = "models/qwen4_exp/nvidia/ple_layer.py"
MANAGER = "v1/core/single_type_kv_cache_manager.py"
R11 = {ABSTRACT: "e4c20e17000e7bf84fadbcb0e7a53e0333233f7fd6d0592ead49b422d57be889",
       UTILS: "ff47fea7cd2d6d0b40f559693820bd5f7438df28cc3c01fca90970a24a137e93"}
IMAGE = {PLE: "68a337bd340f0852ea0698312b7da3e4ca9d721fac262b69c54e376ad9f96e09",
         MANAGER: "19d5a18dd317a20dfd27be33a8c506e479e2a14d5f9c08d6faacdf7cffe48ebb"}

EDITS = {
    ABSTRACT: [
        ('_FLAN_GDN_SLOTS = os.environ.get("FLAN_GDN_SLOTS", "")\n',
         '_FLAN_GDN_SLOTS = os.environ.get("FLAN_GDN_SLOTS", "")\n'
         f'_FLAN_PLE_NOSPEC = os.environ.get("FLAN_PLE_NOSPEC", "")  # {MARK}\n'),
        ("    state_alignment: int = 1\n",
         "    state_alignment: int = 1\n"
         f"    # {MARK}: whether speculative decoding keeps a state per\n"
         "    # draft token in extra blocks. A layer whose draft rows live in a widened conv window of its\n"
         "    # running block sets False and, with FLAN_PLE_NOSPEC=1, reserves no draft blocks.\n"
         "    uses_speculative_state_blocks: bool = True\n"),
        ("            num_speculative_blocks=get_mamba_num_speculative_blocks(vllm_config),\n",
         "            num_speculative_blocks=(\n"
         "                get_mamba_num_speculative_blocks(vllm_config)\n"
         '                if self.uses_speculative_state_blocks or _FLAN_PLE_NOSPEC != "1"\n'
         f"                else 0  # {MARK}\n"
         "            ),\n"
         "            num_block_table_speculative_blocks=get_mamba_num_speculative_blocks(\n"
         "                vllm_config\n"
         "            ),\n"),
    ],
    PLE: [
        ("class Qwen4ExpPLELayer(nn.Module, MambaBase):\n    def __init__(\n",
         "class Qwen4ExpPLELayer(nn.Module, MambaBase):\n"
         f"    # {MARK}: the spec-decode conv reads and writes\n"
         "    # only the running block; its window holds the draft rows (PleShortConvAttentionMetadataBuilder).\n"
         "    uses_speculative_state_blocks = False\n\n"
         "    def __init__(\n"),
    ],
    MANAGER: [
        ("        num_speculative_blocks: int = 0\n        num_prefill_checkpoint_blocks: int = 0\n",
         "        num_speculative_blocks: int = 0\n"
         f"        # {MARK}: draft-state columns of the block\n"
         "        # table. All Mamba groups share one row width, including groups that reserve no draft blocks.\n"
         "        num_block_table_speculative_blocks: int = 0\n"
         "        num_prefill_checkpoint_blocks: int = 0\n"),
        ("        assert isinstance(params, MambaManager.Params)\n        if params.enable_prefix_caching:\n"
         "            # Block table rows are position-indexed",
         "        assert isinstance(params, MambaManager.Params)\n"
         f"        num_table_spec_blocks = max(  # {MARK}\n"
         "            params.num_speculative_blocks, params.num_block_table_speculative_blocks\n"
         "        )\n"
         "        if params.enable_prefix_caching:\n"
         "            # Block table rows are position-indexed"),
        ("            return cdiv(max_len, block_size) + params.num_speculative_blocks\n"
         "        return cls.max_allocated_blocks_per_request(\n"
         "            config, block_size, dcp_sharded, vllm_config\n"
         "        )\n",
         "            return cdiv(max_len, block_size) + num_table_spec_blocks\n"
         "        return 1 + num_table_spec_blocks\n"),
    ],
    UTILS: [
        ("    scheduling = {(p.num_speculative_blocks, p.enable_prefix_caching) for p in params}\n",
         f"    # {MARK}: a group without draft states\n"
         "    # reserves none, but keeps the table width.\n"
         "    scheduling = {\n"
         "        (\n"
         "            max(p.num_speculative_blocks, p.num_block_table_speculative_blocks),\n"
         "            p.enable_prefix_caching,\n"
         "        )\n"
         "        for p in params\n"
         "    }\n"),
        ("    return groups[0].block_size, params[0].num_speculative_blocks\n",
         "    return groups[0].block_size, next(iter(scheduling))[0]\n"),
    ],
}


def sha(b):
    return hashlib.sha256(b).hexdigest()


def main():
    if len(sys.argv) not in (3, 4):
        sys.exit(__doc__)
    image, r11 = sys.argv[1], sys.argv[2]
    out = sys.argv[3] if len(sys.argv) == 4 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "overlay", "ple-nospec")
    sources = []
    for rel, want in list(IMAGE.items()) + list(R11.items()):
        path = os.path.join(image if rel in IMAGE else r11, rel if rel in IMAGE else os.path.basename(rel))
        raw = open(path, "rb").read()
        assert sha(raw) == want, f"{path}: sha256 {sha(raw)}, expected {want}"
        text = raw.decode()
        for old, new in EDITS[rel]:
            assert text.count(old) == 1, f"{rel}: anchor found {text.count(old)} times: {old[:70]!r}"
            text = text.replace(old, new)
        compile(text, rel, "exec")
        dst = os.path.join(out, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        open(dst, "w").write(text)
        sources.append(f"{want}  {'image' if rel in IMAGE else 'r11'}/{rel}\n")
        print(f"wrote {dst} ({len(EDITS[rel])} edits)")
    open(os.path.join(out, "SOURCES.sha256"), "w").write("".join(sources))


if __name__ == "__main__":
    main()
