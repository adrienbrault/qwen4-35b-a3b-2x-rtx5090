#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Write flan's overlays that run the DFlash2 drafter's sliding-window attention as FlashAttention-2 with a fixed KV
split over a window-trimmed block table (gated by FLAN_DFLASH_WINDOW_SPLITS; unset or 0 keeps upstream attention).

    python3 -I make_dflash_window_overlay.py --flash-attn <upstream v1/attention/backends/flash_attn.py> <out.py>
    python3 -I make_dflash_window_overlay.py --speculator <upstream v1/worker/gpu/spec_decode/dflash/speculator.py> \
        <out.py>
    python3 -I make_dflash_window_overlay.py --helper <out flan_window_split.py>

Image paths (vllm = /usr/local/lib/python3.14/dist-packages/vllm): the first two forms replace
vllm/v1/attention/backends/flash_attn.py and vllm/v1/worker/gpu/spec_decode/dflash/speculator.py, the third writes a
new module, vllm/v1/attention/backends/flan_window_split.py, that the flash_attn.py overlay imports (all three go in
together). tools/window_attn_bench.py runs the helper's code on one GPU, from this file, before any boot.

Why: the drafter's five layers are BF16 sliding-window attention (window 2,048, query block of Q = 8 rows at 1-4
running requests and 5 at 5-16), head_dim 128, 8 q heads and 1 kv head per rank. On SM120 they run FA2
(fa_utils.get_flash_attn_version: no FA3/FA4 there) as flash_fwd_splitkv_kernel with grid (1, num_reqs, 8): one CTA
per (request, head) walks the whole window, 315 us of a 6.15 ms c1 step (round-5 profile). Upstream never splits it:
the builder sets max_num_splits only with FA3's AOT schedule (FA2 passes 0), and the image's flash_attn_varlen_func
refuses num_splits > 1 for FA2. In Dao-AILab's FA2 (the vLLM fork's C++ is not in the image's Python tree; the
profile's unsplit grid agrees) mha_varlen_fwd sets up split-KV only for one-token decode without a window
(seqlenq_ngroups_swapped), and the split kernel divides params.seqlen_k (the max_seqlen_k argument, 262,144 in the
draft graphs, captured with max_model_len) evenly among the splits, so at long context nearly every split would lie
outside the window. TRITON_ATTN (round-5 arm dtr) was 4.9 % faster per c1 step but 1.7 % slower at c16-32K.

Environment (read once, when the DFlash speculator sets up its attention):
  FLAN_DFLASH_WINDOW_SPLITS  unset or 0: exactly upstream (no trim, no new kernel; the overlay only adds a None field
                             and a None check). N in 1..128: trim, then N KV splits (1 = the trim alone), at every
                             batch size. Or a schedule over the metadata's request count (the captured graph's batch),
                             e.g. 1-4:4,5-8:2: N splits for lo..hi requests; 0 or a count no range covers keeps the
                             upstream call for that batch size (window_attn_bench.py: the split pays at 1-8 requests,
                             not at 16).
  FLAN_DFLASH_WINDOW_OP      kvcache (default) or varlen: the FA2 operator, see below.
  FLAN_DFLASH_WINDOW_PAGE    0 (default): trim in whole KV cache blocks. P (a multiple of 16 dividing the block size):
                             address each block as pages of P tokens, for a tighter trim when the block is large.

Mechanism. For a draft windowed group only, each step (inside the draft's FULL graph, from the builder's
update_draft_decode_metadata, which the speculator already records there; from build() when the draft runs eagerly)
one Triton kernel computes per request, from the live query_start_loc / seq_lens / block table:
    first = max(0, seq_len - q_len - w) // P,   seq_len' = seq_len - first * P,   table'[c] = page (first + c)
(w = the layer's left window, 2,047; P = the page the trimmed table addresses: the KV cache block, or with
FLAN_DFLASH_WINDOW_PAGE a sub-block page of a token-contiguous block), into buffers sized once from max_num_seqs and
max_num_batched_tokens. Attention then runs FA2's split-KV kernel with FLAN_DFLASH_WINDOW_SPLITS splits over
seq_len' keys, the split range bounded statically by q_len + w + P - 1 (>= every seq_len'), so the splits fall on the
window at any context. Default operator: _vllm_fa2_C.fwd_kvcache, FA2's own split-KV entry (Q rows per request: the
drafter's batches are uniform, checked on the host at build; padded graph requests have seq_len 0 and get zero rows).
FLAN_DFLASH_WINDOW_OP=varlen calls _vllm_fa2_C.varlen_fwd with num_splits instead; FA2's combine kernel was written
for non-varlen q, so use it only where window_attn_bench.py shows it exact. Everything host-side is decided at build
time (static per captured graph): no host sync, no data-dependent shape; FA2 allocates its split accumulators
([splits, reqs, heads, Q, 128] fp32) itself, inside the graph's pool at capture.

Exactness (FA2 semantics, flash_attn_varlen_func docstring and BlockInfo): with K = seqused_k and Q = the request's
query rows, row r (absolute position K - Q + r) attends key j iff 0 <= j < K and K - Q + r - wl <= j <= K - Q + r + wr
(wr = 0 for the served drafter, which is causal; wl after _maybe_symmetrize_window for a non-causal one; the trim only uses wl). Let
T = first * P. If K - Q - wl <= 0 then T = 0 and nothing changes. Otherwise T <= K - Q - wl, a multiple of P. The
trimmed call has K' = K - T and table'[c] = table page (c + T / P), so key j' of the trimmed request is key j = j' + T
of the original: same page, same slot, same K/V bytes (RoPE is applied before K is cached; no ALiBi, softcap 0,
no sinks). Its mask is 0 <= j' < K' and K' - Q + r - wl <= j' <= K' - Q + r + wr, i.e. T <= j < K and
K - Q + r - wl <= j <= K - Q + r + wr; since T <= K - Q - wl <= K - Q + r - wl, the bound j >= T is implied, so every
row attends exactly the same keys with the same scores and the softmax is unchanged. FA2 drops a window side that is
>= max_seqlen_k (-1, "infinite"): both calls pass a bound >= every request's K (K' <= min(K, Q + wl + P - 1)), and when
the side is dropped every key of every request lies inside it (K <= max_seqlen_k <= wl gives K - Q + r - wl < 0 and
K - 1 <= K - Q + r + wr since wr >= Q - 1), so dropping it changes nothing either. What can differ is rounding only:
the trimmed call's 128-key tiles start at T (T mod 128 is 0 or 64 at P = 2,240), and splits combine partial softmaxes
through their log-sum-exp in fp32; the bench reports max |diff| and bitwise equality, an inclusion test of the window
edge (q = 0, one-hot V around seq_len - Q - wl) and an fp32 reference. The first tile of the trimmed call can read
masked keys from its first page, which holds in-window keys and is resident, as upstream's first tile reads masked keys
of its own. The target verifies every drafted token, so even a wrong drafter attention would cost acceptance, not
output.

Only the DFlash speculator's own attention groups are touched (the target's builders are separate objects): groups
whose layers are all FlashAttentionImpl on FA2, decoder, one sliding window, no sinks, no ALiBi. Shapes the trim does
not cover (non-uniform query rows for kvcache, more requests than max_num_seqs, batch-invariant mode, DCP) keep the
upstream call. Every edit is asserted against the upstream text; every inserted block is marked.
"""
import sys

TAG = "flan overlay (flan/qwen4-35b/tools/make_dflash_window_overlay.py)"

# ---------------------------------------------------------------------------------------------------------------------
# vllm/v1/attention/backends/flash_attn.py
FLASH_ATTN_EDITS = [
    (  # the helper module
        "from vllm.v1.worker.workspace import current_workspace_manager\n",
        "from vllm.v1.worker.workspace import current_workspace_manager\n"
        f"\n# {TAG}:\n# the DFlash drafter's window-trimmed split-KV attention.\n"
        "from vllm.v1.attention.backends import flan_window_split\n",
    ),
    (  # the metadata carries the trimmed tensors beside the upstream ones, which stay as built
        "    rswa_window_tensor: torch.Tensor | None = None\n\n\ndef _get_sliding_window_configs(",
        "    rswa_window_tensor: torch.Tensor | None = None\n\n"
        f"    # {TAG}: a draft windowed group's\n"
        "    # flan_window_split.WindowState (trimmed lengths and block table); None runs the upstream call.\n"
        "    flan_window: Any = None\n\n\ndef _get_sliding_window_configs(",
    ),
    (  # the switch, called by the DFlash speculator for its own groups
        "class FlashAttentionMetadataBuilder(AttentionMetadataBuilder[FlashAttentionMetadata]):\n",
        "def flan_enable_window_split(vllm_config: VllmConfig, attn_groups: Any) -> None:\n"
        f'    """{TAG}: with\n'
        "    FLAN_DFLASH_WINDOW_SPLITS set, give each attention group whose layers all run FlashAttention-2 with one\n"
        "    sliding window (decoder, no sinks, no ALiBi) a window-trimmed split-KV path. The DFlash speculator calls\n"
        '    this for its own groups only: the target\'s builders are other objects and never get one."""\n'
        "    config = flan_window_split.config_from_env()\n"
        "    if config is None:\n"
        "        return\n"
        "    num_splits, op, page = config\n"
        "    scheduler_config = vllm_config.scheduler_config\n"
        "    for groups in attn_groups:\n"
        "        for group in groups:\n"
        "            builders = [\n"
        "                builder\n"
        "                for builder in group.metadata_builders\n"
        "                if isinstance(builder, FlashAttentionMetadataBuilder)\n"
        "            ]\n"
        "            if not builders:\n"
        "                continue\n"
        "            layers = get_layers_from_vllm_config(vllm_config, Attention, group.layer_names)\n"
        "            impls = [getattr(layers.get(name), \"impl\", None) for name in group.layer_names]\n"
        "            windows = {getattr(impl, \"sliding_window\", None) for impl in impls}\n"
        "            window = windows.pop() if len(windows) == 1 else None\n"
        "            eligible = (\n"
        "                window is not None\n"
        "                and window[0] >= 0\n"
        "                and all(\n"
        "                    isinstance(impl, FlashAttentionImpl)\n"
        "                    and impl.vllm_flash_attn_version == 2\n"
        "                    and impl.attn_type == AttentionType.DECODER\n"
        "                    and impl.sinks is None\n"
        "                    and impl.alibi_slopes is None\n"
        "                    for impl in impls\n"
        "                )\n"
        "            )\n"
        "            if not eligible:\n"
        "                logger.info(\n"
        "                    \"flan window split: draft layers %s keep upstream attention (not FlashAttention-2 \"\n"
        "                    \"sliding-window layers sharing one window)\",\n"
        "                    group.layer_names,\n"
        "                )\n"
        "                continue\n"
        "            for builder in builders:\n"
        "                builder.flan_window = flan_window_split.WindowTrim(\n"
        "                    window_left=window[0],\n"
        "                    num_splits=num_splits,\n"
        "                    op=op,\n"
        "                    block_size=builder.block_size,\n"
        "                    page=page,\n"
        "                    max_num_reqs=scheduler_config.max_num_seqs,\n"
        "                    max_query_len=scheduler_config.max_num_batched_tokens,\n"
        "                    device=builder.device,\n"
        "                )\n"
        "            logger.info(\n"
        "                \"flan window split on draft layers %s: %s\",\n"
        "                group.layer_names,\n"
        "                builders[0].flan_window.describe(),\n"
        "            )\n\n\n"
        "class FlashAttentionMetadataBuilder(AttentionMetadataBuilder[FlashAttentionMetadata]):\n",
    ),
    (  # unset on every builder but a draft windowed group's
        "    supports_update_block_table: bool = True\n",
        "    supports_update_block_table: bool = True\n"
        f"    # {TAG}: set by\n"
        "    # flan_enable_window_split on a draft windowed group's builders only.\n"
        "    flan_window: \"flan_window_split.WindowTrim | None\" = None\n",
    ),
    (  # build(): trim once now (eager drafts, and the capture's first values)
        "            attn_metadata.rswa_window_tensor = self.persistent_rswa_window_tensor\n\n"
        "        return attn_metadata\n",
        "            attn_metadata.rswa_window_tensor = self.persistent_rswa_window_tensor\n\n"
        f"        # {TAG}: a draft windowed\n"
        "        # group trims its block table to the pages that can meet the window and runs a fixed KV split\n"
        "        # (FLAN_DFLASH_WINDOW_SPLITS). Shapes the trim does not cover get None: the upstream call.\n"
        "        if (\n"
        "            self.flan_window is not None\n"
        "            and self.dcp_world_size == 1\n"
        "            and not envs.VLLM_BATCH_INVARIANT\n"
        "        ):\n"
        "            attn_metadata.flan_window = self.flan_window.prepare(\n"
        "                query_start_loc=query_start_loc,\n"
        "                query_start_loc_cpu=common_attn_metadata.query_start_loc_cpu,\n"
        "                seq_lens=seq_lens,\n"
        "                block_table=block_table_tensor,\n"
        "                num_reqs=num_reqs,\n"
        "                num_actual_tokens=num_actual_tokens,\n"
        "                max_query_len=max_query_len,\n"
        "                max_seq_len=max_seq_len,\n"
        "                causal=causal,\n"
        "            )\n\n"
        "        return attn_metadata\n",
    ),
    (  # every FULL draft graph replays this before the draft's forward: the trim follows the live inputs
        "    def update_draft_decode_metadata(self, metadata: FlashAttentionMetadata) -> None:\n"
        "        if metadata.scheduler_metadata is None:\n"
        "            return\n",
        "    def update_draft_decode_metadata(self, metadata: FlashAttentionMetadata) -> None:\n"
        f"        # {TAG}: recompute the\n"
        "        # trimmed lengths and block table from this step's inputs (one kernel, recorded in the draft graph).\n"
        "        if metadata.flan_window is not None:\n"
        "            metadata.flan_window.refresh()\n"
        "        if metadata.scheduler_metadata is None:\n"
        "            return\n",
    ),
    (  # forward(): the trimmed split call in place of the upstream one
        "                causal = not has_window\n\n"
        "            _FA4_DENSE_ATTENTION_KERNEL(\n",
        "                causal = not has_window\n\n"
        f"            # {TAG}: a draft windowed\n"
        "            # group's metadata carries the window-trimmed block table and lengths: FA2, fixed KV split.\n"
        "            flan_window = attn_metadata.flan_window\n"
        "            if (\n"
        "                flan_window is not None\n"
        "                and dynamic_causal is None\n"
        "                and mm_mask_mod is None\n"
        "                and rswa_mask_mod_fn is None\n"
        "            ):\n"
        "                flan_window_split.window_attention(\n"
        "                    flan_window,\n"
        "                    query[:num_actual_tokens],\n"
        "                    key_cache,\n"
        "                    value_cache,\n"
        "                    output[:num_actual_tokens],\n"
        "                    cu_seqlens_q=cu_seqlens_q,\n"
        "                    max_seqlen_q=max_seqlen_q,\n"
        "                    softmax_scale=self.scale,\n"
        "                    causal=causal,\n"
        "                    window=sliding_window_size,\n"
        "                    layer_window=self.sliding_window,\n"
        "                    softcap=self.logits_soft_cap,\n"
        "                    fa_version=self.vllm_flash_attn_version,\n"
        "                    has_sinks=self.sinks is not None,\n"
        "                    has_alibi=self.alibi_slopes is not None,\n"
        "                )\n"
        "                return output\n\n"
        "            _FA4_DENSE_ATTENTION_KERNEL(\n",
    ),
]

# ---------------------------------------------------------------------------------------------------------------------
# vllm/v1/worker/gpu/spec_decode/dflash/speculator.py: DFlashSpeculator.set_attn (DFlash2Speculator inherits it)
SPECULATOR_EDITS = [
    (
        "                    builder.aot_schedule = False  # type: ignore[attr-defined]\n\n"
        "        self.draft_kv_cache_group_ids = [\n",
        "                    builder.aot_schedule = False  # type: ignore[attr-defined]\n\n"
        f"        # {TAG}:\n"
        "        # FLAN_DFLASH_WINDOW_SPLITS gives this draft's windowed FlashAttention-2 groups a window-trimmed\n"
        "        # block table and a fixed KV split; unset or 0 leaves them as above.\n"
        "        import os\n\n"
        "        if os.environ.get(\"FLAN_DFLASH_WINDOW_SPLITS\", \"\").strip() not in (\"\", \"0\"):\n"
        "            from vllm.v1.attention.backends.flash_attn import flan_enable_window_split\n\n"
        "            flan_enable_window_split(self.vllm_config, self.attn_groups)\n\n"
        "        self.draft_kv_cache_group_ids = [\n",
    ),
]

# ---------------------------------------------------------------------------------------------------------------------
# vllm/v1/attention/backends/flan_window_split.py (new; tools/window_attn_bench.py imports this text too)
HELPER = '''# SPDX-License-Identifier: Apache-2.0
# flan overlay (flan/qwen4-35b/tools/make_dflash_window_overlay.py): a new module, absent upstream.
"""Window-trimmed split-KV FlashAttention-2 for the DFlash drafter's sliding-window layers.

A request's Q query rows over seq_len keys attend, under FlashAttention's bottom-right aligned window (left w), to no
key below seq_len - Q - w. FA2 walks one CTA per (request, head) over the window and splits the KV range only for
one-token decode; a requested split count divides the whole seqlen_k. Here each request's block table loses the
leading pages that lie wholly below seq_len - Q - w, seq_len shrinks by the same whole pages, and FA2 runs a fixed
split count over what is left: the attended keys, their K/V and every mask decision stay the same (proof in
flan/qwen4-35b/tools/make_dflash_window_overlay.py).

Environment, read when the DFlash speculator sets up its attention (flash_attn.flan_enable_window_split):
  FLAN_DFLASH_WINDOW_SPLITS  unset or 0: upstream attention. N in 1..128: trim, then N KV splits. lo-hi:N,...: N
                             splits for lo..hi requests, upstream for 0 or an uncovered request count.
  FLAN_DFLASH_WINDOW_OP      kvcache (default): _vllm_fa2_C.fwd_kvcache, FA2's split-KV entry (Q rows per request).
                             varlen: _vllm_fa2_C.varlen_fwd with num_splits (the image's wrapper refuses that for
                             FA2): only where window_attn_bench.py shows it exact.
  FLAN_DFLASH_WINDOW_PAGE    0 (default): trim in KV cache blocks. P: address each block as pages of P tokens (P a
                             multiple of 16 dividing the block size; the cache's blocks must be token-contiguous).
"""

import os
from dataclasses import dataclass

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

ENV_SPLITS = "FLAN_DFLASH_WINDOW_SPLITS"
ENV_OP = "FLAN_DFLASH_WINDOW_OP"
ENV_PAGE = "FLAN_DFLASH_WINDOW_PAGE"
OPS = ("kvcache", "varlen")
MAX_SPLITS = 128  # FA2 set_params_splitkv

# varlen_fwd's arguments in the order the image's flash_attn_varlen_func passes them (its FA2 branch).
_VARLEN_ORDER = (
    "q", "k", "v", "out", "cu_seqlens_q", "cu_seqlens_k", "seqused_k", "leftpad_k", "block_table", "alibi_slopes",
    "max_seqlen_q", "max_seqlen_k", "p_dropout", "softmax_scale", "zero_tensors", "is_causal", "window_size_left",
    "window_size_right", "softcap", "return_softmax", "num_splits", "gen",
)


def parse_schedule(text):
    """FLAN_DFLASH_WINDOW_SPLITS as ((lo, hi, splits), ...): "N" covers every batch size, "lo-hi:N,..." the listed
    request counts; () when nothing splits (unset, 0 or only 0 entries)."""
    text = text.strip()
    if not text:
        return ()
    if ":" not in text:
        n = int(text)
        entries = [(1, 1 << 30, n)] if n > 0 else []
    else:
        entries = []
        for part in text.split(","):
            rng, _, n = part.partition(":")
            lo, _, hi = rng.partition("-")
            lo, hi, n = int(lo), int(hi or lo), int(n)
            if not 1 <= lo <= hi or n < 0:
                raise ValueError(f"{ENV_SPLITS}={text!r}: bad entry {part!r} (want lo-hi:N, 1 <= lo <= hi, N >= 0)")
            entries.append((lo, hi, n))
        entries.sort()
        for (_, hi0, _), (lo1, _, _) in zip(entries, entries[1:]):
            if lo1 <= hi0:
                raise ValueError(f"{ENV_SPLITS}={text!r}: overlapping ranges")
        entries = [e for e in entries if e[2] > 0]
    for _, _, n in entries:
        if n > MAX_SPLITS:
            raise ValueError(f"{ENV_SPLITS}={text!r}: FA2 runs at most {MAX_SPLITS} KV splits")
    return tuple(entries)


def config_from_env(environ=None):
    """(schedule, op, page) from the environment; None when FLAN_DFLASH_WINDOW_SPLITS splits nothing."""
    environ = os.environ if environ is None else environ
    splits = parse_schedule(environ.get(ENV_SPLITS, ""))
    if not splits:
        return None
    op = environ.get(ENV_OP, "").strip() or "kvcache"
    page = int(environ.get(ENV_PAGE, "").strip() or 0)
    if op not in OPS:
        raise ValueError(f"{ENV_OP}={op!r}: expected one of {OPS}")
    if page < 0 or page % 16:
        raise ValueError(f"{ENV_PAGE}={page}: expected 0 or a positive multiple of 16")
    return splits, op, page


@triton.jit
def _flan_window_trim_kernel(
    query_start_loc_ptr,
    seq_lens_ptr,
    block_table_ptr,
    block_table_stride,
    block_table_width,
    out_seq_lens_ptr,
    out_block_table_ptr,
    out_width,
    window_left,
    page_size,
    pages_per_block,
    BLOCK_W: tl.constexpr,
):
    # One program per request: drop the leading pages wholly below seq_len - q_len - window_left.
    req = tl.program_id(0)
    q_len = tl.load(query_start_loc_ptr + req + 1) - tl.load(query_start_loc_ptr + req)
    seq_len = tl.load(seq_lens_ptr + req)
    first_page = tl.maximum(seq_len - q_len - window_left, 0) // page_size
    tl.store(out_seq_lens_ptr + req, seq_len - first_page * page_size)
    cols = tl.arange(0, BLOCK_W)
    mask = cols < out_width
    pages = first_page + cols
    # Columns past the request's last page are never read (the kernel stops at seq_len'): clamp, do not fault.
    block_cols = tl.minimum(pages // pages_per_block, block_table_width - 1)
    blocks = tl.load(block_table_ptr + req.to(tl.int64) * block_table_stride + block_cols, mask=mask, other=0)
    page_ids = blocks * pages_per_block + pages % pages_per_block
    tl.store(out_block_table_ptr + req * out_width + cols, page_ids, mask=mask)


class _Op:
    """A _vllm_fa2_C operator, called with its schema's argument names (positional order as a fallback)."""

    def __init__(self, name, positional=None):
        import vllm.vllm_flash_attn.flash_attn_interface  # noqa: F401  (loads _vllm_fa2_C)

        try:
            self.op = getattr(torch.ops._vllm_fa2_C, name)
            schema = self.op.default._schema
        except (AttributeError, RuntimeError) as e:
            raise RuntimeError(f"this image's _vllm_fa2_C has no {name} operator") from e
        self.name = name
        self.schema = str(schema)
        self.args = [
            (a.name, a.type.kind() == "OptionalType", a.has_default_value(), a.default_value)
            for a in schema.arguments
        ]
        self.positional = positional if positional and len(positional) == len(self.args) else None

    def __call__(self, values):
        args = []
        for i, (name, optional, has_default, default) in enumerate(self.args):
            key = name if name in values else (self.positional[i] if self.positional else None)
            if key is not None and key in values:
                args.append(values[key])
            elif optional:
                args.append(None)
            elif has_default:
                args.append(default)
            else:
                raise RuntimeError(f"flan window split cannot bind {self.name} argument {name!r}: {self.schema}")
        return self.op(*args)


@dataclass(eq=False)
class WindowState:
    """One built metadata's trim: views of the persistent outputs and of the live inputs they are computed from."""

    trim: "WindowTrim"
    num_reqs: int
    query_start_loc: torch.Tensor
    src_seq_lens: torch.Tensor
    src_block_table: torch.Tensor
    seq_lens: torch.Tensor  # [num_reqs] int32, trimmed
    block_table: torch.Tensor  # [num_reqs, width] int32, in pages of trim.page tokens
    width: int
    max_seqlen_k: int  # static bound on every trimmed length
    q_len: int  # query rows per request (kvcache)
    num_q_reqs: int  # requests in the query tensor (kvcache)
    num_splits: int  # FA2 KV splits for this metadata (the schedule's entry for num_reqs)

    def refresh(self) -> None:
        """Recompute the trimmed lengths and block table from the live inputs: one kernel, capture-safe."""
        _flan_window_trim_kernel[(self.num_reqs,)](
            self.query_start_loc,
            self.src_seq_lens,
            self.src_block_table,
            self.src_block_table.stride(0),
            self.src_block_table.shape[1],
            self.seq_lens,
            self.block_table,
            self.width,
            self.trim.window_left,
            self.trim.page,
            self.trim.pages_per_block,
            BLOCK_W=max(16, triton.next_power_of_2(self.width)),
        )


class WindowTrim:
    """One metadata builder's trim: its configuration, FA2 operator and persistent outputs (sized once)."""

    def __init__(
        self, *, window_left, num_splits, op, block_size, page, max_num_reqs, max_query_len, device
    ):
        page = page or block_size
        if isinstance(num_splits, int):
            num_splits = ((1, 1 << 30, num_splits),)
        if window_left < 0:
            raise ValueError("flan window split needs a sliding window")
        if not num_splits or not all(1 <= n <= MAX_SPLITS for _, _, n in num_splits) or op not in OPS:
            raise ValueError(f"flan window split: num_splits {num_splits}, op {op!r}")
        if page % 16 or block_size % page:
            raise ValueError(f"flan window split: page {page} must be a multiple of 16 dividing {block_size}")
        self.window_left = window_left
        self.num_splits = tuple(num_splits)  # ((lo, hi, splits), ...) over the metadata's request count
        self.op = op
        self.block_size = block_size
        self.page = page
        self.pages_per_block = block_size // page
        self.max_num_reqs = max_num_reqs
        self.max_width = triton.cdiv(max_query_len + window_left + page - 1, page)
        self.seq_lens = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
        self.block_table = torch.zeros(max_num_reqs * self.max_width, dtype=torch.int32, device=device)
        self.call = _Op("fwd_kvcache") if op == "kvcache" else _Op("varlen_fwd", _VARLEN_ORDER)
        self._logged = False
        self._warned = False
        self._upstream_sizes = set()

    def splits_for(self, num_reqs: int) -> int:
        """The schedule's split count for this request count; 0 keeps the upstream call."""
        for lo, hi, n in self.num_splits:
            if lo <= num_reqs <= hi:
                return n
        return 0

    def describe(self) -> str:
        sched = ",".join(f"{lo}-{hi}:{n}" if hi < 1 << 30 else f"{lo}+:{n}" for lo, hi, n in self.num_splits)
        return (
            f"window_left={self.window_left} splits={sched} op={self.op} block={self.block_size} "
            f"page={self.page} max_width={self.max_width} max_reqs={self.max_num_reqs}"
        )

    def _skip(self, why):
        if not self._warned:
            self._warned = True
            logger.warning("flan window split: %s; this metadata keeps the upstream call", why)
        return None

    def prepare(
        self,
        *,
        query_start_loc,
        query_start_loc_cpu,
        seq_lens,
        block_table,
        num_reqs,
        num_actual_tokens,
        max_query_len,
        max_seq_len,
        causal,
    ):
        """A WindowState for this build (its trim run once now), or None to keep the upstream call."""
        if not isinstance(causal, bool):
            return self._skip("per-request causal tensor")
        if not 0 < num_reqs <= self.max_num_reqs or max_query_len <= 0:
            return self._skip(f"{num_reqs} requests of up to {max_query_len} rows")
        num_splits = self.splits_for(num_reqs)
        if num_splits == 0:  # the schedule keeps upstream here: by choice, so no warning
            if num_reqs not in self._upstream_sizes:
                self._upstream_sizes.add(num_reqs)
                logger.info("flan window split: %d requests keep the upstream call (schedule)", num_reqs)
            return None
        if (
            block_table.dtype != torch.int32
            or block_table.stride(-1) != 1
            or seq_lens.dtype != torch.int32
            or query_start_loc.dtype != torch.int32
        ):
            return self._skip("unexpected block table / seq_lens / query_start_loc layout")
        bound = max(1, min(max_query_len + self.window_left + self.page - 1, max_seq_len))
        width = triton.cdiv(bound, self.page)
        if width > self.max_width:
            return self._skip(f"{width} trimmed pages > {self.max_width}")
        num_q_reqs = 0
        if self.op == "kvcache":
            # FA2's kvcache entry takes Q rows for every request: the draft's batches are uniform.
            if query_start_loc_cpu is None or num_actual_tokens % max_query_len:
                return self._skip("query rows not a whole number of requests")
            num_q_reqs = num_actual_tokens // max_query_len
            qsl = query_start_loc_cpu[: num_q_reqs + 1]
            uniform = torch.arange(0, num_actual_tokens + 1, max_query_len, dtype=qsl.dtype)
            if num_q_reqs > num_reqs or not torch.equal(qsl, uniform):
                return self._skip("query rows not uniform across requests")
        state = WindowState(
            trim=self,
            num_reqs=num_reqs,
            query_start_loc=query_start_loc[: num_reqs + 1],
            src_seq_lens=seq_lens[:num_reqs],
            src_block_table=block_table[:num_reqs],
            seq_lens=self.seq_lens[:num_reqs],
            block_table=self.block_table[: num_reqs * width].view(num_reqs, width),
            width=width,
            max_seqlen_k=bound,
            q_len=max_query_len,
            num_q_reqs=num_q_reqs,
            num_splits=num_splits,
        )
        state.refresh()
        if not self._logged:
            self._logged = True
            logger.info(
                "flan window split: first metadata %d requests x %d rows, %d pages of %d, %d splits, max_seqlen_k %d "
                "(%s)", num_reqs, max_query_len, width, self.page, num_splits, bound, self.describe(),
            )
        return state


def page_view(cache, page):
    """A [blocks, block_size, heads, dim] cache view addressed in pages of `page` tokens (token-contiguous blocks)."""
    num_blocks, block_size, heads, dim = cache.shape
    s_block, s_token, s_head, s_dim = cache.stride()
    if block_size % page or s_block != block_size * s_token or s_dim != 1:
        raise RuntimeError(
            f"{ENV_PAGE}={page} needs whole token-contiguous KV blocks; got shape {tuple(cache.shape)} strides "
            f"{tuple(cache.stride())}: unset {ENV_PAGE}"
        )
    pages = block_size // page
    return cache.as_strided((num_blocks * pages, page, heads, dim), (page * s_token, s_token, s_head, s_dim))


def window_attention(
    state,
    q,
    k_cache,
    v_cache,
    out,
    *,
    cu_seqlens_q,
    max_seqlen_q,
    softmax_scale,
    causal,
    window,
    layer_window,
    softcap,
    fa_version,
    has_sinks=False,
    has_alibi=False,
):
    """FA2 over the trimmed block table with the trim's fixed split count; writes `out` ([tokens, heads, dim])."""
    trim = state.trim
    if fa_version != 2 or has_sinks or has_alibi:
        raise RuntimeError(f"flan window split runs FA2 without sinks or ALiBi, not FA{fa_version}")
    if (
        window is None
        or layer_window is None
        or window[0] != trim.window_left
        or layer_window[0] != trim.window_left
    ):
        raise RuntimeError(f"flan window split set up for window_left {trim.window_left}, layer has {layer_window}")
    if trim.pages_per_block > 1:
        k_cache = page_view(k_cache, trim.page)
        v_cache = page_view(v_cache, trim.page)
    if k_cache.shape[1] != trim.page:
        raise RuntimeError(f"KV cache pages of {k_cache.shape[1]} tokens, trim set up for {trim.page}")
    if q.stride(-1) != 1:
        q = q.contiguous()
    values = dict(
        softmax_scale=float(softmax_scale),
        is_causal=bool(causal),
        window_size_left=int(window[0]),
        window_size_right=int(window[1]),
        softcap=float(softcap),
        num_splits=state.num_splits,
        alibi_slopes=None,
        leftpad_k=None,
    )
    if trim.op == "kvcache":
        reqs, rows = state.num_q_reqs, state.q_len
        values.update(
            q=q[: reqs * rows].unflatten(0, (reqs, rows)),
            kcache=k_cache,
            vcache=v_cache,
            k=None,
            v=None,
            seqlens_k=state.seq_lens[:reqs],
            rotary_cos=None,
            rotary_sin=None,
            cache_batch_idx=None,
            block_table=state.block_table[:reqs],
            out=out[: reqs * rows].unflatten(0, (reqs, rows)),
            is_rotary_interleaved=False,
        )
    else:
        values.update(
            q=q,
            k=k_cache,
            v=v_cache,
            out=out,
            cu_seqlens_q=cu_seqlens_q,
            cu_seqlens_k=torch.empty_like(cu_seqlens_q),  # unused with seqused_k, as in the image's wrapper
            seqused_k=state.seq_lens,
            block_table=state.block_table,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=state.max_seqlen_k,
            p_dropout=0.0,
            zero_tensors=False,
            return_softmax=False,
            gen=None,
        )
    trim.call(values)
'''


def apply(src, out, edits):
    s = open(src).read()
    assert TAG not in s, "already patched"
    for old, new in edits:
        assert s.count(old) == 1, f"upstream changed: {old[:70]!r}"
        s = s.replace(old, new)
    open(out, "w").write(s)


def main():
    form = sys.argv[1]
    if form == "--helper":
        open(sys.argv[2], "w").write(HELPER)
        return
    src, out = sys.argv[2:4]
    apply(src, out, {"--flash-attn": FLASH_ATTN_EDITS, "--speculator": SPECULATOR_EDITS}[form])


if __name__ == "__main__":
    main()
