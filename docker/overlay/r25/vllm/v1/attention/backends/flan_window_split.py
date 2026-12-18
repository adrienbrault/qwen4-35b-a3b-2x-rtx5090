# SPDX-License-Identifier: Apache-2.0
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
