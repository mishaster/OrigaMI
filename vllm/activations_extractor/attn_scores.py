# SPDX-License-Identifier: Apache-2.0
"""xMIx 'attention.scores': sparse softmax(QK^T) rows recovered from FlashAttention.

FlashAttention never materializes P = softmax(scale * Q K^T), but its forward
already returns the per-row log-sum-exp (LSE = m + log l, natural units) that
vLLM normally discards. Given the LSE, every probability is a single
elementwise expression, P_ij = exp(scale * q_i.k_j - lse_i), with no row
reduction. So right after a layer's FlashAttention call we run one Triton
kernel that recomputes S = Q K^T tile by tile from Q and the paged K cache,
turns each tile into exact probabilities in registers, and writes only the
entries with P >= t into a fixed-capacity sparse buffer. Because a softmax row
sums to 1, at most floor(1/t) entries can be >= t, so the per-row capacity is
known at startup (t = 0 keeps the whole causal row; capacity = max_model_len).

Nothing intermediate touches memory: the only writes are the survivors
(6 bytes each). The extra cost is one QK^T per layer (half of FlashAttention's
FLOPs, ~2% of a Llama-8B prefill step at 2K context) and one K-cache read per
layer in decode.

Backend 'fa' (XMIX_ATTN_SCORES_BACKEND=fa; needs the patched vllm-flash-attn
build) removes that second pass: the FA2 split-KV kernel itself, while each key
block's unnormalized probabilities are in registers, writes every entry that
MIGHT be >= t (p~_ij >= t * running_row_sum, a provable superset) as (key
column, s_ij * scale * log2 e) into a candidate scratch shared by all layers,
and the post-pass kernel below normalizes with the LSE, drops the false
positives and compacts into the same cols/vals/counts rows. Candidate rows
hold cand_factor * cap slots; a row that overflows sets a sticky per-layer
flag that is raised at dump / stats time (never a per-step sync). The kernel
also reads a per-layer device-side enable word, so toggling the app off
removes the in-kernel cost even inside captured CUDA graphs.

Wiring: the runner builds one AttnScoresBuffers and attaches a LayerHandle to
each Attention module as ``attn._xmix_scores``. FlashAttentionImpl.forward sees
the handle, requests the LSE, and passes it through the toggle registry
(``app_hook``) to ``handle.run``, which launches the kernel. That makes the
kernel a regular app node: recorded at CUDA-graph capture, removed by
cuGraphNodeSetEnabled when the app is disabled, skipped on the eager path.

Row layout of the results, per attached layer:
    cols[h, tok, :counts[h, tok]]  int32  absolute key position in the sequence
    vals[h, tok, :counts[h, tok]]         probability (val_dtype)
where ``tok`` is the batch-token index of that forward (the same index the
model's hidden states use) and ``h`` the per-rank query head. ``token_map()``
gives (request index, absolute query position) per batch token so apps can
place rows under chunked prefill.
"""

import math

import torch

from vllm.attention.ops.triton_unified_attention import cdiv_fn, find_seq_idx
from vllm.logger import init_logger
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

_LOG2E = 1.4426950408889634


# NOTE: kernel names must not contain "att": the cudagraph node walker in
# vllm/compilation/cuda_graph.py counts attention layers by that substring.
@triton.jit
def xmix_scores_recompute_kernel(
    query_ptr,  # [num_tokens, num_query_heads, head_size]
    key_cache_ptr,  # [num_blks, BLOCK_SIZE, num_kv_heads, head_size]
    lse_ptr,  # [num_query_heads, num_tokens] fp32, natural log
    block_tables_ptr,  # [num_seqs, max_num_blocks_per_seq]
    seq_lens_ptr,  # [num_seqs]
    query_start_len_ptr,  # [num_seqs + 1]
    out_col_ptr,  # [num_query_heads, MAXT, CAP] int32
    out_val_ptr,  # [num_query_heads, MAXT, CAP]
    out_cnt_ptr,  # [num_query_heads, MAXT] int32
    scale_log2,  # softmax scale * log2(e)
    num_seqs,
    num_query_heads: tl.constexpr,
    block_table_stride,
    query_stride_0,
    query_stride_1,
    stride_k_cache_0,
    stride_k_cache_1,
    stride_k_cache_2,
    stride_k_cache_3,
    stride_lse_0,
    stride_lse_1,
    BLOCK_SIZE: tl.constexpr,
    HEAD_SIZE: tl.constexpr,
    HEAD_SIZE_PADDED: tl.constexpr,
    num_queries_per_kv: tl.constexpr,
    BLOCK_Q: tl.constexpr,
    BLOCK_M: tl.constexpr,
    TILE_SIZE: tl.constexpr,
    CAP: tl.constexpr,
    MAXT: tl.constexpr,
    THRESH: tl.constexpr,
    IS_CAUSAL: tl.constexpr,
    NUM_SEGMENTS: tl.constexpr,
):
    # Same program geometry as kernel_unified_attention_2d: one program per
    # (block of BLOCK_Q query tokens x the num_queries_per_kv heads sharing a
    # kv head). With NUM_SEGMENTS == 1 every (head, token) row is owned by one
    # program, so slots are a running prefix and the output is deterministic.
    # With NUM_SEGMENTS > 1 (decode) the key range is split over a third grid
    # axis; segments claim slots with an atomic add on the row counter, which
    # the launcher zeroes first, so a row's order depends on segment timing.
    q_block_global_idx = tl.program_id(0)
    kv_head_idx = tl.program_id(1)
    segm_idx = tl.program_id(2)

    seq_idx = find_seq_idx(
        query_start_len_ptr, q_block_global_idx, num_seqs, BLOCK_Q, True
    )
    q_block_start_idx = tl.load(query_start_len_ptr + seq_idx) // BLOCK_Q + seq_idx
    q_block_local_idx = q_block_global_idx - q_block_start_idx

    cur_batch_in_all_start_index = tl.load(query_start_len_ptr + seq_idx)
    cur_batch_in_all_stop_index = tl.load(query_start_len_ptr + seq_idx + 1)
    cur_batch_query_len = cur_batch_in_all_stop_index - cur_batch_in_all_start_index

    # Also skips cudagraph-padded requests (query length 0).
    if q_block_local_idx * BLOCK_Q >= cur_batch_query_len:
        return

    offs_m = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_SIZE_PADDED)
    offs_t = tl.arange(0, TILE_SIZE)
    query_pos = q_block_local_idx * BLOCK_Q + offs_m // num_queries_per_kv

    query_offset_0 = cur_batch_in_all_start_index + query_pos  # batch token
    query_offset_1 = kv_head_idx * num_queries_per_kv + offs_m % num_queries_per_kv

    dim_mask = tl.where(offs_d < HEAD_SIZE, 1, 0).to(tl.int1)
    query_mask_0 = tl.where(query_pos < cur_batch_query_len, 1, 0).to(tl.int1)
    query_mask_1 = tl.where(query_offset_1 < num_query_heads, 1, 0).to(tl.int1)
    row_mask = query_mask_0 & query_mask_1

    query_offset = (
        query_offset_0[:, None] * query_stride_0
        + query_offset_1[:, None] * query_stride_1
        + offs_d[None, :]
    )
    # Q : (BLOCK_M, HEAD_SIZE_PADDED)
    Q = tl.load(
        query_ptr + query_offset,
        mask=dim_mask[None, :] & row_mask[:, None],
        other=0.0,
    )

    # lse in log2 units; +inf on masked rows makes every P exactly 0.
    lse2 = (
        tl.load(
            lse_ptr + query_offset_1 * stride_lse_0 + query_offset_0 * stride_lse_1,
            mask=row_mask,
            other=float("inf"),
        ).to(tl.float32)
        * 1.4426950408889634
    )

    seq_len = tl.load(seq_lens_ptr + seq_idx)
    context_len = seq_len - cur_batch_query_len

    if IS_CAUSAL:
        # longest prefix any query row of this block may attend to
        max_seq_prefix_len = (
            context_len
            + q_block_local_idx * BLOCK_Q
            + (BLOCK_M - 1) // num_queries_per_kv
            + 1
        )
        max_seq_prefix_len = tl.minimum(max_seq_prefix_len, seq_len)
    else:
        max_seq_prefix_len = seq_len
    num_tiles = cdiv_fn(max_seq_prefix_len, TILE_SIZE)
    if NUM_SEGMENTS > 1:
        tiles_per_segm = cdiv_fn(num_tiles, NUM_SEGMENTS)
        tile_start = segm_idx * tiles_per_segm
        tile_end = tl.minimum(tile_start + tiles_per_segm, num_tiles)
    else:
        tile_start = 0
        tile_end = num_tiles

    block_table_offset = seq_idx * block_table_stride
    cnt_ptrs = out_cnt_ptr + query_offset_1 * MAXT + query_offset_0
    # int64: with t = 0 the row stride H*MAXT*CAP exceeds 2^31.
    row_base = (
        query_offset_1.to(tl.int64) * MAXT + query_offset_0.to(tl.int64)
    ) * CAP
    base = tl.zeros([BLOCK_M], dtype=tl.int32)

    for j in range(tile_start, tile_end):
        seq_offset = j * TILE_SIZE + offs_t
        tile_mask = seq_offset < max_seq_prefix_len

        physical_block_idx = tl.load(
            block_tables_ptr + block_table_offset + seq_offset // BLOCK_SIZE,
            mask=tile_mask,
            other=0,
        ).to(tl.int64)

        k_offset = (
            physical_block_idx[None, :] * stride_k_cache_0
            + kv_head_idx * stride_k_cache_2
            + offs_d[:, None] * stride_k_cache_3
            + (seq_offset % BLOCK_SIZE)[None, :] * stride_k_cache_1
        )
        # K : (HEAD_SIZE_PADDED, TILE_SIZE)
        K = tl.load(
            key_cache_ptr + k_offset,
            mask=dim_mask[:, None] & tile_mask[None, :],
            other=0.0,
        )

        valid = row_mask[:, None] & tile_mask[None, :]
        if IS_CAUSAL:
            valid = valid & (seq_offset[None, :] < context_len + query_pos[:, None] + 1)

        # S : (BLOCK_M, TILE_SIZE); P is the exact final probability.
        S = tl.dot(Q, K).to(tl.float32) * scale_log2
        P = tl.exp2(S - lse2[:, None])

        keep = valid & (P >= THRESH)
        k_i = keep.to(tl.int32)
        n_row = tl.sum(k_i, axis=1)
        # Most tiles keep nothing at useful thresholds: skip the compaction.
        if tl.sum(n_row) > 0:
            if NUM_SEGMENTS > 1:
                first = tl.atomic_add(cnt_ptrs, n_row, mask=row_mask)
            else:
                first = base
            # exclusive prefix along the tile gives each survivor its slot
            slot = first[:, None] + tl.cumsum(k_i, axis=1) - k_i
            store_mask = keep & (slot < CAP)
            ptrs = row_base[:, None] + slot
            tl.store(
                out_col_ptr + ptrs,
                tl.broadcast_to(seq_offset[None, :], (BLOCK_M, TILE_SIZE)),
                mask=store_mask,
            )
            tl.store(
                out_val_ptr + ptrs,
                P.to(out_val_ptr.dtype.element_ty),
                mask=store_mask,
            )
            base += n_row

    if NUM_SEGMENTS == 1:
        tl.store(cnt_ptrs, tl.minimum(base, CAP), mask=row_mask)


@triton.jit
def xmix_scores_tokmap_kernel(
    query_start_len_ptr,  # [num_seqs + 1]
    seq_lens_ptr,  # [num_seqs]
    req_out_ptr,  # [MAXT] int32
    pos_out_ptr,  # [MAXT] int32
    BLOCK: tl.constexpr,
):
    """Per batch token: owning request index and absolute query position
    (context_len + i), so apps can place rows under chunked prefill."""
    r = tl.program_id(0)
    seq_len = tl.load(seq_lens_ptr + r)
    if seq_len == 0:  # cudagraph-padded request
        return
    start = tl.load(query_start_len_ptr + r)
    end = tl.load(query_start_len_ptr + r + 1)
    qlen = end - start
    if qlen <= 0:
        return
    ctx = seq_len - qlen
    for i in range(0, qlen, BLOCK):
        offs = start + i + tl.arange(0, BLOCK)
        m = offs < end
        tl.store(req_out_ptr + offs, tl.zeros([BLOCK], dtype=tl.int32) + r, mask=m)
        tl.store(pos_out_ptr + offs, ctx + (offs - start), mask=m)


@triton.jit
def xmix_scores_fa_compact_kernel(
    cand_col_ptr,  # [MAXT, H, CAND_CAP] int32, token-major (row = tok * H + h)
    cand_val_ptr,  # [MAXT, H, CAND_CAP] fp32: s * scale * log2(e)
    cand_cnt_ptr,  # [MAXT, H] int32: candidates claimed (may exceed CAND_CAP)
    lse_ptr,  # [H, num_tokens] fp32, natural log
    out_col_ptr,  # [H, MAXT, CAP] int32
    out_val_ptr,  # [H, MAXT, CAP]
    out_cnt_ptr,  # [H, MAXT] int32
    num_tokens,
    stride_lse_0,
    stride_lse_1,
    H: tl.constexpr,
    MAXT: tl.constexpr,
    CAND_CAP: tl.constexpr,
    CAP: tl.constexpr,
    THRESH: tl.constexpr,
    BLOCK_T: tl.constexpr,
    CHUNK: tl.constexpr,
):
    """fa backend post-pass: P = exp2(val - lse / ln 2) for each candidate of a
    (head, token) row, keep P >= t, compact into the cols/vals/counts layout.
    One program per (BLOCK_T tokens, head); slot order follows candidate order."""
    h = tl.program_id(1)
    offs_t = tl.program_id(0) * BLOCK_T + tl.arange(0, BLOCK_T)
    row_mask = offs_t < num_tokens
    cand_row = offs_t.to(tl.int64) * H + h
    n_cand = tl.load(cand_cnt_ptr + cand_row, mask=row_mask, other=0)
    # FA dropped (and flagged) everything past CAND_CAP
    n_cand = tl.minimum(n_cand, CAND_CAP)
    # lse in log2 units; +inf on padded rows makes every P exactly 0.
    lse2 = (
        tl.load(
            lse_ptr + h * stride_lse_0 + offs_t * stride_lse_1,
            mask=row_mask,
            other=float("inf"),
        ).to(tl.float32)
        * 1.4426950408889634
    )
    out_row = h.to(tl.int64) * MAXT + offs_t.to(tl.int64)
    offs_c = tl.arange(0, CHUNK)
    base = tl.zeros([BLOCK_T], dtype=tl.int32)
    n_max = tl.max(n_cand, axis=0)
    for c0 in range(0, n_max, CHUNK):
        slot_in = c0 + offs_c
        m = row_mask[:, None] & (slot_in[None, :] < n_cand[:, None])
        ptr = cand_row[:, None] * CAND_CAP + slot_in[None, :]
        col = tl.load(cand_col_ptr + ptr, mask=m, other=0)
        val = tl.load(cand_val_ptr + ptr, mask=m, other=float("-inf"))
        P = tl.exp2(val - lse2[:, None])
        keep = m & (P >= THRESH)
        k_i = keep.to(tl.int32)
        # exclusive prefix along the chunk gives each survivor its slot
        slot_out = base[:, None] + tl.cumsum(k_i, axis=1) - k_i
        st = keep & (slot_out < CAP)
        optr = out_row[:, None] * CAP + slot_out
        tl.store(out_col_ptr + optr, col, mask=st)
        tl.store(out_val_ptr + optr, P.to(out_val_ptr.dtype.element_ty), mask=st)
        base += tl.sum(k_i, axis=1)
    tl.store(out_cnt_ptr + out_row, tl.minimum(base, CAP), mask=row_mask)


def _fa_supports_scores() -> bool:
    """True if the installed vllm_flash_attn FA2 op carries the xMIx scores_*
    arguments (patched vllm-project/flash-attention build)."""
    try:
        import vllm.vllm_flash_attn  # noqa: F401  (registers torch.ops._vllm_fa2_C)

        schema = str(torch.ops._vllm_fa2_C.varlen_fwd.default._schema)
    except Exception:  # pragma: no cover - missing / old extension
        return False
    return "scores_cols" in schema


class LayerHandle:
    """Attached to one Attention module as ``attn._xmix_scores``.

    FlashAttentionImpl.forward calls ``begin_layer`` with the tensors of the
    current call and then routes the LSE through the toggle registry to
    ``run``. Python executes these in order (also during graph capture), so
    the stash is always the matching call's.
    """

    def __init__(self, buffers: "AttnScoresBuffers", layer_idx: int):
        self.buffers = buffers
        self.layer_idx = layer_idx
        self.app_key = f"xmix_scores_l{layer_idx}"
        self._query = None
        self._key_cache = None
        self._attn_metadata = None
        self._scale = 1.0
        # fa backend: extra kwargs for flash_attn_varlen_func (FA2), precomputed
        # so the per-call cost is one dict splat. overflow / enable are per-layer
        # 1-element views of the shared tensors.
        self.fa_kwargs: dict = {}
        if buffers.backend == "fa":
            self.fa_kwargs = dict(
                scores_cols=buffers.cand_cols,
                scores_vals=buffers.cand_vals,
                scores_counts=buffers.cand_counts,
                scores_overflow=buffers.overflow[layer_idx : layer_idx + 1],
                scores_enable=buffers.enable[layer_idx : layer_idx + 1],
                scores_threshold=buffers.t,
                scores_ascending=buffers.fa_ascending,
            )

    def begin_layer(self, query, key_cache, attn_metadata, scale: float) -> None:
        self._query = query
        self._key_cache = key_cache
        self._attn_metadata = attn_metadata
        self._scale = scale

    def run(self, lse: torch.Tensor) -> None:
        """Registry fn: ``fn(x)`` with x = the LSE FlashAttention returned."""
        if self.fa_kwargs:
            self.buffers.compact_fa(self.layer_idx, lse, self._attn_metadata)
            return
        self.buffers.recompute(
            self.layer_idx,
            self._query,
            self._key_cache,
            lse,
            self._attn_metadata,
            self._scale,
        )


class AttnScoresBuffers:
    """Preallocated sparse-score buffers for every attached layer.

    CUDA graph safety: everything is allocated once, sized for max_tokens
    (>= max_num_batched_tokens), and only written in place by the kernels.
    """

    KERNEL_ALIASES = ["xmix_scores"]
    # Launch tuning. Decode is latency-bound per program (one token's GQA group
    # walks its sequence alone), so it gets wide tiles and a segment split.
    PREFILL_TILE = 64
    DECODE_TILE = 128
    DECODE_SEGMENTS = 16

    def __init__(
        self,
        num_layers: int,
        num_heads: int,  # query heads on this rank
        num_kv_heads: int,  # kv heads on this rank
        head_size: int,
        max_tokens: int,
        max_num_reqs: int,
        max_model_len: int,
        t: float,
        layers: list[int] | None = None,
        val_dtype: torch.dtype = torch.bfloat16,
        device: str = "cuda",
        max_bytes: float | None = None,
        backend: str = "recompute",
        cand_factor: int = 32,
        fa_ascending: bool = False,
    ):
        assert 0.0 <= t < 1.0, f"threshold t must be in [0, 1), got {t}"
        assert num_heads % num_kv_heads == 0
        assert backend in ("recompute", "fa"), f"unknown attention.scores backend {backend!r}"
        self.t = float(t)
        self.backend = backend
        # fa backend: key-block order of the extraction kernel. False (default) = the
        # vanilla kernel's order, which keeps the attention output bitwise identical
        # to an unpatched server; True = block 0 first (tightest candidate bound, so
        # cand_factor 8 suffices, but the output differs by bf16 rounding).
        self.fa_ascending = bool(fa_ascending)
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_size = head_size
        self.max_tokens = max_tokens
        self.max_num_reqs = max_num_reqs
        self.val_dtype = val_dtype
        # A softmax row sums to 1: at most floor(1/t) entries can be >= t.
        self.cap = max_model_len if t == 0 else min(int(math.floor(1.0 / t)), max_model_len)
        self.layers = sorted(layers) if layers is not None else list(range(num_layers))
        assert all(0 <= l < num_layers for l in self.layers), self.layers
        # fa backend: FA2 writes a superset of candidates per row (<= cand_cap slots
        # of 8 bytes) into ONE scratch shared by all layers; the post-pass runs on
        # the same stream right after each layer's FA call, before the next layer's.
        self.cand_cap = 0
        if backend == "fa":
            assert t > 0, "attention.scores backend 'fa' needs t > 0 (use 'recompute' for whole rows)"
            if not _fa_supports_scores():
                raise RuntimeError(
                    "XMIX_ATTN_SCORES_BACKEND=fa needs the patched vllm-flash-attn build "
                    "(torch.ops._vllm_fa2_C.varlen_fwd has no scores_* arguments). Rebuild "
                    "_vllm_fa2_C with VLLM_FLASH_ATTN_SRC_DIR pointing at the xmix fork, or "
                    "use XMIX_ATTN_SCORES_BACKEND=recompute."
                )
            self.cand_cap = min(int(cand_factor) * self.cap, max_model_len)

        per_row = self.cap * (4 + torch.tensor([], dtype=val_dtype).element_size()) + 4
        total = len(self.layers) * num_heads * max_tokens * per_row
        cand_total = num_heads * max_tokens * (self.cand_cap * 8 + 4) if backend == "fa" else 0
        total += cand_total
        logger.info(
            "xmix attention.scores: backend=%s t=%g cap=%d cand_cap=%d heads=%d max_tokens=%d "
            "layers=%d -> %.2f GiB of score buffers (%.2f GiB candidate scratch)",
            backend, self.t, self.cap, self.cand_cap, num_heads, max_tokens, len(self.layers),
            total / 2**30, cand_total / 2**30,
        )
        if max_bytes is not None and total > max_bytes:
            raise ValueError(
                f"xmix attention.scores buffers need {total / 2**30:.2f} GiB "
                f"(> {max_bytes / 2**30:.2f} GiB allowed): t={self.t} gives cap={self.cap} "
                f"per row, x {num_heads} heads x {max_tokens} tokens x {len(self.layers)} "
                f"layers (+ {cand_total / 2**30:.2f} GiB candidate scratch, cand_cap="
                f"{self.cand_cap}). Raise the threshold (XMIX_ATTN_SCORES_THRESHOLD), restrict "
                "the layers (XMIX_ATTN_SCORES_LAYERS), lower --max-num-batched-tokens, lower "
                "--max-model-len (bounds cap when t=0), lower XMIX_ATTN_SCORES_CAND_FACTOR "
                "(fa backend), or raise XMIX_ATTN_SCORES_MAX_GB."
            )

        def z(*shape, dtype=torch.int32):
            return torch.zeros(*shape, dtype=dtype, device=device)

        self.cols = {l: z(num_heads, max_tokens, self.cap) for l in self.layers}
        self.vals = {l: z(num_heads, max_tokens, self.cap, dtype=val_dtype) for l in self.layers}
        self.counts = {l: z(num_heads, max_tokens) for l in self.layers}
        if backend == "fa":
            # token-major so the per-call zeroing of counts[:total_q] is one memset
            self.cand_cols = z(max_tokens, num_heads, self.cand_cap)
            self.cand_vals = z(max_tokens, num_heads, self.cand_cap, dtype=torch.float32)
            self.cand_counts = z(max_tokens, num_heads)
            self.overflow = z(num_layers)  # sticky, per layer
            self.enable = torch.ones(num_layers, dtype=torch.int32, device=device)
        # decode split target: enough programs for a few waves over the SMs
        self._target_programs = 4 * torch.cuda.get_device_properties(device).multi_processor_count
        self.tok_req = torch.full((max_tokens,), -1, dtype=torch.int32, device=device)
        self.tok_pos = torch.full((max_tokens,), -1, dtype=torch.int32, device=device)
        self._handles: dict[int, LayerHandle] = {}

    # ---- attach / consume ---------------------------------------------------
    def has_layer(self, layer_idx: int) -> bool:
        return layer_idx in self.cols

    def handle(self, layer_idx: int) -> LayerHandle:
        """Idempotent: _dummy_run re-attaches on every call."""
        assert self.has_layer(layer_idx), layer_idx
        h = self._handles.get(layer_idx)
        if h is None:
            h = self._handles[layer_idx] = LayerHandle(self, layer_idx)
        return h

    def layer_view(self, layer_idx: int):
        """(cols, vals, counts) of one layer, full max_tokens extent; slice
        the token dim to the current forward's token count. For t > 0 a row
        holds at most cap entries mathematically; clamp counts to cap when
        reading anyway (the segmented decode path does not clamp)."""
        return self.cols[layer_idx], self.vals[layer_idx], self.counts[layer_idx]

    def token_map(self):
        """(request index, absolute query position) per batch token; -1 where
        never written. Refreshed each forward by the first attached layer."""
        return self.tok_req, self.tok_pos

    def check_overflow(self) -> None:
        """fa backend: raise if any layer dropped candidates (cand_cap too small),
        so a dump never silently misses entries. One device sync: call from the
        dump / stats paths, never per step."""
        if self.backend != "fa":
            return
        bad = torch.nonzero(self.overflow).flatten().tolist()
        if bad:
            raise RuntimeError(
                f"xmix attention.scores (fa backend): candidate buffer overflow in layers "
                f"{bad} (cand_cap={self.cand_cap} = {self.cand_cap // max(self.cap, 1)}x cap); "
                "rows in those layers may be missing entries. Raise "
                "XMIX_ATTN_SCORES_CAND_FACTOR."
            )

    def set_enabled(self, layer: int, enabled: bool) -> None:
        """fa backend: device-side gate the FA2 kernel reads per CTA. Its candidate
        writes are baked into captured CUDA graphs (the FA call is not an app
        node), so the app toggle alone cannot stop them. layer == -1: all layers."""
        if self.backend != "fa":
            return
        if layer < 0:
            self.enable.fill_(int(enabled))
        else:
            self.enable[layer].fill_(int(enabled))

    # ---- kernel launch ------------------------------------------------------
    def _refresh_token_map(self, layer_idx, attn_metadata) -> None:
        """First attached layer of each forward rewrites (request, position)."""
        if layer_idx != self.layers[0]:
            return
        seq_lens = attn_metadata.seq_lens
        # -1 first, over the whole map: cudagraph-padded tokens (which can
        # extend past num_tokens, up to the padded batch a consumer sees)
        # belong to no request and must not keep a stale position.
        self.tok_pos.fill_(-1)
        xmix_scores_tokmap_kernel[(seq_lens.shape[0],)](
            attn_metadata.query_start_loc, seq_lens, self.tok_req, self.tok_pos, BLOCK=256
        )

    def compact_fa(self, layer_idx, lse, attn_metadata):
        """fa backend post-pass: the FlashAttention call that returned ``lse``
        filled the shared cand_* scratch for this layer; normalize, threshold
        and compact it into this layer's cols/vals/counts rows."""
        num_tokens = lse.shape[1]
        assert lse.shape[0] == self.num_heads, lse.shape
        assert num_tokens <= self.max_tokens, (num_tokens, self.max_tokens)
        self._refresh_token_map(layer_idx, attn_metadata)
        BLOCK_T = 32
        CHUNK = min(64, triton.next_power_of_2(self.cand_cap))
        grid = ((num_tokens + BLOCK_T - 1) // BLOCK_T, self.num_heads)
        xmix_scores_fa_compact_kernel[grid](
            self.cand_cols,
            self.cand_vals,
            self.cand_counts,
            lse,
            self.cols[layer_idx],
            self.vals[layer_idx],
            self.counts[layer_idx],
            num_tokens,
            lse.stride(0),
            lse.stride(1),
            H=self.num_heads,
            MAXT=self.max_tokens,
            CAND_CAP=self.cand_cap,
            CAP=self.cap,
            THRESH=self.t,
            BLOCK_T=BLOCK_T,
            CHUNK=CHUNK,
            num_warps=4,
        )

    def recompute(self, layer_idx, query, key_cache, lse, attn_metadata, scale):
        num_q_heads = query.shape[1]
        head_size = query.shape[2]
        assert num_q_heads == self.num_heads and head_size == self.head_size
        num_queries_per_kv = num_q_heads // self.num_kv_heads
        block_size = key_cache.shape[1]
        seq_lens = attn_metadata.seq_lens
        query_start_loc = attn_metadata.query_start_loc
        block_table = attn_metadata.block_table
        num_seqs = seq_lens.shape[0]
        num_tokens = query.shape[0]
        assert num_tokens <= self.max_tokens, (num_tokens, self.max_tokens)

        self._refresh_token_map(layer_idx, attn_metadata)

        # Same block geometry as unified_attention(): pack the GQA group into
        # the M dimension so decode rows are not wasted.
        BLOCK_M = 16 if num_queries_per_kv <= 16 else triton.next_power_of_2(num_queries_per_kv)
        BLOCK_Q = BLOCK_M // num_queries_per_kv
        # upper bound on sum_i ceil(query_len_i / BLOCK_Q); extra programs exit early
        total_num_q_blocks = num_tokens // BLOCK_Q + num_seqs
        if attn_metadata.max_query_len > 1:
            # prefill-shaped batch: one program walks a row's whole key range
            TILE_SIZE, num_segments = self.PREFILL_TILE, 1
        else:
            # decode: wide tiles, and split each sequence's keys over segments
            # only when the base grid cannot fill the GPU (FA2's split-KV
            # heuristic). The split depends on the batch size alone, never on
            # context lengths, so it is a fixed function of each captured
            # CUDA graph. Segments claim slots atomically: counters start at 0.
            TILE_SIZE = self.DECODE_TILE
            base_programs = total_num_q_blocks * self.num_kv_heads
            num_segments = min(
                self.DECODE_SEGMENTS,
                max(1, -(-self._target_programs // base_programs)),
            )
            if num_segments > 1:
                self.counts[layer_idx][:, :num_tokens].zero_()

        xmix_scores_recompute_kernel[(total_num_q_blocks, self.num_kv_heads, num_segments)](
            query,
            key_cache,
            lse,
            block_table,
            seq_lens,
            query_start_loc,
            self.cols[layer_idx],
            self.vals[layer_idx],
            self.counts[layer_idx],
            scale * _LOG2E,
            num_seqs,
            num_query_heads=num_q_heads,
            block_table_stride=block_table.stride(0),
            query_stride_0=query.stride(0),
            query_stride_1=query.stride(1),
            stride_k_cache_0=key_cache.stride(0),
            stride_k_cache_1=key_cache.stride(1),
            stride_k_cache_2=key_cache.stride(2),
            stride_k_cache_3=key_cache.stride(3),
            stride_lse_0=lse.stride(0),
            stride_lse_1=lse.stride(1),
            BLOCK_SIZE=block_size,
            HEAD_SIZE=head_size,
            HEAD_SIZE_PADDED=triton.next_power_of_2(head_size),
            num_queries_per_kv=num_queries_per_kv,
            BLOCK_Q=BLOCK_Q,
            BLOCK_M=BLOCK_M,
            TILE_SIZE=TILE_SIZE,
            CAP=self.cap,
            MAXT=self.max_tokens,
            THRESH=self.t,
            IS_CAUSAL=attn_metadata.causal,
            NUM_SEGMENTS=num_segments,
            num_warps=4,
            num_stages=3,  # prefetch the next K tile during the current dot
        )


class AttnScoresRecorder(torch.nn.Module):
    """Verification consumer for 'attention.scores': keeps every row of ONE
    in-flight request by absolute position, across prefill chunks and decode
    steps, so a dump after generation holds rows [0, prompt_len + generated).

        rec_cols[layer, h, pos, :rec_cnt[layer, h, pos]]  key positions
        rec_vals[layer, h, pos, :rec_cnt[layer, h, pos]]  probabilities

    Rows are scattered by AttnScoresBuffers.token_map(); tokens without a
    request (cudagraph padding, pos == -1) and positions >= max_record_len land
    in a trash row. A new request simply overwrites positions, so send one
    request at a time (same discipline as the HeadMeanProbe recipe) - unless
    ``track_substr`` is set (XMIX_ATTN_SCORES_TRACK_REQ): then only the batch
    rows whose request id contains it are recorded, so one request can be
    followed while a concurrent load runs. The runner marks this step's rows on
    the host before the forward (``mark_tracked``); the graph-captured ``run``
    only gathers from the GPU copy. In-place writes only; tolerates forwards
    where attention did not run.
    """

    def __init__(self, buffers: AttnScoresBuffers, num_layers: int,
                 max_record_len: int, device: str = "cuda",
                 track_substr: str | None = None):
        super().__init__()
        self.buffers = buffers
        self.max_record_len = max_record_len
        H, cap = buffers.num_heads, buffers.cap
        R = max_record_len + 1  # last row is the trash row
        self.register_buffer("rec_cols", torch.zeros(num_layers, H, R, cap, dtype=torch.int32, device=device))
        self.register_buffer("rec_vals", torch.zeros(num_layers, H, R, cap, dtype=buffers.val_dtype, device=device))
        self.register_buffer("rec_cnt", torch.zeros(num_layers, H, R, dtype=torch.int32, device=device))
        self.track_substr = track_substr
        if track_substr is None:
            self.tracked_rows = None
        else:
            # one word per batch row (tok_req indexes it); address fixed for graph capture
            self.register_buffer("tracked_rows",
                                 torch.zeros(buffers.max_num_reqs, dtype=torch.int32, device=device))
            # host staging copy, pinned for the async H2D copy; explicit device="cpu" like
            # vLLM's CpuGpuBuffer, so an ambient default device of "cuda" cannot leak in
            self._tracked_cpu = torch.zeros(buffers.max_num_reqs, dtype=torch.int32, device="cpu", pin_memory=True)
            self._tracked_np = self._tracked_cpu.numpy()

    def mark_tracked(self, req_ids: list[str]) -> None:
        """Host side, once per step, before the forward, outside any graph:
        row r is recorded this step iff track_substr in req_ids[r]."""
        v = self._tracked_np
        v[:] = 0
        hits = 0
        for r, rid in enumerate(req_ids):
            if self.track_substr in rid:
                v[r] = 1
                hits += 1
        if hits > 1:
            logger.warning_once(
                "xmix attention.scores recorder: %d in-flight requests match %r; "
                "their rows will overwrite each other", hits, self.track_substr)
        self.tracked_rows.copy_(self._tracked_cpu, non_blocking=True)

    def run(self, x: torch.Tensor, layer_idx: int) -> torch.Tensor:
        if self.buffers.has_layer(layer_idx):
            n = x.shape[0]  # batch tokens of this forward (frozen per graph)
            cols, vals, counts = self.buffers.layer_view(layer_idx)
            pos = self.buffers.tok_pos[:n].long()
            valid = (pos >= 0) & (pos < self.max_record_len)
            if self.tracked_rows is not None:
                # tok_req is never reset (-1 / stale where pos < 0, already
                # masked by `valid`); the clamp only keeps the gather in range.
                req = self.buffers.tok_req[:n].clamp(min=0).long()
                valid &= self.tracked_rows[req] != 0
            idx = torch.where(valid, pos, torch.full_like(pos, self.max_record_len))
            self.rec_cols[layer_idx].index_copy_(1, idx, cols[:, :n])
            self.rec_vals[layer_idx].index_copy_(1, idx, vals[:, :n])
            self.rec_cnt[layer_idx].index_copy_(1, idx, counts[:, :n])
        return x

    def dump(self, n_positions: int) -> dict:
        """CPU copy of positions [0, n_positions) for Worker.dump_probe_buffers."""
        n = min(n_positions, self.max_record_len)
        return {
            "layers": list(self.buffers.layers),
            "t": self.buffers.t,
            "cap": self.buffers.cap,
            "track_substr": self.track_substr,
            "rec_cols": self.rec_cols[:, :, :n].cpu(),
            "rec_vals": self.rec_vals[:, :, :n].float().cpu(),
            "rec_cnt": self.rec_cnt[:, :, :n].cpu(),
        }


class AttnScoresStats(torch.nn.Module):
    """Optional read consumer for 'attention.scores' (smoke tests): per layer,
    the total number of survivors and the largest row count of the last
    forward. In-place writes only; tolerates stale/zero counts on forwards
    where attention did not run."""

    def __init__(self, buffers: AttnScoresBuffers, num_layers: int, device: str = "cuda"):
        super().__init__()
        self.buffers = buffers
        self.register_buffer("total", torch.zeros(num_layers, dtype=torch.int64, device=device))
        self.register_buffer("max_cnt", torch.zeros(num_layers, dtype=torch.int32, device=device))

    def run(self, x: torch.Tensor, layer_idx: int) -> torch.Tensor:
        if self.buffers.has_layer(layer_idx):
            n = x.shape[0]  # batch tokens of this forward
            cnt = self.buffers.counts[layer_idx][:, :n]
            self.total[layer_idx].copy_(cnt.sum())
            self.max_cnt[layer_idx].copy_(cnt.max())
        return x
