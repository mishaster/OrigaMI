# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dominance-score export (Ben-Tov, Geva & Sharif, arXiv:2506.12880, Eq. 3).

For the last token ``j`` of every request in the step -- the paper's
``chat[-1]`` on the prefill step -- export, per attached layer and query head,
the full attention row ``A[h, j, i]`` over every source ``i <= j`` and the
dominance share of each source::

    D[h, j, i] = A[h, j, i] * <v_i^h, (W_O^h)^T a_j> / ||a_j||^2

where ``a_j`` is the attention block's output at ``j`` (after ``o_proj`` and
its TP all-reduce) and ``v_i`` is the paged V cache. ``sum_{h,i} D == 1``.

Two passes, because their inputs sit on opposite sides of ``o_proj``:

* :class:`AttnScoreExportContext` recovers ``A`` right after the layer's
  FlashAttention call from the ``softmax_lse`` it already returns,
  ``A[h, j, i] = exp(scale * q_j.k_i - lse[h, j])``, with one Triton kernel
  over the destination row and the K cache. FlashAttention is not modified.
* :class:`AttnDominanceExport` runs from the decoder layer's ``attention.post``
  hook, folds ``W_O`` onto the destination with one GEMM
  (``a_j @ o_proj.weight``) and multiplies ``A`` by the per-source value dot
  product in a second kernel over the V cache.

Installed by an .xmix spec (``m.read(self.dominance.run)...``): the compiler
calls :meth:`AttnDominanceExport.install_layer` per layer, which attaches the
score pass to the layer's ``FlashAttentionImpl`` and registers both passes
in the toggle registry as app nodes -- recorded at CUDA-graph capture, toggled
by ``/v1/custom_kernel_disable`` (``scores_export`` / ``dominance``), skipped
on the eager path when disabled.

Self-contained on purpose. The score pass runs inside the attention op, where
the step's metadata exists, and copies ``seq_lens``, ``query_start_loc`` and
the block table into buffers this module owns. The dominance pass -- which
fires from inside the compiled region, where PIECEWISE capture hands attention
no metadata at all -- reads only those buffers, so its launch is valid at
capture and at replay. The V cache is read off the attention module at launch
time, so nothing has to be bound after ``initialize_kv_cache``.

Kernel names deliberately avoid the substring ``att``:
``vllm/compilation/cuda_graph.py`` counts attention layers by it.

**Valid extent of ``scores`` / ``dominance``.** The grid spans ``max_num_reqs``
and ``max_sources`` to stay static under capture, but the kernels do not write
the whole buffer. Two regions are *undefined*, not zero: request rows at or
past the live request count, and source indices at or past that request's
``seq_len`` (rounded up to a source tile). Inside those bounds everything is
written every step.
"""

import torch

from vllm.activations_extractor.toggle_registry import register_app
from vllm.triton_utils import tl, triton

# Rows per program. 16 is the smallest `tl.dot` accepts; the GQA group of one
# KV head rides along in M, so the waste is at most 16 - gqa_group rows, in
# the small dimension.
BLOCK_M = 16

# Sources per inner iteration. Bounds register pressure so `max_sources` can
# run into the thousands.
BLOCK_S = 128

# Toggle-registry naming of the score pass (the dominance pass is named by the
# xmix spec: app_key "dominance", per-layer "dominance_l<idx>"). The two must
# not be substrings of each other -- toggle requests match bidirectionally --
# so either can be disabled alone.
SCORES_APP_PREFIX = "scores_export_l"
SCORES_KERNEL_ALIASES = ("scores_export_kernel",)


@triton.jit
def _scores_export_kernel(
    q_ptr,  # [num_tokens, num_q_heads, head_dim]
    k_cache_ptr,  # [num_blocks, page_size, num_kv_heads, head_dim]
    lse_ptr,  # [num_q_heads, num_tokens], fp32
    block_table_ptr,  # [max_num_reqs, max_blocks_per_req]
    cu_seqlens_q_ptr,  # [max_num_reqs + 1]
    seq_lens_ptr,  # [max_num_reqs], 0 past the live batch
    out_ptr,  # [max_num_reqs, num_q_heads, MAX_SOURCES]
    scale,
    window_left,
    num_tokens,  # rows in q_ptr / lse_ptr; hard bound on the query gather
    q_stride_t: tl.int64,
    q_stride_h: tl.int64,
    kc_stride_b: tl.int64,
    kc_stride_p: tl.int64,
    kc_stride_h: tl.int64,
    lse_stride_h: tl.int64,
    bt_stride_r: tl.int64,
    out_stride_r: tl.int64,
    out_stride_h: tl.int64,
    MAX_SOURCES: tl.constexpr,
    M_TILES_PER_REQ: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_S: tl.constexpr,
    CAUSAL: tl.constexpr,
    SLIDING: tl.constexpr,
):
    """``A[h, j, i] = exp(scale * q_j.k_i - lse[h, j])`` for ``j = seq_len-1``.

    Grid: ``(max_num_reqs * M_TILES_PER_REQ, num_kv_heads)``. ``program_id(1)``
    is the **KV** head; every query head of its GQA group rides along in M so
    the key tile is gathered once per group -- the dominant cost, this kernel
    is memory bound. Under MHA (``GQA_GROUP == 1``) one query head per program.
    """
    pid = tl.program_id(0)
    hid = tl.program_id(1)

    r = pid // M_TILES_PER_REQ
    row = (pid % M_TILES_PER_REQ) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_ok = row < GQA_GROUP
    kv_h = hid
    h = hid * GQA_GROUP + (row % GQA_GROUP)

    # Request slots past the live batch. The grid spans `max_num_reqs` to stay
    # static under capture; `seq_lens` is zero past the live count (vLLM zeros
    # it in _prepare_inputs and _dummy_run, and the context's own copy is
    # zeroed past the batch), so it is the one trustworthy liveness bit. Rows
    # at or past the live count are therefore *undefined*, not zero.
    seq_len = tl.load(seq_lens_ptr + r)
    if seq_len <= 0:
        return

    # The destination is the request's newest token, which is always in this
    # step's query block: its flat row is the last of the request's range.
    q_start = tl.load(cu_seqlens_q_ptr + r)
    q_len = tl.load(cu_seqlens_q_ptr + r + 1) - q_start
    dpos = seq_len - 1
    tok = q_start + q_len - 1
    # Hard backstop on the query gather: _dummy_run stages partially padded
    # metadata, so bound `tok` by the tensor in hand rather than trusting it.
    live = (q_len > 0) & (tok >= 0) & (tok < num_tokens)
    load_ok = row_ok & live
    tok_safe = tl.where(load_ok, tok, 0)

    d = tl.arange(0, HEAD_DIM)
    q = tl.load(
        q_ptr + tok_safe[:, None] * q_stride_t + h[:, None] * q_stride_h
        + d[None, :],
        mask=load_ok[:, None],
        other=0.0,
    )  # [BLOCK_M, HEAD_DIM]
    lse = tl.load(lse_ptr + h * lse_stride_h + tok_safe, mask=load_ok, other=0.0)

    # Source position is its own index, so everything at or past `seq_len` is
    # guaranteed zero. Stop there instead of running out to MAX_SOURCES.
    n_source_tiles = (tl.minimum(seq_len, MAX_SOURCES) + BLOCK_S - 1) // BLOCK_S

    for t in range(n_source_tiles):
        spos = t * BLOCK_S + tl.arange(0, BLOCK_S)
        s_ok = (spos < MAX_SOURCES) & (spos < seq_len)
        spos_safe = tl.where(s_ok, spos, 0)

        blk = tl.load(
            block_table_ptr + r * bt_stride_r + spos_safe // PAGE_SIZE,
            mask=s_ok,
            other=0,
        )
        k = tl.load(
            k_cache_ptr
            + blk[:, None] * kc_stride_b
            + (spos_safe % PAGE_SIZE)[:, None] * kc_stride_p
            + kv_h * kc_stride_h
            + d[None, :],
            mask=s_ok[:, None],
            other=0.0,
        )  # [BLOCK_S, HEAD_DIM]

        s = tl.dot(q, tl.trans(k)) * scale  # [BLOCK_M, BLOCK_S], fp32
        p = tl.exp(s - lse[:, None])

        ok = load_ok[:, None] & s_ok[None, :]
        if CAUSAL:
            ok = ok & (spos[None, :] <= dpos)
        if SLIDING:
            ok = ok & (dpos - spos[None, :] <= window_left)
        p = tl.where(ok, p, 0.0)

        tl.store(
            out_ptr + r * out_stride_r + h[:, None] * out_stride_h + spos[None, :],
            p,
            mask=row_ok[:, None] & (spos[None, :] < MAX_SOURCES),
        )


@triton.jit
def _dominance_gather_norm_kernel(
    a_ptr,  # [num_tokens, HIDDEN] -- the layer's attention-block output
    cu_seqlens_q_ptr,  # [max_num_reqs + 1]
    seq_lens_ptr,  # [max_num_reqs]
    a_dest_ptr,  # [max_num_reqs, HIDDEN]
    inv_ptr,  # [max_num_reqs] fp32
    num_tokens,
    a_stride_t: tl.int64,
    ad_stride_r: tl.int64,
    HIDDEN: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    """Gather ``a_j`` (the request's newest token) for every request slot and
    precompute ``1/||a_j||^2``, in one pass so the fp32 upcast for the norm
    never materializes a tensor. Bounds the row by `num_tokens`: the metadata
    copies may be stale on a dummy run, and `attn_out` is the tensor in hand.
    """
    r = tl.program_id(0)
    seq_len = tl.load(seq_lens_ptr + r)
    q_start = tl.load(cu_seqlens_q_ptr + r)
    q_len = tl.load(cu_seqlens_q_ptr + r + 1) - q_start
    row = q_start + q_len - 1
    ok = (seq_len > 0) & (q_len > 0) & (row >= 0) & (row < num_tokens)
    row = tl.where(ok, row, 0)

    acc = tl.zeros([], tl.float32)
    for h0 in range(0, HIDDEN, BLOCK_H):
        off = h0 + tl.arange(0, BLOCK_H)
        h_ok = off < HIDDEN
        a = tl.load(a_ptr + row * a_stride_t + off, mask=h_ok, other=0.0)
        a = tl.where(ok, a, 0.0)
        tl.store(a_dest_ptr + r * ad_stride_r + off, a, mask=h_ok)
        af = a.to(tl.float32)
        acc += tl.sum(af * af, axis=0)

    # Zero rather than 1/eps for dead slots: a finite factor keeps the product
    # from depending on 0 * 1e12 staying 0.
    tl.store(inv_ptr + r, tl.where(ok, 1.0 / tl.maximum(acc, 1e-12), 0.0))


@triton.jit
def _dominance_kernel(
    v_cache_ptr,  # [num_blocks, page_size, num_kv_heads, head_dim]
    w_ptr,  # [max_num_reqs, num_q_heads * head_dim] -- (W_O^h)^T a_j
    inv_ptr,  # [max_num_reqs] fp32 -- 1/||a_j||^2
    a_ptr,  # scores slice: [max_num_reqs, num_q_heads, MAX_SOURCES]
    block_table_ptr,  # [max_num_reqs, max_blocks_per_req]
    seq_lens_ptr,  # [max_num_reqs]
    out_ptr,  # dominance slice, same shape as `a_ptr`
    vc_stride_b: tl.int64,
    vc_stride_p: tl.int64,
    vc_stride_h: tl.int64,
    bt_stride_r: tl.int64,
    w_stride_r: tl.int64,
    a_stride_r: tl.int64,
    a_stride_h: tl.int64,
    out_stride_r: tl.int64,
    out_stride_h: tl.int64,
    MAX_SOURCES: tl.constexpr,
    M_TILES_PER_REQ: tl.constexpr,
    GQA_GROUP: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_S: tl.constexpr,
):
    """``D[h, j, i] = A[h, j, i] * <v_i, w_j^h> / ||a_j||^2``.

    Same grid mapping as `_scores_export_kernel` (value tile gathered once per
    GQA group; `w` differs per query head). No causal or sliding-window mask
    is needed: `A` is already exactly zero wherever the mask applies.
    """
    pid = tl.program_id(0)
    hid = tl.program_id(1)

    r = pid // M_TILES_PER_REQ
    row = (pid % M_TILES_PER_REQ) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_ok = row < GQA_GROUP
    kv_h = hid
    h = hid * GQA_GROUP + (row % GQA_GROUP)

    seq_len = tl.load(seq_lens_ptr + r)
    if seq_len <= 0:
        return

    d = tl.arange(0, HEAD_DIM)
    w = tl.load(
        w_ptr + r * w_stride_r + h[:, None] * HEAD_DIM + d[None, :],
        mask=row_ok[:, None],
        other=0.0,
    )  # [BLOCK_M, HEAD_DIM]
    inv = tl.load(inv_ptr + r)

    n_source_tiles = (tl.minimum(seq_len, MAX_SOURCES) + BLOCK_S - 1) // BLOCK_S

    for t in range(n_source_tiles):
        spos = t * BLOCK_S + tl.arange(0, BLOCK_S)
        s_ok = (spos < MAX_SOURCES) & (spos < seq_len)
        spos_safe = tl.where(s_ok, spos, 0)

        blk = tl.load(
            block_table_ptr + r * bt_stride_r + spos_safe // PAGE_SIZE,
            mask=s_ok,
            other=0,
        )
        v = tl.load(
            v_cache_ptr
            + blk[:, None] * vc_stride_b
            + (spos_safe % PAGE_SIZE)[:, None] * vc_stride_p
            + kv_h * vc_stride_h
            + d[None, :],
            mask=s_ok[:, None],
            other=0.0,
        )  # [BLOCK_S, HEAD_DIM]
        vw = tl.dot(w, tl.trans(v))  # [BLOCK_M, BLOCK_S], fp32

        rw_ok = row_ok[:, None] & (spos[None, :] < MAX_SOURCES)
        a = tl.load(
            a_ptr + r * a_stride_r + h[:, None] * a_stride_h + spos[None, :],
            mask=rw_ok,
            other=0.0,
        )
        tl.store(
            out_ptr + r * out_stride_r + h[:, None] * out_stride_h + spos[None, :],
            a * vw * inv,
            mask=rw_ok,
        )


class ScoreLayerHandle:
    """Installed on one ``FlashAttentionImpl`` as ``attn_score_export``.

    ``app_hook(x, key)`` hands the registered fn exactly one tensor, but the
    score kernel also needs the call's query, K cache and metadata. The impl
    calls :meth:`begin_layer` with those right before its FlashAttention call
    and routes the returned LSE through the registry to :meth:`run`. Python
    executes the two in order (also during graph capture), so the stash is
    always the matching call's.
    """

    def __init__(self, ctx: "AttnScoreExportContext", layer_idx: int):
        self.ctx = ctx
        self.layer_idx = layer_idx
        self.app_key = f"{SCORES_APP_PREFIX}{layer_idx}"
        self._query = None
        self._key_cache = None
        self._attn_metadata = None
        self._scale = 1.0
        self._window_left = -1

    def begin_layer(self, query, key_cache, attn_metadata, scale, window_left) -> None:
        self._query = query
        self._key_cache = key_cache
        self._attn_metadata = attn_metadata
        self._scale = scale
        self._window_left = window_left

    def run(self, lse: torch.Tensor) -> None:
        """Registry fn: ``fn(x)`` with ``x`` the LSE FlashAttention returned."""
        self.ctx.run(
            self._query,
            self._key_cache,
            lse,
            self._attn_metadata,
            self._scale,
            self._window_left,
            self.layer_idx,
        )


class AttnScoreExportContext:
    """Attention-row export for the newest token of every request. Owns every
    buffer on the step path, including its own copies of the batch metadata.

    Args:
        max_num_reqs: upper bound on requests per step (sizes the grid).
        num_q_heads: query heads on this rank (already TP-sharded).
        max_sources: upper bound on source positions per row; longer sequences
            are truncated there and their rows no longer sum to 1.
        max_model_len / block_size: size the block-table copy
            (``ceil(max_model_len / block_size)`` columns).
        layers: layer indices to export; fixes the layer -> slot mapping and is
            what :meth:`AttnDominanceExport.steers_layer` consults at install.
    """

    def __init__(
        self,
        max_num_reqs: int,
        num_q_heads: int,
        max_sources: int,
        max_model_len: int,
        block_size: int,
        device: torch.device,
        layers: list[int],
        dtype: torch.dtype = torch.float32,
    ):
        if not layers:
            raise ValueError("layers must name at least one layer")
        if len(set(layers)) != len(layers):
            raise ValueError(f"layers contains duplicates: {layers}")

        self.max_num_reqs = max_num_reqs
        self.num_q_heads = num_q_heads
        self.max_sources = max_sources
        self.layers = list(layers)
        self._layer_slot = {idx: slot for slot, idx in enumerate(self.layers)}

        # [n_layers, max_num_reqs, num_q_heads, max_sources]
        self.scores = torch.zeros(
            (len(self.layers), max_num_reqs, num_q_heads, max_sources),
            dtype=dtype,
            device=device,
        )
        # Persistent copies of the step's metadata, refreshed by `run()` (which
        # executes inside the attention op, where the metadata exists) and
        # read by the dominance pass (which executes inside the compiled
        # region, where it does not). Fixed addresses, so launches reading
        # them are valid under capture and at replay.
        max_blocks = (max_model_len + block_size - 1) // block_size
        self.seq_lens = torch.zeros(max_num_reqs, dtype=torch.int32, device=device)
        self.query_start_loc = torch.zeros(
            max_num_reqs + 1, dtype=torch.int32, device=device
        )
        self.block_table = torch.zeros(
            (max_num_reqs, max_blocks), dtype=torch.int32, device=device
        )
        # Layer index of the most recent score kernel launch. The dominance
        # pass reads it to tell "attention ran this forward" from a forward
        # that returned early (profiling), where `A` would be a stale step's.
        self.last_layer_idx = -1
        self._handles: dict[int, ScoreLayerHandle] = {}

    def handle(self, layer_idx: int) -> ScoreLayerHandle:
        """Memoised: the install block re-runs on every ``_dummy_run``."""
        if layer_idx not in self._layer_slot:
            raise KeyError(
                f"layer {layer_idx} is not in layers={self.layers}; "
                "it has no slice to write to"
            )
        h = self._handles.get(layer_idx)
        if h is None:
            h = self._handles[layer_idx] = ScoreLayerHandle(self, layer_idx)
        return h

    def run(
        self,
        query: torch.Tensor,
        key_cache: torch.Tensor,
        softmax_lse: torch.Tensor,
        attn_metadata,
        scale: float,
        window_left: int,
        layer_idx: int,
    ) -> torch.Tensor | None:
        """Export one layer's row. Runs on the captured path."""
        slot = self._layer_slot.get(layer_idx)
        if slot is None:
            raise KeyError(
                f"layer {layer_idx} was installed but is not in layers="
                f"{self.layers}; it has no slice to write to"
            )

        # Refresh the metadata copies. Every attached layer does this (a few
        # KB of device-to-device copies) rather than only the first, so a
        # layer subset toggled off cannot leave the others reading stale
        # metadata. Rows past the batch are zeroed: a smaller batch after a
        # larger one would otherwise keep the old rows live.
        seq_lens = attn_metadata.seq_lens
        n = seq_lens.shape[0]
        bt = attn_metadata.block_table
        if bt.shape[1] > self.block_table.shape[1]:
            raise RuntimeError(
                f"block table has {bt.shape[1]} columns but the export's copy "
                f"has {self.block_table.shape[1]}: construct the context with "
                "the kernel block size (max_model_len / block_size must cover it)"
            )
        self.seq_lens[:n].copy_(seq_lens)
        self.seq_lens[n:].zero_()
        self.query_start_loc[: n + 1].copy_(attn_metadata.query_start_loc[: n + 1])
        self.block_table[:n, : bt.shape[1]].copy_(bt)

        num_tokens, num_q_heads, head_dim = query.shape
        num_kv_heads = key_cache.shape[2]
        gqa_group = num_q_heads // num_kv_heads
        self.last_layer_idx = layer_idx
        block_size = max(16, triton.next_power_of_2(min(BLOCK_S, self.max_sources)))
        m_tiles = (gqa_group + BLOCK_M - 1) // BLOCK_M
        out = self.scores[slot]

        _scores_export_kernel[(self.max_num_reqs * m_tiles, num_kv_heads)](
            query,
            key_cache,
            softmax_lse,
            self.block_table,
            self.query_start_loc,
            self.seq_lens,
            out,
            scale,
            window_left,
            num_tokens,
            query.stride(0),
            query.stride(1),
            key_cache.stride(0),
            key_cache.stride(1),
            key_cache.stride(2),
            softmax_lse.stride(0),
            self.block_table.stride(0),
            out.stride(0),
            out.stride(1),
            MAX_SOURCES=self.max_sources,
            M_TILES_PER_REQ=m_tiles,
            GQA_GROUP=gqa_group,
            HEAD_DIM=head_dim,
            PAGE_SIZE=key_cache.shape[1],
            BLOCK_M=BLOCK_M,
            BLOCK_S=block_size,
            CAUSAL=attn_metadata.causal,
            SLIDING=window_left >= 0,
        )
        return out


class AttnDominanceExport:
    """Dominance score of arXiv:2506.12880 Eq. 3, layered on a score export.

    The paper decomposes an attention block's output into per-(source, head)
    contributions and measures each one's share of it::

        Y^(l,h)_{i->j} = A^(l,h)_{j,i} * X^(l-1)_i * W_VO^(l,h)
        D^(l,h)_{i->j} = <Y^(l,h)_{i->j}, a^(l)_j> / ||a^(l)_j||^2

    Since ``a_j = sum_h sum_i Y_{i->j}``, the entries sum to exactly 1 over
    (head, source). Neither projection matrix is materialized: ``X W_V`` is the
    paged V cache as stored by ``reshape_and_cache_flash``, and ``W_O`` folds
    onto the destination, ``<A (W_O^h v_i), a_j> = A <v_i, (W_O^h)^T a_j>``,
    where ``(W_O^h)^T a_j`` for every head at once is ``a_j @ o_proj.weight``.

    It is a second pass because ``a_j`` exists only after ``o_proj`` and its
    TP all-reduce, downstream of the attention call where ``q`` and ``lse``
    live. Under TP nothing extra is required: ``a_j`` is identical on every
    rank once reduced and each rank owns its own heads' ``W_O`` columns, so
    ranks merge on the head axis exactly as ``scores`` does.

    xmix op: ``m.read(self.dominance.run).layer("all").submodule("attention.post")``.
    The compiler asks :meth:`steers_layer` per layer, calls
    :meth:`install_layer` on the ones it says yes to, and registers
    ``run(x, layer_idx)`` under ``dominance_l<idx>``.

    Args:
        hidden_size: model hidden size (full, not TP-sharded).
        model_dtype: activation dtype. Must match both the attention output
            and the KV cache.
    """

    def __init__(
        self,
        scores: AttnScoreExportContext,
        hidden_size: int,
        head_dim: int,
        model_dtype: torch.dtype,
        device: torch.device,
    ):
        self.scores_ctx = scores
        self.hidden_size = hidden_size
        self.head_dim = head_dim
        n = scores.max_num_reqs
        num_q_heads = scores.num_q_heads

        self.dominance = torch.zeros_like(scores.scores)
        # `a_j` gathered to request rows, and the head-space probes
        # `(W_O^h)^T a_j` derived from it. Both are tiny next to `dominance`.
        self._a_dest = torch.zeros((n, hidden_size), dtype=model_dtype, device=device)
        self._w = torch.zeros(
            (n, num_q_heads * head_dim), dtype=model_dtype, device=device
        )
        self._inv_a_sq = torch.zeros((n,), dtype=torch.float32, device=device)
        # Per layer: the o_proj weight (a reference, never a copy) and the
        # Attention module whose `kv_cache[0]` is this layer's paged cache.
        # The cache is looked up at launch, not bound: it does not exist at
        # profiling time and is allocated later by initialize_kv_cache.
        self._o_proj_weight: dict[int, torch.Tensor] = {}
        self._attn: dict[int, torch.nn.Module] = {}

    # ---- install (called by the xmix install loop) ---------------------------
    def steers_layer(self, layer_idx: int) -> bool:
        """Only layers the score context has a slice for."""
        return layer_idx in self.scores_ctx._layer_slot

    def install_layer(self, layer) -> None:
        """Attach both passes to one decoder layer. Idempotent: the install
        block re-runs on every ``_dummy_run``."""
        idx = layer.self_attn.layer_idx
        attn = layer.self_attn.attn
        assert type(attn.impl).__name__ == "FlashAttentionImpl", (
            "dominance export needs the FlashAttention backend, got "
            f"{type(attn.impl).__name__}"
        )
        self.attach(idx, attn, layer.self_attn.o_proj.weight)

    def attach(self, layer_idx: int, attn, o_proj_weight: torch.Tensor) -> None:
        """The install step without the decoder-layer walk (tests use it
        directly with a stand-in ``attn`` exposing ``kv_cache`` and ``impl``)."""
        expected = (self.hidden_size, self._w.shape[1])
        if tuple(o_proj_weight.shape) != expected:
            raise ValueError(
                f"o_proj weight for layer {layer_idx} has shape "
                f"{tuple(o_proj_weight.shape)}, expected {expected}: the "
                "unquantized RowParallelLinear layout is required"
            )
        handle = self.scores_ctx.handle(layer_idx)
        impl = getattr(attn, "impl", None)
        if impl is not None:
            impl.set_attn_score_export(handle, layer_idx)
        # Pass 1 as an app node: FlashAttentionImpl routes the LSE through
        # app_hook under this key.
        register_app(handle.app_key, list(SCORES_KERNEL_ALIASES), handle.run)
        self._o_proj_weight[layer_idx] = o_proj_weight
        self._attn[layer_idx] = attn

    # ---- per-step --------------------------------------------------------------
    def run(self, attn_out: torch.Tensor, layer_idx: int) -> torch.Tensor | None:
        """Export one layer's dominance. Registry fn for ``app_hook`` on the
        layer's ``attention.post`` hook; ``attn_out`` is the block output
        after ``o_proj`` and its all-reduce, for every token in the step.
        """
        ctx = self.scores_ctx
        slot = ctx._layer_slot.get(layer_idx)
        if slot is None:
            raise KeyError(
                f"layer {layer_idx} was installed but is not in layers="
                f"{ctx.layers}; it has no slice to write to"
            )
        weight = self._o_proj_weight.get(layer_idx)
        attn = self._attn.get(layer_idx)
        if weight is None or attn is None:
            raise KeyError(
                f"layer {layer_idx} was not attached; install_layer() must run "
                "before the first forward"
            )
        # While a CUDA graph is being captured this pass must run **even though
        # attention may not have** (PIECEWISE capture leaves attn_metadata
        # None), or its kernels never enter the graph and the buffer is frozen
        # at replay. Values written during capture are discarded.
        capturing = torch.cuda.is_current_stream_capturing()
        # Outside capture, skip forwards where attention did not run: the
        # profiling run returns from FlashAttentionImpl.forward before the
        # score export while this hook still fires, and `A` is then stale.
        if not capturing and ctx.last_layer_idx != layer_idx:
            return None
        ctx.last_layer_idx = -1

        # [2, num_blocks, page, num_kv_heads, head_dim]; index 1 is V, matching
        # `kv_cache.unbind(0)` in FlashAttentionImpl.forward. Empty until
        # initialize_kv_cache has run -- the profiling forward -- and there is
        # legitimately nothing to do then.
        kv = attn.kv_cache[0]
        if kv.numel() == 0:
            return None
        v_cache = kv[1]

        n, hidden = self._a_dest.shape
        # `attn_out.shape[0]` is a property of the tensor in hand, so the bound
        # stays correct when this launch is replayed from a graph.
        _dominance_gather_norm_kernel[(n,)](
            attn_out,
            ctx.query_start_loc,
            ctx.seq_lens,
            self._a_dest,
            self._inv_a_sq,
            attn_out.shape[0],
            attn_out.stride(0),
            self._a_dest.stride(0),
            HIDDEN=hidden,
            BLOCK_H=min(1024, triton.next_power_of_2(hidden)),
        )
        # (W_O^h)^T a_j for every head at once: o_proj restricted to the
        # destination rows, reusing the layer's weight in place.
        torch.matmul(self._a_dest, weight, out=self._w)

        num_q_heads = ctx.num_q_heads
        num_kv_heads = v_cache.shape[2]
        gqa_group = num_q_heads // num_kv_heads
        m_tiles = (gqa_group + BLOCK_M - 1) // BLOCK_M
        block_size = max(16, triton.next_power_of_2(min(BLOCK_S, ctx.max_sources)))
        a = ctx.scores[slot]
        out = self.dominance[slot]

        _dominance_kernel[(n * m_tiles, num_kv_heads)](
            v_cache,
            self._w,
            self._inv_a_sq,
            a,
            ctx.block_table,
            ctx.seq_lens,
            out,
            v_cache.stride(0),
            v_cache.stride(1),
            v_cache.stride(2),
            ctx.block_table.stride(0),
            self._w.stride(0),
            a.stride(0),
            a.stride(1),
            out.stride(0),
            out.stride(1),
            MAX_SOURCES=ctx.max_sources,
            M_TILES_PER_REQ=m_tiles,
            GQA_GROUP=gqa_group,
            HEAD_DIM=self.head_dim,
            PAGE_SIZE=v_cache.shape[1],
            BLOCK_M=BLOCK_M,
            BLOCK_S=block_size,
        )
        return out

    # ---- inspection (POST /v1/probe_dump) ---------------------------------------
    def dump_probe(self, n_reqs: int) -> dict:
        """Host copies of the defined extent of both buffers for the first
        ``n_reqs`` request rows of the last step, sliced to the longest live
        sequence. ``scores`` rows sum to ~1 per (layer, head); ``dominance``
        sums to this rank's share of 1 over (head, source) -- merge TP ranks on
        the head axis before checking the invariant.
        """
        ctx = self.scores_ctx
        n = min(n_reqs, ctx.max_num_reqs)
        seq_lens = ctx.seq_lens[:n].cpu()
        n_src = min(ctx.max_sources, int(seq_lens.max())) if n > 0 else 0
        return {
            "layers": list(ctx.layers),
            "seq_lens": seq_lens,
            "max_sources": ctx.max_sources,
            "scores": ctx.scores[:, :n, :, :n_src].float().cpu(),
            "dominance": self.dominance[:, :n, :, :n_src].float().cpu(),
        }
