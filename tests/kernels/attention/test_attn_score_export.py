# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Correctness tests for the dominance-score export.

Three levels:

* score kernel against a dense fp32 softmax reference, fed an LSE computed in
  PyTorch (isolates the paged gather, GQA mapping, causal masking, tiling);
* ``test_integration_lse_from_flash_attention`` takes the LSE from a real
  ``flash_attn_varlen_func`` call, which validates the premise of the design:
  FlashAttention's ``softmax_lse`` is the exact softmax denominator;
* dominance against a literal Eq. 1 + Eq. 3 reference, plus the sum-to-1
  invariant and the capture / profiling guards.

Run: ``pytest tests/kernels/attention/test_attn_score_export.py -x -q``
"""

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.v1.attention.ops.attn_score_export import (
    BLOCK_M,
    BLOCK_S,
    AttnDominanceExport,
    AttnScoreExportContext,
)

HEAD_DIM = 128
PAGE_SIZE = 16
SCALE = HEAD_DIM**-0.5
# `_run_export` allocates this many slots beyond the batch so the padded-slot
# path (dead requests) is always exercised.
PAD_SLOTS = 3

cuda_only = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


class _FakeMetadata:
    def __init__(self, block_table, query_start_loc, seq_lens, causal=True):
        self.block_table = block_table
        self.query_start_loc = query_start_loc
        self.seq_lens = seq_lens
        self.causal = causal


def _build_batch(query_lens, seq_lens, num_q_heads, num_kv_heads, device, dtype):
    """Lay out a paged KV cache and matching query tensor for one batch."""
    num_reqs = len(query_lens)
    max_blocks = max((s + PAGE_SIZE - 1) // PAGE_SIZE for s in seq_lens)
    num_blocks = num_reqs * max_blocks + 1  # +1 keeps block 0 unused as a canary

    key_cache = torch.randn(
        num_blocks, PAGE_SIZE, num_kv_heads, HEAD_DIM, device=device, dtype=dtype
    )
    value_cache = torch.randn_like(key_cache)

    # Give every request a disjoint, deliberately non-contiguous block range so
    # a bug in the block-table walk cannot pass by accident.
    block_table = torch.zeros(num_reqs, max_blocks, dtype=torch.int32, device=device)
    for r in range(num_reqs):
        for b in range(max_blocks):
            block_table[r, b] = 1 + ((r * max_blocks + b) * 7) % (num_blocks - 1)

    total_q = sum(query_lens)
    query = torch.randn(total_q, num_q_heads, HEAD_DIM, device=device, dtype=dtype)

    cu_q = np.zeros(num_reqs + 1, dtype=np.int32)
    np.cumsum(np.asarray(query_lens, dtype=np.int32), out=cu_q[1:])

    return key_cache, value_cache, block_table, query, cu_q


def _gather_keys(key_cache, block_table, r, seq_len):
    """[seq_len, num_kv_heads, head_dim] for request r, via the block table."""
    pos = torch.arange(seq_len, device=key_cache.device)
    blocks = block_table[r, pos // PAGE_SIZE].long()
    return key_cache[blocks, pos % PAGE_SIZE]


def _reference_probs(query, key_cache, block_table, cu_q, query_lens, seq_lens, r):
    """Full fp32 softmax for request r -> [query_len, num_q_heads, seq_len]."""
    q_len, s_len = query_lens[r], seq_lens[r]
    num_q_heads = query.shape[1]
    num_kv_heads = key_cache.shape[2]
    gqa = num_q_heads // num_kv_heads

    q = query[cu_q[r] : cu_q[r] + q_len].float()  # [q_len, H, D]
    k = _gather_keys(key_cache, block_table, r, s_len).float()  # [s_len, Hkv, D]
    k = k.repeat_interleave(gqa, dim=1)  # [s_len, H, D]

    scores = torch.einsum("qhd,khd->qhk", q, k) * SCALE

    ctx = s_len - q_len
    q_pos = torch.arange(q_len, device=q.device) + ctx
    k_pos = torch.arange(s_len, device=q.device)
    scores.masked_fill_(k_pos[None, None, :] > q_pos[:, None, None], float("-inf"))

    return torch.softmax(scores, dim=-1)


def _lse_from_reference(query, key_cache, block_table, cu_q, query_lens, seq_lens):
    """Exact log-sum-exp per (head, token), matching FA's softmax_lse layout."""
    num_q_heads = query.shape[1]
    lse = torch.empty(num_q_heads, query.shape[0], device=query.device)
    num_kv_heads = key_cache.shape[2]
    gqa = num_q_heads // num_kv_heads

    for r, (q_len, s_len) in enumerate(zip(query_lens, seq_lens)):
        q = query[cu_q[r] : cu_q[r] + q_len].float()
        k = _gather_keys(key_cache, block_table, r, s_len).float()
        k = k.repeat_interleave(gqa, dim=1)
        scores = torch.einsum("qhd,khd->qhk", q, k) * SCALE
        ctx = s_len - q_len
        q_pos = torch.arange(q_len, device=q.device) + ctx
        k_pos = torch.arange(s_len, device=q.device)
        scores.masked_fill_(k_pos[None, None, :] > q_pos[:, None, None], float("-inf"))
        lse[:, cu_q[r] : cu_q[r] + q_len] = torch.logsumexp(scores, dim=-1).T

    return lse


def _padded_metadata(block_table, cu_q, seq_lens, max_num_reqs, device):
    """Mirror gpu_model_runner's padding: query_start_loc repeats its final
    value and seq_lens is zeroed past num_reqs, so padding slots have
    query_len 0."""
    num_reqs = len(seq_lens)
    cu_q_padded = np.full(max_num_reqs + 1, cu_q[-1], dtype=np.int32)
    cu_q_padded[: num_reqs + 1] = cu_q
    seq_lens_padded = np.zeros(max_num_reqs, dtype=np.int32)
    seq_lens_padded[:num_reqs] = seq_lens
    bt_padded = torch.zeros(
        max_num_reqs, block_table.shape[1], dtype=torch.int32, device=device
    )
    bt_padded[:num_reqs] = block_table
    return _FakeMetadata(
        block_table=bt_padded,
        query_start_loc=torch.from_numpy(cu_q_padded).to(device),
        seq_lens=torch.from_numpy(seq_lens_padded).to(device),
    )


def _make_ctx(query, max_sources, seq_lens, layers=(0,), max_num_reqs=None):
    max_num_reqs = max_num_reqs or len(seq_lens) + PAD_SLOTS
    return AttnScoreExportContext(
        max_num_reqs=max_num_reqs,
        num_q_heads=query.shape[1],
        max_sources=max_sources,
        max_model_len=max(max(seq_lens), 1) + PAGE_SIZE,
        block_size=PAGE_SIZE,
        device=query.device,
        layers=list(layers),
    )


def _run_export(
    query, key_cache, softmax_lse, block_table, cu_q, seq_lens, max_sources,
    layers=(0,), poison=None, return_ctx=False,
):
    """Drive AttnScoreExportContext once for layer 0 and return its slice."""
    ctx = _make_ctx(query, max_sources, seq_lens, layers)
    md = _padded_metadata(block_table, cu_q, seq_lens, ctx.max_num_reqs, query.device)
    if poison is not None:
        # `scores` is zero-allocated, so a region the kernel skips is
        # indistinguishable from one it fills with zeros. Poisoning first is
        # what makes the two visible apart.
        ctx.scores.fill_(poison)
    scores = ctx.run(
        query=query,
        key_cache=key_cache,
        softmax_lse=softmax_lse,
        attn_metadata=md,
        scale=SCALE,
        window_left=-1,
        layer_idx=layers[0],
    )
    return (scores, ctx, md) if return_ctx else scores


def _setup(query_lens, seq_lens, num_q_heads=8, num_kv_heads=2, seed=0,
           dtype=torch.bfloat16):
    torch.manual_seed(seed)
    device = torch.device("cuda")
    key_cache, value_cache, block_table, query, cu_q = _build_batch(
        query_lens, seq_lens, num_q_heads, num_kv_heads, device, dtype
    )
    lse = _lse_from_reference(query, key_cache, block_table, cu_q, query_lens, seq_lens)
    return key_cache, value_cache, block_table, query, cu_q, lse


def _check_last_rows(scores, query, key_cache, block_table, cu_q, query_lens,
                     seq_lens):
    """Every request's row must equal the reference row of its newest token."""
    for r, s_len in enumerate(seq_lens):
        ref = _reference_probs(
            query, key_cache, block_table, cu_q, query_lens, seq_lens, r
        )  # [q_len, H, s_len]
        torch.testing.assert_close(
            scores[r, :, :s_len].float(), ref[-1], atol=2e-3, rtol=2e-3
        )


# ---------------------------------------------------------------------------
# Score export: A for the newest token of each request
# ---------------------------------------------------------------------------


@cuda_only
@pytest.mark.parametrize("seq_len", [BLOCK_S - 1, BLOCK_S, BLOCK_S + 1, 300])
def test_full_row_sums_to_one(seq_len):
    """Sequence lengths straddle BLOCK_S to catch off-by-one in the tile loop."""
    query_lens, seq_lens = [seq_len], [seq_len]
    key_cache, _, block_table, query, cu_q, lse = _setup(query_lens, seq_lens)

    scores = _run_export(query, key_cache, lse, block_table, cu_q, seq_lens, seq_len)
    row = scores[0].float()  # [heads, sources]
    torch.testing.assert_close(
        row.sum(dim=-1), torch.ones_like(row[:, 0]), atol=2e-3, rtol=2e-3
    )
    _check_last_rows(scores, query, key_cache, block_table, cu_q, query_lens, seq_lens)


@cuda_only
@pytest.mark.parametrize(
    "query_lens,seq_lens",
    [
        ([64], [64]),  # single prefill
        ([1] * 8, [37, 64, 65, 100, 16, 17, 128, 5]),  # pure decode
        ([48, 1, 1, 17], [48, 90, 33, 200]),  # mixed / chunked prefill
        ([BLOCK_M * 3], [BLOCK_M * 3]),  # exact tile multiple
    ],
)
@pytest.mark.parametrize("num_q_heads,num_kv_heads", [(8, 8), (8, 2)])
def test_ragged_batch_matches_reference(query_lens, seq_lens, num_q_heads,
                                        num_kv_heads):
    """Each request's newest token, in a ragged batch, against the dense
    reference. Decode rows resolve to the single query token of the step;
    chunked-prefill rows to the last token of the chunk."""
    key_cache, _, block_table, query, cu_q, lse = _setup(
        query_lens, seq_lens, num_q_heads=num_q_heads, num_kv_heads=num_kv_heads
    )
    scores = _run_export(
        query, key_cache, lse, block_table, cu_q, seq_lens, max(seq_lens)
    )
    _check_last_rows(scores, query, key_cache, block_table, cu_q, query_lens, seq_lens)


@cuda_only
@pytest.mark.parametrize("num_q_heads,num_kv_heads", [(8, 2), (8, 1), (4, 4)])
def test_head_mapping(num_q_heads, num_kv_heads):
    """Every row must land on the head it was computed for.

    A program owns one KV head's key tile and carries that head's whole GQA
    group in the M dimension, so a mistake in the row -> head mapping permutes
    heads while every row still sums to 1. Only an elementwise reference sees
    it. ``(4, 4)`` is MHA, where the mapping has to degenerate cleanly.
    """
    seq_len = 100
    query_lens, seq_lens = [seq_len], [seq_len]
    key_cache, _, block_table, query, cu_q, lse = _setup(
        query_lens, seq_lens, num_q_heads=num_q_heads, num_kv_heads=num_kv_heads
    )
    scores = _run_export(query, key_cache, lse, block_table, cu_q, seq_lens, seq_len)
    _check_last_rows(scores, query, key_cache, block_table, cu_q, query_lens, seq_lens)


@cuda_only
def test_dead_request_slots_are_skipped():
    """Slots past the live request count must be left untouched, not
    zero-filled: the grid spans `max_num_reqs` so it stays static under graph
    capture, and the dead programs must bail out."""
    seq_len = 64
    query_lens, seq_lens = [seq_len], [seq_len]
    key_cache, _, block_table, query, cu_q, lse = _setup(query_lens, seq_lens)

    scores = _run_export(
        query, key_cache, lse, block_table, cu_q, seq_lens, seq_len, poison=-7.0
    )
    assert torch.all(scores[1:] == -7.0), "dead slots must be left untouched"
    assert not torch.any(scores[0] == -7.0), "the live slot must be written"
    torch.testing.assert_close(
        scores[0].float().sum(dim=-1),
        torch.ones(scores.shape[1], device=scores.device),
        atol=2e-3,
        rtol=2e-3,
    )


@cuda_only
def test_smaller_batch_after_larger_does_not_revive_rows():
    """The context's seq_lens copy must be zeroed past the current batch.

    A step with 3 requests followed by a step with 1 must not keep rows 1-2
    live from the stale copy; they would run the source loop on a stale block
    table and overwrite the (undefined, but poisoned here) rows.
    """
    query_lens, seq_lens = [32, 32, 32], [32, 32, 32]
    key_cache, _, block_table, query, cu_q, lse = _setup(query_lens, seq_lens)
    scores, ctx, _ = _run_export(
        query, key_cache, lse, block_table, cu_q, seq_lens, 32, return_ctx=True
    )
    assert not torch.any(scores[:3] == -7.0)

    md1 = _padded_metadata(block_table[:1], cu_q[:2], seq_lens[:1],
                           ctx.max_num_reqs, query.device)
    ctx.scores.fill_(-7.0)
    ctx.run(query=query, key_cache=key_cache, softmax_lse=lse, attn_metadata=md1,
            scale=SCALE, window_left=-1, layer_idx=0)
    assert torch.all(ctx.scores[0, 1:] == -7.0), "rows past the batch were revived"
    assert not torch.any(ctx.scores[0, 0] == -7.0)


@cuda_only
def test_source_loop_stops_at_seq_len():
    """Positions at or past `seq_len` can only be zero, so the loop stops at
    the tile boundary above it and leaves the rest of the row undefined."""
    seq_len, max_sources = 100, 512
    query_lens, seq_lens = [seq_len], [seq_len]
    key_cache, _, block_table, query, cu_q, lse = _setup(query_lens, seq_lens)

    scores = _run_export(
        query, key_cache, lse, block_table, cu_q, seq_lens, max_sources, poison=-7.0
    )
    row = scores[0].float()
    written = -(-seq_len // BLOCK_S) * BLOCK_S  # 128, one whole tile
    assert written < max_sources, "the test must leave a tail to check"
    assert torch.all(row[:, written:] == -7.0), "loop ran past seq_len"
    # Inside the written tile: exact zeros past the sequence, a normalized
    # distribution within it.
    assert torch.all(row[:, seq_len:written] == 0.0)
    torch.testing.assert_close(
        row[:, :seq_len].sum(dim=-1), torch.ones_like(row[:, 0]), atol=2e-3, rtol=2e-3
    )


@cuda_only
def test_layers_write_independent_slices():
    """Two layers must not overwrite each other: each is driven with
    different query/lse inputs, so a missing layer offset leaves both slices
    holding the second layer's numbers."""
    query_lens, seq_lens = [24], [24]
    key_cache, _, block_table, q_a, cu_q, lse_a = _setup(query_lens, seq_lens)
    q_b = torch.randn_like(q_a)
    lse_b = _lse_from_reference(q_b, key_cache, block_table, cu_q, query_lens, seq_lens)

    ctx = _make_ctx(q_a, 24, seq_lens, layers=[5, 9])
    md = _padded_metadata(block_table, cu_q, seq_lens, ctx.max_num_reqs, q_a.device)
    for q, lse, layer in ((q_a, lse_a, 5), (q_b, lse_b, 9)):
        ctx.run(query=q, key_cache=key_cache, softmax_lse=lse, attn_metadata=md,
                scale=SCALE, window_left=-1, layer_idx=layer)

    assert ctx.scores.shape[0] == 2
    slice_a, slice_b = ctx.scores[0, 0], ctx.scores[1, 0]
    assert not torch.allclose(slice_a, slice_b), "layer slices were not separated"
    for q, got in ((q_a, slice_a), (q_b, slice_b)):
        ref = _reference_probs(q, key_cache, block_table, cu_q, query_lens, seq_lens, 0)
        torch.testing.assert_close(got.float(), ref[-1], atol=2e-3, rtol=2e-3)


@cuda_only
def test_unpadded_metadata_tail_is_safe():
    """Reproduce the _dummy_run metadata that once caused an illegal access:
    query_start_loc's tail is left stale (hostile values here) while seq_lens
    is zeroed past num_reqs. Dead slots must be decided by seq_lens alone, and
    the live slot's query gather must stay in bounds."""
    query_lens, seq_lens = [8], [8]
    key_cache, _, block_table, query, cu_q, lse = _setup(query_lens, seq_lens)

    num_reqs, max_num_reqs = 1, 16
    ctx = _make_ctx(query, 16, seq_lens, max_num_reqs=max_num_reqs)
    cu_q_padded = np.zeros(max_num_reqs + 1, dtype=np.int32)
    cu_q_padded[: num_reqs + 1] = cu_q
    n_tail = max_num_reqs - num_reqs
    cu_q_padded[num_reqs + 1 :] = np.tile(
        np.array([10**6, -(10**6)], dtype=np.int32), n_tail // 2 + 1
    )[:n_tail]
    seq_lens_padded = np.zeros(max_num_reqs, dtype=np.int32)
    seq_lens_padded[:num_reqs] = seq_lens
    bt_padded = torch.zeros(max_num_reqs, block_table.shape[1], dtype=torch.int32,
                            device=query.device)
    bt_padded[:num_reqs] = block_table
    md = _FakeMetadata(
        block_table=bt_padded,
        query_start_loc=torch.from_numpy(cu_q_padded).to(query.device),
        seq_lens=torch.from_numpy(seq_lens_padded).to(query.device),
    )
    ctx.scores.fill_(-7.0)
    out = ctx.run(query=query, key_cache=key_cache, softmax_lse=lse, attn_metadata=md,
                  scale=SCALE, window_left=-1, layer_idx=0)
    torch.cuda.synchronize()  # surface any illegal access here
    assert torch.all(out[1:] == -7.0), "dead slots must be left untouched"
    _check_last_rows(out, query, key_cache, block_table, cu_q, query_lens, seq_lens)


@cuda_only
def test_unknown_layer_raises():
    """A layer installed but absent from `layers` has nowhere to write."""
    device = torch.device("cuda")
    ctx = AttnScoreExportContext(
        max_num_reqs=2, num_q_heads=8, max_sources=16, max_model_len=32,
        block_size=PAGE_SIZE, device=device, layers=[3],
    )
    with pytest.raises(KeyError, match="not in layers"):
        ctx.handle(7)
    with pytest.raises(KeyError, match="not in layers"):
        ctx.run(
            query=torch.zeros(8, 8, HEAD_DIM, device=device, dtype=torch.bfloat16),
            key_cache=torch.zeros(2, PAGE_SIZE, 8, HEAD_DIM, device=device,
                                  dtype=torch.bfloat16),
            softmax_lse=torch.zeros(8, 8, device=device),
            attn_metadata=None,
            scale=SCALE,
            window_left=-1,
            layer_idx=7,
        )


@cuda_only
def test_duplicate_layers_rejected():
    with pytest.raises(ValueError, match="duplicates"):
        AttnScoreExportContext(
            max_num_reqs=2, num_q_heads=8, max_sources=16, max_model_len=32,
            block_size=PAGE_SIZE, device=torch.device("cuda"), layers=[3, 3],
        )


@cuda_only
@pytest.mark.parametrize(
    "query_lens,seq_lens",
    [([64], [64]), ([1] * 8, [37, 64, 65, 100, 16, 17, 128, 5])],
)
def test_integration_lse_from_flash_attention(query_lens, seq_lens):
    """Use the LSE FlashAttention actually produces, not a recomputed one.
    This is the test that validates the premise of the whole design."""
    from vllm.vllm_flash_attn import flash_attn_varlen_func

    torch.manual_seed(0)
    device = torch.device("cuda")
    key_cache, value_cache, block_table, query, cu_q = _build_batch(
        query_lens, seq_lens, 8, 2, device, torch.bfloat16
    )
    _, softmax_lse = flash_attn_varlen_func(
        q=query,
        k=key_cache,
        v=value_cache,
        max_seqlen_q=max(query_lens),
        cu_seqlens_q=torch.from_numpy(cu_q).to(device),
        max_seqlen_k=max(seq_lens),
        seqused_k=torch.tensor(seq_lens, dtype=torch.int32, device=device),
        block_table=block_table,
        softmax_scale=SCALE,
        causal=True,
        return_softmax_lse=True,
        fa_version=2,
    )
    scores = _run_export(
        query, key_cache, softmax_lse, block_table, cu_q, seq_lens, max(seq_lens)
    )
    _check_last_rows(scores, query, key_cache, block_table, cu_q, query_lens, seq_lens)


# ---------------------------------------------------------------------------
# Dominance score (arXiv:2506.12880 Eq. 3)
# ---------------------------------------------------------------------------


def _attention_block_output(
    query, key_cache, value_cache, block_table, cu_q, query_lens, seq_lens, o_proj_w,
):
    """The real `a_j` for every query token: o_proj(attention output).

    Built honestly rather than with a random tensor: `a_j` has to be the
    actual sum of the Y vectors being decomposed, or the shares do not add up.
    """
    num_q_heads = query.shape[1]
    gqa = num_q_heads // key_cache.shape[2]
    out = torch.zeros(query.shape[0], o_proj_w.shape[0], device=query.device,
                      dtype=query.dtype)
    for r, (q_len, s_len) in enumerate(zip(query_lens, seq_lens)):
        probs = _reference_probs(
            query, key_cache, block_table, cu_q, query_lens, seq_lens, r
        )  # [q_len, H, s_len]
        v = _gather_keys(value_cache, block_table, r, s_len).float()
        v = v.repeat_interleave(gqa, dim=1)  # [s_len, H, D]
        o = torch.einsum("qhk,khd->qhd", probs, v)  # [q_len, H, D]
        flat = o.reshape(q_len, num_q_heads * HEAD_DIM)
        out[cu_q[r] : cu_q[r] + q_len] = (flat @ o_proj_w.float().T).to(out.dtype)
    return out


def _reference_dominance(
    query, key_cache, value_cache, block_table, cu_q, query_lens, seq_lens, r,
    attn_out, o_proj_w,
):
    """Eq. 1 then Eq. 3, literally, for request r's newest token -- no
    algebraic shortcut. Materializes Y per (head, source) and projects it onto
    a_j, so this is an independent check of the kernel's factored form."""
    q_len, s_len = query_lens[r], seq_lens[r]
    num_q_heads = query.shape[1]
    gqa = num_q_heads // key_cache.shape[2]

    probs = _reference_probs(query, key_cache, block_table, cu_q, query_lens, seq_lens, r)
    A = probs[-1].double()  # [H, s_len]
    v = _gather_keys(value_cache, block_table, r, s_len).float()
    v = v.repeat_interleave(gqa, dim=1).double()  # [s_len, H, D]
    W = o_proj_w.double()  # [hidden, H*D]
    a = attn_out[cu_q[r] + q_len - 1].double()  # [hidden]
    a_sq = a.pow(2).sum()

    D = torch.zeros(num_q_heads, s_len, dtype=torch.float64, device=query.device)
    for h in range(num_q_heads):
        Wh = W[:, h * HEAD_DIM : (h + 1) * HEAD_DIM]  # [hidden, D]
        u = v[:, h, :] @ Wh.T  # [s_len, hidden] -- X W_VO per source
        Y = A[h][:, None] * u  # [s_len, hidden] -- Eq. 1
        D[h] = (Y @ a) / a_sq  # Eq. 3
    return D


def _fake_attn(key_cache, value_cache):
    """Stand-in for the Attention module: `kv_cache[0]` is the [2, ...] paged
    cache FlashAttentionImpl unbinds, and `impl` is absent (no FlashAttention
    handle to install in a unit test)."""
    return SimpleNamespace(kv_cache=[torch.stack([key_cache, value_cache])])


def _run_dominance(
    query, key_cache, value_cache, block_table, cu_q, query_lens, seq_lens,
    max_sources, hidden_size=None, poison=None, return_dom=False,
):
    """Run the score export then the dominance export over the same batch."""
    device = query.device
    num_q_heads = query.shape[1]
    hidden_size = hidden_size or num_q_heads * HEAD_DIM
    o_proj_w = torch.randn(hidden_size, num_q_heads * HEAD_DIM, device=device,
                           dtype=query.dtype) * 0.05

    lse = _lse_from_reference(query, key_cache, block_table, cu_q, query_lens, seq_lens)
    scores, ctx, _ = _run_export(
        query, key_cache, lse, block_table, cu_q, seq_lens, max_sources, return_ctx=True
    )
    dom = AttnDominanceExport(
        scores=ctx, hidden_size=hidden_size, head_dim=HEAD_DIM,
        model_dtype=query.dtype, device=device,
    )
    dom.attach(0, _fake_attn(key_cache, value_cache), o_proj_w)

    attn_out = _attention_block_output(
        query, key_cache, value_cache, block_table, cu_q, query_lens, seq_lens, o_proj_w,
    )
    if poison is not None:
        dom.dominance.fill_(poison)
    dominance = dom.run(attn_out, 0)
    if return_dom:
        return scores, dominance, attn_out, o_proj_w, dom
    return scores, dominance, attn_out, o_proj_w


def _setup_dom(query_lens, seq_lens, num_q_heads=8, num_kv_heads=2, seed=0):
    """Like `_setup`, but fp16: dominance chains two model-dtype products, so
    bf16's 8-bit mantissa would push the elementwise tolerance toward 1e-2 and
    stop the test discriminating. fp16 is also what the deployment serves."""
    return _setup(query_lens, seq_lens, num_q_heads, num_kv_heads, seed,
                  dtype=torch.float16)


@cuda_only
@pytest.mark.parametrize("num_q_heads,num_kv_heads", [(8, 2), (8, 1), (4, 4)])
def test_dominance_matches_reference(num_q_heads, num_kv_heads):
    """Elementwise against a literal Eq. 1 + Eq. 3 reference."""
    seq_len = 100
    query_lens, seq_lens = [seq_len], [seq_len]
    key_cache, value_cache, block_table, query, cu_q, _ = _setup_dom(
        query_lens, seq_lens, num_q_heads=num_q_heads, num_kv_heads=num_kv_heads
    )
    _, dominance, attn_out, o_proj_w = _run_dominance(
        query, key_cache, value_cache, block_table, cu_q, query_lens, seq_lens, seq_len,
    )
    ref = _reference_dominance(
        query, key_cache, value_cache, block_table, cu_q, query_lens, seq_lens, 0,
        attn_out, o_proj_w,
    )
    torch.testing.assert_close(dominance[0].double(), ref, atol=2e-3, rtol=2e-2)


@cuda_only
def test_dominance_ragged_batch_matches_reference():
    """Prefill, decode and chunked-prefill rows in one batch, each against the
    reference for its own newest token."""
    query_lens, seq_lens = [48, 1, 1, 17], [48, 90, 33, 200]
    key_cache, value_cache, block_table, query, cu_q, _ = _setup_dom(query_lens, seq_lens)
    _, dominance, attn_out, o_proj_w = _run_dominance(
        query, key_cache, value_cache, block_table, cu_q, query_lens, seq_lens,
        max(seq_lens),
    )
    for r, s_len in enumerate(seq_lens):
        ref = _reference_dominance(
            query, key_cache, value_cache, block_table, cu_q, query_lens, seq_lens, r,
            attn_out, o_proj_w,
        )
        torch.testing.assert_close(
            dominance[r, :, :s_len].double(), ref, atol=2e-3, rtol=2e-2
        )


@cuda_only
@pytest.mark.parametrize("seq_len", [BLOCK_S - 1, BLOCK_S, BLOCK_S + 1, 300])
def test_dominance_sums_to_one(seq_len):
    """`sum_{h,i} D == 1`: each entry is a share of the block output. Holds
    only if every head's contribution lands in its own slot and nothing is
    double counted or dropped -- strictly stronger than rows-sum-to-1 on A."""
    query_lens, seq_lens = [seq_len], [seq_len]
    key_cache, value_cache, block_table, query, cu_q, _ = _setup_dom(query_lens, seq_lens)
    _, dominance, _, _ = _run_dominance(
        query, key_cache, value_cache, block_table, cu_q, query_lens, seq_lens, seq_len,
    )
    total = dominance[0].double().sum()
    torch.testing.assert_close(
        total, torch.tensor(1.0, dtype=torch.float64, device=total.device),
        atol=5e-3, rtol=5e-3,
    )


@cuda_only
def test_dominance_dead_request_slots_are_skipped():
    seq_len = 64
    query_lens, seq_lens = [seq_len], [seq_len]
    key_cache, value_cache, block_table, query, cu_q, _ = _setup_dom(query_lens, seq_lens)
    _, dominance, _, _ = _run_dominance(
        query, key_cache, value_cache, block_table, cu_q, query_lens, seq_lens, seq_len,
        poison=-7.0,
    )
    assert torch.all(dominance[1:] == -7.0), "dead slots must be left untouched"
    assert not torch.any(dominance[0] == -7.0), "the live slot must be written"


@cuda_only
def test_dominance_source_loop_stops_at_seq_len():
    seq_len, max_sources = 100, 512
    query_lens, seq_lens = [seq_len], [seq_len]
    key_cache, value_cache, block_table, query, cu_q, _ = _setup_dom(query_lens, seq_lens)
    _, dominance, _, _ = _run_dominance(
        query, key_cache, value_cache, block_table, cu_q, query_lens, seq_lens,
        max_sources, poison=-7.0,
    )
    row = dominance[0].float()
    written = -(-seq_len // BLOCK_S) * BLOCK_S  # 128, one whole tile
    assert written < max_sources, "the test must leave a tail to check"
    assert torch.all(row[:, written:] == -7.0), "loop ran past seq_len"
    assert torch.all(row[:, seq_len:written] == 0.0)


@cuda_only
def test_dominance_skips_when_attention_did_not_run():
    """The hook fires on forwards where attention did not (profiling,
    `_dummy_run(skip_attn=True)`): `A` then holds a previous step's values and
    exporting a share of an output never produced is the one wrong answer
    available. The pass consumes the score export's stamp, so it stays skipped
    until attention runs again."""
    seq_len = 64
    query_lens, seq_lens = [seq_len], [seq_len]
    key_cache, value_cache, block_table, query, cu_q, _ = _setup_dom(query_lens, seq_lens)
    *_, attn_out, _, dom = _run_dominance(
        query, key_cache, value_cache, block_table, cu_q, query_lens, seq_lens, seq_len,
        return_dom=True,
    )
    dom.dominance.fill_(-999.0)
    for _ in range(2):
        assert dom.run(attn_out, 0) is None
        assert torch.all(dom.dominance == -999.0)


@cuda_only
def test_dominance_kernels_are_recorded_during_capture():
    """The pass must emit kernels while a graph is being captured.

    PIECEWISE capture leaves `attn_metadata` None, so attention never runs and
    the score export never stamps the layer. If the dominance pass skipped on
    that, its kernels would never enter the graph and the buffer would be
    frozen at replay. Values written during capture are meaningless; only the
    recording matters.
    """
    seq_len = 64
    query_lens, seq_lens = [seq_len], [seq_len]
    key_cache, value_cache, block_table, query, cu_q, _ = _setup_dom(query_lens, seq_lens)
    *_, attn_out, _, dom = _run_dominance(
        query, key_cache, value_cache, block_table, cu_q, query_lens, seq_lens, seq_len,
        return_dom=True,
    )
    ctx = dom.scores_ctx

    # Warm up on a side stream: cuBLAS picks its algorithm and allocates its
    # workspace here, which cannot happen inside a capture.
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):
        ctx.last_layer_idx = 0
        dom.run(attn_out, 0)
    torch.cuda.current_stream().wait_stream(side)

    # Capture with the stamp cleared -- attention did not run, exactly the
    # state PIECEWISE capture is in.
    ctx.last_layer_idx = -1
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        dom.run(attn_out, 0)

    dom.dominance.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    # Only the defined extent: dead slots and sources at or past seq_len are
    # deliberately never written. [layer, request, head, source].
    written = dom.dominance[0, 0, :, :seq_len]
    assert not torch.isnan(written).any(), (
        "replaying the captured graph did not rewrite `dominance`, so the "
        "dominance kernels were never recorded into it"
    )


@cuda_only
def test_dominance_unbound_profiling_forward_is_noop():
    """Memory profiling runs the model before initialize_kv_cache, so on that
    forward the KV cache is an empty tensor and the hook still fires. It must
    be a no-op, not an error."""
    device = torch.device("cuda")
    ctx = AttnScoreExportContext(
        max_num_reqs=2, num_q_heads=4, max_sources=16, max_model_len=32,
        block_size=PAGE_SIZE, device=device, layers=[0],
    )
    dom = AttnDominanceExport(
        scores=ctx, hidden_size=4 * HEAD_DIM, head_dim=HEAD_DIM,
        model_dtype=torch.float16, device=device,
    )
    w = torch.zeros(4 * HEAD_DIM, 4 * HEAD_DIM, dtype=torch.float16, device=device)
    unallocated = SimpleNamespace(kv_cache=[torch.tensor([], device=device)])
    dom.attach(0, unallocated, w)

    attn_out = torch.zeros(8, 4 * HEAD_DIM, dtype=torch.float16, device=device)
    # No attention has run: the stamp gate alone must skip it ...
    assert ctx.last_layer_idx == -1
    assert dom.run(attn_out, 0) is None
    # ... and with the stamp set but the cache still unallocated, the cache
    # check must. Neither may raise.
    ctx.last_layer_idx = 0
    assert dom.run(attn_out, 0) is None


@cuda_only
def test_dominance_install_rejects_bad_o_proj_shape():
    device = torch.device("cuda")
    ctx = AttnScoreExportContext(
        max_num_reqs=2, num_q_heads=4, max_sources=16, max_model_len=32,
        block_size=PAGE_SIZE, device=device, layers=[0],
    )
    dom = AttnDominanceExport(
        scores=ctx, hidden_size=4 * HEAD_DIM, head_dim=HEAD_DIM,
        model_dtype=torch.float16, device=device,
    )
    assert dom.steers_layer(0) and not dom.steers_layer(1)
    bad = torch.zeros(4 * HEAD_DIM, 2 * HEAD_DIM, dtype=torch.float16, device=device)
    with pytest.raises(ValueError, match="o_proj weight"):
        dom.attach(0, SimpleNamespace(kv_cache=[torch.tensor([], device=device)]), bad)
