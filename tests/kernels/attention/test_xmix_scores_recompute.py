# SPDX-License-Identifier: Apache-2.0
"""xMIx 'attention.scores': the LSE + thresholded-recompute kernel against a
dense fp32 reference.

For every (head, query row) the kernel must emit exactly the key positions
whose softmax probability is >= t (within a small margin at the threshold,
since Triton's dot accumulates in a different order than FlashAttention's),
with matching values, and t = 0 must reproduce the whole causal row. The LSE
comes from the real FA2 call, which also validates its [H, token] layout on
the GQA-decode path (max_seqlen_q == 1), where FA2 reshapes it internally.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.activations_extractor.attn_scores import AttnScoresBuffers
from vllm.platforms import current_platform
from vllm.vllm_flash_attn import flash_attn_varlen_func

NUM_QUERY_HEADS = 32
NUM_KV_HEADS = 8
HEAD_SIZE = 128
BLOCK_SIZE = 16
NUM_BLOCKS = 4096
DTYPE = torch.bfloat16

# name -> (query_lens, context_lens, causal). kv_len = query_len + context_len.
CASES = {
    "prefill": ([37, 128, 301, 5], [0, 0, 0, 0], True),
    "chunked_prefill": ([37, 128, 301, 5], [200, 64, 1000, 0], True),
    "chunked_noncausal": ([37, 128, 301, 5], [200, 64, 1000, 0], False),
    # max_seqlen_q == 1: FA2's GQA "swapped" decode path (num_splits > 1 for b=2)
    "decode_b2": ([1, 1], [4095, 776], True),
    # b=64 keeps num_splits == 1; trailing zero-length request mimics cudagraph padding
    "decode_b64_padded": ([1] * 64 + [0], [int(x) for x in torch.randint(0, 600, (64,))] + [0], True),
}
THRESHOLDS = [0.05, 0.01, 0.0]


def _ref_probs(query, key_cache, query_lens, kv_lens, block_tables, scale, causal):
    """Per sequence: dense fp32 probabilities [H, qlen, kvlen], masked -> 0."""
    bt = block_tables.cpu().numpy()
    out = []
    start = 0
    for i, (qlen, kvlen) in enumerate(zip(query_lens, kv_lens)):
        if qlen == 0:
            out.append(None)
            continue
        q = query[start : start + qlen].float()  # [qlen, H, D]
        nblk = (kvlen + BLOCK_SIZE - 1) // BLOCK_SIZE
        k = key_cache[bt[i, :nblk]].view(-1, NUM_KV_HEADS, HEAD_SIZE)[:kvlen].float()
        k = torch.repeat_interleave(k, NUM_QUERY_HEADS // NUM_KV_HEADS, dim=1)
        s = torch.einsum("qhd,khd->hqk", q, k) * scale
        if causal:
            mask = torch.triu(torch.ones(qlen, kvlen, dtype=torch.bool), diagonal=kvlen - qlen + 1)
            s.masked_fill_(mask[None], float("-inf"))
        out.append(torch.softmax(s, dim=-1))
        start += qlen
    return out


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("t", THRESHOLDS)
@torch.inference_mode()
def test_xmix_scores_recompute(case: str, t: float) -> None:
    torch.set_default_device("cuda")
    current_platform.seed_everything(0)
    query_lens, context_lens, causal = CASES[case]
    kv_lens = [q + c for q, c in zip(query_lens, context_lens)]
    num_seqs = len(query_lens)
    total_q = sum(query_lens)
    max_query_len = max(query_lens)
    max_kv_len = max(kv_lens)
    scale = HEAD_SIZE**-0.5
    # Full-cudagraph decode replay: the trailing padded requests have zero
    # query tokens (query_start_loc tail flat, seq_len 0) while Q is padded to
    # the captured token count, i.e. one Q row per padded request. FA2's
    # GQA-decode path needs that row; our kernel must ignore it.
    n_pad = sum(1 for q in query_lens if q == 0)
    n_rows = total_q + n_pad

    query = torch.randn(n_rows, NUM_QUERY_HEADS, HEAD_SIZE, dtype=DTYPE)
    key_cache = torch.randn(NUM_BLOCKS, BLOCK_SIZE, NUM_KV_HEADS, HEAD_SIZE, dtype=DTYPE)
    value_cache = torch.randn_like(key_cache)
    query_start_loc = torch.tensor([0] + query_lens, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    seq_lens = torch.tensor(kv_lens, dtype=torch.int32)
    max_blocks = (max_kv_len + BLOCK_SIZE - 1) // BLOCK_SIZE
    block_tables = torch.randint(0, NUM_BLOCKS, (num_seqs, max_blocks), dtype=torch.int32)

    _, lse = flash_attn_varlen_func(
        q=query, k=key_cache, v=value_cache,
        cu_seqlens_q=query_start_loc, seqused_k=seq_lens,
        max_seqlen_q=max_query_len, max_seqlen_k=max_kv_len,
        softmax_scale=scale, causal=causal, window_size=(-1, -1),
        block_table=block_tables, softcap=0, fa_version=2,
        return_softmax_lse=True,
    )
    assert lse.shape == (NUM_QUERY_HEADS, n_rows), lse.shape

    buffers = AttnScoresBuffers(
        num_layers=1, num_heads=NUM_QUERY_HEADS, num_kv_heads=NUM_KV_HEADS,
        head_size=HEAD_SIZE, max_tokens=n_rows, max_num_reqs=num_seqs,
        max_model_len=max_kv_len, t=t, val_dtype=torch.float32,
    )
    cap = buffers.cap
    meta = SimpleNamespace(
        seq_lens=seq_lens, query_start_loc=query_start_loc, block_table=block_tables,
        max_query_len=max_query_len, causal=causal,
    )
    buffers.recompute(0, query, key_cache, lse, meta, scale)
    torch.cuda.synchronize()
    cols, vals, counts = buffers.layer_view(0)
    tok_req, tok_pos = buffers.token_map()

    refs = _ref_probs(query, key_cache, query_lens, kv_lens, block_tables, scale, causal)
    margin = 1e-2  # relative slack at the threshold for accumulation-order differences
    start = 0
    for i, (qlen, kvlen) in enumerate(zip(query_lens, kv_lens)):
        if qlen == 0:
            continue
        p_ref = refs[i]  # [H, qlen, kvlen]
        c = cols[:, start : start + qlen].long()  # [H, qlen, cap]
        v = vals[:, start : start + qlen]
        n = counts[:, start : start + qlen]  # [H, qlen]
        assert (n <= cap).all()
        slot_ok = torch.arange(cap)[None, None, :] < n[..., None]

        # survivors are valid, unique key positions
        assert ((c >= 0) & (c < kvlen))[slot_ok].all(), "col out of range"
        if causal:
            qpos = kvlen - qlen + torch.arange(qlen)
            assert (c <= qpos[None, :, None])[slot_ok].all(), "col violates causality"
        got = torch.zeros_like(p_ref, dtype=torch.int32)
        got.scatter_add_(2, c.clamp(0, kvlen - 1), slot_ok.int())
        assert (got <= 1).all(), "duplicate col in a row"
        got = got.bool()

        if t > 0:
            must = p_ref >= t * (1 + margin)
            may = p_ref >= t * (1 - margin)
            assert (must <= got).all(), f"{case}: missing entries >= t"
            assert (got <= may).all(), f"{case}: kept entries < t"
        else:
            valid = p_ref > 0 if causal else torch.ones_like(p_ref, dtype=torch.bool)
            if causal:
                valid = torch.arange(kvlen)[None, None, :] <= (kvlen - qlen + torch.arange(qlen))[None, :, None]
            assert (got == valid).all(), f"{case}: t=0 must keep the whole row"

        # values: compare against the reference probability at each kept col
        p_got = torch.gather(p_ref, 2, c.clamp(0, kvlen - 1))
        err = (v - p_got).abs()
        assert (err[slot_ok] <= 1e-3 + 2e-2 * p_got[slot_ok]).all(), f"{case}: value mismatch"

        # token map
        assert (tok_req[start : start + qlen] == i).all()
        assert (tok_pos[start : start + qlen] == kvlen - qlen + torch.arange(qlen, dtype=torch.int32)).all()
        start += qlen
    # padded Q rows belong to no request: position -1, no survivors written
    if n_pad:
        assert (tok_pos[total_q:n_rows] == -1).all()
        assert (counts[:, total_q:n_rows] == 0).all()
