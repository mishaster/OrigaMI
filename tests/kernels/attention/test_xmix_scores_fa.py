# SPDX-License-Identifier: Apache-2.0
"""xMIx 'attention.scores', backend 'fa': the in-kernel FA2 candidate scan plus
the compaction post-pass, against a dense fp32 reference AND against the
verified 'recompute' backend on the same LSE.

Needs the patched vllm-flash-attn build (torch.ops._vllm_fa2_C.varlen_fwd with
the scores_* arguments); skipped otherwise. Same cases as the recompute test,
including the GQA-decode (swapped, split-KV) path.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.activations_extractor.attn_scores import AttnScoresBuffers, _fa_supports_scores
from vllm.platforms import current_platform
from vllm.vllm_flash_attn import flash_attn_varlen_func

pytestmark = pytest.mark.skipif(
    not _fa_supports_scores(), reason="vllm_flash_attn build without scores_* support"
)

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
THRESHOLDS = [0.05, 0.01]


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


def _dense_sets(cols, counts, qlen, kvlen, cap):
    """[H, qlen, kvlen] bool membership from sparse rows; asserts validity."""
    c = cols.long()  # [H, qlen, cap]
    slot_ok = torch.arange(cap)[None, None, :] < counts[..., None]
    assert ((c >= 0) & (c < kvlen))[slot_ok].all(), "col out of range"
    got = torch.zeros(NUM_QUERY_HEADS, qlen, kvlen, dtype=torch.int32)
    got.scatter_add_(2, c.clamp(0, kvlen - 1), slot_ok.int())
    assert (got <= 1).all(), "duplicate col in a row"
    return got.bool(), slot_ok


def _setup(case):
    query_lens, context_lens, causal = CASES[case]
    kv_lens = [q + c for q, c in zip(query_lens, context_lens)]
    num_seqs = len(query_lens)
    total_q = sum(query_lens)
    n_pad = sum(1 for q in query_lens if q == 0)
    n_rows = total_q + n_pad  # one padded Q row per zero-length request (full-graph replay)
    query = torch.randn(n_rows, NUM_QUERY_HEADS, HEAD_SIZE, dtype=DTYPE)
    key_cache = torch.randn(NUM_BLOCKS, BLOCK_SIZE, NUM_KV_HEADS, HEAD_SIZE, dtype=DTYPE)
    value_cache = torch.randn_like(key_cache)
    query_start_loc = torch.tensor([0] + query_lens, dtype=torch.int32).cumsum(0, dtype=torch.int32)
    seq_lens = torch.tensor(kv_lens, dtype=torch.int32)
    max_blocks = (max(kv_lens) + BLOCK_SIZE - 1) // BLOCK_SIZE
    block_tables = torch.randint(0, NUM_BLOCKS, (num_seqs, max_blocks), dtype=torch.int32)
    meta = SimpleNamespace(
        seq_lens=seq_lens, query_start_loc=query_start_loc, block_table=block_tables,
        max_query_len=max(query_lens), causal=causal,
    )
    return query, key_cache, value_cache, meta, query_lens, kv_lens, total_q, n_rows, n_pad


def _fa(query, key_cache, value_cache, meta, kv_lens, **extra):
    return flash_attn_varlen_func(
        q=query, k=key_cache, v=value_cache,
        cu_seqlens_q=meta.query_start_loc, seqused_k=meta.seq_lens,
        max_seqlen_q=meta.max_query_len, max_seqlen_k=max(kv_lens),
        softmax_scale=HEAD_SIZE**-0.5, causal=meta.causal, window_size=(-1, -1),
        block_table=meta.block_table, softcap=0, fa_version=2,
        return_softmax_lse=True, **extra,
    )


@pytest.mark.parametrize("case", list(CASES))
@pytest.mark.parametrize("t", THRESHOLDS)
@pytest.mark.parametrize("ascending", [True, False], ids=["asc", "desc"])
@torch.inference_mode()
def test_xmix_scores_fa(case: str, t: float, ascending: bool) -> None:
    torch.set_default_device("cuda")
    current_platform.seed_everything(0)
    query, key_cache, value_cache, meta, query_lens, kv_lens, total_q, n_rows, n_pad = _setup(case)
    scale = HEAD_SIZE**-0.5
    num_seqs = len(query_lens)

    common = dict(
        num_layers=1, num_heads=NUM_QUERY_HEADS, num_kv_heads=NUM_KV_HEADS, head_size=HEAD_SIZE,
        max_tokens=n_rows, max_num_reqs=num_seqs, max_model_len=max(kv_lens), t=t,
        val_dtype=torch.float32,
    )
    # descending (vanilla) order admits more candidates per row: give it more slots
    fa_bufs = AttnScoresBuffers(backend="fa", cand_factor=8 if ascending else 32,
                                fa_ascending=ascending, **common)
    rc_bufs = AttnScoresBuffers(backend="recompute", **common)
    cap = fa_bufs.cap
    handle = fa_bufs.handle(0)
    fa_bufs.cand_counts.fill_(777)  # the op must zero the rows it uses

    # fa backend: same sequence as FlashAttentionImpl.forward (begin_layer stashes
    # the metadata, the FA call fills the candidate scratch, run() compacts)
    handle.begin_layer(query, key_cache, meta, scale)
    out_fa, lse = _fa(query, key_cache, value_cache, meta, kv_lens, **handle.fa_kwargs)
    assert lse.shape == (NUM_QUERY_HEADS, n_rows), lse.shape
    handle.run(lse)
    # recompute backend on the SAME lse (reference path, verified against HF fp32)
    rc_bufs.recompute(0, query, key_cache, lse, meta, scale)
    # vanilla output for comparison
    out_ref, _ = _fa(query, key_cache, value_cache, meta, kv_lens)
    torch.cuda.synchronize()

    fa_bufs.check_overflow()
    torch.testing.assert_close(out_fa, out_ref, atol=2e-2, rtol=1e-2)
    if not ascending:
        # vanilla block order: attention output bitwise identical to the unpatched kernel
        assert torch.equal(out_fa, out_ref), f"{case}: descending-order O differs from vanilla"
    cols_fa, vals_fa, cnt_fa = fa_bufs.layer_view(0)
    cols_rc, vals_rc, cnt_rc = rc_bufs.layer_view(0)
    tok_req, tok_pos = fa_bufs.token_map()

    refs = _ref_probs(query, key_cache, query_lens, kv_lens, meta.block_table, scale, meta.causal)
    margin = 1e-2  # relative slack at the threshold for accumulation-order differences
    start = 0
    for i, (qlen, kvlen) in enumerate(zip(query_lens, kv_lens)):
        if qlen == 0:
            continue
        p_ref = refs[i]  # [H, qlen, kvlen]
        sl = slice(start, start + qlen)
        assert (cnt_fa[:, sl] <= cap).all()
        got_fa, ok_fa = _dense_sets(cols_fa[:, sl], cnt_fa[:, sl], qlen, kvlen, cap)
        got_rc, ok_rc = _dense_sets(cols_rc[:, sl], cnt_rc[:, sl], qlen, kvlen, cap)
        if meta.causal:
            qpos = kvlen - qlen + torch.arange(qlen)
            assert (cols_fa[:, sl].long() <= qpos[None, :, None])[ok_fa].all(), "causality"

        # vs dense reference
        must = p_ref >= t * (1 + margin)
        may = p_ref >= t * (1 - margin)
        assert (must <= got_fa).all(), f"{case}: missing entries >= t"
        assert (got_fa <= may).all(), f"{case}: kept entries < t"
        p_got = torch.gather(p_ref, 2, cols_fa[:, sl].long().clamp(0, kvlen - 1))
        err = (vals_fa[:, sl] - p_got).abs()
        assert (err[ok_fa] <= 1e-3 + 2e-2 * p_got[ok_fa]).all(), f"{case}: value mismatch"

        # vs recompute backend: identical sets except entries within 1e-3 of t
        diff = got_fa ^ got_rc
        assert ((p_ref[diff] - t).abs() <= 1e-3 * t + 1e-6).all(), f"{case}: fa/recompute set mismatch"
        # unused slots hold stale/zero columns: route them to a trash column (kvlen)
        # instead of letting them overwrite a real column's value
        def _dense_vals(cols, vals, ok):
            d = torch.zeros(NUM_QUERY_HEADS, qlen, kvlen + 1)
            idx = torch.where(ok, cols.long().clamp(0, kvlen - 1), torch.full_like(cols.long(), kvlen))
            d.scatter_(2, idx, vals)
            return d[..., :kvlen]

        dense_fa = _dense_vals(cols_fa[:, sl], vals_fa[:, sl], ok_fa)
        dense_rc = _dense_vals(cols_rc[:, sl], vals_rc[:, sl], ok_rc)
        both = got_fa & got_rc
        assert ((dense_fa - dense_rc).abs()[both] <= 1e-4).all(), f"{case}: fa/recompute value mismatch"

        # token map
        assert (tok_req[sl] == i).all()
        assert (tok_pos[sl] == kvlen - qlen + torch.arange(qlen, dtype=torch.int32)).all()
        start += qlen
    # padded Q rows belong to no request: position -1, no survivors written
    if n_pad:
        assert (tok_pos[total_q:n_rows] == -1).all()
        assert (cnt_fa[:, total_q:n_rows] == 0).all()


@torch.inference_mode()
def test_xmix_scores_fa_toggle_and_overflow() -> None:
    torch.set_default_device("cuda")
    current_platform.seed_everything(0)
    query, key_cache, value_cache, meta, query_lens, kv_lens, total_q, n_rows, _ = _setup("prefill")
    common = dict(
        num_layers=2, num_heads=NUM_QUERY_HEADS, num_kv_heads=NUM_KV_HEADS, head_size=HEAD_SIZE,
        max_tokens=n_rows, max_num_reqs=len(query_lens), max_model_len=max(kv_lens),
        val_dtype=torch.float32,
    )
    # device-side gate: disabled layer emits nothing, enabled layer does
    bufs = AttnScoresBuffers(backend="fa", t=0.05, **common)
    bufs.set_enabled(0, False)
    h0, h1 = bufs.handle(0), bufs.handle(1)
    scale = HEAD_SIZE**-0.5
    h0.begin_layer(query, key_cache, meta, scale)
    _, lse = _fa(query, key_cache, value_cache, meta, kv_lens, **h0.fa_kwargs)
    h0.run(lse)
    h1.begin_layer(query, key_cache, meta, scale)
    _, lse = _fa(query, key_cache, value_cache, meta, kv_lens, **h1.fa_kwargs)
    h1.run(lse)
    torch.cuda.synchronize()
    assert (bufs.counts[0] == 0).all()
    assert (bufs.counts[1][:, :total_q] > 0).any()
    bufs.set_enabled(-1, True)
    assert (bufs.enable == 1).all()
    bufs.check_overflow()  # no overflow

    # tiny candidate rows at a low threshold: sticky flag -> hard error at check time
    small = AttnScoresBuffers(backend="fa", t=0.01, cand_factor=1, **common)
    hs = small.handle(0)
    small.cand_cap = 2  # shrink after construction: pass 2-slot views to the op
    hs.fa_kwargs["scores_cols"] = small.cand_cols[:, :, :2].contiguous()
    hs.fa_kwargs["scores_vals"] = small.cand_vals[:, :, :2].contiguous()
    _, lse = _fa(query, key_cache, value_cache, meta, kv_lens, **hs.fa_kwargs)
    torch.cuda.synchronize()
    with pytest.raises(RuntimeError, match="overflow"):
        small.check_overflow()
