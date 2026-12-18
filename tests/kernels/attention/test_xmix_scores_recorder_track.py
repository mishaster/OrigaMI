# SPDX-License-Identifier: Apache-2.0
"""xMIx 'attention.scores' recorder in tracked-request mode: with several
requests in one batch, only the rows of the request whose id contains the
tracked substring are recorded; the others (and padded tokens) go to the trash
row. Pure tensor test with a stub in place of AttnScoresBuffers."""

from types import SimpleNamespace

import torch

from vllm.activations_extractor.attn_scores import AttnScoresRecorder

H, CAP, MAX_REQS, REC_LEN = 2, 3, 8, 16


def _stub(tok_req, tok_pos, cols, vals, counts):
    layer = (cols, vals, counts)
    return SimpleNamespace(
        num_heads=H, cap=CAP, val_dtype=torch.float32, max_num_reqs=MAX_REQS,
        layers=[0], t=0.05, has_layer=lambda l: l == 0, layer_view=lambda l: layer,
        tok_req=tok_req, tok_pos=tok_pos,
    )


@torch.inference_mode()
def test_recorder_tracks_one_request() -> None:
    torch.set_default_device("cuda")
    # batch: request row 0 (2 tokens, positions 0,1), row 1 (2 tokens, positions 0,1),
    # row 2 (1 token, position 5), one padded token (pos -1)
    n = 6
    tok_req = torch.tensor([0, 0, 1, 1, 2, -1], dtype=torch.int32)
    tok_pos = torch.tensor([0, 1, 0, 1, 5, -1], dtype=torch.int32)
    # per (head, token): distinct values so the writer can be identified
    cols = torch.arange(H * n * CAP, dtype=torch.int32).view(H, n, CAP)
    vals = cols.float() / 10
    counts = (torch.arange(n, dtype=torch.int32) + 1).repeat(H, 1)  # token i -> count i+1

    buffers = _stub(tok_req, tok_pos, cols, vals, counts)
    rec = AttnScoresRecorder(buffers, num_layers=1, max_record_len=REC_LEN, track_substr="xmix-track")
    rec.mark_tracked(["cmpl-load-0-0", "cmpl-xmix-track-load-0", "cmpl-load-1-0"])
    torch.cuda.synchronize()
    assert rec.tracked_rows.tolist() == [0, 1, 0, 0, 0, 0, 0, 0]

    rec.run(torch.zeros(n, 4), 0)
    torch.cuda.synchronize()
    # positions 0 and 1 hold request row 1's tokens (batch tokens 2 and 3), not row 0's
    assert rec.rec_cnt[0, :, 0].tolist() == [3, 3]
    assert rec.rec_cnt[0, :, 1].tolist() == [4, 4]
    assert torch.equal(rec.rec_cols[0, :, 0], cols[:, 2])
    assert torch.equal(rec.rec_cols[0, :, 1], cols[:, 3])
    # request row 2 (position 5) is not tracked: untouched
    assert rec.rec_cnt[0, :, 5].tolist() == [0, 0]
    # everything else landed in the trash row (last writer wins; it holds one of the untracked tokens)
    assert rec.rec_cnt[0, 0, REC_LEN].item() in (1, 2, 5, 6)

    # re-mark with a different tracked row: positions get overwritten by row 0
    rec.mark_tracked(["cmpl-xmix-track-x-0", "cmpl-load-9-0", "cmpl-load-1-0"])
    rec.run(torch.zeros(n, 4), 0)
    torch.cuda.synchronize()
    assert rec.rec_cnt[0, :, 0].tolist() == [1, 1]
    assert rec.rec_cnt[0, :, 1].tolist() == [2, 2]

    d = rec.dump(8)
    assert d["track_substr"] == "xmix-track" and d["rec_cnt"].shape == (1, H, 8)


@torch.inference_mode()
def test_recorder_untracked_mode_unchanged() -> None:
    torch.set_default_device("cuda")
    n = 3
    tok_req = torch.tensor([0, 1, -1], dtype=torch.int32)
    tok_pos = torch.tensor([0, 1, -1], dtype=torch.int32)
    cols = torch.zeros(H, n, CAP, dtype=torch.int32)
    vals = torch.zeros(H, n, CAP)
    counts = torch.tensor([[1, 2, 3]] * H, dtype=torch.int32)
    rec = AttnScoresRecorder(_stub(tok_req, tok_pos, cols, vals, counts), num_layers=1, max_record_len=REC_LEN)
    assert rec.tracked_rows is None
    rec.run(torch.zeros(n, 4), 0)
    torch.cuda.synchronize()
    assert rec.rec_cnt[0, :, 0].tolist() == [1, 1] and rec.rec_cnt[0, :, 1].tolist() == [2, 2]
    assert rec.rec_cnt[0, :, REC_LEN].tolist() == [3, 3]
    assert rec.dump(4)["track_substr"] is None
