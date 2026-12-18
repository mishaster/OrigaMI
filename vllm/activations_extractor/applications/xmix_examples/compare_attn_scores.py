# SPDX-License-Identifier: Apache-2.0
"""Compare two AttnScoresRecorder dumps (from POST /v1/probe_dump). Pure torch.

    python compare_attn_scores.py <path_a> <path_b> [--pos-start S] [--pos-end E]
                                  [--atol 1e-2] [--rtol 5e-2] [--band <abs>]

Each path is the ``path`` given to /v1/probe_dump; every ``<path>.rank<r>.pt``
is picked up and the ranks' head ranges are concatenated in rank order (under
TP each rank records its own heads), so TP=2 vs TP=1 compares the full head set.

Both dumps hold, per layer / head / absolute position, the sparse row
{(key position, probability)} of entries with P >= t. Two runs of the same
model on the same tokens (prefill vs decode, chunked vs not, graphs vs eager,
TP sizes) differ only by floating-point noise, so the rows must agree except
for entries whose probability sits within the value tolerance of t, which may
legitimately be present on one side only. Shared entries must agree in value
to atol + rtol * P. Exit status 1 on any violation. This says whether two
execution paths agree, not which one is right (see compare_attn_scores_hf.py).
"""

import argparse
import glob

import torch


def load(path: str) -> list[dict]:
    files = sorted(glob.glob(f"{path}.rank*.pt"))
    assert files, f"no {path}.rank*.pt files"
    ranks = [torch.load(f) for f in files]
    return sorted(ranks, key=lambda r: r["tp_rank"])


def recorder(ranks: list[dict]) -> dict:
    """Concatenate the recorder entry of every rank along the head dim."""
    names = [k for k, v in ranks[0].items() if isinstance(v, dict) and "rec_cols" in v]
    assert len(names) == 1, f"expected one recorder in the dump, found {names}"
    recs = [r[names[0]] for r in ranks]
    return {
        "layers": recs[0]["layers"], "t": recs[0]["t"], "cap": recs[0]["cap"],
        "rec_cols": torch.cat([r["rec_cols"] for r in recs], dim=1),
        "rec_vals": torch.cat([r["rec_vals"] for r in recs], dim=1),
        "rec_cnt": torch.cat([r["rec_cnt"] for r in recs], dim=1),
        "n_tokens": ranks[0]["n_tokens"],
    }


def dense(rec: dict, layer: int, pos_lo: int, pos_hi: int):
    """-> present [H, P, K] bool, value [H, P, K] float for positions [lo, hi);
    K = pos_hi (a row's keys are < its position + 1 <= pos_hi)."""
    cols = rec["rec_cols"][layer, :, pos_lo:pos_hi].long()  # [H, P, cap]
    vals = rec["rec_vals"][layer, :, pos_lo:pos_hi]
    cnt = rec["rec_cnt"][layer, :, pos_lo:pos_hi]
    H, P, cap = cols.shape
    K = pos_hi
    slot_ok = torch.arange(cap)[None, None, :] < cnt[..., None]
    assert ((cols >= 0) & (cols < K))[slot_ok].all(), f"layer {layer}: key index out of range"
    # Unused slots hold stale key indices from earlier forwards; route them to
    # a trash column (K) so they can never overwrite a real entry.
    idx = torch.where(slot_ok, cols, torch.full_like(cols, K))
    present = torch.zeros(H, P, K + 1, dtype=torch.int32)
    present.scatter_add_(2, idx, slot_ok.int())
    present = present[..., :K]
    assert (present <= 1).all(), f"layer {layer}: duplicate key in a row"
    value = torch.zeros(H, P, K + 1)
    value.scatter_(2, idx, vals)
    return present.bool(), value[..., :K]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path_a")
    ap.add_argument("path_b")
    ap.add_argument("--pos-start", type=int, default=0, help="first position to compare")
    ap.add_argument("--pos-end", type=int, default=None, help="one past the last position (default: all)")
    ap.add_argument("--band", type=float, default=None,
                    help="absolute margin above t where membership may differ "
                         "(default: atol + rtol*t, i.e. the value tolerance at t)")
    # Defaults sit at the measured bf16 noise floor of Llama-3.1-8B: runs on
    # different execution paths (compiled vs eager, prefill vs decode) differ
    # from fp32 ground truth, and so from each other, by up to ~0.02 on the
    # sharpest entries. Same-server repeats must still agree exactly.
    ap.add_argument("--atol", type=float, default=1e-2)
    ap.add_argument("--rtol", type=float, default=5e-2)
    args = ap.parse_args()

    a, b = recorder(load(args.path_a)), recorder(load(args.path_b))
    assert a["t"] == b["t"] and a["cap"] == b["cap"], "dumps use different thresholds"
    assert a["layers"] == b["layers"], "dumps attached different layers"
    t = a["t"]
    n = min(a["n_tokens"], b["n_tokens"], a["rec_cols"].shape[2], b["rec_cols"].shape[2])
    lo, hi = args.pos_start, n if args.pos_end is None else min(args.pos_end, n)
    print(f"{args.path_a} vs {args.path_b}: t={t} cap={a['cap']} heads={a['rec_cols'].shape[1]} "
          f"positions [{lo}, {hi})")

    failed = 0
    # An entry on one side only is fine iff its probability is within the
    # value tolerance of t (the other side then has it just below t). Present
    # entries must never be below t itself (the kernel filters P >= t; allow
    # bf16 rounding of the stored value).
    band = args.band if args.band is not None else args.atol + args.rtol * t
    hi_t, lo_t = t + band, t - 2e-3
    for layer in a["layers"]:
        pa, va = dense(a, layer, lo, hi)
        pb, vb = dense(b, layer, lo, hi)
        only_a, only_b = pa & ~pb, pb & ~pa
        bad_a = only_a & (va >= hi_t)
        bad_b = only_b & (vb >= hi_t)
        if t > 0:
            bad_a |= pa & (va < lo_t)
            bad_b |= pb & (vb < lo_t)
        both = pa & pb
        err = (va - vb).abs()
        tol = args.atol + args.rtol * torch.maximum(va, vb)
        bad_v = both & (err > tol)
        n_bad = int(bad_a.sum() + bad_b.sum() + bad_v.sum())
        failed += n_bad
        max_err = float(err[both].max()) if both.any() else 0.0
        print(f"  layer {layer:2d}: shared={int(both.sum()):7d} only_a={int(only_a.sum()):5d} "
              f"only_b={int(only_b.sum()):5d} max|dP| on shared={max_err:.3g} "
              f"{'OK' if n_bad == 0 else f'VIOLATIONS={n_bad}'}")
        if 0 < n_bad <= 5:
            for name, bad, v in (("only_a", bad_a, va), ("only_b", bad_b, vb), ("value err", bad_v, err)):
                for h, p, k in bad.nonzero().tolist():
                    print(f"      {name}: head {h} pos {p + lo} key {k} -> {float(v[h, p, k]):.4g}")
    print("FAILED" if failed else "ok: rows agree up to the threshold band")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
