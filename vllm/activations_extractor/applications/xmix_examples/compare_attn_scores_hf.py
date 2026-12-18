# SPDX-License-Identifier: Apache-2.0
"""Compare an AttnScoresRecorder dump against HuggingFace eager attention
(``output_attentions=True``), the oracle CHARM / LookBack Lens are built on.

    python compare_attn_scores_hf.py <dump_path> <ids.json> --model <hf path>
        [--band 0.2] [--atol 0.02] [--rtol 0.05] [--layers 0,5,12] [--device cuda]

``ids.json`` (written by verify_attn_scores.sh) holds the exact token ids the
vLLM run computed rows for, so no re-tokenization is involved. HF runs the
whole sequence in one forward; row i of its [S, S] matrix is what vLLM
produced for position i (in prefill, or in the decode step that consumed it).

vLLM and HF differ in kernels and rounding (bf16), so membership is checked
with a band around t: entries with P_hf >= t(1+band) must be present, present
entries must have P_hf >= t(1-band); values must agree to atol + rtol * P_hf.
Also reported: the fraction of each row's mass the kept entries capture.
Memory: HF keeps every attention matrix (L x H x S x S); keep S <= ~1K.
"""

import argparse
import glob
import json

import torch


def load_recorder(path: str) -> dict:
    files = sorted(glob.glob(f"{path}.rank*.pt"))
    assert files, f"no {path}.rank*.pt files"
    ranks = sorted((torch.load(f) for f in files), key=lambda r: r["tp_rank"])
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


def hf_attentions(model_path: str, ids: list[int], device: str, dtype: torch.dtype) -> list[torch.Tensor]:
    import sys
    import time

    from transformers import AutoModelForCausalLM

    # Load straight onto the device (device_map) instead of materializing the fp32 model in
    # host memory first: the weights stream to the GPU shard by shard, and GPU memory grows
    # while loading, so progress is visible in nvidia-smi. Timing lines show it is not stuck.
    t0 = time.time()
    print(f"loading {model_path} in {dtype} onto {device} ...", file=sys.stderr, flush=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path, torch_dtype=dtype, attn_implementation="eager", device_map=device
    ).eval()
    print(f"loaded in {time.time() - t0:.0f}s; forward over {len(ids)} tokens with output_attentions ...",
          file=sys.stderr, flush=True)
    t0 = time.time()
    with torch.inference_mode():
        out = model(torch.tensor([ids], device=device), output_attentions=True)
    print(f"forward done in {time.time() - t0:.0f}s", file=sys.stderr, flush=True)
    # tuple of L x [1, H, S, S]
    return [a[0].float().cpu() for a in out.attentions]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dump")
    ap.add_argument("ids_json")
    ap.add_argument("--model", required=True, help="HF model path (same weights as the vLLM server)")
    ap.add_argument("--band", type=float, default=0.2)
    ap.add_argument("--atol", type=float, default=0.02)
    ap.add_argument("--rtol", type=float, default=0.05)
    ap.add_argument("--layers", default=None, help="comma-separated subset (default: all recorded)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"],
                    help="HF model dtype; float32 removes the oracle's own bf16 rounding (~35 GB)")
    args = ap.parse_args()

    rec = load_recorder(args.dump)
    ids = json.load(open(args.ids_json))["ids"]
    S = min(len(ids), rec["n_tokens"], rec["rec_cols"].shape[2])
    ids = ids[:S]
    t, cap = rec["t"], rec["cap"]
    layers = [int(x) for x in args.layers.split(",")] if args.layers else rec["layers"]
    assert all(l in rec["layers"] for l in layers), "layer not recorded"
    print(f"{args.dump}: t={t} cap={cap} S={S} heads={rec['rec_cols'].shape[1]} layers={layers}")

    atts = hf_attentions(args.model, ids, args.device, getattr(torch, args.dtype))
    hi_t, lo_t = t * (1 + args.band), t * (1 - args.band)
    causal = torch.tril(torch.ones(S, S, dtype=torch.bool))[None]
    # entry classes for the error breakdown: the sink column (key 0), the
    # diagonal (key == position) and everything else. Sharp entries live in
    # the first two; bf16 rounding of massive activations shows up there.
    pos = torch.arange(S)
    failed = 0
    for layer in layers:
        p_hf = atts[layer][:, :S, :S]  # [H, S, S], rows sum to 1
        H = p_hf.shape[0]
        cols = rec["rec_cols"][layer, :H, :S].long()
        vals = rec["rec_vals"][layer, :H, :S]
        cnt = rec["rec_cnt"][layer, :H, :S]
        slot_ok = torch.arange(cap)[None, None, :] < cnt[..., None]
        assert ((cols >= 0) & (cols < S))[slot_ok].all(), f"layer {layer}: key index out of range"
        got = torch.zeros(H, S, S, dtype=torch.int32)
        got.scatter_add_(2, cols.clamp(0, S - 1), slot_ok.int())
        assert (got <= 1).all(), f"layer {layer}: duplicate key in a row"
        got = got.bool()

        must = (p_hf >= hi_t) & causal
        may = (p_hf >= lo_t) & causal if t > 0 else causal
        missing = must & ~got
        extra = got & ~may
        p_got = torch.gather(p_hf, 2, cols.clamp(0, S - 1))
        err = (vals - p_got).abs()
        bad_v = slot_ok & (err > args.atol + args.rtol * p_got)
        n_bad = int(missing.sum() + extra.sum() + bad_v.sum())
        failed += n_bad

        strict = (p_hf >= t) & causal if t > 0 else causal
        flips = int((strict ^ got).sum())
        mass_got = float((p_hf * got).sum(-1).mean())
        mass_strict = float((p_hf * strict).sum(-1).mean())
        # max error per entry class (over kept slots)
        is_sink = slot_ok & (cols == 0)
        is_diag = slot_ok & (cols == pos[None, :, None])
        is_other = slot_ok & ~is_sink & ~is_diag
        def mx(m):
            return float(err[m].max()) if m.any() else 0.0
        print(f"  layer {layer:2d}: kept/row={float(got.sum(-1).float().mean()):6.2f} "
              f"strict-set flips={flips:6d} missing(>={hi_t:.3g})={int(missing.sum()):5d} "
              f"extra(<{lo_t:.3g})={int(extra.sum()):5d} "
              f"max|dP| sink={mx(is_sink):.3g} diag={mx(is_diag):.3g} other={mx(is_other):.3g} "
              f"mass kept={mass_got:.3f} (strict {mass_strict:.3f}) "
              f"{'OK' if n_bad == 0 else f'VIOLATIONS={n_bad}'}")
    print("FAILED" if failed else "ok: agrees with HF eager attention within the band")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
