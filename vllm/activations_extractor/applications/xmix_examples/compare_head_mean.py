# SPDX-License-Identifier: Apache-2.0
"""Compare HeadMeanProbe dumps (from POST /v1/probe_dump) across ranks and TP
sizes. Pure torch; no vLLM involved.

    python compare_head_mean.py /tmp/hm_tp1 /tmp/hm_tp2

Each argument is the ``path`` given to /v1/probe_dump; every ``<path>.rank<r>.pt``
next to it is picked up. Checks, per run:
  * heads_seen == total q heads (32) for *_q probes and total KV heads (8) for
    *_k / *_v probes on every rank - the gather delivered the full head set;
  * all ranks agree bitwise - after the gather they average identical data.
Across the two runs: max |diff| per probe and per layer. TP=1 vs TP=2 is not
bitwise (the sharded qkv_proj GEMM and the o_proj all-reduce round differently
in fp16), so expect ~1e-3 at layer 0 growing with depth; ~1e-1 would mean the
wrong tensor was gathered.
"""

import glob
import sys

import torch

NUM_HEADS, NUM_KV_HEADS = 32, 8   # Llama-3.1-8B


def load(path: str) -> list[dict]:
    files = sorted(glob.glob(f"{path}.rank*.pt"))
    assert files, f"no {path}.rank*.pt files"
    return [torch.load(f) for f in files]


def probe_names(rank: dict) -> list[str]:
    return [k for k, v in rank.items() if isinstance(v, dict) and "output" in v]


def check_run(label: str, ranks: list[dict]) -> int:
    failed = 0
    for name in probe_names(ranks[0]):
        want = NUM_HEADS if name.endswith("_q") else NUM_KV_HEADS
        for r in ranks:
            seen = r[name]["heads_seen"]
            if not bool((seen == want).all()):
                print(f"[{label} rank {r['tp_rank']}] {name}: heads_seen "
                      f"{seen.unique().tolist()} != {want}")
                failed += 1
        outs = [r[name]["output"] for r in ranks]
        if not all(torch.equal(outs[0], o) for o in outs[1:]):
            print(f"[{label}] {name}: ranks disagree")
            failed += 1
    # Within-run consistency, independent of TP: RoPE never touches v, so the
    # two v probes must match bitwise; q pre- vs post-RoPE must differ.
    r0 = ranks[0]
    if "head_mean_post_qkv_v" in r0 and "head_mean_pre_attn_v" in r0:
        dv = (r0["head_mean_post_qkv_v"]["output"]
              - r0["head_mean_pre_attn_v"]["output"]).abs().amax(dim=(1, 2))
        if dv.max() > 0:
            print(f"[{label}] post_qkv_v != pre_attn_v within the run: "
                  f"layer0={dv[0]:.4g} max={dv.max():.4g}")
            failed += 1
    if "head_mean_post_qkv_q" in r0 and "head_mean_pre_attn_q" in r0:
        dq = (r0["head_mean_post_qkv_q"]["output"]
              - r0["head_mean_pre_attn_q"]["output"]).abs().amax(dim=(1, 2))
        print(f"[{label}] q pre- vs post-RoPE (must be > 0): layer0={dq[0]:.4g} "
              f"max={dq.max():.4g}")
        # Layer-0 pre-RoPE q depends only on the token id: identical rows mean
        # identical tokens, i.e. the buffers hold a _dummy_run (token id 0,
        # position 0 everywhere), not the prompt.
        l0 = r0["head_mean_post_qkv_q"]["output"][0]
        if l0.shape[0] > 1 and (l0 - l0[0]).abs().max() < 1e-3 or dq[0] == 0:
            print(f"[{label}] looks like a DUMMY RUN, not the prompt: identical "
                  f"rows / no RoPE effect at layer 0 - dump right after the "
                  f"request, nothing else in between")
            failed += 1
    print(f"[{label}] {len(ranks)} rank(s), {len(probe_names(ranks[0]))} "
          f"probe(s), n_tokens={ranks[0]['n_tokens']}: "
          f"{'FAILED' if failed else 'heads_seen + rank agreement + v consistency ok'}")
    return failed


def main(path_a: str, path_b: str) -> int:
    a, b = load(path_a), load(path_b)
    assert a[0]["n_tokens"] == b[0]["n_tokens"], "runs used different prompts"
    failed = check_run(path_a, a) + check_run(path_b, b)
    print(f"\nmax |diff| {path_a} vs {path_b} (rank 0):")
    for name in probe_names(a[0]):
        if name not in b[0]:
            continue
        oa, ob = a[0][name]["output"], b[0][name]["output"]
        per_layer = (oa - ob).abs().amax(dim=(1, 2))
        print(f"  {name:24s} max={per_layer.max():.4g} layer0={per_layer[0]:.4g} "
              f"last={per_layer[-1]:.4g}  (|values| up to {oa.abs().max():.3g})")
    return 1 if failed else 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2]))
