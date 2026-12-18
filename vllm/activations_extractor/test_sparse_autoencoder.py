# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Standalone checks for SparseAutoEncoder and sae_loader.

    python -m vllm.activations_extractor.test_sparse_autoencoder

Covers: numeric agreement with a pure-torch SAE reference for both ReLU and
JumpReLU, gating (ungated rows passed through bit-identically), accumulator
hygiene across repeated calls, CUDA graph capture/replay, the hook-site run()
signature, and checkpoint loading/transposition.
"""

import json
import tempfile
import time
from pathlib import Path

import torch

from vllm.activations_extractor.sae_loader import (
    build_stub_sae, load_sae, load_saelens)
from vllm.activations_extractor.sparse_autoencoder import SparseAutoEncoder

torch.manual_seed(0)
DEV = "cuda"


# ──────────────────────────────────────────────────────────────────────────────
# helpers
# ──────────────────────────────────────────────────────────────────────────────

def make_weights(d_model, d_sae, dtype, activation="relu"):
    """SAE-shaped random weights on the GPU, in SparseAutoEncoder's layout."""
    w = build_stub_sae(d_model, d_sae, activation=activation, seed=1234)
    to = lambda t: None if t is None else t.to(DEV, dtype)   # noqa: E731
    return (to(w.w_enc), to(w.b_enc), to(w.w_dec), to(w.b_dec), to(w.threshold))


def torch_reference(x, w_enc, b_enc, w_dec, b_dec, threshold, vi,
                    activation="relu"):
    """out[row] = act(x@W_enc.T + b_enc) @ W_dec.T + b_dec where gated, else x[row]."""
    n_rows = x.shape[0]
    xf     = x.float()
    pre    = xf @ w_enc.float().T + b_enc.float()
    if activation == "relu":
        z = torch.relu(pre)
    else:
        z = pre * (pre > threshold.float())
    x_hat = z @ w_dec.float().T + b_dec.float()

    gate = (vi[:n_rows] != 0)
    out  = xf.clone()
    out[gate] = x_hat[gate]
    return out, z


def rel_err(out, ref):
    return ((out.float() - ref).norm() / ref.norm()).item()


def atomic_noise(a, b):
    """Compare two runs that differ only by atomic accumulation order.

    The decode is a split-K reduction over d_sae/BLOCK_F feature blocks summed
    with fp32 atomics, so completion order — and therefore the last bits of the
    sum — varies per launch. Results are reproducible to within that noise, not
    bit-exact.

    Measured in absolute terms, normalised by the tensor scale. Integer ulp
    distance is the wrong instrument here: where the reconstruction nearly
    cancels to zero, an fp16 ulp is vanishingly small, so unchanged absolute
    noise shows up as a large ulp count. Reorder noise sits around 1e-7 of the
    tensor scale; a lost or double-counted feature block would sit near 1e-3
    or above, which is what these numbers must separate.

    Returns (fraction differing, max |diff| / max |a|, relative L2 diff).
    """
    a32, b32 = a.float(), b.float()
    diff  = (a32 - b32).abs()
    frac  = (a32 != b32).float().mean().item()
    scale = a32.abs().max().item()
    return (frac,
            diff.max().item() / scale,
            (diff.norm() / a32.norm()).item())


def report(name, ok, detail=""):
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}{'  ' + detail if detail else ''}")
    assert ok, name


def report_noise(name, a, b, max_rel=1e-5):
    frac, max_norm, rel_l2 = atomic_noise(a, b)
    report(name, rel_l2 < max_rel and max_norm < 1e-3,
           f"{frac:.3%} of elements differ, "
           f"max |diff| = {max_norm:.2e} of scale, rel L2 = {rel_l2:.2e}")


# ──────────────────────────────────────────────────────────────────────────────
# 1. numerics — fp32 weights, exact (ieee) accumulation
# ──────────────────────────────────────────────────────────────────────────────

def test_numerics_fp32():
    print("\n[1] numerics vs torch reference — fp32 / ieee / relu")
    d_model, d_sae, n_rows = 256, 1024, 100

    # Full fp32 GEMMs, not TF32 — this is what makes the tight bound below
    # meaningful. torch defaults this to False; set it explicitly so the test
    # does not depend on ambient state.
    torch.backends.cuda.matmul.allow_tf32 = False

    sae = SparseAutoEncoder(d_model, d_sae, max_tokens=128,
                            dtype=torch.float32, device=DEV)

    w = make_weights(d_model, d_sae, torch.float32)
    sae.load_weights(*w)

    x = torch.randn(n_rows, d_model, device=DEV, dtype=torch.float32)
    out = sae(x)
    ref, z = torch_reference(x, *w, sae.vec_indices)

    err = rel_err(out, ref)
    print(f"       sparsity of z: {(z > 0).float().mean().item():.1%} nonzero")
    report("all rows match reference", err < 1e-5, f"rel L2 err = {err:.3e}")


# ──────────────────────────────────────────────────────────────────────────────
# 2. numerics — fp16 weights at a realistic aspect ratio
# ──────────────────────────────────────────────────────────────────────────────

def test_numerics_fp16():
    print("\n[2] numerics vs torch reference — fp16 / relu, d_sae = 8x d_model")
    d_model, d_sae, n_rows = 512, 4096, 400

    sae = SparseAutoEncoder(d_model, d_sae, max_tokens=512,
                            dtype=torch.float16, device=DEV)
    w = make_weights(d_model, d_sae, torch.float16)
    sae.load_weights(*w)

    x   = torch.randn(n_rows, d_model, device=DEV, dtype=torch.float16)
    out = sae(x)
    ref, _ = torch_reference(x, *w, sae.vec_indices)

    err = rel_err(out, ref)
    report("fp16 reconstruction within tolerance", err < 3e-3,
           f"rel L2 err = {err:.3e}")


# ──────────────────────────────────────────────────────────────────────────────
# 3. JumpReLU
# ──────────────────────────────────────────────────────────────────────────────

def test_jumprelu():
    print("\n[3] JumpReLU activation")
    d_model, d_sae, n_rows = 512, 4096, 400

    sae = SparseAutoEncoder(d_model, d_sae, max_tokens=512,
                            activation="jumprelu",
                            dtype=torch.float16, device=DEV)
    w = make_weights(d_model, d_sae, torch.float16, activation="jumprelu")
    sae.load_weights(*w)

    x   = torch.randn(n_rows, d_model, device=DEV, dtype=torch.float16)
    out = sae(x)
    ref, z = torch_reference(x, *w, sae.vec_indices, activation="jumprelu")

    err = rel_err(out, ref)
    print(f"       sparsity of z: {(z != 0).float().mean().item():.1%} nonzero")

    # JumpReLU is a STEP function, so it cannot be held to the smooth-path
    # tolerance. Where a pre-activation lands within fp16 rounding distance of
    # its threshold, the fp16 module and the fp32 reference disagree about
    # whether that feature fires — and a flipped feature contributes a whole
    # decoder column scaled by ~threshold, not a small perturbation.
    #
    # So decompose the error instead of loosening the bound. Reusing the mask
    # the module actually computed, but with fp32 arithmetic, isolates the
    # arithmetic error from the boundary-flip error. If the threshold logic
    # were wrong (wrong comparison, wrong operand, threshold ignored), the
    # arithmetic term below would blow up too — this stays a real check.
    pre32      = x.float() @ w[0].float().T + w[1].float()
    mask_ref   = pre32 > w[4].float()
    mask_module = sae.act_mask[:n_rows]
    flips      = (mask_module != mask_ref).sum().item()

    ref_module_mask = (pre32 * mask_module) @ w[2].float().T + w[3].float()
    err_arith = rel_err(out, ref_module_mask)

    print(f"       {flips} threshold flips over {mask_ref.numel()} features "
          f"({flips / n_rows:.2f} per token)")
    report("jumprelu arithmetic matches reference", err_arith < 3e-3,
           f"rel L2 err = {err_arith:.3e} (module's own mask, fp32 math)")
    report("total error explained by boundary flips", err_arith < err / 5,
           f"total = {err:.3e}, arithmetic-only = {err_arith:.3e}")

    # Same weights in fp32: no rounding near the threshold, so the step
    # function stops mattering and the tight bound must hold.
    sae32 = SparseAutoEncoder(d_model, d_sae, max_tokens=512,
                              activation="jumprelu",
                              dtype=torch.float32, device=DEV)
    w32 = tuple(t.float() if t is not None else None for t in w)
    sae32.load_weights(*w32)
    out32 = sae32(x.float())
    ref32, _ = torch_reference(x.float(), *w32, sae32.vec_indices,
                               activation="jumprelu")
    report("jumprelu exact in fp32", rel_err(out32, ref32) < 1e-5,
           f"rel L2 err = {rel_err(out32, ref32):.3e}")

    # A JumpReLU SAE run through the ReLU path must differ — otherwise the
    # threshold is being ignored and this test proves nothing.
    sae_relu = SparseAutoEncoder(d_model, d_sae, max_tokens=512,
                                 activation="relu",
                                 dtype=torch.float16, device=DEV)
    sae_relu.load_weights(*w)
    out_relu = sae_relu(x)
    report("threshold actually applied",
           rel_err(out_relu, ref) > 1e-2,
           f"relu-path rel L2 err vs jumprelu ref = {rel_err(out_relu, ref):.3e}")

    try:
        SparseAutoEncoder(d_model, d_sae, max_tokens=8, activation="jumprelu",
                          dtype=torch.float16, device=DEV).load_weights(*w[:4])
        report("jumprelu without threshold rejected", False)
    except AssertionError:
        report("jumprelu without threshold rejected", True)


# ──────────────────────────────────────────────────────────────────────────────
# 4. gating — ungated rows pass through, repeated calls stable
# ──────────────────────────────────────────────────────────────────────────────

def test_gating():
    print("\n[4] gating and repeated-call stability")
    d_model, d_sae, max_tokens, n_rows = 256, 2048, 256, 200

    sae = SparseAutoEncoder(d_model, d_sae, max_tokens,
                            dtype=torch.float16, device=DEV)
    w = make_weights(d_model, d_sae, torch.float16)
    sae.load_weights(*w)

    x = torch.randn(n_rows, d_model, device=DEV, dtype=torch.float16)
    x_before = x.clone()

    # Scattered gate, deliberately not aligned to the BLOCK_M=64 token tiling,
    # so partially-gated tiles are exercised alongside fully-skipped ones.
    vi = torch.zeros(max_tokens, dtype=torch.int32, device=DEV)
    gated_rows = [0, 1, 63, 64, 65, 130, 199]
    vi[gated_rows] = 1
    sae.load_vec_indices(vi)

    out1 = sae(x).clone()
    ref, _ = torch_reference(x, *w, vi)

    ungated = torch.ones(n_rows, dtype=torch.bool, device=DEV)
    ungated[gated_rows] = False

    report("x not modified", torch.equal(x, x_before))
    report("ungated rows bit-identical to x",
           torch.equal(out1[ungated], x[ungated]),
           f"({int(ungated.sum())} rows)")
    err = rel_err(out1[~ungated], ref[~ungated])
    report("gated rows reconstructed", err < 3e-3,
           f"{len(gated_rows)} rows, rel L2 err = {err:.3e}")
    report("gated rows actually changed",
           bool((out1[~ungated] != x[~ungated]).any(dim=1).all()))

    # cuBLAS picks a fixed algorithm per shape, so unlike the retired atomics
    # path these are bit-identical. Kept as a noise check rather than
    # torch.equal so the assertion still holds if the epilogue ever changes.
    out2 = sae(x).clone()
    out3 = sae(x).clone()
    report_noise("repeated calls stable", out1, out2)
    report_noise("third call stable",     out2, out3)
    report("repeated calls match reference", rel_err(out3, ref) < 3e-3,
           f"rel L2 err = {rel_err(out3, ref):.3e}")

    # Default gate is all-ones: an SAE with no condition wired up must
    # reconstruct every row, not silently pass everything through.
    sae_default = SparseAutoEncoder(d_model, d_sae, max_tokens,
                                    dtype=torch.float16, device=DEV)
    sae_default.load_weights(*w)
    out_def = sae_default(x)
    report("default gate reconstructs every row",
           bool((out_def != x).any(dim=1).all()))

    # Hook-site entry point: 1-arg, matching the read-site call hook(x).
    out_run = sae.run(x)
    report_noise("run(x) matches forward", out_run, out3)


# ──────────────────────────────────────────────────────────────────────────────
# 5. CUDA graph capture / replay
# ──────────────────────────────────────────────────────────────────────────────

def test_cuda_graph():
    print("\n[5] CUDA graph capture / replay")
    d_model, d_sae, max_tokens, n_rows = 256, 2048, 256, 192

    sae = SparseAutoEncoder(d_model, d_sae, max_tokens,
                            dtype=torch.float16, device=DEV)
    w = make_weights(d_model, d_sae, torch.float16)
    sae.load_weights(*w)

    x  = torch.randn(n_rows, d_model, device=DEV, dtype=torch.float16)
    vi = torch.zeros(max_tokens, dtype=torch.int32, device=DEV)
    vi[:n_rows:3] = 1
    sae.load_vec_indices(vi)

    eager = sae(x).clone()

    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            sae(x)
    torch.cuda.current_stream().wait_stream(s)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_out = sae(x)
    graph.replay()
    torch.cuda.synchronize()

    report_noise("replay reproduces eager result", graph_out, eager)

    # New inputs written into the captured addresses; weights hot-swapped; gate
    # changed — all without recapture.
    x.copy_(torch.randn_like(x))
    vi.zero_()
    vi[1:n_rows:2] = 1
    sae.load_vec_indices(vi)
    w2 = make_weights(d_model, d_sae, torch.float16)
    sae.load_weights(*w2)

    graph.replay()
    torch.cuda.synchronize()
    replayed = graph_out.clone()

    ref, _ = torch_reference(x, *w2, vi)
    report("replay picks up new inputs / weights / gate",
           rel_err(replayed, ref) < 3e-3,
           f"rel L2 err = {rel_err(replayed, ref):.3e}")


# ──────────────────────────────────────────────────────────────────────────────
# 6. checkpoint loading
# ──────────────────────────────────────────────────────────────────────────────

def test_loader():
    print("\n[6] sae_loader")
    from safetensors.torch import save_file
    import numpy as np

    d_model, d_sae = 64, 256

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        # ── SAELens directory: W_enc (d_in, d_sae), W_dec (d_sae, d_in) ──
        sl = tmp / "saelens"
        sl.mkdir()
        w_enc_disk = torch.randn(d_model, d_sae)
        w_dec_disk = torch.randn(d_sae, d_model)
        b_enc_disk = torch.randn(d_sae)
        b_dec_disk = torch.randn(d_model)
        save_file({"W_enc": w_enc_disk, "b_enc": b_enc_disk,
                   "W_dec": w_dec_disk, "b_dec": b_dec_disk},
                  str(sl / "sae_weights.safetensors"))
        (sl / "cfg.json").write_text(json.dumps(
            {"d_in": d_model, "d_sae": d_sae, "architecture": "standard",
             "activation_fn_str": "relu", "normalize_activations": "none"}))

        w = load_sae(sl, d_model=d_model)
        report("saelens: dims", w.d_model == d_model and w.d_sae == d_sae,
               f"d_model={w.d_model}, d_sae={w.d_sae}, act={w.activation!r}")
        report("saelens: W_enc transposed to (d_sae, d_model)",
               torch.equal(w.w_enc, w_enc_disk.T.contiguous()))
        report("saelens: W_dec transposed to (d_model, d_sae)",
               torch.equal(w.w_dec, w_dec_disk.T.contiguous()))
        report("saelens: relu has no threshold", w.threshold is None)

        # d_in mismatch must be caught at load, not later.
        try:
            load_sae(sl, d_model=d_model + 1)
            report("saelens: wrong d_model rejected", False)
        except ValueError:
            report("saelens: wrong d_model rejected", True)

        # normalize_activations must be refused, not silently ignored.
        (sl / "cfg.json").write_text(json.dumps(
            {"d_in": d_model, "d_sae": d_sae, "architecture": "standard",
             "activation_fn_str": "relu",
             "normalize_activations": "expected_average_only_in"}))
        try:
            load_saelens(sl, d_model=d_model)
            report("saelens: normalize_activations refused", False)
        except ValueError as e:
            report("saelens: normalize_activations refused",
                   "normalize_activations" in str(e))

        # ── Gemma Scope npz: W_enc (d_model, d_sae), W_dec (d_sae, d_model) ──
        npz = tmp / "params.npz"
        np.savez(npz,
                 W_enc=np.random.randn(d_model, d_sae).astype(np.float32),
                 b_enc=np.random.randn(d_sae).astype(np.float32),
                 W_dec=np.random.randn(d_sae, d_model).astype(np.float32),
                 b_dec=np.random.randn(d_model).astype(np.float32),
                 threshold=np.abs(np.random.randn(d_sae)).astype(np.float32))

        g = load_sae(npz, d_model=d_model)
        report("gemma scope: detected as jumprelu",
               g.activation == "jumprelu" and g.threshold is not None,
               f"d_model={g.d_model}, d_sae={g.d_sae}")
        report("gemma scope: shapes in module layout",
               g.w_enc.shape == (d_sae, d_model)
               and g.w_dec.shape == (d_model, d_sae))

    # ── loaded weights drive the module end to end ──
    stub = build_stub_sae(d_model, d_sae, activation="jumprelu", seed=7)
    sae  = SparseAutoEncoder(stub.d_model, stub.d_sae, max_tokens=64,
                             activation=stub.activation,
                             dtype=torch.float16, device=DEV)
    sae.load_weights(*(t.to(DEV) if t is not None else None
                       for t in stub.tensors))
    x   = torch.randn(64, d_model, device=DEV, dtype=torch.float16)
    out = sae(x)
    w_gpu = tuple(t.to(DEV, torch.float16) if t is not None else None
                  for t in stub.tensors)
    ref, z = torch_reference(x, *w_gpu, sae.vec_indices, activation="jumprelu")
    report("stub weights drive the module", rel_err(out, ref) < 3e-3,
           f"sparsity {(z != 0).float().mean().item():.1%}, "
           f"rel L2 err = {rel_err(out, ref):.3e}")


# ──────────────────────────────────────────────────────────────────────────────
# 7. production-scale smoke test + timing
# ──────────────────────────────────────────────────────────────────────────────

def test_large_scale():
    print("\n[7] production scale: d_model=4096, d_sae=65536, max_tokens=2048")
    d_model, d_sae, max_tokens = 4096, 65536, 2048

    sae = SparseAutoEncoder(d_model, d_sae, max_tokens,
                            dtype=torch.float16, device=DEV)
    w = make_weights(d_model, d_sae, torch.float16)
    sae.load_weights(*w)
    print(f"       weights: {2 * d_model * d_sae * 2 / 2**30:.2f} GiB, "
          f"z buffer: {max_tokens * d_sae * 2 / 2**20:.0f} MiB, "
          f"output buffer: {max_tokens * d_model * 2 / 2**20:.0f} MiB")
    print("       note: cost tracks batch size, not gate count — the 8-gated "
          "row below should time the same as all-gated")

    for n_rows, n_gated, label in ((1, 1, "decode, 1 token"),
                                   (2048, 2048, "prefill, all gated"),
                                   (2048, 8, "prefill, 8 gated")):
        x  = torch.randn(n_rows, d_model, device=DEV, dtype=torch.float16)
        vi = torch.zeros(max_tokens, dtype=torch.int32, device=DEV)
        vi[:n_gated] = 1
        sae.load_vec_indices(vi)

        out = sae(x)
        ref, _ = torch_reference(x, *w, vi)
        err = rel_err(out, ref)

        for _ in range(3):
            sae(x)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(10):
            sae(x)
        torch.cuda.synchronize()
        ms = (time.perf_counter() - t0) * 100

        report(f"{label:<22}", err < 3e-3, f"{ms:7.2f} ms   rel L2 err = {err:.3e}")


if __name__ == "__main__":
    assert torch.cuda.is_available(), "CUDA required"
    print(f"device: {torch.cuda.get_device_name(0)}")
    test_numerics_fp32()
    test_numerics_fp16()
    test_jumprelu()
    test_gating()
    test_cuda_graph()
    test_loader()
    test_large_scale()
    print("\nAll checks passed.")
