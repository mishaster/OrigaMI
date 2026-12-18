# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""
Tests for SteeringVectorDotSubtractNormalized (dot_product_kernel +
subtract_projection_kernel via subtract_refusal_projection) in
write_activations.py.

Current API: the op is constructed with its steering vector and a shared
``vec_indices`` gate buffer; rows of x are selected by ``vec_indices[row]``
directly (no token_indices / n_valid indirection), and ``r`` is normalised at
run time, so ``load_vector`` stores the raw vector.

Run with:
    pytest vllm/activations_extractor/test_steering_dot_subtract.py -v
"""

import pytest
import torch

from vllm.activations_extractor.write_activations import (
    SteeringVectorDotSubtractNormalized,
)


# ── helpers ───────────────────────────────────────────────────────────────────

def make_subtractor(
    hidden_size: int = 64,
    max_tokens:  int = 16,
    dtype:       torch.dtype = torch.float32,
) -> SteeringVectorDotSubtractNormalized:
    return SteeringVectorDotSubtractNormalized(
        hidden_size=hidden_size,
        max_tokens=max_tokens,
        # (1, hidden): load_vector asserts the loaded shape matches this.
        steering_vector=torch.zeros(1, hidden_size, dtype=dtype, device="cuda"),
        vec_indices=torch.ones(max_tokens, dtype=torch.int32, device="cuda"),
        dtype=dtype,
        device="cuda",
    )


def set_vec_indices(sub: SteeringVectorDotSubtractNormalized,
                    vi: torch.Tensor) -> None:
    """Per-row gate: vec_indices[row] != 0 steers row `row` of x."""
    sub.vec_indices.copy_(vi)


_UNUSED_N = None


def run(sub: SteeringVectorDotSubtractNormalized, x: torch.Tensor) -> torch.Tensor:
    """run(x, r, steered_tokens_num): the trailing runner args are ignored by
    the active path, which reads self.r and self.vec_indices."""
    global _UNUSED_N
    if _UNUSED_N is None:
        _UNUSED_N = torch.zeros(1, dtype=torch.int32, device="cuda")
    return sub.run(x, sub.r, _UNUSED_N)


def reference_subtract_projection(
    x:             torch.Tensor,   # (n_rows, hidden_size)
    r_raw:         torch.Tensor,   # (1, hidden_size) — unnormalised
    vec_indices:   torch.Tensor,   # (n_rows,) int32
) -> torch.Tensor:
    """Pure PyTorch reference: normalise r, then subtract projection per gated row."""
    x      = x.clone().float()
    r_norm = r_raw.float().flatten()
    r_norm = r_norm / r_norm.norm()

    for row in range(x.shape[0]):
        if vec_indices[row].item() == 0:
            continue
        dot    = (x[row] * r_norm).sum()
        x[row] = x[row] - dot * r_norm

    return x


# ── kernel correctness ────────────────────────────────────────────────────────

class TestKernelCorrectness:

    @pytest.mark.parametrize("n_tokens,hidden_size", [
        (1,   64),
        (4,   64),
        (8,   512),
        (16,  4096),
        (8,   100),    # non-power-of-2 hidden
    ])
    def test_matches_pytorch_reference(self, n_tokens, hidden_size):
        torch.manual_seed(0)
        sub = make_subtractor(hidden_size=hidden_size, max_tokens=n_tokens)

        r_raw = torch.randn(1, hidden_size, device="cuda", dtype=torch.float32)
        x     = torch.randn(n_tokens, hidden_size, device="cuda", dtype=torch.float32)

        sub.load_vector(r_raw)
        vi = torch.ones(n_tokens, dtype=torch.int32, device="cuda")
        set_vec_indices(sub, vi)

        x_ref = reference_subtract_projection(x, r_raw, vi)
        run(sub, x)

        torch.testing.assert_close(x.float(), x_ref.float(), atol=1e-4, rtol=1e-4,
            msg=f"Mismatch for n_tokens={n_tokens}, hidden={hidden_size}")

    def test_projection_removed(self):
        """After subtraction, dot(x_result, r_norm) must be ~0 for each steered token."""
        hidden, n_tok = 64, 8
        sub = make_subtractor(hidden_size=hidden, max_tokens=n_tok)

        r_raw = torch.randn(1, hidden, device="cuda", dtype=torch.float32)
        x     = torch.randn(n_tok, hidden, device="cuda", dtype=torch.float32)

        sub.load_vector(r_raw)
        run(sub, x)

        r_norm = (r_raw / r_raw.norm()).flatten()
        residual_dots = (x.float() @ r_norm).abs()
        assert residual_dots.max().item() < 1e-4, \
            f"Projection not fully removed; max residual dot = {residual_dots.max().item()}"

    def test_x_norm_does_not_increase(self):
        """Subtracting a projection should never increase the norm of a token."""
        hidden, n_tok = 64, 16
        sub = make_subtractor(hidden_size=hidden, max_tokens=n_tok)

        r_raw = torch.randn(1, hidden, device="cuda", dtype=torch.float32)
        x     = torch.randn(n_tok, hidden, device="cuda", dtype=torch.float32)
        norms_before = x.norm(dim=-1).clone()

        sub.load_vector(r_raw)
        run(sub, x)

        norms_after = x.norm(dim=-1)
        assert (norms_after <= norms_before + 1e-5).all(), \
            "Projection subtraction increased a token's norm"


# ── normalisation ─────────────────────────────────────────────────────────────

class TestNormalisation:

    def test_unnormalised_r_gives_same_result_as_normalised(self):
        """r is normalised at run time; passing 2*r must give the same result as r."""
        hidden, n_tok = 64, 4
        torch.manual_seed(1)

        r_unit = torch.randn(1, hidden, device="cuda", dtype=torch.float32)
        r_unit = r_unit / r_unit.norm()
        x_orig = torch.randn(n_tok, hidden, device="cuda", dtype=torch.float32)

        # Run with unit r
        sub_a = make_subtractor(hidden_size=hidden, max_tokens=n_tok)
        sub_a.load_vector(r_unit.clone())
        x_a = x_orig.clone()
        run(sub_a, x_a)

        # Run with 2 * r — the run-time normalisation must cancel the scale
        sub_b = make_subtractor(hidden_size=hidden, max_tokens=n_tok)
        sub_b.load_vector(r_unit.clone() * 2.0)
        x_b = x_orig.clone()
        run(sub_b, x_b)

        torch.testing.assert_close(x_a, x_b, atol=1e-5, rtol=1e-5,
            msg="scaling r changed the result: run-time normalisation is broken")

    def test_load_vector_stores_raw_vector(self):
        """load_vector stores r as given (normalisation happens at run time),
        and never changes the parameter's address (CUDA-graph stability)."""
        hidden = 64
        sub = make_subtractor(hidden_size=hidden, max_tokens=4)
        addr_before = sub.r.data_ptr()
        r_raw = torch.randn(1, hidden, device="cuda", dtype=torch.float32) * 5.0
        sub.load_vector(r_raw)
        assert sub.r.data_ptr() == addr_before, "load_vector reallocated r"
        torch.testing.assert_close(sub.r, r_raw, atol=0, rtol=0)


# ── vec_indices gating ────────────────────────────────────────────────────────

class TestVecIndicesGating:

    def test_zero_flag_skips_token(self):
        """vec_indices=0 for a token must leave that row unchanged."""
        hidden, n_tok = 64, 4
        sub = make_subtractor(hidden_size=hidden, max_tokens=n_tok)

        sub.load_vector(torch.randn(1, hidden, device="cuda", dtype=torch.float32))
        set_vec_indices(sub, torch.zeros(n_tok, dtype=torch.int32, device="cuda"))

        x        = torch.randn(n_tok, hidden, device="cuda", dtype=torch.float32)
        x_before = x.clone()
        run(sub, x)

        torch.testing.assert_close(x, x_before,
            msg="Tokens with vec_indices=0 must not be modified")

    def test_nonzero_flag_steers_token(self):
        """vec_indices=1 for a token must modify that row."""
        hidden, n_tok = 64, 4
        sub = make_subtractor(hidden_size=hidden, max_tokens=n_tok)

        r_raw = torch.randn(1, hidden, device="cuda", dtype=torch.float32)
        x     = torch.randn(n_tok, hidden, device="cuda", dtype=torch.float32)
        x_before = x.clone()

        sub.load_vector(r_raw)
        set_vec_indices(sub, torch.ones(n_tok, dtype=torch.int32, device="cuda"))
        run(sub, x)

        assert not torch.allclose(x, x_before), \
            "Tokens with vec_indices=1 were not modified"

    def test_mixed_flags_steers_only_marked_tokens(self):
        """Only rows where vec_indices != 0 should be modified."""
        hidden, n_tok = 64, 6
        sub = make_subtractor(hidden_size=hidden, max_tokens=n_tok)

        r_raw = torch.randn(1, hidden, device="cuda", dtype=torch.float32)
        # Alternate: steer rows 0, 2, 4 — skip rows 1, 3, 5
        vi = torch.tensor([1, 0, 1, 0, 1, 0], dtype=torch.int32, device="cuda")
        steer_rows = [0, 2, 4]
        skip_rows  = [1, 3, 5]

        sub.load_vector(r_raw)
        set_vec_indices(sub, vi)

        x        = torch.randn(n_tok, hidden, device="cuda", dtype=torch.float32)
        x_before = x.clone()
        x_ref    = reference_subtract_projection(x, r_raw, vi)
        run(sub, x)

        for row in skip_rows:
            torch.testing.assert_close(x[row], x_before[row],
                msg=f"Row {row} has vec_indices=0 but was modified")

        for row in steer_rows:
            torch.testing.assert_close(x[row].float(), x_ref[row].float(),
                atol=1e-4, rtol=1e-4,
                msg=f"Row {row} has vec_indices=1 but result is incorrect")

    def test_vec_indices_nonzero_value_does_not_matter(self):
        """Any nonzero value in vec_indices (1, 5, 255) should steer identically."""
        hidden, n_tok = 64, 4
        torch.manual_seed(3)
        r_raw  = torch.randn(1, hidden, device="cuda", dtype=torch.float32)
        x_orig = torch.randn(n_tok, hidden, device="cuda", dtype=torch.float32)

        results = []
        for flag_value in [1, 5, 255]:
            vi  = torch.full((n_tok,), flag_value, dtype=torch.int32, device="cuda")
            sub = make_subtractor(hidden_size=hidden, max_tokens=n_tok)
            sub.load_vector(r_raw.clone())
            set_vec_indices(sub, vi)
            x = x_orig.clone()
            run(sub, x)
            results.append(x.clone())

        torch.testing.assert_close(results[0], results[1], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(results[0], results[2], atol=1e-5, rtol=1e-5)
