# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""The SteeringVectorDotSubtractNormalized module must produce the same
result as the free function subtract_refusal_projection it wraps.

Run with:
    pytest vllm/activations_extractor/test_subtract_refusal_projection.py -v
or as a script.
"""

import pytest
import torch

from vllm.activations_extractor.write_activations import (
    SteeringVectorDotSubtractNormalized,
    subtract_refusal_projection,
)

HIDDEN_SIZE = 4096
TOLERANCE = 1e-2  # float16 limited precision


def _run_module(x: torch.Tensor, r_normalized: torch.Tensor) -> torch.Tensor:
    """Run SteeringVectorDotSubtractNormalized on all rows of x."""
    n_rows = x.shape[0]
    mod = SteeringVectorDotSubtractNormalized(
        hidden_size=HIDDEN_SIZE,
        max_tokens=n_rows,
        steering_vector=r_normalized.clone(),
        vec_indices=torch.ones(n_rows, dtype=torch.int32, device=x.device),
        dtype=x.dtype,
        device=x.device,
    )
    unused_n = torch.zeros(1, dtype=torch.int32, device=x.device)
    return mod(x, mod.r, unused_n)


@pytest.mark.parametrize("n_rows", [1, 8, 64, 512])
def test_equivalence(n_rows: int, seed: int = 42):
    torch.manual_seed(seed)
    device = "cuda"
    dtype = torch.float16

    x_ref = torch.randn(n_rows, HIDDEN_SIZE, device=device, dtype=dtype)
    x_mod = x_ref.clone()
    r = torch.randn(HIDDEN_SIZE, device=device, dtype=dtype)
    r_normalized = r / r.norm()
    gate = torch.ones(n_rows, dtype=torch.int32, device=device)

    subtract_refusal_projection(x_ref, r, gate)
    _run_module(x_mod, r_normalized)

    assert torch.allclose(x_ref, x_mod, atol=TOLERANCE), (
        f"n_rows={n_rows}: max diff = {(x_ref - x_mod).abs().max().item():.6f}"
    )
    print(f"PASS equivalence n_rows={n_rows}")


if __name__ == "__main__":
    for n in [1, 8, 64, 512]:
        test_equivalence(n)
    print("\nAll tests passed.")
