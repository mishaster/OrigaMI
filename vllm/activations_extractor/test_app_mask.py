# SPDX-License-Identifier: Apache-2.0
"""Per-request app selection: every gated op honours its bit of the packed
app_mask, and stays byte-for-byte ungated until set_app_bit is called.

Run on a GPU:  pytest vllm/activations_extractor/test_app_mask.py -v
"""
import pytest
import torch

import vllm.distributed
from vllm.activations_extractor.moe_router_steering import MoERouterLogitSteerer
from vllm.activations_extractor.write_activations import (
    ITIHeadSparseAdder,
    SteeringLinear,
    SteeringVectorAdder,
    SteeringVectorDotSubtractNormalized,
    SteeringVectorScaledAdder,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

DEV = "cuda"
N_ROWS = 64          # rows in x (also the ops' max_tokens, so grid == rows)
HIDDEN = 256
DTYPE = torch.float16


def bit_word(bit: int) -> int:
    """int64 value of a single set bit (bit 63 is the sign bit)."""
    shift = bit % 64
    return (1 << shift) - ((1 << 64) if shift == 63 else 0)


def even_rows_mask(bit: int) -> torch.Tensor:
    """(N_ROWS, 2) int64 mask with `bit` set on even rows only."""
    mask = torch.zeros((N_ROWS, 2), dtype=torch.int64, device=DEV)
    mask[::2, bit // 64] = bit_word(bit)
    return mask


# ── op factories: each returns (op, run(x)) where run acts in place on x ────

def make_scaled_adder():
    r = torch.randn(HIDDEN, dtype=DTYPE, device=DEV)
    op = SteeringVectorScaledAdder(r=r, coeff=0.5, max_tokens=N_ROWS)
    return op, lambda x: op(x)


def make_dot_subtract():
    vec = torch.randn(HIDDEN, dtype=DTYPE, device=DEV)
    gate = torch.ones(N_ROWS, dtype=torch.int32, device=DEV)
    op = SteeringVectorDotSubtractNormalized(
        hidden_size=HIDDEN, max_tokens=N_ROWS, steering_vector=vec,
        vec_indices=gate, dtype=DTYPE, device=DEV)
    n = torch.tensor([N_ROWS], dtype=torch.int32, device=DEV)
    return op, lambda x: op.run(x, vec, n)


def make_vector_adder():
    max_vecs = 3
    r = torch.randn(max_vecs, HIDDEN, dtype=DTYPE, device=DEV)
    scales = torch.full((N_ROWS, max_vecs), 0.25, dtype=DTYPE, device=DEV)
    vi = torch.arange(max_vecs, dtype=torch.int32, device=DEV).repeat(N_ROWS, 1)
    nv = torch.full((N_ROWS,), max_vecs, dtype=torch.int32, device=DEV)
    op = SteeringVectorAdder(r, scales, vi, nv)
    op.input_map.fill_(1)                      # the op's own gate: every row
    n = torch.tensor([N_ROWS], dtype=torch.int32, device=DEV)
    return op, lambda x: op(x, n)


def make_linear():
    W = torch.randn(HIDDEN, HIDDEN, dtype=DTYPE, device=DEV) * 0.05
    b = torch.randn(HIDDEN, dtype=DTYPE, device=DEV)
    gate = torch.ones(N_ROWS, dtype=torch.int32, device=DEV)
    op = SteeringLinear(W=W, b=b, vec_indices=gate, max_tokens=N_ROWS)
    op.n_valid_buf.fill_(N_ROWS)
    op.token_indices.copy_(torch.arange(N_ROWS, dtype=torch.int32, device=DEV))
    return op, lambda x: op(x)


def make_iti(monkeypatch):
    monkeypatch.setattr(vllm.distributed, "get_tensor_model_parallel_rank", lambda: 0)
    monkeypatch.setattr(vllm.distributed, "get_tensor_model_parallel_world_size", lambda: 1)
    head_dim, n_heads = 32, HIDDEN // 32
    artifact = {0: {"head_ids": torch.tensor([1, 5]),
                    "dirs": torch.randn(2, head_dim)}}
    op = ITIHeadSparseAdder(artifact, num_heads_total=n_heads, head_dim=head_dim,
                            alpha=4.0, dtype=DTYPE, device=DEV)
    return op, lambda x: op.run(x, 0)


def make_moe():
    n_exp = 8
    weights = torch.tensor([1, 0, 0, -1, 1, 0, 0, 0], dtype=torch.int32, device=DEV)
    gate = torch.ones(N_ROWS, dtype=torch.int32, device=DEV)
    op = MoERouterLogitSteerer(num_experts=n_exp, max_tokens=N_ROWS,
                               weights=weights, input_map=gate, device=DEV)
    n = torch.tensor([N_ROWS], dtype=torch.int32, device=DEV)
    return op, lambda x: op(x, n)


FACTORIES = {
    "scaled_adder": make_scaled_adder,
    "dot_subtract": make_dot_subtract,
    "vector_adder": make_vector_adder,
    "linear": make_linear,
    "iti": make_iti,
    "moe": make_moe,
}


def build(name, monkeypatch):
    f = FACTORIES[name]
    return f(monkeypatch) if name == "iti" else f()


def fresh_x(name):
    width = 8 if name == "moe" else HIDDEN
    torch.manual_seed(0)
    return torch.randn(N_ROWS, width, dtype=DTYPE, device=DEV)


@pytest.mark.parametrize("name", list(FACTORIES))
def test_ungated_default_touches_every_row(name, monkeypatch):
    op, run = build(name, monkeypatch)
    x = fresh_x(name)
    x0 = x.clone()
    run(x)
    changed = (x != x0).any(dim=1)
    assert changed.all(), "without set_app_bit every row must be steered"


@pytest.mark.parametrize("name", list(FACTORIES))
@pytest.mark.parametrize("bit", [0, 63, 70])
def test_bit_gates_rows(name, bit, monkeypatch):
    op, run = build(name, monkeypatch)
    x = fresh_x(name)
    x0 = x.clone()
    ref = x.clone()
    run(ref)                                    # ungated reference

    op.set_app_bit(bit, even_rows_mask(bit))
    run(x)
    torch.testing.assert_close(x[::2], ref[::2], rtol=0, atol=0)
    torch.testing.assert_close(x[1::2], x0[1::2], rtol=0, atol=0)


@pytest.mark.parametrize("name", list(FACTORIES))
def test_all_ones_mask_matches_ungated(name, monkeypatch):
    op, run = build(name, monkeypatch)
    x = fresh_x(name)
    ref = x.clone()
    run(ref)
    op.set_app_bit(5, torch.full((N_ROWS, 2), -1, dtype=torch.int64, device=DEV))
    run(x)
    torch.testing.assert_close(x, ref, rtol=0, atol=0)


@pytest.mark.parametrize("name", list(FACTORIES))
def test_zero_mask_leaves_x_untouched(name, monkeypatch):
    op, run = build(name, monkeypatch)
    x = fresh_x(name)
    x0 = x.clone()
    op.set_app_bit(5, torch.zeros((N_ROWS, 2), dtype=torch.int64, device=DEV))
    run(x)
    torch.testing.assert_close(x, x0, rtol=0, atol=0)
