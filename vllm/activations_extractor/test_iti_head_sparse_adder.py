# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""
Tests for ITIHeadSparseAdder and iti_head_add_kernel in write_activations.py.

Scope is the kernel. Serving already works and nsys confirms the kernel runs in
the graph; what these tests establish is that it computes the right values.

Every test uses the configuration the op is actually constructed with in
gpu_model_runner.py (the applied `iti` app), so the tests cannot drift from what
is served.

Run with:
    pytest vllm/activations_extractor/test_iti_head_sparse_adder.py -v
"""

import contextlib

import pytest
import torch

import vllm.distributed
from vllm.activations_extractor.applications.iti_app.directions import (
    build_stub_iti_artifact,
)
from vllm.activations_extractor.write_activations import ITIHeadSparseAdder

# ── production configuration (gpu_model_runner.py, `xmix:begin iti runner_setup`)
NUM_HEADS = 32          # model_config.hf_config.num_attention_heads
HEAD_DIM = 128          # model_config.get_head_size()
ALPHA = 15.0
SEED = 42
N_HEADS_SELECTED = 48
NUM_LAYERS = 32
DTYPE = torch.bfloat16  # model_config.dtype for Llama-3.1-8B-Instruct

HIDDEN = NUM_HEADS * HEAD_DIM   # 4096 — the TP=1 local width

ARTIFACT = build_stub_iti_artifact(
    num_layers=NUM_LAYERS,
    num_heads_total=NUM_HEADS,
    head_dim=HEAD_DIM,
    num_heads_to_intervene=N_HEADS_SELECTED,
    seed=SEED,
)

STEERED_LAYERS = sorted(ARTIFACT.keys())


# ── helpers ───────────────────────────────────────────────────────────────────

@contextlib.contextmanager
def tp(rank: int, size: int, monkeypatch):
    """Pretend to be rank `rank` of a `size`-way tensor-parallel group.

    ITIHeadSparseAdder.__init__ imports the parallel-state helpers *inside* the
    function, so patching the attributes on vllm.distributed takes effect at
    call time. This also avoids needing an initialised process group.
    """
    monkeypatch.setattr(vllm.distributed,
                        "get_tensor_model_parallel_rank", lambda: rank)
    monkeypatch.setattr(vllm.distributed,
                        "get_tensor_model_parallel_world_size", lambda: size)
    yield


def make_adder(monkeypatch, rank: int = 0, size: int = 1,
               alpha: float = ALPHA) -> ITIHeadSparseAdder:
    with tp(rank, size, monkeypatch):
        return ITIHeadSparseAdder(
            artifact=ARTIFACT,
            num_heads_total=NUM_HEADS,
            head_dim=HEAD_DIM,
            alpha=alpha,
            dtype=DTYPE,
            device="cuda",
        )


def reference_iti(x: torch.Tensor, layer_idx: int, alpha: float = ALPHA,
                  lo: int = 0) -> torch.Tensor:
    """Dense pure-torch ITI update.

    Accumulated in fp32 from upcast inputs, then cast back, so that kernel error
    is not confounded with rounding of the reference itself. `lo` is the first
    global head this shard owns; columns are relative to it.
    """
    entry = ARTIFACT[layer_idx]
    out = x.float().clone()
    hi = lo + x.shape[-1] // HEAD_DIM
    for head, direction in zip(entry["head_ids"].tolist(), entry["dirs"]):
        if not lo <= head < hi:
            continue
        col = (head - lo) * HEAD_DIM
        # Match the kernel's operand precision: the direction is stored in the
        # activation dtype, so upcast the *stored* value, not the fp32 original.
        d = direction.to(DTYPE).float().cuda()
        out[:, col:col + HEAD_DIM] += alpha * d
    return out.to(x.dtype)


def random_activation(n_rows: int, width: int = HIDDEN) -> torch.Tensor:
    return torch.randn(n_rows, width, device="cuda", dtype=DTYPE)


def untouched_columns(layer_idx: int, lo: int = 0, width: int = HIDDEN):
    """Boolean column mask of everything this layer must not modify."""
    mask = torch.ones(width, dtype=torch.bool, device="cuda")
    hi = lo + width // HEAD_DIM
    for head in ARTIFACT[layer_idx]["head_ids"].tolist():
        if lo <= head < hi:
            col = (head - lo) * HEAD_DIM
            mask[col:col + HEAD_DIM] = False
    return mask


# ── kernel correctness ────────────────────────────────────────────────────────

class TestKernelCorrectness:

    @pytest.mark.parametrize("n_rows", [1, 17, 256])
    def test_matches_reference_every_layer(self, monkeypatch, n_rows):
        """The steered layers are the ones the artifact selects; check them all
        rather than a sampled few — the head sets differ per layer."""
        torch.manual_seed(0)
        iti = make_adder(monkeypatch)

        for layer in STEERED_LAYERS:
            x = random_activation(n_rows)
            expected = reference_iti(x, layer)
            iti.run(x, layer)
            torch.testing.assert_close(
                x, expected,
                msg=lambda m, l=layer: f"layer {l}, n_rows={n_rows}: {m}")

    def test_unselected_heads_bitwise_untouched(self, monkeypatch):
        """Head sparsity is the claim that justifies hooking pre-o_proj at all:
        everything outside the selected heads must be untouched exactly, not
        approximately."""
        torch.manual_seed(0)
        iti = make_adder(monkeypatch)

        for layer in STEERED_LAYERS:
            x = random_activation(64)
            before = x.clone()
            iti.run(x, layer)

            keep = untouched_columns(layer)
            assert torch.equal(x[:, keep], before[:, keep]), \
                f"layer {layer} modified columns outside its selected heads"
            # and it did change something, or the test above is vacuous
            assert not torch.equal(x[:, ~keep], before[:, ~keep])

# ── batch padding ─────────────────────────────────────────────────────────────

class TestPadding:

    def test_padding_rows_cannot_affect_real_rows(self, monkeypatch):
        """vLLM pads a batch up to the captured CUDA-graph size, so the kernel
        steers padding rows too. That costs work but must not change the real
        tokens' results."""
        torch.manual_seed(0)
        iti = make_adder(monkeypatch)
        layer = STEERED_LAYERS[0]

        n_real, n_padded = 13, 64
        x_padded = random_activation(n_padded)
        x_real = x_padded[:n_real].clone()

        iti.run(x_padded, layer)
        iti.run(x_real, layer)

        assert torch.equal(x_padded[:n_real], x_real)


# ── CUDA graph ────────────────────────────────────────────────────────────────

class TestCudaGraph:

    @staticmethod
    def _capture(iti, x, layer):
        """Warm up on a side stream, then capture. Returns the graph."""
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                iti.run(x, layer)
        torch.cuda.current_stream().wait_stream(s)

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            iti.run(x, layer)
        return g

    def test_replay_matches_eager(self, monkeypatch):
        torch.manual_seed(0)
        iti = make_adder(monkeypatch)
        layer = STEERED_LAYERS[0]

        fresh = random_activation(32)
        expected = reference_iti(fresh, layer)

        x = fresh.clone()
        g = self._capture(iti, x, layer)

        x.copy_(fresh)
        g.replay()
        torch.cuda.synchronize()

        torch.testing.assert_close(x, expected)

    def test_load_alpha_takes_effect_after_capture(self, monkeypatch):
        """alpha is a (1,) tensor precisely so the kernel dereferences it at
        replay. Were it a Python float it would be baked in at capture and this
        test would keep seeing ALPHA — the toggle would silently do nothing."""
        torch.manual_seed(0)
        iti = make_adder(monkeypatch)
        layer = STEERED_LAYERS[0]

        fresh = random_activation(32)
        x = fresh.clone()
        g = self._capture(iti, x, layer)

        # 0.0 disables the intervention entirely, inside the captured graph.
        iti.load_alpha(0.0)
        x.copy_(fresh)
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(x, fresh), \
            "load_alpha(0.0) did not disable the intervention on replay"

        # any other value scales correctly
        iti.load_alpha(7.5)
        x.copy_(fresh)
        g.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(x, reference_iti(fresh, layer, alpha=7.5))

        # and it is restorable
        iti.load_alpha(ALPHA)
        x.copy_(fresh)
        g.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(x, reference_iti(fresh, layer))


# ── tensor parallelism ────────────────────────────────────────────────────────

class TestTensorParallel:

    @pytest.mark.parametrize("tp_size", [2, 4])
    def test_shards_reassemble_to_single_rank_result(self, monkeypatch, tp_size):
        """Under TP the pre-o_proj tensor is head-sharded, so each rank sees a
        HIDDEN/tp_size-wide slice and owns a contiguous block of global heads.
        Steering every shard and concatenating must equal the TP=1 result."""
        torch.manual_seed(0)
        width = HIDDEN // tp_size

        for layer in STEERED_LAYERS:
            x_full = random_activation(32)
            expected = x_full.clone()
            make_adder(monkeypatch).run(expected, layer)

            shards = []
            for rank in range(tp_size):
                shard = x_full[:, rank * width:(rank + 1) * width].clone()
                iti = make_adder(monkeypatch, rank=rank, size=tp_size)
                if iti.steers_layer(layer):
                    iti.run(shard, layer)
                shards.append(shard)

            assert torch.equal(torch.cat(shards, dim=-1), expected), \
                f"layer {layer} differs between tp={tp_size} shards and tp=1"

    @pytest.mark.parametrize("tp_size", [2, 4])
    def test_steers_layer_matches_local_ownership(self, monkeypatch, tp_size):
        """steers_layer() is what the generated install loop consults, so it must
        agree with which heads a rank actually owns. At tp=4 some (layer, rank)
        pairs own nothing — that is the case the install-time guard exists for,
        since a Triton grid dimension of 0 is illegal."""
        heads_per_rank = NUM_HEADS // tp_size
        saw_empty = False

        for rank in range(tp_size):
            iti = make_adder(monkeypatch, rank=rank, size=tp_size)
            lo, hi = rank * heads_per_rank, (rank + 1) * heads_per_rank
            for layer in STEERED_LAYERS:
                heads = ARTIFACT[layer]["head_ids"]
                owns = int(((heads >= lo) & (heads < hi)).sum())
                assert iti.steers_layer(layer) == (owns > 0), \
                    f"rank {rank}/{tp_size}, layer {layer}: owns {owns} heads"
                saw_empty |= owns == 0

        if tp_size == 4:
            assert saw_empty, \
                "expected some rank to own no heads for some layer at tp=4"

    def test_unowned_layer_is_a_no_op(self, monkeypatch):
        """A rank with no local heads for a layer must leave it bitwise alone."""
        torch.manual_seed(0)
        tp_size = 4
        width = HIDDEN // tp_size

        for rank in range(tp_size):
            iti = make_adder(monkeypatch, rank=rank, size=tp_size)
            for layer in STEERED_LAYERS:
                if iti.steers_layer(layer):
                    continue
                x = random_activation(8, width)
                before = x.clone()
                iti.run(x, layer)
                assert torch.equal(x, before)
