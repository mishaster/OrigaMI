# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Readers for released SAE checkpoints, normalised to SparseAutoEncoder's layout.

Two on-disk formats are supported:

  SAELens directory      cfg.json + sae_weights.safetensors
                         W_enc (d_in, d_sae), W_dec (d_sae, d_in)
  Gemma Scope .npz       params.npz (or the file itself)
                         W_enc (d_model, d_sae), W_dec (d_sae, d_model),
                         threshold (d_sae,)  — always JumpReLU

Both store W_enc as (d_in, d_sae), i.e. the transpose of the torch.nn.Linear
layout SparseAutoEncoder expects, so every path here transposes on the way in.
Tensors are returned contiguous and on CPU; SparseAutoEncoder.load_weights
casts and copies them to the GPU buffers.

    w = load_sae("path/to/sae", d_model=4096)
    sae = SparseAutoEncoder(w.d_model, w.d_sae, max_tokens=2048,
                            activation=w.activation, dtype=..., device=...)
    sae.load_weights(*w.tensors)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import torch


@dataclass(frozen=True)
class SAEWeights:
    """SAE parameters in SparseAutoEncoder's layout.

    w_enc:     (d_sae, d_model)
    b_enc:     (d_sae,)
    w_dec:     (d_model, d_sae)
    b_dec:     (d_model,)
    threshold: (d_sae,) for jumprelu, None for relu
    """

    w_enc:      torch.Tensor
    b_enc:      torch.Tensor
    w_dec:      torch.Tensor
    b_dec:      torch.Tensor
    threshold:  torch.Tensor | None
    activation: str
    source:     str = ""

    @property
    def d_model(self) -> int:
        return self.w_enc.shape[1]

    @property
    def d_sae(self) -> int:
        return self.w_enc.shape[0]

    @property
    def tensors(self) -> tuple:
        """Positional args for SparseAutoEncoder.load_weights(*w.tensors)."""
        return (self.w_enc, self.b_enc, self.w_dec, self.b_dec, self.threshold)

    def __repr__(self) -> str:
        return (f"SAEWeights(d_model={self.d_model}, d_sae={self.d_sae}, "
                f"activation={self.activation!r}, source={self.source!r})")


def _check(w_enc, b_enc, w_dec, b_dec, threshold, activation, d_model, source):
    """Mutual-consistency and d_model checks, with the source named on failure."""
    d_sae, d_in = w_enc.shape

    if d_model is not None and d_in != d_model:
        raise ValueError(
            f"{source}: SAE was trained on d_in={d_in}, but the model has "
            f"hidden_size={d_model}. Wrong SAE for this model.")
    if b_enc.shape != (d_sae,):
        raise ValueError(f"{source}: b_enc is {tuple(b_enc.shape)}, expected ({d_sae},)")
    if w_dec.shape != (d_in, d_sae):
        raise ValueError(f"{source}: W_dec is {tuple(w_dec.shape)}, expected ({d_in}, {d_sae})")
    if b_dec.shape != (d_in,):
        raise ValueError(f"{source}: b_dec is {tuple(b_dec.shape)}, expected ({d_in},)")
    if activation == "jumprelu":
        if threshold is None:
            raise ValueError(f"{source}: jumprelu SAE has no threshold tensor")
        if threshold.shape != (d_sae,):
            raise ValueError(
                f"{source}: threshold is {tuple(threshold.shape)}, expected ({d_sae},)")


def _to_float32_contiguous(t: torch.Tensor) -> torch.Tensor:
    return t.detach().to(torch.float32).contiguous()


# ─────────────────────────────────────────────────────────────────────────────
# SAELens
# ─────────────────────────────────────────────────────────────────────────────

def load_saelens(path: str | Path, d_model: int | None = None) -> SAEWeights:
    """Read a SAELens SAE directory (cfg.json + sae_weights.safetensors)."""
    from safetensors.torch import load_file

    path = Path(path)
    cfg_file = path / "cfg.json"
    if not cfg_file.exists():
        raise FileNotFoundError(f"{path}: no cfg.json — not a SAELens directory")

    with open(cfg_file) as f:
        cfg = json.load(f)

    weights_file = path / "sae_weights.safetensors"
    if not weights_file.exists():
        raise FileNotFoundError(f"{path}: no sae_weights.safetensors")
    sd = load_file(str(weights_file))

    # Checkpoints trained on rescaled activations reconstruct wrongly unless the
    # same scaling is applied at inference, which this kernel does not do.
    norm = cfg.get("normalize_activations", "none")
    if norm not in (None, "none"):
        raise ValueError(
            f"{path}: SAE was trained with normalize_activations={norm!r}, which "
            f"this kernel does not implement. Its reconstruction would be wrong.")

    # SAELens 'architecture' is standard | gated | jumprelu | topk.
    arch = cfg.get("architecture", "standard")
    act  = cfg.get("activation_fn_str", "relu")
    if arch == "jumprelu" or "threshold" in sd:
        activation = "jumprelu"
    elif arch == "standard" and act == "relu":
        activation = "relu"
    else:
        raise ValueError(
            f"{path}: unsupported SAE architecture={arch!r} activation_fn={act!r}. "
            f"Only ReLU and JumpReLU are implemented.")

    missing = {"W_enc", "b_enc", "W_dec", "b_dec"} - set(sd)
    if missing:
        raise ValueError(f"{path}: checkpoint is missing {sorted(missing)}")

    # SAELens stores W_enc (d_in, d_sae) and W_dec (d_sae, d_in) — both are the
    # transpose of what SparseAutoEncoder wants.
    w_enc = _to_float32_contiguous(sd["W_enc"].T)
    b_enc = _to_float32_contiguous(sd["b_enc"])
    w_dec = _to_float32_contiguous(sd["W_dec"].T)
    b_dec = _to_float32_contiguous(sd["b_dec"])
    threshold = (_to_float32_contiguous(sd["threshold"])
                 if activation == "jumprelu" else None)

    _check(w_enc, b_enc, w_dec, b_dec, threshold, activation, d_model, str(path))
    return SAEWeights(w_enc, b_enc, w_dec, b_dec, threshold, activation, str(path))


# ─────────────────────────────────────────────────────────────────────────────
# Gemma Scope
# ─────────────────────────────────────────────────────────────────────────────

def load_gemma_scope(path: str | Path, d_model: int | None = None) -> SAEWeights:
    """Read a Gemma Scope .npz (a params.npz file, or a directory holding one)."""
    import numpy as np

    path = Path(path)
    if path.is_dir():
        candidates = sorted(path.glob("*.npz"))
        if not candidates:
            raise FileNotFoundError(f"{path}: no .npz file in directory")
        path = candidates[0]

    params = np.load(path)
    missing = {"W_enc", "b_enc", "W_dec", "b_dec"} - set(params.files)
    if missing:
        raise ValueError(f"{path}: npz is missing {sorted(missing)}")

    # Gemma Scope SAEs are JumpReLU; the threshold is what makes them sparse.
    if "threshold" not in params.files:
        raise ValueError(
            f"{path}: Gemma Scope SAE has no 'threshold' — cannot apply JumpReLU")

    # Stored as W_enc (d_model, d_sae), W_dec (d_sae, d_model).
    w_enc = _to_float32_contiguous(torch.from_numpy(params["W_enc"]).T)
    b_enc = _to_float32_contiguous(torch.from_numpy(params["b_enc"]))
    w_dec = _to_float32_contiguous(torch.from_numpy(params["W_dec"]).T)
    b_dec = _to_float32_contiguous(torch.from_numpy(params["b_dec"]))
    threshold = _to_float32_contiguous(torch.from_numpy(params["threshold"]))

    _check(w_enc, b_enc, w_dec, b_dec, threshold, "jumprelu", d_model, str(path))
    return SAEWeights(w_enc, b_enc, w_dec, b_dec, threshold, "jumprelu", str(path))


# ─────────────────────────────────────────────────────────────────────────────
# dispatch + synthetic weights
# ─────────────────────────────────────────────────────────────────────────────

def load_sae(
    path:    str | Path,
    d_model: int | None = None,
    format:  str = "auto",
) -> SAEWeights:
    """Load an SAE checkpoint, normalised to SparseAutoEncoder's layout.

    Args:
        path:    SAELens directory, or a Gemma Scope .npz (or a directory
                 containing one).
        d_model: model hidden size. When given, a checkpoint trained on a
                 different width is rejected rather than failing later in
                 load_weights.
        format:  "auto" | "saelens" | "gemma_scope".
    """
    path = Path(path)
    if format == "saelens":
        return load_saelens(path, d_model)
    if format == "gemma_scope":
        return load_gemma_scope(path, d_model)
    if format != "auto":
        raise ValueError(f"unknown format {format!r}")

    if path.is_dir() and (path / "cfg.json").exists():
        return load_saelens(path, d_model)
    if path.suffix == ".npz" or (path.is_dir() and any(path.glob("*.npz"))):
        return load_gemma_scope(path, d_model)
    raise FileNotFoundError(
        f"{path}: cannot infer SAE format — expected a SAELens directory "
        f"(cfg.json + sae_weights.safetensors) or a Gemma Scope .npz. "
        f"Pass format= explicitly if the layout is non-standard.")


def build_stub_sae(
    d_model:    int,
    d_sae:      int,
    activation: str = "relu",
    sparsity:   float = 0.05,
    seed:       int = 42,
) -> SAEWeights:
    """Random SAE weights of the right shape, for plumbing and overhead runs.

    Scaled so the reconstruction lands in the same range as the input, and
    biased so roughly `sparsity` of features fire — a stub that reconstructs
    to the wrong magnitude makes the intervention look broken for reasons that
    have nothing to do with the kernel.
    """
    if activation not in ("relu", "jumprelu"):
        raise ValueError(f"unknown activation {activation!r}")

    g = torch.Generator().manual_seed(seed)
    w_enc = torch.randn(d_sae, d_model, generator=g) / d_model ** 0.5
    w_dec = torch.randn(d_model, d_sae, generator=g) / d_sae ** 0.5
    b_dec = torch.zeros(d_model)

    # Pre-activations are ~N(0, 1); place the cut so ~`sparsity` clear it.
    cut = torch.distributions.Normal(0.0, 1.0).icdf(
        torch.tensor(1.0 - sparsity)).item()
    if activation == "relu":
        b_enc     = torch.full((d_sae,), -cut)
        threshold = None
    else:
        b_enc     = torch.zeros(d_sae)
        threshold = torch.full((d_sae,), cut)

    return SAEWeights(w_enc, b_enc, w_dec, b_dec, threshold, activation,
                      f"stub(d_model={d_model}, d_sae={d_sae}, seed={seed})")
