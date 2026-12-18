# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Sparse Autoencoder (SAE).

Read-only: this module never modifies the activations it is given. It computes
the SAE reconstruction of every token row gated by `vec_indices` into its own
output buffer, copying ungated rows through so the buffer is always a complete
tensor. Installed as a read hook, the model's forward pass is unaffected — the
result lands in `output_buf` for a downstream consumer to read.

    z     = act(x @ W_enc.T + b_enc)      # (n_tokens, d_sae)
    x_hat = z   @ W_dec.T + b_dec         # (n_tokens, d_model)

    out[row] = x_hat[row]  if vec_indices[row] != 0 else x[row]

where act is ReLU or JumpReLU (`z = pre * (pre > threshold)`, the activation
used by Gemma Scope and SAELens jumprelu checkpoints).

Both matmuls go through cuBLAS via `torch.addmm`, which also folds in the bias:
the encoder is one GEMM, the decoder is another, and the activation and gating
epilogues are plain torch elementwise ops. Nothing here is hand-tiled.

    z     = addmm(b_enc, x, W_enc.T)      # GEMM + bias
    act_(z)                               # relu_ / threshold mask
    x_hat = addmm(b_dec, z, W_dec.T)      # GEMM + bias
    out   = where(gate, x_hat, x)         # gated select

This materialises `z` at (max_tokens, d_sae) — 268 MB in fp16 at d_sae=65536,
per instance, and SAE weights are layer-specific so each hooked layer pays it.
That is the price of a library GEMM: the shapes must be known on the host, so
the feature matrix cannot stay in registers the way a fused kernel keeps it.

The GEMM is sized to the live token count of this pass, so batch size costs
what it costs. The gate does NOT reduce compute: every live row goes through
both GEMMs and `vec_indices` only selects which reconstructions land in
`output_buf`. A static shape is what makes CUDA graph capture possible, and
cuBLAS has no early-exit hook, so a gate count computed on the GPU cannot
shrink the problem. Reconstructing 8 of 2048 tokens costs the same as all
2048.

`sae_fused_encode_decode_kernel` and `sae_writeback_kernel` below are the
previous hand-tiled implementation, kept for reference. They are no longer
called: forward() uses the GEMM path exclusively. The fused kernel skips whole
token tiles whose rows are all ungated, so it remains much faster when only a
handful of tokens are gated; reinstating it would also mean restoring the fp32
accumulator buffer that forward() no longer allocates.

Gating
──────
`vec_indices` is the only gate: entry i selects row i of x. It defaults to
all-ones, so an SAE installed without a condition reconstructs every live
token rather than silently doing nothing. The row bound is the real row count
of x. Gating an SAE is a compute saving, not a correctness device: ungated
rows are copied through to `output_buf` verbatim.

CUDA graph safety
─────────────────
* Every buffer is registered module state, allocated once, address-stable.
* Grids are sized from `max_tokens` / `d_model` — static across replays.
* forward() allocates nothing and never syncs.

Determinism
───────────
cuBLAS picks a fixed algorithm per shape, so repeated calls are bit-identical.
(The retired fused kernel summed feature blocks with fp32 atomics and was only
reproducible to ~1e-7 of the tensor scale.)

Note: fp32 GEMM precision is governed by `torch.backends.cuda.matmul.allow_tf32`
— torch defaults it to False, i.e. full fp32. The `_INPUT_PRECISION` attribute
below applies only to the retired Triton kernels.
"""

import torch

from vllm.triton_utils import tl, triton

# Activation codes passed to the kernel as a constexpr.
ACT_RELU     = 0
ACT_JUMPRELU = 1

ACTIVATIONS = {"relu": ACT_RELU, "jumprelu": ACT_JUMPRELU}


# ─────────────────────────────────────────────────────────────────────────────
# RETIRED — hand-tiled fused encode → activation → decode.
#
# Superseded by the cuBLAS path in SparseAutoEncoder.forward(); kept for
# reference and as the basis for a sparse-gating fallback. Not called anywhere.
# Needs an fp32 accumulator buffer (acc_ptr) that the class no longer allocates.
# ─────────────────────────────────────────────────────────────────────────────

@triton.jit
def sae_fused_encode_decode_kernel(
    x_ptr,            # (n_rows, d_model)          — read-only
    w_enc_ptr,        # (d_sae, d_model)
    b_enc_ptr,        # (d_sae,)
    w_dec_ptr,        # (d_model, d_sae)
    threshold_ptr,    # (d_sae,)                   — JumpReLU only, else unread
    acc_ptr,          # (max_tokens, d_model) fp32 — atomically accumulated
    vec_indices_ptr,  # (max_tokens,) int32        — 0 = skip row, != 0 = intervene
    stride_xm,        # row stride of x, in elements
    n_rows,           # live token rows in x
    d_model,
    d_sae,
    ACT: tl.constexpr,
    INPUT_PRECISION: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_F: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """
    Grid: (cdiv(max_tokens, BLOCK_M), cdiv(d_sae, BLOCK_F))

    Program (m, f) owns token rows [m*BLOCK_M, (m+1)*BLOCK_M) and features
    [f*BLOCK_F, (f+1)*BLOCK_F). It computes that slab of z and scatters its
    contribution to the full reconstruction:

        acc[rows, :] += act(x[rows, :] @ W_enc[feats, :].T + b_enc[feats])
                        @ W_dec[:, feats].T

    Summing the slabs over f is what the atomics are for. b_dec is added later,
    once, by the write-back kernel — adding it here would count it once per
    feature block.
    """
    pid_m = tl.program_id(axis=0)
    pid_f = tl.program_id(axis=1)

    row_start = pid_m * BLOCK_M
    if row_start >= n_rows:
        return

    rows     = row_start + tl.arange(0, BLOCK_M)
    row_mask = rows < n_rows
    gate     = tl.load(vec_indices_ptr + rows, mask=row_mask, other=0)
    row_mask = row_mask & (gate != 0)

    # Whole tile ungated — skip the two GEMMs entirely. SAE steering usually
    # touches a subset of tokens, so this is a common path.
    if tl.sum(row_mask.to(tl.int32)) == 0:
        return

    f_idx  = pid_f * BLOCK_F + tl.arange(0, BLOCK_F)
    f_mask = f_idx < d_sae

    # ── Encode: z = act(x @ W_enc.T + b_enc) ─────────────────────────────────
    z = tl.zeros((BLOCK_M, BLOCK_F), dtype=tl.float32)
    for k_start in range(0, d_model, BLOCK_K):
        k_idx  = k_start + tl.arange(0, BLOCK_K)
        k_mask = k_idx < d_model

        xt = tl.load(
            x_ptr + rows[:, None] * stride_xm + k_idx[None, :],
            mask=row_mask[:, None] & k_mask[None, :], other=0.0,
        )                                                   # (BLOCK_M, BLOCK_K)
        we = tl.load(
            w_enc_ptr + f_idx[:, None] * d_model + k_idx[None, :],
            mask=f_mask[:, None] & k_mask[None, :], other=0.0,
        )                                                   # (BLOCK_F, BLOCK_K)

        z = tl.dot(xt.to(we.dtype), tl.trans(we), acc=z,
                   input_precision=INPUT_PRECISION)

    z += tl.load(b_enc_ptr + f_idx, mask=f_mask, other=0.0).to(tl.float32)[None, :]

    if ACT == 0:      # ReLU
        z = tl.maximum(z, 0.0)
    else:             # JumpReLU: keep pre-activation where it clears threshold
        thr = tl.load(threshold_ptr + f_idx, mask=f_mask, other=0.0).to(tl.float32)
        z = tl.where(z > thr[None, :], z, 0.0)

    # Zero out padding lanes: masked-off features/rows must not contribute to
    # the decode (b_enc could otherwise make them non-zero after the ReLU).
    z = tl.where(row_mask[:, None] & f_mask[None, :], z, 0.0)

    # ── Decode: acc[rows, :] += z @ W_dec[:, feats].T ────────────────────────
    for n_start in range(0, d_model, BLOCK_N):
        n_idx  = n_start + tl.arange(0, BLOCK_N)
        n_mask = n_idx < d_model

        wd = tl.load(
            w_dec_ptr + n_idx[:, None] * d_sae + f_idx[None, :],
            mask=n_mask[:, None] & f_mask[None, :], other=0.0,
        )                                                   # (BLOCK_N, BLOCK_F)

        partial = tl.dot(z.to(wd.dtype), tl.trans(wd), out_dtype=tl.float32,
                         input_precision=INPUT_PRECISION)   # (BLOCK_M, BLOCK_N)

        tl.atomic_add(
            acc_ptr + rows[:, None] * d_model + n_idx[None, :], partial,
            mask=row_mask[:, None] & n_mask[None, :],
        )


# ─────────────────────────────────────────────────────────────────────────────
# RETIRED — write-back epilogue for the fused kernel above. Not called anywhere;
# forward() does this with torch.where.
# ─────────────────────────────────────────────────────────────────────────────

@triton.jit
def sae_writeback_kernel(
    x_ptr,            # (n_rows, d_model)          — read-only
    out_ptr,          # (max_tokens, d_model)      — written
    acc_ptr,          # (max_tokens, d_model) fp32 — consumed and zeroed
    b_dec_ptr,        # (d_model,)
    vec_indices_ptr,  # (max_tokens,) int32
    stride_xm,
    n_rows,
    d_model,
    BLOCK_C: tl.constexpr,
):
    """
    Grid: (max_tokens, cdiv(d_model, BLOCK_C))

    Gated rows (vec_indices[row] != 0):  out[row, :] = acc[row, :] + b_dec
    Every other row of x:                out[row, :] = x[row, :]

    so out[:n_rows] is always a complete activation tensor, never a partially
    written one. Rows beyond n_rows are left alone — they are not part of this
    pass and the caller must not read them.

    The accumulator is zeroed on the way out so the next call starts clean.
    The fused kernel writes exactly the rows this kernel clears, so the
    all-zero invariant holds.
    """
    row     = tl.program_id(axis=0)
    c_block = tl.program_id(axis=1)

    if row >= n_rows:
        return

    c_idx   = c_block * BLOCK_C + tl.arange(0, BLOCK_C)
    c_mask  = c_idx < d_model
    out_off = out_ptr + row * d_model + c_idx

    if tl.load(vec_indices_ptr + row) != 0:
        acc_off = acc_ptr + row * d_model + c_idx
        val     = tl.load(acc_off, mask=c_mask, other=0.0)
        tl.store(acc_off, tl.zeros((BLOCK_C,), dtype=tl.float32), mask=c_mask)

        b = tl.load(b_dec_ptr + c_idx, mask=c_mask, other=0.0)
        tl.store(out_off, (val + b.to(tl.float32)).to(out_ptr.dtype.element_ty),
                 mask=c_mask)
    else:
        x = tl.load(x_ptr + row * stride_xm + c_idx, mask=c_mask, other=0.0)
        tl.store(out_off, x.to(out_ptr.dtype.element_ty), mask=c_mask)


# ─────────────────────────────────────────────────────────────────────────────
# SparseAutoEncoder class
# ─────────────────────────────────────────────────────────────────────────────

class SparseAutoEncoder(torch.nn.Module):
    """
    Reconstruct selected token activations through an SAE, into an output buffer.

        out[row, :] = act(x[row, :] @ W_enc.T + b_enc) @ W_dec.T + b_dec

    for every row where `vec_indices[row] != 0`. All other rows are copied
    through from x unchanged. `x` itself is never modified.

    Both matmuls are cuBLAS GEMMs (torch.addmm, bias folded in); the activation
    and gating epilogues are torch elementwise ops. Every live row goes through
    both GEMMs regardless of the gate — see the module docstring.

    Weight buffers are allocated at construction from the given dimensions and
    never reallocated; `load_weights` copies into them (casting if needed), so
    weights can be hot-swapped while a CUDA graph holds the addresses.

    Usage
    ─────
    sae = SparseAutoEncoder(d_model=4096, d_sae=65536, max_tokens=2048,
                            activation="jumprelu",
                            dtype=torch.float16, device="cuda")
    sae.load_weights(w_enc, b_enc, w_dec, b_dec, threshold=thr)

    # Optional gate, written by an upstream condition kernel or set directly.
    # Defaults to all-ones: every live token is reconstructed.
    sae.load_vec_indices(vi)          # (max_tokens,) int32

    out = sae(x)                      # (n_tokens, d_model) view of output_buf

    See sae_loader.load_sae() for reading SAELens / Gemma Scope checkpoints.
    """

    # Tile sizes and GEMM precision for the RETIRED Triton kernels only. The
    # cuBLAS path in forward() reads none of these; fp32 GEMM precision there is
    # governed by torch.backends.cuda.matmul.allow_tf32.
    _BLOCK_M = 64
    _BLOCK_F = 64
    _BLOCK_K = 64
    _BLOCK_N = 128
    _BLOCK_C = 512
    _INPUT_PRECISION = "tf32"

    def __init__(
        self,
        d_model:    int,
        d_sae:      int,
        max_tokens: int,
        activation: str         = "relu",
        dtype:      torch.dtype = torch.float16,
        device:     str         = "cuda",
    ):
        super().__init__()

        assert d_model > 0 and d_sae > 0 and max_tokens > 0, \
            "d_model, d_sae and max_tokens must all be positive"
        assert activation in ACTIVATIONS, \
            f"unknown activation {activation!r}, expected one of {sorted(ACTIVATIONS)}"

        self.d_model    = d_model
        self.d_sae      = d_sae
        self.max_tokens = max_tokens
        self.activation = activation
        self.dtype      = dtype
        self._act_code  = ACTIVATIONS[activation]

        # Encoder / decoder weights. Layout matches torch.nn.Linear, i.e.
        # W_enc is (out, in) = (d_sae, d_model) and W_dec is (d_model, d_sae),
        # so both are used transposed — same convention as MLPProbe. Released
        # checkpoints store the transpose of this; sae_loader handles it.
        self.register_parameter('w_enc', torch.nn.Parameter(
            torch.zeros(d_sae, d_model, dtype=dtype, device=device),
            requires_grad=False))
        self.register_parameter('b_enc', torch.nn.Parameter(
            torch.zeros(d_sae, dtype=dtype, device=device),
            requires_grad=False))
        self.register_parameter('w_dec', torch.nn.Parameter(
            torch.zeros(d_model, d_sae, dtype=dtype, device=device),
            requires_grad=False))
        self.register_parameter('b_dec', torch.nn.Parameter(
            torch.zeros(d_model, dtype=dtype, device=device),
            requires_grad=False))

        # JumpReLU firing thresholds. Allocated for both activations so the
        # kernel always has a valid pointer; only read when ACT == jumprelu.
        self.register_parameter('threshold', torch.nn.Parameter(
            torch.zeros(d_sae, dtype=dtype, device=device),
            requires_grad=False))

        # Result buffer. Sized for the worst case (max_tokens) and sliced per
        # call, so the address never moves. Rows the SAE did not touch are
        # copied through from x, making out[:n_rows] a drop-in replacement for
        # the input activations.
        self.register_buffer('output_buf',
            torch.zeros(max_tokens, d_model, dtype=dtype, device=device))

        # Feature matrix between the two GEMMs. The dominant cost of the cuBLAS
        # path: 268 MB at (2048, 65536) in fp16, per instance. Pre-allocated so
        # forward() never allocates and the address is graph-stable.
        self.register_buffer('z_buf',
            torch.zeros(max_tokens, d_sae, dtype=dtype, device=device))

        # Boolean gate, recomputed from vec_indices each call (an upstream
        # condition kernel may rewrite vec_indices between calls, so this
        # cannot be cached at load time).
        self.register_buffer('gate_buf',
            torch.zeros(max_tokens, dtype=torch.bool, device=device))

        # JumpReLU firing mask. Only allocated for that activation — the ReLU
        # path is done in-place by relu_() and needs no temporary. Same shape
        # as z_buf, so another 134 MB at production scale.
        if self._act_code == ACT_JUMPRELU:
            self.register_buffer('act_mask',
                torch.zeros(max_tokens, d_sae, dtype=torch.bool, device=device))
        else:
            self.act_mask = None

        # Per-row gate: entry i == 0 passes row i of x through untouched.
        # All-ones by default so an SAE installed without a condition
        # reconstructs every live token instead of silently doing nothing.
        self.register_parameter('vec_indices', torch.nn.Parameter(
            torch.ones(max_tokens, dtype=torch.int32, device=device),
            requires_grad=False))

    # ── loaders ──────────────────────────────────────────────────────────────

    def load_weights(
        self,
        w_enc:     torch.Tensor,            # (d_sae, d_model)
        b_enc:     torch.Tensor,            # (d_sae,)
        w_dec:     torch.Tensor,            # (d_model, d_sae)
        b_dec:     torch.Tensor,            # (d_model,)
        threshold: torch.Tensor | None = None,   # (d_sae,) — jumprelu only
    ) -> None:
        """Copy SAE weights into the pre-allocated buffers, casting to the
        module dtype. Addresses stay stable — safe inside a live CUDA graph."""
        assert w_enc.shape == self.w_enc.shape, \
            f"w_enc shape mismatch: expected {tuple(self.w_enc.shape)}, got {tuple(w_enc.shape)}"
        assert b_enc.shape == self.b_enc.shape, \
            f"b_enc shape mismatch: expected {tuple(self.b_enc.shape)}, got {tuple(b_enc.shape)}"
        assert w_dec.shape == self.w_dec.shape, \
            f"w_dec shape mismatch: expected {tuple(self.w_dec.shape)}, got {tuple(w_dec.shape)}"
        assert b_dec.shape == self.b_dec.shape, \
            f"b_dec shape mismatch: expected {tuple(self.b_dec.shape)}, got {tuple(b_dec.shape)}"

        if self.activation == "jumprelu":
            assert threshold is not None, \
                "activation='jumprelu' requires a threshold vector"
        if threshold is not None:
            assert threshold.shape == self.threshold.shape, \
                f"threshold shape mismatch: expected {tuple(self.threshold.shape)}, got {tuple(threshold.shape)}"
            self.threshold.copy_(threshold)

        self.w_enc.copy_(w_enc)
        self.b_enc.copy_(b_enc)
        self.w_dec.copy_(w_dec)
        self.b_dec.copy_(b_dec)

    def load_vec_indices(self, vi: torch.Tensor) -> None:
        """Copy per-row gate flags into the pre-allocated buffer.

        Args:
            vi: (max_tokens,) int32 — 0 = pass that row through unchanged,
                non-zero = replace it with its SAE reconstruction. Entry i
                corresponds to row i of the activation tensor x.
        """
        assert vi.shape == self.vec_indices.shape, \
            f"Shape mismatch: expected {tuple(self.vec_indices.shape)}, got {tuple(vi.shape)}"
        self.vec_indices.copy_(vi)

    # ── forward ──────────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (..., d_model) activations — read-only. Leading dims are
               flattened into tokens; must be at most max_tokens rows.

        Returns:
            (n_tokens, d_model) view of output_buf: SAE reconstruction on gated
            rows, x passed through elsewhere.
        """
        assert x.shape[-1] == self.d_model, \
            f"x last dim {x.shape[-1]} != d_model {self.d_model}"
        assert x.dtype == self.dtype, \
            f"x dtype {x.dtype} != module dtype {self.dtype}; cuBLAS requires " \
            f"x and the weights to share a dtype"

        n_rows = x.numel() // self.d_model
        assert n_rows <= self.max_tokens, \
            f"x has {n_rows} rows, exceeds max_tokens {self.max_tokens}"

        x_2d = x.view(n_rows, self.d_model)
        z    = self.z_buf[:n_rows]
        out  = self.output_buf[:n_rows]

        # ── Encode: z = act(x @ W_enc.T + b_enc) ─────────────────────────────
        # addmm folds the bias into the GEMM; b_enc broadcasts over rows.
        torch.addmm(self.b_enc, x_2d, self.w_enc.T, out=z)

        if self._act_code == ACT_RELU:
            torch.relu_(z)
        else:
            # JumpReLU: keep the pre-activation where it clears its per-feature
            # threshold. Done as gt-into-a-buffer then mul_ so no (n, d_sae)
            # temporary is allocated per call.
            mask = self.act_mask[:n_rows]
            torch.gt(z, self.threshold, out=mask)
            z.mul_(mask)

        # ── Decode: x_hat = z @ W_dec.T + b_dec, straight into output_buf ────
        torch.addmm(self.b_dec, z, self.w_dec.T, out=out)

        # ── Gate: keep the reconstruction where selected, else pass x through ─
        gate = self.gate_buf[:n_rows]
        torch.ne(self.vec_indices[:n_rows], 0, out=gate)
        torch.where(gate.unsqueeze(1), out, x_2d, out=out)

        return out

    def run(self, x: torch.Tensor) -> torch.Tensor:
        """Hook-site entry point.

        Installed as a READ hook: the site calls `hook(hidden_states)` and
        discards the return value, so the model's activations are untouched.
        The reconstruction lands in `output_buf`, where a downstream consumer
        reads it. The 1-arg signature matches the read-site arity directly.
        """
        return self(x)
