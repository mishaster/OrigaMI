# SPDX-License-Identifier: Apache-2.0
"""Data-driven SPEC for the xmix DSL.

This is the single extension point of the DSL: to support a new steering class,
submodule hook-point, comparison op, or model family, edit only this file. The
parser (Phase A) and lowering (Phase B) read everything they need from ``SPEC``.

Class/builder references are stored as *dotted import paths* (strings) so this
module stays torch-free and importable for CPU-only static validation; Phase B
resolves them lazily.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class OpSpec:
    """A head op usable as ``m.<verb>(<Op>(args).<method>)``."""

    cls_path: str        # dotted path to the real class instantiated in Phase B
    flag: str            # hook flag: "w" or "r"
    arity: int           # number of positional symbolic args in the DSL
    method: str          # trailing chained attr that yields the installed callable
    build_kind: str | None = None  # key into lower.BUILDERS; None -> cls(*args)
    # Constructor arg schema for the variable-ref form (hand-built in the .xmix
    # preamble): ordered {name -> default}. None default ⇒ required (compile
    # error if omitted); a string ⇒ optional, injected verbatim as name=<expr>.
    # Authoritative over the real signature (may add defaults the class lacks).
    # Synthesized ops (build_kind set) are not preamble-constructed ⇒ leave None.
    args: dict[str, str | None] | None = None
    # Kernel-name aliases for /v1/custom_kernel_disable (toggle_registry):
    # the names of the kernels this op's method launches, matched by
    # bidirectional substring against toggle requests and against cudagraph
    # node names. Keep in sync with the class's launch sites. The app_key
    # always matches too, so an empty tuple only loses kernel-name-style
    # addressing. Avoid broad substrings (e.g. "gemm") — they would match
    # unrelated model kernels on the graph path.
    kernels: tuple[str, ...] = ()
    # "local" (default): the op sees this rank's shard of a head-sharded
    # activation. "full": read ops only, at submodules declaring "tensor" - the
    # registry fn is wrapped in toggle_registry.full_view, which all-gathers
    # every head first (inside app_hook, so a disabled app skips the gather).
    tp_view: str = "local"
    # True for ops mixing in toggle_registry.AppBitMixin: codegen emits
    # `<op>.set_app_bit(app_bit("<app_key>"), self.app_mask.gpu)` so a request
    # can select the app via vllm_xargs.apps. Read ops stay ungated.
    app_gated: bool = False
    # Tensor kinds (see SPEC["submodules"][*]["kind"]) this op can be installed
    # at. The parser rejects a statement whose site has another kind, e.g. a
    # hidden-size steering vector at the per-head pre_o_proj site.
    kinds: tuple[str, ...] = ("hidden",)
    # Names of the op's int32 (max_tokens,) per-row gate sinks — the buffers a
    # .cond(<inst>.gates("<name>")) may drive. Empty ⇒ the op cannot be gated.
    gates: tuple[str, ...] = ()


@dataclass(frozen=True)
class CompareSpec:
    """A comparison op usable inside ``.cond(<Probe>.<compare>(args)...)``.

    ``builder_path`` points to a *user-defined* factory with the contract:

        factory(probe, threshold, target_buffer) -> Callable[[Tensor], Any]

    i.e. given the constructed probe, a threshold, and the steerer's
    ``input_map`` buffer, it returns the read-hook callable that runs the probe
    and writes the 0/1 mask into ``input_map``. The framework only constructs
    and installs this callable — it does NOT synthesize the probability->mask
    bridge itself. ``builder_path`` is None until such a factory is provided.
    """

    builder_path: str | None  # dotted path to the user factory, or None
    ctor_kind: str            # describes how the builder is invoked
    arity: int                # symbolic-arg count of the compare call


SPEC = {
    # ── head ops: m.write(<Op>(args).run) ──────────────────────────────────
    "ops": {
        "SteeringVector": OpSpec(
            cls_path="vllm.activations_extractor.write_activations.SteeringVectorAdder",
            flag="w",
            arity=1,
            method="run",
            build_kind="steering_vector_adder",
            kernels=("add_scaled_summed_vectors_kernel",),
            app_gated=True,
            gates=("input_map",),
        ),
        # Dominance score (arXiv:2506.12880 Eq. 3) of every source into the
        # request's newest token, per layer and head. Hand-constructed: the
        # preamble builds an AttnScoreExportContext (the A row, recovered from
        # FlashAttention's LSE) and this op on top of it. Per-layer (codegen
        # binds the layer index), declares install_layer() so the install loop
        # attaches the score pass to each layer's FlashAttentionImpl, and
        # steers_layer() so the context's `layers` list alone picks the layers.
        "AttnDominanceExport": OpSpec(
            cls_path="vllm.v1.attention.ops.attn_score_export.AttnDominanceExport",
            flag="r",
            arity=0,
            method="run",
            build_kind=None,
            args={
                "scores": None,
                "hidden_size": "self.model_config.hidden_size",
                "head_dim": "self.model_config.get_head_size()",
                "model_dtype": "self.model_config.dtype",
                "device": "self.device",
            },
            # The pass's own Triton kernels (the o_proj GEMM is reached through
            # provenance recording). The app_key "dominance" is always an alias.
            kernels=("dominance_kernel", "dominance_gather_norm_kernel"),
        ),
        # Hand-constructed op: the user builds the instance in the .xmix preamble
        # and references it by variable (m.write(self.steer_refusal_vec.run)).
        # build_kind=None ⇒ no synthesis; arity=0 ⇒ no DSL construction args.
        # cls_path/method still drive static .run validation and arity reconciling.
        "SteeringVectorDotSubtractNormalized": OpSpec(
            cls_path="vllm.activations_extractor.write_activations.SteeringVectorDotSubtractNormalized",
            flag="w",
            arity=0,
            method="run",
            build_kind=None,
            # SteeringVectorDotSubtractNormalized(hidden_size, max_tokens,
            #     steering_vector, vec_indices, dtype, device)
            args={
                "hidden_size": "self.model_config.hidden_size",
                "max_tokens": "2048",
                "steering_vector": None,
                "vec_indices": None,
                "dtype": "self.model_config.dtype",
                "device": "self.device",
            },
            kernels=("dot_product_kernel", "subtract_projection_kernel",
                     "fused_subtract_projection_selected_kernel"),
            app_gated=True,
            gates=("input_map", "vec_indices", "token_indices"),
        ),
        # Hand-constructed variable-reference form of SteeringVectorAdder. The
        # synthesized form is keyed "SteeringVector" above; this entry is keyed by
        # the real class name so the variable-ref path (class resolved from the
        # preamble assignment) can look it up. build_kind=None ⇒ no synthesis.
        "SteeringVectorAdder": OpSpec(
            cls_path="vllm.activations_extractor.write_activations.SteeringVectorAdder",
            flag="w",
            arity=0,
            method="run",
            build_kind=None,
            # SteeringVectorAdder(r, scales, vec_indices, n_vecs_per_token)
            args={
                "r": None,
                "scales": None,
                "vec_indices": None,
                "n_vecs_per_token": None,
            },
            kernels=("add_scaled_summed_vectors_kernel",),
            app_gated=True,
            gates=("input_map",),
        ),
        # More hand-constructed variable-reference ops (built in the .xmix
        # preamble, referenced by variable). All install bare at their site:
        # the three write ops' run(x, r, steered_tokens_num) is 3-arg = mlp.post
        # write site; LinearProbe.run(x) is 1-arg = mlp.post read site.
        "SteeringVectorScaledAdder": OpSpec(
            cls_path="vllm.activations_extractor.write_activations.SteeringVectorScaledAdder",
            flag="w",
            arity=0,
            method="run",
            build_kind=None,
            # SteeringVectorScaledAdder(r, coeff, max_tokens)
            args={"r": None, "coeff": None, "max_tokens": "2048"},
            kernels=("add_scaled_vector_kernel",),
            app_gated=True,
        ),
        "SteeringLinear": OpSpec(
            cls_path="vllm.activations_extractor.write_activations.SteeringLinear",
            flag="w",
            arity=0,
            method="run",
            build_kind=None,
            # SteeringLinear(W, b, vec_indices, max_tokens)
            args={"W": None, "b": None, "vec_indices": None,
                  "max_tokens": "2048"},
            # The mm is an extern cuBLAS call; the select-write is the named
            # Triton kernel. app_key addressing always covers the whole op.
            kernels=("linear_select_write_kernel",),
            app_gated=True,
            gates=("vec_indices", "token_indices"),
        ),
        # Sparse Autoencoder reconstruction. A READ op: it never modifies the
        # activation, it reconstructs into its own output_buf for a downstream
        # consumer, so the site discards its return value. run(x) is 1-arg,
        # matching the read arity of every submodule below with no reconciling.
        # Hand-constructed in the preamble because SAE weights are
        # layer-specific: one instance per layer, one m.read statement per layer.
        "SparseAutoEncoder": OpSpec(
            cls_path="vllm.activations_extractor.sparse_autoencoder.SparseAutoEncoder",
            flag="r",
            arity=0,
            method="run",
            build_kind=None,
            # SparseAutoEncoder(d_model, d_sae, max_tokens, activation,
            #                   dtype, device)
            args={
                "d_model": "self.model_config.hidden_size",
                "d_sae": None,
                "max_tokens": "2048",
                "activation": '"relu"',
                "dtype": "self.model_config.dtype",
                "device": "self.device",
            },
            # Named kernels exist in the class but the active path is cuBLAS
            # addmm + elementwise — toggle by app_key for full coverage.
            kernels=("sae_fused_encode_decode_kernel", "sae_writeback_kernel"),
            gates=("vec_indices",),
        ),
        # Read op used via m.read(self.truth_probe.run). Also present in
        # cond_ops below for the .cond(LinearProbe.<compare>...) form — separate
        # parser entry points, no conflict.
        "LinearProbe": OpSpec(
            cls_path="vllm.activations_extractor.read_activations.LinearProbe",
            flag="r",
            arity=0,
            method="run",
            build_kind=None,
            # LinearProbe(weights, bias, max_tokens)
            args={"weights": None, "bias": None, "max_tokens": "2048"},
            # The probe's mm is extern cuBLAS: aliases name the cuBLAS gemv/dot
            # kernels (arch-dependent). app_key addressing always works.
            kernels=("dot_kernel", "reduce_1Block_kernel", "gemv2T_kernel",
                     "cublasDot", "cublasGemv"),
        ),
        # ITI head-sparse steering. Installs at attention.pre_o_proj, whose write
        # site is 2-arg — run(x, layer_idx) matches it with no reconciling.
        "ITIHeadSparseAdder": OpSpec(
            cls_path="vllm.activations_extractor.write_activations.ITIHeadSparseAdder",
            flag="w",
            arity=0,
            method="run",
            build_kind=None,
            # ITIHeadSparseAdder(artifact, num_heads_total, head_dim, alpha,
            #                    dtype, device)
            args={
                "artifact": None,
                "num_heads_total": "self.model_config.hf_config.num_attention_heads",
                "head_dim": "self.model_config.get_head_size()",
                "alpha": "15.0",
                "dtype": "self.model_config.dtype",
                "device": "self.device",
            },
            kernels=("iti_head_add_kernel",),
            app_gated=True,
            kinds=("heads",),
        ),
        # Debug read probe for the full-view path: per-token mean over all heads
        # at a q/k/v site. tp_view="full" makes codegen wrap it in full_view, so
        # it sees every head on every rank. run(x, layer_idx) writes a per-layer
        # buffer, so it installs per layer like ITI. No kernel aliases: torch.mean
        # launches a generic reduce kernel; address it by app_key.
        "HeadMeanProbe": OpSpec(
            cls_path="vllm.activations_extractor.read_activations.HeadMeanProbe",
            flag="r",
            arity=0,
            method="run",
            build_kind=None,
            # HeadMeanProbe(num_layers, head_dim, max_tokens, dtype, device)
            args={
                "num_layers": "self.model_config.hf_config.num_hidden_layers",
                "head_dim": "self.model_config.get_head_size()",
                "max_tokens": "self.scheduler_config.max_num_batched_tokens",
                "dtype": "self.model_config.dtype",
                "device": "self.device",
            },
            tp_view="full",
            kinds=("qkv",),
        ),
        # SteerMoE router-logit steering (Mixtral). One instance spans every
        # layer: it owns the (L, E) sign tensor and run(logits, layer_idx)
        # selects the row, so it installs per layer like ITI. It holds its own
        # n_valid_buf because make_hook passes only the activation.
        "MoERouterLogitSteererLayers": OpSpec(
            cls_path="vllm.activations_extractor.moe_router_steering.MoERouterLogitSteererLayers",
            flag="w",
            arity=0,
            method="run",
            build_kind=None,
            # MoERouterLogitSteererLayers(num_layers, num_experts, max_tokens,
            #     weights, n_valid_buf, input_map, eps, device)
            args={
                "num_layers": "self.model_config.hf_config.num_hidden_layers",
                "num_experts": "self.model_config.hf_config.num_local_experts",
                "max_tokens": "2048",
                "weights": None,
                "n_valid_buf": "self.steered_tokens_num",
                "input_map": None,
                "eps": "0.01",
                "device": "self.device",
            },
            kernels=("moe_router_logit_steer_kernel",),
            app_gated=True,
            kinds=("router_logits",),
        ),
    },

    # ── cond ops: .cond(<Probe>.<compare>(args).layer([..]).submodule("..")) ─
    "cond_ops": {
        "LinearProbe": {
            "cls_path": "vllm.activations_extractor.read_activations.LinearProbe",
            "flag": "r",
            "arity": 2,
            "method": "run",
            "kernels": ("dot_kernel", "reduce_1Block_kernel", "gemv2T_kernel",
                        "cublasDot", "cublasGemv"),
            "kinds": ("hidden",),
            "compares": {
                # builder_path None: bridge not provided yet (see CompareSpec).
                "biggerThan": CompareSpec(
                    builder_path=None,
                    ctor_kind="probe_threshold_mask",
                    arity=2,
                ),
            },
        },
    },

    # ── cond instances: .cond(<prebuilt-var>.gates("buffer").layer(..).submodule(..)) ─
    # The condition evaluator (e.g. CondProjCosSim) is hand-built in the .xmix
    # preamble with its threshold baked in. The DSL only declares the gating
    # *relationship*: which steerer buffer the condition output drives, and
    # where the condition reads. The imperative plug mechanics live here as a
    # per-class default (overridable per-statement via .gates(.., via=, kind=)):
    #   <instance>.<plug_fn>(<plug_kind>=[<steerer>.<buffer>])
    # and the condition's read hook (<instance>.<method>) installs at .layer/.submodule.
    "cond_instances": {
        "CondProjCosSim": {
            "cls_path": "vllm.activations_extractor.cond_kernels.CondProjCosSim",
            "flag": "r",
            "method": "run",        # installed as the read hook
            "plug_fn": "set_output_buffers",  # default wiring function
            "plug_kind": "out_bool",          # default kwarg / sink-kind
            "scope": "layer",       # installed as a per-decoder-layer read hook
            "kinds": ("hidden",),   # reads a (n_tokens, hidden) activation
            # CondProjCosSim(condition_projector, threshold, max_tokens)
            "args": {"condition_projector": None, "threshold": None,
                     "max_tokens": "2048"},
            "kernels": ("_cond_proj_cos_sim_threshold_kernel",
                        "_cond_proj_cos_sim_kernel"),
        },
        # Model-scope condition: the EOL token detector runs once per forward at
        # LlamaModel.forward (gated idx==0), NOT as a per-layer hook. The DSL
        # writes .layer("model") to mark it; the steerer-gating relationship is
        # the per-token EOL mask fanned into the steerer's buffer. Its
        # set_output_buffers takes a POSITIONAL list (plug_kind=None), unlike the
        # kwarg form above. model_attr is the attribute on the inner model object
        # (model.model.<attr>) that the forward already invokes.
        "EOLTokenDetector": {
            "cls_path": "vllm.activations_extractor.write_activations.EOLTokenDetector",
            "flag": "r",
            "method": "run",
            "plug_fn": "set_output_buffers",
            "plug_kind": None,      # None ⇒ positional list: set_output_buffers([target])
            "scope": "model",       # runs at LlamaModel.forward (idx==0), not per-layer
            "model_attr": "token_detector",  # model.model.<attr> the forward invokes
            # EOLTokenDetector(eol_token_ids, vocab_size, max_tokens, device)
            "args": {"eol_token_ids": None, "vocab_size": "self.vocab_size",
                     "max_tokens": "2048", "device": "self.device"},
            "kernels": ("eol_mask_kernel",),
            # Placement markers: dest/run_dest are human banner text (echoed
            # verbatim into comments, never parsed); dest_anchor is the apply
            # landmark KEY whose concrete file is resolved per-model from
            # SPEC["models"][<model>]["anchors"] (→ llama.py / qwen3.py /
            # mixtral.py depending on the .xmix `#model:` pragma).
            "dest": "model file — model construction (e.g. init_token_detector)",
            "dest_anchor": "model_construct",
            "run_dest": "model file — Model.forward (injected at the model_forward anchor)",
            # Forward run-site: the call injected inside Model.forward's layer
            # loop. run_call lines are templates ({attr} -> model_attr); they are
            # emitted at the run_anchor (resolved per-model from the models table).
            # The call goes through the opaque vllm::app_hook custom op so the
            # toggle-registry gate is re-checked on every non-replay forward;
            # model_attr doubles as the registry app_key.
            "run_anchor": "model_forward",
            "run_call": (
                "if idx == 0 and self.{attr} is not None:",
                '    torch.ops.vllm.app_hook(input_ids, "{attr}")',
            ),
        },
    },

    # ── destination markers: where each emitted region belongs in real code ─
    # The codegen groups the synthesized text by these labels (see codegen._Sink)
    # so the reader knows which excerpt to plant where. Per-class model-scope
    # destinations live on the cond_instances entry above ("dest"/"run_dest").
    "destinations": {
        "runner_setup": "gpu_model_runner — constructed once (e.g. in __init__/setup)",
        "runner_postload": "gpu_model_runner — after load_model (install hooks + wire buffers)",
    },

    # ── submodule string -> layer setter + per-direction hook call arity ────
    # write_arity / read_arity are how many positional args the layer forward
    # passes to the installed hook at that point (drives signature reconciling).
    # "kind" names the activation the site exposes (matched against OpSpec.kinds):
    #   hidden — (n_tokens, hidden_size) residual-stream activation
    #   heads  — (n_tokens, local_heads*head_dim) per-head attention output
    #   qkv    — one of q/k/v, head-sharded, (n_tokens, local_*_heads*head_dim)
    #   scores — sparse softmax(QK^T) rows (attention.scores); no DSL op takes it yet
    # "rank" is the site's execution order inside one decoder layer (the parser
    # uses (layer, rank) to require a cond's read to precede its steerer).
    # "models" (optional) lists the families whose layer implements the setter:
    # mixtral has post_moe/post_norm_pre_moe setters instead of the mlp ones.
    "submodules": {
        "attention.post": {
            "setter": "set_post_attn_pre_norm_hook",
            "write_arity": 3,
            "read_arity": 1,
            "kind": "hidden",
            "rank": 3,
        },
        "mlp.post": {
            "setter": "set_post_mlp_hook",
            "write_arity": 3,
            "read_arity": 1,
            "kind": "hidden",
            "rank": 5,
            "models": ("llama", "qwen"),
        },
        # Mixtral's counterpart of mlp.post: the residual-stream output of
        # block_sparse_moe, same call shapes as mlp.post.
        "moe.post": {
            "setter": "set_post_moe_hook",
            "write_arity": 3,
            "read_arity": 1,
            "kind": "hidden",
            "rank": 5,
            "models": ("mixtral",),
        },
        "norm.pre_mlp": {
            "setter": "set_post_norm_pre_mlp_hook",
            "write_arity": 3,
            "read_arity": 1,
            "kind": "hidden",
            "rank": 4,
            "models": ("llama", "qwen"),
        },
        # Mixtral's counterpart of norm.pre_mlp: the post_attention_layernorm
        # output just before block_sparse_moe, same call shapes as norm.pre_mlp.
        "norm.pre_moe": {
            "setter": "set_post_norm_pre_moe_hook",
            "write_arity": 3,
            "read_arity": 1,
            "kind": "hidden",
            "rank": 4,
            "models": ("mixtral",),
        },
        # Inside the attention module, between the attention core and o_proj —
        # the per-head attention output, where head h owns columns
        # [h*head_dim, (h+1)*head_dim). Two keys are unique to this entry and
        # read with .get() defaults elsewhere, so the three above are unaffected:
        #   "owner"  — the hook lives on layer.self_attn, not on layer itself
        #              (precedent: MixtralMoE.set_inside_moe_hook)
        #   "models" — not every family implements the setter
        # The call site passes (activation, layer_idx): the attention forward has
        # no access to steering_vectors/steered_tokens_num (they stop at the
        # decoder layer), and a per-head op needs layer identity to select its
        # head set.
        "attention.pre_o_proj": {
            "setter": "set_pre_o_proj_hook",
            "write_arity": 2,
            "read_arity": 2,
            "owner": "self_attn",
            "models": ("llama", "qwen", "mixtral"),
            "kind": "heads",
            "rank": 2,
        },
        # Sparse softmax(QK^T) rows of the layer (activations_extractor/
        # attn_scores.py), available once the runner attaches score buffers
        # (XMIX_ATTN_SCORES_THRESHOLD). Read-only, per-rank heads; the hook receives
        # (attn_output, layer_idx) and reads the scores from AttnScoresBuffers.
        "attention.scores": {
            "setter": "set_attn_scores_hook",
            "read_arity": 2,
            "owner": "self_attn",
            "models": ("llama",),
            "kind": "scores",
        },
        # q/k/v inside the attention module, head-sharded under TP like
        # pre_o_proj: "post_qkv" is right after the qkv split (pre-RoPE),
        # "pre_attn" is post-RoPE, just before the attention core. Same owner and
        # (activation, layer_idx) call shape as pre_o_proj. "tensor" marks a site
        # where a read op may declare tp_view="full"; it tells full_view which
        # head geometry (q vs replicated kv) to gather.
        **{
            f"attention.{site}.{t}": {
                "setter": f"set_{site}_{t}_hook",
                "write_arity": 2,
                "read_arity": 2,
                "owner": "self_attn",
                "models": ("llama", "mixtral"),
                "tensor": t,
                "kind": "qkv",
                "rank": rank,
            }
            for rank, site in enumerate(("post_qkv", "pre_attn"))
            for t in ("q", "k", "v")
        },
        # Inside MixtralMoE, right after the router gate and before the experts:
        # the (n_tokens, num_experts) router logits. The hook lives on
        # layer.block_sparse_moe; the site calls write hooks as
        # (router_logits, steered_tokens_num) and read hooks as (router_logits).
        "moe.router": {
            "setter": "set_inside_moe_hook",
            "write_arity": 2,
            "read_arity": 1,
            "owner": "block_sparse_moe",
            "models": ("mixtral",),
            "kind": "router_logits",
            "rank": 5,
        },
    },

    # ── model families: how to reach decoder layers + their index, and where
    # each apply-anchor lives for that model. The .xmix declares which model via
    # a `#model: <name>` pragma (default below); the compiler bakes that model's
    # concrete file per anchor into the synthesized XMIX-APPLY tags. The runner
    # file is shared across models; only the model file (model_construct) differs.
    # Add a new model by adding an entry here — no code change.
    "models": {
        "llama": {
            "arch": "LlamaForCausalLM",
            "layers_attr": "model.layers",
            "layer_idx_attr": "self_attn.layer_idx",
            "anchors": {
                "runner_setup": "vllm/v1/worker/gpu_model_runner.py",
                "runner_postload": "vllm/v1/worker/gpu_model_runner.py",
                "model_construct": "vllm/model_executor/models/llama.py",
                "model_forward": "vllm/model_executor/models/llama.py",
            },
        },
        "qwen": {
            "arch": "Qwen3ForCausalLM",
            "layers_attr": "model.layers",
            "layer_idx_attr": "self_attn.layer_idx",
            "anchors": {
                "runner_setup": "vllm/v1/worker/gpu_model_runner.py",
                "runner_postload": "vllm/v1/worker/gpu_model_runner.py",
                "model_construct": "vllm/model_executor/models/qwen3.py",
                "model_forward": "vllm/model_executor/models/qwen3.py",
            },
        },
        "mixtral": {
            "arch": "MixtralForCausalLM",
            "layers_attr": "model.layers",
            "layer_idx_attr": "self_attn.layer_idx",
            "anchors": {
                "runner_setup": "vllm/v1/worker/gpu_model_runner.py",
                "runner_postload": "vllm/v1/worker/gpu_model_runner.py",
                "model_construct": "vllm/model_executor/models/mixtral.py",
                "model_forward": "vllm/model_executor/models/mixtral.py",
            },
        },
    },

    # Model assumed when an .xmix omits the `#model: <name>` pragma.
    "default_model": "llama",
}
