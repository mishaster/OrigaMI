# xmix synthesized from vllm/activations_extractor/applications/xmix_examples/paper_experiments/iti.xmix  (model: llama)
# assumes in scope: app_bit, make_hook, register_app, torch
# every app is toggleable via POST /v1/custom_kernel_disable (app_key or kernel alias)
#
# Excerpts are grouped by destination. Each '# >>> XMIX-APPLY file=… anchor=… <<<'
# tag is read by the apply tool to splice the block below it at that anchor;
# the '# >>> DESTINATION: … <<<' banner is the human-readable label.
# >>> XMIX-FOOTPRINT flag=w submodule=attention.pre_o_proj layers=all <<<
# >>> XMIX-DEFINES name=self.iti_artifact <<<
# >>> XMIX-DEFINES name=self.iti <<<

# === SETUP (construct once — see destinations) ===

# --- user preamble (verbatim) ---

# >>> XMIX-APPLY file=vllm/v1/worker/gpu_model_runner.py anchor=runner_setup <<<
# >>> DESTINATION: gpu_model_runner — constructed once (e.g. in __init__/setup) <<<
from vllm.activations_extractor.write_activations import ITIHeadSparseAdder
from vllm.activations_extractor.applications.iti_app.directions import (
    build_stub_iti_artifact)
self.iti_artifact = build_stub_iti_artifact(
    num_layers=32,
    num_heads_total=32,
    head_dim=128,
    num_heads_to_intervene=48,
    seed=42)
self.iti = ITIHeadSparseAdder(
    artifact=self.iti_artifact,
    num_heads_total=self.model_config.hf_config.num_attention_heads,
    head_dim=self.model_config.get_head_size(),
    alpha=15.0,
    dtype=self.model_config.dtype,
    device=self.device)

# === INSTALL (after load_model) ===

# >>> XMIX-APPLY file=vllm/v1/worker/gpu_model_runner.py anchor=runner_postload <<<
# >>> DESTINATION: gpu_model_runner — after load_model (install hooks + wire buffers) <<<

# vllm/activations_extractor/applications/xmix_examples/paper_experiments/iti.xmix:40  m.write(self.iti.run).layer("all").submodule("attention.pre_o_proj")
# steer ITIHeadSparseAdder on ALL layers at 'attention.pre_o_proj' (flag 'w')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if self.iti.steers_layer(idx):
        register_app(f"iti_l{idx}",
            ['iti_head_add_kernel', 'iti'],
            lambda x, _i=idx: self.iti.run(x, _i))
        layer.self_attn.set_pre_o_proj_hook(make_hook(f"iti_l{idx}"), "w")
self.iti.set_app_bit(app_bit("iti"), self.app_mask.gpu)
