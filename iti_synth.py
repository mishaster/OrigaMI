# xmix synthesized from vllm/activations_extractor/applications/xmix_examples/iti.xmix  (model: llama)
# assumes in scope: torch
#
# Excerpts are grouped by destination. Each '# >>> XMIX-APPLY file=… anchor=… <<<'
# tag is read by the apply tool to splice the block below it at that anchor;
# the '# >>> DESTINATION: … <<<' banner is the human-readable label.
# >>> XMIX-FOOTPRINT flag=w submodule=attention.pre_o_proj layers=all <<<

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

# vllm/activations_extractor/applications/xmix_examples/iti.xmix:40  m.write(self.iti.run).layer("all").submodule("attention.pre_o_proj")
# steer ITIHeadSparseAdder on ALL layers at 'attention.pre_o_proj' (flag 'w')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if self.iti.steers_layer(idx):
        layer.self_attn.set_pre_o_proj_hook(self.iti.run, "w")
