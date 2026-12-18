# xmix synthesized from vllm/activations_extractor/applications/xmix_examples/head_mean_post_qkv_v.xmix  (model: llama)
# assumes in scope: full_view, make_hook, register_app, torch
# every app is toggleable via POST /v1/custom_kernel_disable (app_key or kernel alias)
#
# Excerpts are grouped by destination. Each '# >>> XMIX-APPLY file=… anchor=… <<<'
# tag is read by the apply tool to splice the block below it at that anchor;
# the '# >>> DESTINATION: … <<<' banner is the human-readable label.
# >>> XMIX-FOOTPRINT flag=r submodule=attention.post_qkv.v layers=all <<<

# === SETUP (construct once — see destinations) ===

# --- user preamble (verbatim) ---

# >>> XMIX-APPLY file=vllm/v1/worker/gpu_model_runner.py anchor=runner_setup <<<
# >>> DESTINATION: gpu_model_runner — constructed once (e.g. in __init__/setup) <<<
from vllm.activations_extractor.read_activations import HeadMeanProbe
self.head_mean_post_qkv_v = HeadMeanProbe(
    num_layers=self.model_config.hf_config.num_hidden_layers,
    head_dim=self.model_config.get_head_size(),
    max_tokens=self.scheduler_config.max_num_batched_tokens,
    dtype=self.model_config.dtype,
    device=self.device)

# === INSTALL (after load_model) ===

# >>> XMIX-APPLY file=vllm/v1/worker/gpu_model_runner.py anchor=runner_postload <<<
# >>> DESTINATION: gpu_model_runner — after load_model (install hooks + wire buffers) <<<

# vllm/activations_extractor/applications/xmix_examples/head_mean_post_qkv_v.xmix:23  m.read(self.head_mean_post_qkv_v.run).layer("all").submodule("attention.post_qkv.v")
# steer HeadMeanProbe on ALL layers at 'attention.post_qkv.v' (flag 'r')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    register_app(f"head_mean_post_qkv_v_l{idx}",
        ['head_mean_post_qkv_v'],
        full_view(lambda x, _i=idx: self.head_mean_post_qkv_v.run(x, _i), layer.self_attn, "v"))
    layer.self_attn.set_post_qkv_v_hook(make_hook(f"head_mean_post_qkv_v_l{idx}"), "r")
