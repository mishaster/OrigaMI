# xmix synthesized from vllm/activations_extractor/applications/xmix_examples/steermoe.xmix  (model: mixtral)
# assumes in scope: app_bit, make_hook, register_app, torch
# every app is toggleable via POST /v1/custom_kernel_disable (app_key or kernel alias)
#
# Excerpts are grouped by destination. Each '# >>> XMIX-APPLY file=… anchor=… <<<'
# tag is read by the apply tool to splice the block below it at that anchor;
# the '# >>> DESTINATION: … <<<' banner is the human-readable label.
# >>> XMIX-FOOTPRINT flag=w submodule=moe.router layers=all <<<
# >>> XMIX-DEFINES name=self.steermoe_weights <<<
# >>> XMIX-DEFINES name=self.steermoe_input_map <<<
# >>> XMIX-DEFINES name=self.steermoe <<<

# === SETUP (construct once — see destinations) ===

# --- user preamble (verbatim) ---

# >>> XMIX-APPLY file=vllm/v1/worker/gpu_model_runner.py anchor=runner_setup <<<
# >>> DESTINATION: gpu_model_runner — constructed once (e.g. in __init__/setup) <<<
from vllm.activations_extractor.moe_router_steering import MoERouterLogitSteererLayers
import vllm.activations_extractor.moe_router_steering as steermoe_module
self.steermoe_weights = torch.load(
    steermoe_module.__file__.rpartition("/")[0]
    + "/applications/steermoe_app_5/moe_weights_mixtral_safety.pt",
    map_location=self.device)
self.steermoe_input_map = torch.ones(2048, dtype=torch.int32, device=self.device)
self.steermoe = MoERouterLogitSteererLayers(num_layers=self.model_config.hf_config.num_hidden_layers, num_experts=self.model_config.hf_config.num_local_experts, max_tokens=2048, weights=self.steermoe_weights, n_valid_buf=self.steered_tokens_num, input_map=self.steermoe_input_map, eps=0.01, device=self.device)

# === INSTALL (after load_model) ===

# >>> XMIX-APPLY file=vllm/v1/worker/gpu_model_runner.py anchor=runner_postload <<<
# >>> DESTINATION: gpu_model_runner — after load_model (install hooks + wire buffers) <<<

# vllm/activations_extractor/applications/xmix_examples/steermoe.xmix:36  m.write(self.steermoe.run).layer("all").submodule("moe.router")
# steer MoERouterLogitSteererLayers on ALL layers at 'moe.router' (flag 'w')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    register_app(f"steermoe_l{idx}",
        ['moe_router_logit_steer_kernel', 'steermoe'],
        lambda x, _i=idx: self.steermoe.run(x, _i))
    layer.block_sparse_moe.set_inside_moe_hook(make_hook(f"steermoe_l{idx}"), "w")
self.steermoe.set_app_bit(app_bit("steermoe"), self.app_mask.gpu)
