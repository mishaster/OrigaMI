# xmix synthesized from vllm/activations_extractor/applications/xmix_examples/paper_experiments/app6_mixtral.xmix  (model: mixtral)
# assumes in scope: app_bit, make_hook, register_app, torch
# every app is toggleable via POST /v1/custom_kernel_disable (app_key or kernel alias)
#
# Excerpts are grouped by destination. Each '# >>> XMIX-APPLY file=… anchor=… <<<'
# tag is read by the apply tool to splice the block below it at that anchor;
# the '# >>> DESTINATION: … <<<' banner is the human-readable label.
# >>> XMIX-FOOTPRINT flag=w submodule=moe.post layers=13 <<<
# >>> XMIX-DEFINES name=self.w6 <<<
# >>> XMIX-DEFINES name=self.b6 <<<
# >>> XMIX-DEFINES name=self.fc1_bias <<<
# >>> XMIX-DEFINES name=self.linear_steer <<<

# === SETUP (construct once — see destinations) ===

# --- user preamble (verbatim) ---

# >>> XMIX-APPLY file=vllm/v1/worker/gpu_model_runner.py anchor=runner_setup <<<
# >>> DESTINATION: gpu_model_runner — constructed once (e.g. in __init__/setup) <<<
self.w6 = torch.rand((self.hidden_size, self.hidden_size),device=self.device,dtype=self.model_config.dtype)
self.b6 = self.fc1_bias = torch.rand((self.hidden_size),dtype=self.model_config.dtype,device=self.device)
self.linear_steer = SteeringLinear(W =self.w6, b = self.b6, vec_indices = self.vec_indices, max_tokens = 2048)

# === INSTALL (after load_model) ===

# >>> XMIX-APPLY file=vllm/v1/worker/gpu_model_runner.py anchor=runner_postload <<<
# >>> DESTINATION: gpu_model_runner — after load_model (install hooks + wire buffers) <<<

# vllm/activations_extractor/applications/xmix_examples/paper_experiments/app6_mixtral.xmix:5  m.write(self.linear_steer.run).layers([13]).submodule("moe.post")
register_app("linear_steer",
    ['linear_select_write_kernel'],
    lambda _a0: self.linear_steer.run(_a0, self.steering_vectors, self.steered_tokens_num))
# steer SteeringLinear on layers [13] at 'moe.post' (flag 'w')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if idx in (13,):
        layer.set_post_moe_hook(make_hook("linear_steer"), "w")
self.linear_steer.set_app_bit(app_bit("linear_steer"), self.app_mask.gpu)
