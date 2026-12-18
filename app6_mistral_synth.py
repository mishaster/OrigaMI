# xmix synthesized from app6_mistral.xmix  (model: llama)
# assumes in scope: torch
#
# Excerpts are grouped by destination. Each '# >>> XMIX-APPLY file=… anchor=… <<<'
# tag is read by the apply tool to splice the block below it at that anchor;
# the '# >>> DESTINATION: … <<<' banner is the human-readable label.
# >>> XMIX-FOOTPRINT flag=w submodule=mlp.post layers=13 <<<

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

# app6_mistral.xmix:4  m.write(self.linear_steer.run).layers([13]).submodule("mlp.post")
# steer SteeringLinear on layers [13] at 'mlp.post' (flag 'w')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if idx in (13,):
        layer.set_post_mlp_hook(self.linear_steer.run, "w")
