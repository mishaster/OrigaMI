# xmix synthesized from vllm/activations_extractor/applications/xmix_examples/app7_messed.xmix  (model: llama)
# assumes in scope: torch
#
# Excerpts are grouped by destination. Each '# >>> XMIX-APPLY file=… anchor=… <<<'
# tag is read by the apply tool to splice the block below it at that anchor;
# the '# >>> DESTINATION: … <<<' banner is the human-readable label.

# === SETUP (construct once — see destinations) ===

# --- user preamble (verbatim) ---

# >>> XMIX-APPLY file=vllm/v1/worker/gpu_model_runner.py anchor=runner_setup <<<
# >>> DESTINATION: gpu_model_runner — constructed once (e.g. in __init__/setup) <<<
self.r_7 = torch.rand((self.hidden_size),dtype=self.model_config.dtype,device=self.device)
self.scalar_7 = torch.rand((1),dtype=self.model_config.dtype,device=self.device)
self.kl_than_steer = SteeringVectorScaledAdder(r=self.r_7, coeff=self.scalar_7, max_tokens=2048)

# === INSTALL (after load_model) ===

# >>> XMIX-APPLY file=vllm/v1/worker/gpu_model_runner.py anchor=runner_postload <<<
# >>> DESTINATION: gpu_model_runner — after load_model (install hooks + wire buffers) <<<

# vllm/activations_extractor/applications/xmix_examples/app7_messed.xmix:5  m.write(self.kl_than_steer.run).layers([11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30]).submodule("mlp.post")
# steer SteeringVectorScaledAdder on layers [11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30] at 'mlp.post' (flag 'w')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if idx in (11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30):
        layer.set_post_mlp_hook(self.kl_than_steer.run, "w")
