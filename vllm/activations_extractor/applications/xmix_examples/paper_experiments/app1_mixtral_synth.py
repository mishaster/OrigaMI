# xmix synthesized from vllm/activations_extractor/applications/xmix_examples/paper_experiments/app1_mixtral.xmix  (model: mixtral)
# assumes in scope: app_bit, make_hook, register_app, torch
# every app is toggleable via POST /v1/custom_kernel_disable (app_key or kernel alias)
#
# Excerpts are grouped by destination. Each '# >>> XMIX-APPLY file=… anchor=… <<<'
# tag is read by the apply tool to splice the block below it at that anchor;
# the '# >>> DESTINATION: … <<<' banner is the human-readable label.
# >>> XMIX-FOOTPRINT flag=w submodule=moe.post layers=all <<<
# >>> XMIX-DEFINES name=self.vec_indices <<<
# >>> XMIX-DEFINES name=self.arbitrary_vector <<<
# >>> XMIX-DEFINES name=self.steer_refusal_vec <<<

# === SETUP (construct once — see destinations) ===

# --- user preamble (verbatim) ---

# >>> XMIX-APPLY file=vllm/v1/worker/gpu_model_runner.py anchor=runner_setup <<<
# >>> DESTINATION: gpu_model_runner — constructed once (e.g. in __init__/setup) <<<
self.vec_indices = torch.full((2048,),1, dtype=torch.int32, device=self.device)
self.arbitrary_vector = torch.full((self.hidden_size,), 0.1,device=self.device, dtype=self.model_config.dtype)
self.steer_refusal_vec = SteeringVectorDotSubtractNormalized(hidden_size = self.model_config.hidden_size, max_tokens = 2048,
    steering_vector = self.arbitrary_vector, vec_indices = self.vec_indices, dtype = self.model_config.dtype, device = self.device)

# === INSTALL (after load_model) ===

# >>> XMIX-APPLY file=vllm/v1/worker/gpu_model_runner.py anchor=runner_postload <<<
# >>> DESTINATION: gpu_model_runner — after load_model (install hooks + wire buffers) <<<

# vllm/activations_extractor/applications/xmix_examples/paper_experiments/app1_mixtral.xmix:6  m.write(self.steer_refusal_vec.run).layer("all").submodule("moe.post")
register_app("steer_refusal_vec",
    ['dot_product_kernel', 'subtract_projection_kernel', 'fused_subtract_projection_selected_kernel'],
    lambda _a0: self.steer_refusal_vec.run(_a0, self.steering_vectors, self.steered_tokens_num))
# steer SteeringVectorDotSubtractNormalized on ALL layers at 'moe.post' (flag 'w')
for layer in self.model.model.layers:
    layer.set_post_moe_hook(make_hook("steer_refusal_vec"), "w")
self.steer_refusal_vec.set_app_bit(app_bit("steer_refusal_vec"), self.app_mask.gpu)
