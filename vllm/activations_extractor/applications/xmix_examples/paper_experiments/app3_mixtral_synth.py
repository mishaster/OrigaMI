# xmix synthesized from vllm/activations_extractor/applications/xmix_examples/paper_experiments/app3_mixtral.xmix  (model: mixtral)
# assumes in scope: app_bit, make_hook, register_app, torch
# every app is toggleable via POST /v1/custom_kernel_disable (app_key or kernel alias)
#
# Excerpts are grouped by destination. Each '# >>> XMIX-APPLY file=… anchor=… <<<'
# tag is read by the apply tool to splice the block below it at that anchor;
# the '# >>> DESTINATION: … <<<' banner is the human-readable label.
# >>> XMIX-FOOTPRINT flag=w submodule=moe.post layers=12,13,14,15,16,17,18,19,20 <<<
# >>> XMIX-FOOTPRINT flag=r submodule=moe.post layers=1 <<<
# >>> XMIX-DEFINES name=self.vec_indices <<<
# >>> XMIX-DEFINES name=self.arbitrary_vector <<<
# >>> XMIX-DEFINES name=self.steer_refusal_vec <<<
# >>> XMIX-DEFINES name=self.condition_projector <<<
# >>> XMIX-DEFINES name=self.cosine_similarity_instance <<<
# >>> XMIX-GATES sink=self.steer_refusal_vec.vec_indices <<<

# === SETUP (construct once — see destinations) ===

# --- user preamble (verbatim) ---

# >>> XMIX-APPLY file=vllm/v1/worker/gpu_model_runner.py anchor=runner_setup <<<
# >>> DESTINATION: gpu_model_runner — constructed once (e.g. in __init__/setup) <<<
self.vec_indices = torch.full((2048,),1, dtype=torch.int32, device=self.device)
self.arbitrary_vector = torch.full((self.hidden_size,), 0.1,device=self.device, dtype=self.model_config.dtype)
self.steer_refusal_vec = SteeringVectorDotSubtractNormalized(hidden_size = self.model_config.hidden_size, max_tokens = 2048,
                   steering_vector = self.arbitrary_vector, vec_indices = self.vec_indices, dtype = self.model_config.dtype, device = self.device)
self.condition_projector = torch.full((self.model_config.hidden_size,self.model_config.hidden_size), 0.1, device=self.device, dtype=torch.float32)
self.cosine_similarity_instance = CondProjCosSim(condition_projector= self.condition_projector , threshold=0.2, max_tokens = 2048)
self.cosine_similarity_instance.set_output_buffers(out_bool=[self.steer_refusal_vec.vec_indices])   # gate: CondProjCosSim output drives self.steer_refusal_vec.vec_indices

# === INSTALL (after load_model) ===

# >>> XMIX-APPLY file=vllm/v1/worker/gpu_model_runner.py anchor=runner_postload <<<
# >>> DESTINATION: gpu_model_runner — after load_model (install hooks + wire buffers) <<<

# vllm/activations_extractor/applications/xmix_examples/paper_experiments/app3_mixtral.xmix:9  m.write(self.steer_refusal_vec.run).layers([12, 13, 14, 15, 16, 17, 18, 19, 20]).submodule("moe.post")
#               .cond(self.cosine_similarity_instance.gates("vec_indices").layer([1]).submodule("moe.post"))
register_app("steer_refusal_vec",
    ['dot_product_kernel', 'subtract_projection_kernel', 'fused_subtract_projection_selected_kernel'],
    lambda _a0: self.steer_refusal_vec.run(_a0, self.steering_vectors, self.steered_tokens_num))
register_app("cosine_similarity_instance",
    ['_cond_proj_cos_sim_threshold_kernel', '_cond_proj_cos_sim_kernel'],
    self.cosine_similarity_instance.run)
# steer SteeringVectorDotSubtractNormalized on layers [12, 13, 14, 15, 16, 17, 18, 19, 20] at 'moe.post' (flag 'w')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if idx in (12, 13, 14, 15, 16, 17, 18, 19, 20):
        layer.set_post_moe_hook(make_hook("steer_refusal_vec"), "w")
    if idx in (1,):
        layer.set_post_moe_hook(make_hook("cosine_similarity_instance"), "r")
self.steer_refusal_vec.set_app_bit(app_bit("steer_refusal_vec"), self.app_mask.gpu)
