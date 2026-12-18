# xmix synthesized from app3_mistral.xmix  (model: llama)
# assumes in scope: torch
#
# Excerpts are grouped by destination. Each '# >>> XMIX-APPLY file=… anchor=… <<<'
# tag is read by the apply tool to splice the block below it at that anchor;
# the '# >>> DESTINATION: … <<<' banner is the human-readable label.
# >>> XMIX-FOOTPRINT flag=w submodule=mlp.post layers=15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31,32,33,34,35,36,37 <<<
# >>> XMIX-FOOTPRINT flag=r submodule=mlp.post layers=12 <<<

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

# app3_mistral.xmix:8  m.write(self.steer_refusal_vec.run).layers([15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37]).submodule("mlp.post")
#               .cond(self.cosine_similarity_instance.gates("vec_indices").layer([12]).submodule("mlp.post"))
# steer SteeringVectorDotSubtractNormalized on layers [15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37] at 'mlp.post' (flag 'w')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if idx in (15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 36, 37):
        layer.set_post_mlp_hook(self.steer_refusal_vec.run, "w")
    if idx in (12,):
        layer.set_post_mlp_hook(self.cosine_similarity_instance.run, "r")
