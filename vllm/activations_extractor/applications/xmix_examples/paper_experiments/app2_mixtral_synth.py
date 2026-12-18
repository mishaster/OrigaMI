# xmix synthesized from vllm/activations_extractor/applications/xmix_examples/paper_experiments/app2_mixtral.xmix  (model: mixtral)
# assumes in scope: app_bit, make_hook, register_app, torch
# every app is toggleable via POST /v1/custom_kernel_disable (app_key or kernel alias)
#
# Excerpts are grouped by destination. Each '# >>> XMIX-APPLY file=… anchor=… <<<'
# tag is read by the apply tool to splice the block below it at that anchor;
# the '# >>> DESTINATION: … <<<' banner is the human-readable label.
# >>> XMIX-FOOTPRINT flag=w submodule=moe.post layers=15,16,17,18,19,20,21,22,23 <<<
# >>> XMIX-DEFINES name=MAX_VECS <<<
# >>> XMIX-DEFINES name=scales <<<
# >>> XMIX-DEFINES name=self.scales_across_all_tokens <<<
# >>> XMIX-DEFINES name=steering_vec_indices <<<
# >>> XMIX-DEFINES name=self.indices_across_all_tokens <<<
# >>> XMIX-DEFINES name=self.num_of_vecs_across_all_tokens <<<
# >>> XMIX-DEFINES name=self.steer_instance <<<
# >>> XMIX-DEFINES name=self.token_detector <<<
# >>> XMIX-GATES sink=self.steer_instance.input_map <<<

# === SETUP (construct once — see destinations) ===

# --- user preamble (verbatim) ---

# >>> XMIX-APPLY file=vllm/v1/worker/gpu_model_runner.py anchor=runner_setup <<<
# >>> DESTINATION: gpu_model_runner — constructed once (e.g. in __init__/setup) <<<
MAX_VECS=3
scales = torch.tensor([0.5,0.5,-0.5],device=self.device,dtype=self.model_config.dtype)
self.scales_across_all_tokens = scales.repeat(2048,1)
steering_vec_indices = torch.tensor([0,1,2],device=self.device,dtype=torch.int32)
self.indices_across_all_tokens = steering_vec_indices.repeat(2048,1)
self.num_of_vecs_across_all_tokens = torch.full((2048,), 3, device=self.device, dtype=torch.int32)
self.steer_instance = SteeringVectorAdder(r = self.combined_tensor, scales=self.scales_across_all_tokens,
                                          vec_indices=  self.indices_across_all_tokens,
                                          n_vecs_per_token=self.num_of_vecs_across_all_tokens)

# >>> XMIX-APPLY file=vllm/model_executor/models/mixtral.py anchor=model_construct <<<
# >>> DESTINATION: model file — model construction (e.g. init_token_detector) <<<
#     (executes at: model file — Model.forward (injected at the model_forward anchor))
from vllm.utils.look_for_eol_func import EOL_TENSOR_MIXTRAL
self.token_detector = EOLTokenDetector(eol_token_ids=EOL_TENSOR_MIXTRAL, vocab_size=self.vocab_size)

# >>> XMIX-APPLY file=vllm/model_executor/models/mixtral.py anchor=model_forward <<<
# >>> DESTINATION: model file — EOLTokenDetector.forward run-site (in the layer loop) <<<
# run EOLTokenDetector once per forward
if idx == 0 and self.token_detector is not None:
    torch.ops.vllm.app_hook(input_ids, "token_detector")

# === INSTALL (after load_model) ===

# >>> XMIX-APPLY file=vllm/v1/worker/gpu_model_runner.py anchor=runner_postload <<<
# >>> DESTINATION: gpu_model_runner — after load_model (install hooks + wire buffers) <<<

# vllm/activations_extractor/applications/xmix_examples/paper_experiments/app2_mixtral.xmix:18  m.write(self.steer_instance.run).layers([15, 16, 17, 18, 19, 20, 21, 22, 23]).submodule("moe.post")
#               .cond(self.token_detector.gates("input_map").layer("model"))
register_app("steer_instance",
    ['add_scaled_summed_vectors_kernel'],
    lambda _a0: self.steer_instance.run(_a0, self.steering_vectors, self.steered_tokens_num))
# steer SteeringVectorAdder on layers [15, 16, 17, 18, 19, 20, 21, 22, 23] at 'moe.post' (flag 'w')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if idx in (15, 16, 17, 18, 19, 20, 21, 22, 23):
        layer.set_post_moe_hook(make_hook("steer_instance"), "w")

# token-gate: EOLTokenDetector runs at model scope (model file — Model.forward (injected at the model_forward anchor)); drives self.steer_instance.input_map
register_app("token_detector",
    ['eol_mask_kernel'],
    self.model.model.token_detector)
self.model.model.token_detector.set_output_buffers([self.steer_instance.input_map])
self.steer_instance.set_app_bit(app_bit("steer_instance"), self.app_mask.gpu)
