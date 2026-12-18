# xmix synthesized from vllm/activations_extractor/applications/xmix_examples/paper_experiments/app4_mixtral.xmix  (model: mixtral)
# assumes in scope: app_bit, make_hook, register_app, torch
# every app is toggleable via POST /v1/custom_kernel_disable (app_key or kernel alias)
#
# Excerpts are grouped by destination. Each '# >>> XMIX-APPLY file=… anchor=… <<<'
# tag is read by the apply tool to splice the block below it at that anchor;
# the '# >>> DESTINATION: … <<<' banner is the human-readable label.
# >>> XMIX-FOOTPRINT flag=r submodule=moe.post layers=13 <<<
# >>> XMIX-DEFINES name=self.truth_probe_weight <<<
# >>> XMIX-DEFINES name=self.truth_probe_bias <<<
# >>> XMIX-DEFINES name=self.truth_probe <<<

# === SETUP (construct once — see destinations) ===

# --- user preamble (verbatim) ---

# >>> XMIX-APPLY file=vllm/v1/worker/gpu_model_runner.py anchor=runner_setup <<<
# >>> DESTINATION: gpu_model_runner — constructed once (e.g. in __init__/setup) <<<
self.truth_probe_weight = torch.rand((1,self.model_config.hidden_size),dtype=self.model_config.dtype,device = self.device)
self.truth_probe_bias = torch.rand((1,),dtype=self.model_config.dtype,device = self.device)
self.truth_probe = LinearProbe(max_tokens = 2048, weights= self.truth_probe_weight, bias = self.truth_probe_bias)

# === INSTALL (after load_model) ===

# >>> XMIX-APPLY file=vllm/v1/worker/gpu_model_runner.py anchor=runner_postload <<<
# >>> DESTINATION: gpu_model_runner — after load_model (install hooks + wire buffers) <<<

# vllm/activations_extractor/applications/xmix_examples/paper_experiments/app4_mixtral.xmix:6  m.read(self.truth_probe.run).layers([13]).submodule("moe.post")
register_app("truth_probe",
    ['dot_kernel', 'reduce_1Block_kernel', 'gemv2T_kernel', 'cublasDot', 'cublasGemv'],
    self.truth_probe.run)
# steer LinearProbe on layers [13] at 'moe.post' (flag 'r')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if idx in (13,):
        layer.set_post_moe_hook(make_hook("truth_probe"), "r")
