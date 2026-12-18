# xmix synthesized from app4_mistral.xmix  (model: llama)
# assumes in scope: torch
#
# Excerpts are grouped by destination. Each '# >>> XMIX-APPLY file=… anchor=… <<<'
# tag is read by the apply tool to splice the block below it at that anchor;
# the '# >>> DESTINATION: … <<<' banner is the human-readable label.
# >>> XMIX-FOOTPRINT flag=r submodule=mlp.post layers=13 <<<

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

# app4_mistral.xmix:5  m.read(self.truth_probe.run).layers([13]).submodule("mlp.post")
# steer LinearProbe on layers [13] at 'mlp.post' (flag 'r')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if idx in (13,):
        layer.set_post_mlp_hook(self.truth_probe.run, "r")
