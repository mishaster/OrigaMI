# xmix synthesized from vllm/activations_extractor/applications/xmix_examples/sae_2_layers_multi.xmix  (model: llama)
# assumes in scope: app_bit, make_hook, register_app, torch
# every app is toggleable via POST /v1/custom_kernel_disable (app_key or kernel alias)
#
# Excerpts are grouped by destination. Each '# >>> XMIX-APPLY file=… anchor=… <<<'
# tag is read by the apply tool to splice the block below it at that anchor;
# the '# >>> DESTINATION: … <<<' banner is the human-readable label.
# >>> XMIX-FOOTPRINT flag=r submodule=mlp.post layers=0 <<<
# >>> XMIX-FOOTPRINT flag=r submodule=mlp.post layers=1 <<<
# >>> XMIX-DEFINES name=self.sae_weights_0 <<<
# >>> XMIX-DEFINES name=self.sae_0 <<<
# >>> XMIX-DEFINES name=self.sae_weights_1 <<<
# >>> XMIX-DEFINES name=self.sae_1 <<<

# === SETUP (construct once — see destinations) ===

# --- user preamble (verbatim) ---

# >>> XMIX-APPLY file=vllm/v1/worker/gpu_model_runner.py anchor=runner_setup <<<
# >>> DESTINATION: gpu_model_runner — constructed once (e.g. in __init__/setup) <<<
from vllm.activations_extractor.sparse_autoencoder import SparseAutoEncoder
from vllm.activations_extractor.sae_loader import build_stub_sae
self.sae_weights_0 = build_stub_sae(
    d_model=self.model_config.hidden_size,
    d_sae=65536,
    activation="relu",
    seed=0)
with app_memory_pool("sae_0"):
    self.sae_0 = SparseAutoEncoder(
        d_model=self.model_config.hidden_size,
        d_sae=65536,
        max_tokens=self.max_num_tokens,
        activation="relu",
        dtype=self.model_config.dtype,
        device=self.device)
self.sae_0.load_weights(*self.sae_weights_0.tensors)
del self.sae_weights_0
self.sae_weights_1 = build_stub_sae(
    d_model=self.model_config.hidden_size,
    d_sae=65536,
    activation="relu",
    seed=1)
with app_memory_pool("sae_1"):
    self.sae_1 = SparseAutoEncoder(
        d_model=self.model_config.hidden_size,
        d_sae=65536,
        max_tokens=self.max_num_tokens,
        activation="relu",
        dtype=self.model_config.dtype,
        device=self.device)
self.sae_1.load_weights(*self.sae_weights_1.tensors)
del self.sae_weights_1

# === INSTALL (after load_model) ===

# >>> XMIX-APPLY file=vllm/v1/worker/gpu_model_runner.py anchor=runner_postload <<<
# >>> DESTINATION: gpu_model_runner — after load_model (install hooks + wire buffers) <<<

# vllm/activations_extractor/applications/xmix_examples/sae_2_layers_multi.xmix:61  m.read(self.sae_0.run).layers([0]).submodule("mlp.post")
register_app("sae_0",
    ['sae_fused_encode_decode_kernel', 'sae_writeback_kernel'],
    self.sae_0.run)
# steer SparseAutoEncoder on layers [0] at 'mlp.post' (flag 'r')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if idx in (0,):
        layer.set_post_mlp_hook(make_hook("sae_0"), "r")

# vllm/activations_extractor/applications/xmix_examples/sae_2_layers_multi.xmix:62  m.read(self.sae_1.run).layers([1]).submodule("mlp.post")
register_app("sae_1",
    ['sae_fused_encode_decode_kernel', 'sae_writeback_kernel'],
    self.sae_1.run)
# steer SparseAutoEncoder on layers [1] at 'mlp.post' (flag 'r')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if idx in (1,):
        layer.set_post_mlp_hook(make_hook("sae_1"), "r")
