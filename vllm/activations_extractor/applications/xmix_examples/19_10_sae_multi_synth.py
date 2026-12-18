# xmix synthesized from vllm/activations_extractor/applications/xmix_examples/sae_multi.xmix  (model: llama)
# assumes in scope: app_bit, make_hook, register_app, torch
# every app is toggleable via POST /v1/custom_kernel_disable (app_key or kernel alias)
#
# Excerpts are grouped by destination. Each '# >>> XMIX-APPLY file=… anchor=… <<<'
# tag is read by the apply tool to splice the block below it at that anchor;
# the '# >>> DESTINATION: … <<<' banner is the human-readable label.
# >>> XMIX-FOOTPRINT flag=r submodule=mlp.post layers=4 <<<
# >>> XMIX-FOOTPRINT flag=r submodule=mlp.post layers=8 <<<
# >>> XMIX-FOOTPRINT flag=r submodule=mlp.post layers=12 <<<
# >>> XMIX-FOOTPRINT flag=r submodule=mlp.post layers=16 <<<
# >>> XMIX-FOOTPRINT flag=r submodule=mlp.post layers=20 <<<
# >>> XMIX-DEFINES name=self.sae_weights_4 <<<
# >>> XMIX-DEFINES name=self.sae_4 <<<
# >>> XMIX-DEFINES name=self.sae_weights_8 <<<
# >>> XMIX-DEFINES name=self.sae_8 <<<
# >>> XMIX-DEFINES name=self.sae_weights_12 <<<
# >>> XMIX-DEFINES name=self.sae_12 <<<
# >>> XMIX-DEFINES name=self.sae_weights_16 <<<
# >>> XMIX-DEFINES name=self.sae_16 <<<
# >>> XMIX-DEFINES name=self.sae_weights_20 <<<
# >>> XMIX-DEFINES name=self.sae_20 <<<

# === SETUP (construct once — see destinations) ===

# --- user preamble (verbatim) ---

# >>> XMIX-APPLY file=vllm/v1/worker/gpu_model_runner.py anchor=runner_setup <<<
# >>> DESTINATION: gpu_model_runner — constructed once (e.g. in __init__/setup) <<<
from vllm.activations_extractor.sparse_autoencoder import SparseAutoEncoder
from vllm.activations_extractor.sae_loader import build_stub_sae
self.sae_weights_4 = build_stub_sae(
    d_model=self.model_config.hidden_size,
    d_sae=65536,
    activation="relu",
    seed=4)
with app_memory_pool("sae_4"):
    self.sae_4 = SparseAutoEncoder(
        d_model=self.model_config.hidden_size,
        d_sae=65536,
        max_tokens=self.max_num_tokens,
        activation="relu",
        dtype=self.model_config.dtype,
        device=self.device)
self.sae_4.load_weights(*self.sae_weights_4.tensors)
del self.sae_weights_4
self.sae_weights_8 = build_stub_sae(
    d_model=self.model_config.hidden_size,
    d_sae=65536,
    activation="relu",
    seed=8)
with app_memory_pool("sae_8"):
    self.sae_8 = SparseAutoEncoder(
        d_model=self.model_config.hidden_size,
        d_sae=65536,
        max_tokens=self.max_num_tokens,
        activation="relu",
        dtype=self.model_config.dtype,
        device=self.device)
self.sae_8.load_weights(*self.sae_weights_8.tensors)
del self.sae_weights_8
self.sae_weights_12 = build_stub_sae(
    d_model=self.model_config.hidden_size,
    d_sae=65536,
    activation="relu",
    seed=12)
with app_memory_pool("sae_12"):
    self.sae_12 = SparseAutoEncoder(
        d_model=self.model_config.hidden_size,
        d_sae=65536,
        max_tokens=self.max_num_tokens,
        activation="relu",
        dtype=self.model_config.dtype,
        device=self.device)
self.sae_12.load_weights(*self.sae_weights_12.tensors)
del self.sae_weights_12
self.sae_weights_16 = build_stub_sae(
    d_model=self.model_config.hidden_size,
    d_sae=65536,
    activation="relu",
    seed=16)
with app_memory_pool("sae_16"):
    self.sae_16 = SparseAutoEncoder(
        d_model=self.model_config.hidden_size,
        d_sae=65536,
        max_tokens=self.max_num_tokens,
        activation="relu",
        dtype=self.model_config.dtype,
        device=self.device)
self.sae_16.load_weights(*self.sae_weights_16.tensors)
del self.sae_weights_16
self.sae_weights_20 = build_stub_sae(
    d_model=self.model_config.hidden_size,
    d_sae=65536,
    activation="relu",
    seed=20)
with app_memory_pool("sae_20"):
    self.sae_20 = SparseAutoEncoder(
        d_model=self.model_config.hidden_size,
        d_sae=65536,
        max_tokens=self.max_num_tokens,
        activation="relu",
        dtype=self.model_config.dtype,
        device=self.device)
self.sae_20.load_weights(*self.sae_weights_20.tensors)
del self.sae_weights_20

# === INSTALL (after load_model) ===

# >>> XMIX-APPLY file=vllm/v1/worker/gpu_model_runner.py anchor=runner_postload <<<
# >>> DESTINATION: gpu_model_runner — after load_model (install hooks + wire buffers) <<<

# vllm/activations_extractor/applications/xmix_examples/sae_multi.xmix:110  m.read(self.sae_4.run).layers([4]).submodule("mlp.post")
register_app("sae_4",
    ['sae_fused_encode_decode_kernel', 'sae_writeback_kernel'],
    self.sae_4.run)
# steer SparseAutoEncoder on layers [4] at 'mlp.post' (flag 'r')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if idx in (4,):
        layer.set_post_mlp_hook(make_hook("sae_4"), "r")

# vllm/activations_extractor/applications/xmix_examples/sae_multi.xmix:111  m.read(self.sae_8.run).layers([8]).submodule("mlp.post")
register_app("sae_8",
    ['sae_fused_encode_decode_kernel', 'sae_writeback_kernel'],
    self.sae_8.run)
# steer SparseAutoEncoder on layers [8] at 'mlp.post' (flag 'r')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if idx in (8,):
        layer.set_post_mlp_hook(make_hook("sae_8"), "r")

# vllm/activations_extractor/applications/xmix_examples/sae_multi.xmix:112  m.read(self.sae_12.run).layers([12]).submodule("mlp.post")
register_app("sae_12",
    ['sae_fused_encode_decode_kernel', 'sae_writeback_kernel'],
    self.sae_12.run)
# steer SparseAutoEncoder on layers [12] at 'mlp.post' (flag 'r')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if idx in (12,):
        layer.set_post_mlp_hook(make_hook("sae_12"), "r")

# vllm/activations_extractor/applications/xmix_examples/sae_multi.xmix:113  m.read(self.sae_16.run).layers([16]).submodule("mlp.post")
register_app("sae_16",
    ['sae_fused_encode_decode_kernel', 'sae_writeback_kernel'],
    self.sae_16.run)
# steer SparseAutoEncoder on layers [16] at 'mlp.post' (flag 'r')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if idx in (16,):
        layer.set_post_mlp_hook(make_hook("sae_16"), "r")

# vllm/activations_extractor/applications/xmix_examples/sae_multi.xmix:114  m.read(self.sae_20.run).layers([20]).submodule("mlp.post")
register_app("sae_20",
    ['sae_fused_encode_decode_kernel', 'sae_writeback_kernel'],
    self.sae_20.run)
# steer SparseAutoEncoder on layers [20] at 'mlp.post' (flag 'r')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if idx in (20,):
        layer.set_post_mlp_hook(make_hook("sae_20"), "r")
