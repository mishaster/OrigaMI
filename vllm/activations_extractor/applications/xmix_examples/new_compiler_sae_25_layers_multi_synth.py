# xmix synthesized from sae_25_layers_multi.xmix  (model: llama)
# assumes in scope: app_bit, make_hook, register_app, torch
# every app is toggleable via POST /v1/custom_kernel_disable (app_key or kernel alias)
#
# Excerpts are grouped by destination. Each '# >>> XMIX-APPLY file=… anchor=… <<<'
# tag is read by the apply tool to splice the block below it at that anchor;
# the '# >>> DESTINATION: … <<<' banner is the human-readable label.
# >>> XMIX-FOOTPRINT flag=r submodule=mlp.post layers=0 <<<
# >>> XMIX-FOOTPRINT flag=r submodule=mlp.post layers=1 <<<
# >>> XMIX-FOOTPRINT flag=r submodule=mlp.post layers=2 <<<
# >>> XMIX-FOOTPRINT flag=r submodule=mlp.post layers=3 <<<
# >>> XMIX-FOOTPRINT flag=r submodule=mlp.post layers=4 <<<
# >>> XMIX-FOOTPRINT flag=r submodule=mlp.post layers=5 <<<
# >>> XMIX-FOOTPRINT flag=r submodule=mlp.post layers=6 <<<
# >>> XMIX-FOOTPRINT flag=r submodule=mlp.post layers=7 <<<
# >>> XMIX-FOOTPRINT flag=r submodule=mlp.post layers=8 <<<
# >>> XMIX-FOOTPRINT flag=r submodule=mlp.post layers=9 <<<
# >>> XMIX-FOOTPRINT flag=r submodule=mlp.post layers=10 <<<
# >>> XMIX-FOOTPRINT flag=r submodule=mlp.post layers=11 <<<
# >>> XMIX-FOOTPRINT flag=r submodule=mlp.post layers=12 <<<
# >>> XMIX-FOOTPRINT flag=r submodule=mlp.post layers=13 <<<
# >>> XMIX-FOOTPRINT flag=r submodule=mlp.post layers=14 <<<
# >>> XMIX-FOOTPRINT flag=r submodule=mlp.post layers=15 <<<
# >>> XMIX-FOOTPRINT flag=r submodule=mlp.post layers=16 <<<
# >>> XMIX-FOOTPRINT flag=r submodule=mlp.post layers=17 <<<
# >>> XMIX-FOOTPRINT flag=r submodule=mlp.post layers=18 <<<
# >>> XMIX-FOOTPRINT flag=r submodule=mlp.post layers=19 <<<
# >>> XMIX-FOOTPRINT flag=r submodule=mlp.post layers=20 <<<
# >>> XMIX-FOOTPRINT flag=r submodule=mlp.post layers=21 <<<
# >>> XMIX-FOOTPRINT flag=r submodule=mlp.post layers=22 <<<
# >>> XMIX-FOOTPRINT flag=r submodule=mlp.post layers=23 <<<
# >>> XMIX-FOOTPRINT flag=r submodule=mlp.post layers=24 <<<
# >>> XMIX-DEFINES name=self.sae_weights_0 <<<
# >>> XMIX-DEFINES name=self.sae_0 <<<
# >>> XMIX-DEFINES name=self.sae_weights_1 <<<
# >>> XMIX-DEFINES name=self.sae_1 <<<
# >>> XMIX-DEFINES name=self.sae_weights_2 <<<
# >>> XMIX-DEFINES name=self.sae_2 <<<
# >>> XMIX-DEFINES name=self.sae_weights_3 <<<
# >>> XMIX-DEFINES name=self.sae_3 <<<
# >>> XMIX-DEFINES name=self.sae_weights_4 <<<
# >>> XMIX-DEFINES name=self.sae_4 <<<
# >>> XMIX-DEFINES name=self.sae_weights_5 <<<
# >>> XMIX-DEFINES name=self.sae_5 <<<
# >>> XMIX-DEFINES name=self.sae_weights_6 <<<
# >>> XMIX-DEFINES name=self.sae_6 <<<
# >>> XMIX-DEFINES name=self.sae_weights_7 <<<
# >>> XMIX-DEFINES name=self.sae_7 <<<
# >>> XMIX-DEFINES name=self.sae_weights_8 <<<
# >>> XMIX-DEFINES name=self.sae_8 <<<
# >>> XMIX-DEFINES name=self.sae_weights_9 <<<
# >>> XMIX-DEFINES name=self.sae_9 <<<
# >>> XMIX-DEFINES name=self.sae_weights_10 <<<
# >>> XMIX-DEFINES name=self.sae_10 <<<
# >>> XMIX-DEFINES name=self.sae_weights_11 <<<
# >>> XMIX-DEFINES name=self.sae_11 <<<
# >>> XMIX-DEFINES name=self.sae_weights_12 <<<
# >>> XMIX-DEFINES name=self.sae_12 <<<
# >>> XMIX-DEFINES name=self.sae_weights_13 <<<
# >>> XMIX-DEFINES name=self.sae_13 <<<
# >>> XMIX-DEFINES name=self.sae_weights_14 <<<
# >>> XMIX-DEFINES name=self.sae_14 <<<
# >>> XMIX-DEFINES name=self.sae_weights_15 <<<
# >>> XMIX-DEFINES name=self.sae_15 <<<
# >>> XMIX-DEFINES name=self.sae_weights_16 <<<
# >>> XMIX-DEFINES name=self.sae_16 <<<
# >>> XMIX-DEFINES name=self.sae_weights_17 <<<
# >>> XMIX-DEFINES name=self.sae_17 <<<
# >>> XMIX-DEFINES name=self.sae_weights_18 <<<
# >>> XMIX-DEFINES name=self.sae_18 <<<
# >>> XMIX-DEFINES name=self.sae_weights_19 <<<
# >>> XMIX-DEFINES name=self.sae_19 <<<
# >>> XMIX-DEFINES name=self.sae_weights_20 <<<
# >>> XMIX-DEFINES name=self.sae_20 <<<
# >>> XMIX-DEFINES name=self.sae_weights_21 <<<
# >>> XMIX-DEFINES name=self.sae_21 <<<
# >>> XMIX-DEFINES name=self.sae_weights_22 <<<
# >>> XMIX-DEFINES name=self.sae_22 <<<
# >>> XMIX-DEFINES name=self.sae_weights_23 <<<
# >>> XMIX-DEFINES name=self.sae_23 <<<
# >>> XMIX-DEFINES name=self.sae_weights_24 <<<
# >>> XMIX-DEFINES name=self.sae_24 <<<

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
self.sae_weights_2 = build_stub_sae(
    d_model=self.model_config.hidden_size,
    d_sae=65536,
    activation="relu",
    seed=2)
with app_memory_pool("sae_2"):
    self.sae_2 = SparseAutoEncoder(
        d_model=self.model_config.hidden_size,
        d_sae=65536,
        max_tokens=self.max_num_tokens,
        activation="relu",
        dtype=self.model_config.dtype,
        device=self.device)
self.sae_2.load_weights(*self.sae_weights_2.tensors)
del self.sae_weights_2
self.sae_weights_3 = build_stub_sae(
    d_model=self.model_config.hidden_size,
    d_sae=65536,
    activation="relu",
    seed=3)
with app_memory_pool("sae_3"):
    self.sae_3 = SparseAutoEncoder(
        d_model=self.model_config.hidden_size,
        d_sae=65536,
        max_tokens=self.max_num_tokens,
        activation="relu",
        dtype=self.model_config.dtype,
        device=self.device)
self.sae_3.load_weights(*self.sae_weights_3.tensors)
del self.sae_weights_3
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
self.sae_weights_5 = build_stub_sae(
    d_model=self.model_config.hidden_size,
    d_sae=65536,
    activation="relu",
    seed=5)
with app_memory_pool("sae_5"):
    self.sae_5 = SparseAutoEncoder(
        d_model=self.model_config.hidden_size,
        d_sae=65536,
        max_tokens=self.max_num_tokens,
        activation="relu",
        dtype=self.model_config.dtype,
        device=self.device)
self.sae_5.load_weights(*self.sae_weights_5.tensors)
del self.sae_weights_5
self.sae_weights_6 = build_stub_sae(
    d_model=self.model_config.hidden_size,
    d_sae=65536,
    activation="relu",
    seed=6)
with app_memory_pool("sae_6"):
    self.sae_6 = SparseAutoEncoder(
        d_model=self.model_config.hidden_size,
        d_sae=65536,
        max_tokens=self.max_num_tokens,
        activation="relu",
        dtype=self.model_config.dtype,
        device=self.device)
self.sae_6.load_weights(*self.sae_weights_6.tensors)
del self.sae_weights_6
self.sae_weights_7 = build_stub_sae(
    d_model=self.model_config.hidden_size,
    d_sae=65536,
    activation="relu",
    seed=7)
with app_memory_pool("sae_7"):
    self.sae_7 = SparseAutoEncoder(
        d_model=self.model_config.hidden_size,
        d_sae=65536,
        max_tokens=self.max_num_tokens,
        activation="relu",
        dtype=self.model_config.dtype,
        device=self.device)
self.sae_7.load_weights(*self.sae_weights_7.tensors)
del self.sae_weights_7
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
self.sae_weights_9 = build_stub_sae(
    d_model=self.model_config.hidden_size,
    d_sae=65536,
    activation="relu",
    seed=9)
with app_memory_pool("sae_9"):
    self.sae_9 = SparseAutoEncoder(
        d_model=self.model_config.hidden_size,
        d_sae=65536,
        max_tokens=self.max_num_tokens,
        activation="relu",
        dtype=self.model_config.dtype,
        device=self.device)
self.sae_9.load_weights(*self.sae_weights_9.tensors)
del self.sae_weights_9
self.sae_weights_10 = build_stub_sae(
    d_model=self.model_config.hidden_size,
    d_sae=65536,
    activation="relu",
    seed=10)
with app_memory_pool("sae_10"):
    self.sae_10 = SparseAutoEncoder(
        d_model=self.model_config.hidden_size,
        d_sae=65536,
        max_tokens=self.max_num_tokens,
        activation="relu",
        dtype=self.model_config.dtype,
        device=self.device)
self.sae_10.load_weights(*self.sae_weights_10.tensors)
del self.sae_weights_10
self.sae_weights_11 = build_stub_sae(
    d_model=self.model_config.hidden_size,
    d_sae=65536,
    activation="relu",
    seed=11)
with app_memory_pool("sae_11"):
    self.sae_11 = SparseAutoEncoder(
        d_model=self.model_config.hidden_size,
        d_sae=65536,
        max_tokens=self.max_num_tokens,
        activation="relu",
        dtype=self.model_config.dtype,
        device=self.device)
self.sae_11.load_weights(*self.sae_weights_11.tensors)
del self.sae_weights_11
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
self.sae_weights_13 = build_stub_sae(
    d_model=self.model_config.hidden_size,
    d_sae=65536,
    activation="relu",
    seed=13)
with app_memory_pool("sae_13"):
    self.sae_13 = SparseAutoEncoder(
        d_model=self.model_config.hidden_size,
        d_sae=65536,
        max_tokens=self.max_num_tokens,
        activation="relu",
        dtype=self.model_config.dtype,
        device=self.device)
self.sae_13.load_weights(*self.sae_weights_13.tensors)
del self.sae_weights_13
self.sae_weights_14 = build_stub_sae(
    d_model=self.model_config.hidden_size,
    d_sae=65536,
    activation="relu",
    seed=14)
with app_memory_pool("sae_14"):
    self.sae_14 = SparseAutoEncoder(
        d_model=self.model_config.hidden_size,
        d_sae=65536,
        max_tokens=self.max_num_tokens,
        activation="relu",
        dtype=self.model_config.dtype,
        device=self.device)
self.sae_14.load_weights(*self.sae_weights_14.tensors)
del self.sae_weights_14
self.sae_weights_15 = build_stub_sae(
    d_model=self.model_config.hidden_size,
    d_sae=65536,
    activation="relu",
    seed=15)
with app_memory_pool("sae_15"):
    self.sae_15 = SparseAutoEncoder(
        d_model=self.model_config.hidden_size,
        d_sae=65536,
        max_tokens=self.max_num_tokens,
        activation="relu",
        dtype=self.model_config.dtype,
        device=self.device)
self.sae_15.load_weights(*self.sae_weights_15.tensors)
del self.sae_weights_15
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
self.sae_weights_17 = build_stub_sae(
    d_model=self.model_config.hidden_size,
    d_sae=65536,
    activation="relu",
    seed=17)
with app_memory_pool("sae_17"):
    self.sae_17 = SparseAutoEncoder(
        d_model=self.model_config.hidden_size,
        d_sae=65536,
        max_tokens=self.max_num_tokens,
        activation="relu",
        dtype=self.model_config.dtype,
        device=self.device)
self.sae_17.load_weights(*self.sae_weights_17.tensors)
del self.sae_weights_17
self.sae_weights_18 = build_stub_sae(
    d_model=self.model_config.hidden_size,
    d_sae=65536,
    activation="relu",
    seed=18)
with app_memory_pool("sae_18"):
    self.sae_18 = SparseAutoEncoder(
        d_model=self.model_config.hidden_size,
        d_sae=65536,
        max_tokens=self.max_num_tokens,
        activation="relu",
        dtype=self.model_config.dtype,
        device=self.device)
self.sae_18.load_weights(*self.sae_weights_18.tensors)
del self.sae_weights_18
self.sae_weights_19 = build_stub_sae(
    d_model=self.model_config.hidden_size,
    d_sae=65536,
    activation="relu",
    seed=19)
with app_memory_pool("sae_19"):
    self.sae_19 = SparseAutoEncoder(
        d_model=self.model_config.hidden_size,
        d_sae=65536,
        max_tokens=self.max_num_tokens,
        activation="relu",
        dtype=self.model_config.dtype,
        device=self.device)
self.sae_19.load_weights(*self.sae_weights_19.tensors)
del self.sae_weights_19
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
self.sae_weights_21 = build_stub_sae(
    d_model=self.model_config.hidden_size,
    d_sae=65536,
    activation="relu",
    seed=21)
with app_memory_pool("sae_21"):
    self.sae_21 = SparseAutoEncoder(
        d_model=self.model_config.hidden_size,
        d_sae=65536,
        max_tokens=self.max_num_tokens,
        activation="relu",
        dtype=self.model_config.dtype,
        device=self.device)
self.sae_21.load_weights(*self.sae_weights_21.tensors)
del self.sae_weights_21
self.sae_weights_22 = build_stub_sae(
    d_model=self.model_config.hidden_size,
    d_sae=65536,
    activation="relu",
    seed=22)
with app_memory_pool("sae_22"):
    self.sae_22 = SparseAutoEncoder(
        d_model=self.model_config.hidden_size,
        d_sae=65536,
        max_tokens=self.max_num_tokens,
        activation="relu",
        dtype=self.model_config.dtype,
        device=self.device)
self.sae_22.load_weights(*self.sae_weights_22.tensors)
del self.sae_weights_22
self.sae_weights_23 = build_stub_sae(
    d_model=self.model_config.hidden_size,
    d_sae=65536,
    activation="relu",
    seed=23)
with app_memory_pool("sae_23"):
    self.sae_23 = SparseAutoEncoder(
        d_model=self.model_config.hidden_size,
        d_sae=65536,
        max_tokens=self.max_num_tokens,
        activation="relu",
        dtype=self.model_config.dtype,
        device=self.device)
self.sae_23.load_weights(*self.sae_weights_23.tensors)
del self.sae_weights_23
self.sae_weights_24 = build_stub_sae(
    d_model=self.model_config.hidden_size,
    d_sae=65536,
    activation="relu",
    seed=24)
with app_memory_pool("sae_24"):
    self.sae_24 = SparseAutoEncoder(
        d_model=self.model_config.hidden_size,
        d_sae=65536,
        max_tokens=self.max_num_tokens,
        activation="relu",
        dtype=self.model_config.dtype,
        device=self.device)
self.sae_24.load_weights(*self.sae_weights_24.tensors)
del self.sae_weights_24

# === INSTALL (after load_model) ===

# >>> XMIX-APPLY file=vllm/v1/worker/gpu_model_runner.py anchor=runner_postload <<<
# >>> DESTINATION: gpu_model_runner — after load_model (install hooks + wire buffers) <<<

# sae_25_layers_multi.xmix:452  m.read(self.sae_0.run).layers([0]).submodule("mlp.post")
register_app("sae_0",
    ['sae_fused_encode_decode_kernel', 'sae_writeback_kernel'],
    self.sae_0.run)
# steer SparseAutoEncoder on layers [0] at 'mlp.post' (flag 'r')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if idx in (0,):
        layer.set_post_mlp_hook(make_hook("sae_0"), "r")

# sae_25_layers_multi.xmix:453  m.read(self.sae_1.run).layers([1]).submodule("mlp.post")
register_app("sae_1",
    ['sae_fused_encode_decode_kernel', 'sae_writeback_kernel'],
    self.sae_1.run)
# steer SparseAutoEncoder on layers [1] at 'mlp.post' (flag 'r')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if idx in (1,):
        layer.set_post_mlp_hook(make_hook("sae_1"), "r")

# sae_25_layers_multi.xmix:454  m.read(self.sae_2.run).layers([2]).submodule("mlp.post")
register_app("sae_2",
    ['sae_fused_encode_decode_kernel', 'sae_writeback_kernel'],
    self.sae_2.run)
# steer SparseAutoEncoder on layers [2] at 'mlp.post' (flag 'r')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if idx in (2,):
        layer.set_post_mlp_hook(make_hook("sae_2"), "r")

# sae_25_layers_multi.xmix:455  m.read(self.sae_3.run).layers([3]).submodule("mlp.post")
register_app("sae_3",
    ['sae_fused_encode_decode_kernel', 'sae_writeback_kernel'],
    self.sae_3.run)
# steer SparseAutoEncoder on layers [3] at 'mlp.post' (flag 'r')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if idx in (3,):
        layer.set_post_mlp_hook(make_hook("sae_3"), "r")

# sae_25_layers_multi.xmix:456  m.read(self.sae_4.run).layers([4]).submodule("mlp.post")
register_app("sae_4",
    ['sae_fused_encode_decode_kernel', 'sae_writeback_kernel'],
    self.sae_4.run)
# steer SparseAutoEncoder on layers [4] at 'mlp.post' (flag 'r')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if idx in (4,):
        layer.set_post_mlp_hook(make_hook("sae_4"), "r")

# sae_25_layers_multi.xmix:457  m.read(self.sae_5.run).layers([5]).submodule("mlp.post")
register_app("sae_5",
    ['sae_fused_encode_decode_kernel', 'sae_writeback_kernel'],
    self.sae_5.run)
# steer SparseAutoEncoder on layers [5] at 'mlp.post' (flag 'r')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if idx in (5,):
        layer.set_post_mlp_hook(make_hook("sae_5"), "r")

# sae_25_layers_multi.xmix:458  m.read(self.sae_6.run).layers([6]).submodule("mlp.post")
register_app("sae_6",
    ['sae_fused_encode_decode_kernel', 'sae_writeback_kernel'],
    self.sae_6.run)
# steer SparseAutoEncoder on layers [6] at 'mlp.post' (flag 'r')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if idx in (6,):
        layer.set_post_mlp_hook(make_hook("sae_6"), "r")

# sae_25_layers_multi.xmix:459  m.read(self.sae_7.run).layers([7]).submodule("mlp.post")
register_app("sae_7",
    ['sae_fused_encode_decode_kernel', 'sae_writeback_kernel'],
    self.sae_7.run)
# steer SparseAutoEncoder on layers [7] at 'mlp.post' (flag 'r')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if idx in (7,):
        layer.set_post_mlp_hook(make_hook("sae_7"), "r")

# sae_25_layers_multi.xmix:460  m.read(self.sae_8.run).layers([8]).submodule("mlp.post")
register_app("sae_8",
    ['sae_fused_encode_decode_kernel', 'sae_writeback_kernel'],
    self.sae_8.run)
# steer SparseAutoEncoder on layers [8] at 'mlp.post' (flag 'r')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if idx in (8,):
        layer.set_post_mlp_hook(make_hook("sae_8"), "r")

# sae_25_layers_multi.xmix:461  m.read(self.sae_9.run).layers([9]).submodule("mlp.post")
register_app("sae_9",
    ['sae_fused_encode_decode_kernel', 'sae_writeback_kernel'],
    self.sae_9.run)
# steer SparseAutoEncoder on layers [9] at 'mlp.post' (flag 'r')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if idx in (9,):
        layer.set_post_mlp_hook(make_hook("sae_9"), "r")

# sae_25_layers_multi.xmix:462  m.read(self.sae_10.run).layers([10]).submodule("mlp.post")
register_app("sae_10",
    ['sae_fused_encode_decode_kernel', 'sae_writeback_kernel'],
    self.sae_10.run)
# steer SparseAutoEncoder on layers [10] at 'mlp.post' (flag 'r')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if idx in (10,):
        layer.set_post_mlp_hook(make_hook("sae_10"), "r")

# sae_25_layers_multi.xmix:463  m.read(self.sae_11.run).layers([11]).submodule("mlp.post")
register_app("sae_11",
    ['sae_fused_encode_decode_kernel', 'sae_writeback_kernel'],
    self.sae_11.run)
# steer SparseAutoEncoder on layers [11] at 'mlp.post' (flag 'r')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if idx in (11,):
        layer.set_post_mlp_hook(make_hook("sae_11"), "r")

# sae_25_layers_multi.xmix:464  m.read(self.sae_12.run).layers([12]).submodule("mlp.post")
register_app("sae_12",
    ['sae_fused_encode_decode_kernel', 'sae_writeback_kernel'],
    self.sae_12.run)
# steer SparseAutoEncoder on layers [12] at 'mlp.post' (flag 'r')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if idx in (12,):
        layer.set_post_mlp_hook(make_hook("sae_12"), "r")

# sae_25_layers_multi.xmix:465  m.read(self.sae_13.run).layers([13]).submodule("mlp.post")
register_app("sae_13",
    ['sae_fused_encode_decode_kernel', 'sae_writeback_kernel'],
    self.sae_13.run)
# steer SparseAutoEncoder on layers [13] at 'mlp.post' (flag 'r')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if idx in (13,):
        layer.set_post_mlp_hook(make_hook("sae_13"), "r")

# sae_25_layers_multi.xmix:466  m.read(self.sae_14.run).layers([14]).submodule("mlp.post")
register_app("sae_14",
    ['sae_fused_encode_decode_kernel', 'sae_writeback_kernel'],
    self.sae_14.run)
# steer SparseAutoEncoder on layers [14] at 'mlp.post' (flag 'r')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if idx in (14,):
        layer.set_post_mlp_hook(make_hook("sae_14"), "r")

# sae_25_layers_multi.xmix:467  m.read(self.sae_15.run).layers([15]).submodule("mlp.post")
register_app("sae_15",
    ['sae_fused_encode_decode_kernel', 'sae_writeback_kernel'],
    self.sae_15.run)
# steer SparseAutoEncoder on layers [15] at 'mlp.post' (flag 'r')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if idx in (15,):
        layer.set_post_mlp_hook(make_hook("sae_15"), "r")

# sae_25_layers_multi.xmix:468  m.read(self.sae_16.run).layers([16]).submodule("mlp.post")
register_app("sae_16",
    ['sae_fused_encode_decode_kernel', 'sae_writeback_kernel'],
    self.sae_16.run)
# steer SparseAutoEncoder on layers [16] at 'mlp.post' (flag 'r')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if idx in (16,):
        layer.set_post_mlp_hook(make_hook("sae_16"), "r")

# sae_25_layers_multi.xmix:469  m.read(self.sae_17.run).layers([17]).submodule("mlp.post")
register_app("sae_17",
    ['sae_fused_encode_decode_kernel', 'sae_writeback_kernel'],
    self.sae_17.run)
# steer SparseAutoEncoder on layers [17] at 'mlp.post' (flag 'r')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if idx in (17,):
        layer.set_post_mlp_hook(make_hook("sae_17"), "r")

# sae_25_layers_multi.xmix:470  m.read(self.sae_18.run).layers([18]).submodule("mlp.post")
register_app("sae_18",
    ['sae_fused_encode_decode_kernel', 'sae_writeback_kernel'],
    self.sae_18.run)
# steer SparseAutoEncoder on layers [18] at 'mlp.post' (flag 'r')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if idx in (18,):
        layer.set_post_mlp_hook(make_hook("sae_18"), "r")

# sae_25_layers_multi.xmix:471  m.read(self.sae_19.run).layers([19]).submodule("mlp.post")
register_app("sae_19",
    ['sae_fused_encode_decode_kernel', 'sae_writeback_kernel'],
    self.sae_19.run)
# steer SparseAutoEncoder on layers [19] at 'mlp.post' (flag 'r')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if idx in (19,):
        layer.set_post_mlp_hook(make_hook("sae_19"), "r")

# sae_25_layers_multi.xmix:472  m.read(self.sae_20.run).layers([20]).submodule("mlp.post")
register_app("sae_20",
    ['sae_fused_encode_decode_kernel', 'sae_writeback_kernel'],
    self.sae_20.run)
# steer SparseAutoEncoder on layers [20] at 'mlp.post' (flag 'r')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if idx in (20,):
        layer.set_post_mlp_hook(make_hook("sae_20"), "r")

# sae_25_layers_multi.xmix:473  m.read(self.sae_21.run).layers([21]).submodule("mlp.post")
register_app("sae_21",
    ['sae_fused_encode_decode_kernel', 'sae_writeback_kernel'],
    self.sae_21.run)
# steer SparseAutoEncoder on layers [21] at 'mlp.post' (flag 'r')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if idx in (21,):
        layer.set_post_mlp_hook(make_hook("sae_21"), "r")

# sae_25_layers_multi.xmix:474  m.read(self.sae_22.run).layers([22]).submodule("mlp.post")
register_app("sae_22",
    ['sae_fused_encode_decode_kernel', 'sae_writeback_kernel'],
    self.sae_22.run)
# steer SparseAutoEncoder on layers [22] at 'mlp.post' (flag 'r')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if idx in (22,):
        layer.set_post_mlp_hook(make_hook("sae_22"), "r")

# sae_25_layers_multi.xmix:475  m.read(self.sae_23.run).layers([23]).submodule("mlp.post")
register_app("sae_23",
    ['sae_fused_encode_decode_kernel', 'sae_writeback_kernel'],
    self.sae_23.run)
# steer SparseAutoEncoder on layers [23] at 'mlp.post' (flag 'r')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if idx in (23,):
        layer.set_post_mlp_hook(make_hook("sae_23"), "r")

# sae_25_layers_multi.xmix:476  m.read(self.sae_24.run).layers([24]).submodule("mlp.post")
register_app("sae_24",
    ['sae_fused_encode_decode_kernel', 'sae_writeback_kernel'],
    self.sae_24.run)
# steer SparseAutoEncoder on layers [24] at 'mlp.post' (flag 'r')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if idx in (24,):
        layer.set_post_mlp_hook(make_hook("sae_24"), "r")
