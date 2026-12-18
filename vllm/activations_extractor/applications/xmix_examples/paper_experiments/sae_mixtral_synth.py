# xmix synthesized from vllm/activations_extractor/applications/xmix_examples/paper_experiments/sae_mixtral.xmix  (model: mixtral)
# assumes in scope: app_bit, make_hook, register_app, torch
# every app is toggleable via POST /v1/custom_kernel_disable (app_key or kernel alias)
#
# Excerpts are grouped by destination. Each '# >>> XMIX-APPLY file=… anchor=… <<<'
# tag is read by the apply tool to splice the block below it at that anchor;
# the '# >>> DESTINATION: … <<<' banner is the human-readable label.
# >>> XMIX-FOOTPRINT flag=r submodule=moe.post layers=20 <<<
# >>> XMIX-DEFINES name=self.sae_weights_20 <<<
# >>> XMIX-DEFINES name=self.sae_20 <<<

# === SETUP (construct once — see destinations) ===

# --- user preamble (verbatim) ---

# >>> XMIX-APPLY file=vllm/v1/worker/gpu_model_runner.py anchor=runner_setup <<<
# >>> DESTINATION: gpu_model_runner — constructed once (e.g. in __init__/setup) <<<
from vllm.activations_extractor.sparse_autoencoder import SparseAutoEncoder
from vllm.activations_extractor.sae_loader import build_stub_sae
self.sae_weights_20 = build_stub_sae(
    d_model=self.model_config.hidden_size,
    d_sae=65536,
    activation="relu",
    seed=42)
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

# vllm/activations_extractor/applications/xmix_examples/paper_experiments/sae_mixtral.xmix:73  m.read(self.sae_20.run).layers([20]).submodule("moe.post")
register_app("sae_20",
    ['sae_fused_encode_decode_kernel', 'sae_writeback_kernel'],
    self.sae_20.run)
# steer SparseAutoEncoder on layers [20] at 'moe.post' (flag 'r')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if idx in (20,):
        layer.set_post_moe_hook(make_hook("sae_20"), "r")
