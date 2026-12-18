# xmix synthesized from vllm/activations_extractor/applications/xmix_examples/paper_experiments/dominance_mistral_large.xmix  (model: llama)
# assumes in scope: app_bit, make_hook, register_app, torch
# every app is toggleable via POST /v1/custom_kernel_disable (app_key or kernel alias)
#
# Excerpts are grouped by destination. Each '# >>> XMIX-APPLY file=… anchor=… <<<'
# tag is read by the apply tool to splice the block below it at that anchor;
# the '# >>> DESTINATION: … <<<' banner is the human-readable label.
# >>> XMIX-FOOTPRINT flag=r submodule=attention.post layers=41,42,43,44,45,46,47 <<<
# >>> XMIX-DEFINES name=self.dominance_scores <<<
# >>> XMIX-DEFINES name=self.dominance <<<

# === SETUP (construct once — see destinations) ===

# --- user preamble (verbatim) ---

# >>> XMIX-APPLY file=vllm/v1/worker/gpu_model_runner.py anchor=runner_setup <<<
# >>> DESTINATION: gpu_model_runner — constructed once (e.g. in __init__/setup) <<<
from vllm.v1.attention.ops.attn_score_export import (
    AttnDominanceExport,
    AttnScoreExportContext,
)
self.dominance_scores = AttnScoreExportContext(
    max_num_reqs=self.max_num_reqs,
    num_q_heads=self.num_query_heads,
    max_sources=2048,
    max_model_len=self.max_model_len,
    block_size=self.cache_config.block_size,
    device=self.device,
    layers=list(range(41, 48)))
self.dominance = AttnDominanceExport(
    scores=self.dominance_scores,
    hidden_size=self.model_config.hidden_size,
    head_dim=self.model_config.get_head_size(),
    model_dtype=self.model_config.dtype,
    device=self.device)

# === INSTALL (after load_model) ===

# >>> XMIX-APPLY file=vllm/v1/worker/gpu_model_runner.py anchor=runner_postload <<<
# >>> DESTINATION: gpu_model_runner — after load_model (install hooks + wire buffers) <<<

# vllm/activations_extractor/applications/xmix_examples/paper_experiments/dominance_mistral_large.xmix:48  m.read(self.dominance.run).layers([41, 42, 43, 44, 45, 46, 47]).submodule("attention.post")
# steer AttnDominanceExport on layers [41, 42, 43, 44, 45, 46, 47] at 'attention.post' (flag 'r')
for layer in self.model.model.layers:
    idx = layer.self_attn.layer_idx
    if idx in (41, 42, 43, 44, 45, 46, 47) and self.dominance.steers_layer(idx):
        register_app(f"dominance_l{idx}",
            ['dominance_kernel', 'dominance_gather_norm_kernel', 'dominance'],
            lambda x, _i=idx: self.dominance.run(x, _i))
        self.dominance.install_layer(layer)
        layer.set_post_attn_pre_norm_hook(make_hook(f"dominance_l{idx}"), "r")
