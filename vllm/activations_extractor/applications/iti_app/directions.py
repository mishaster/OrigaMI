# SPDX-License-Identifier: Apache-2.0
"""ITI direction artifacts.

An artifact is ``{layer_idx: {"head_ids": int64 (k,), "dirs": (k, head_dim)}}``,
with head ids GLOBAL (0..num_heads-1, before any TP sharding) and directions
already scaled by the per-head projection std. ``ITIHeadSparseAdder`` consumes
it directly and shards it to the local rank.

Phase 1 uses ``build_stub_iti_artifact`` to exercise plumbing and measure
overhead. Phase 2 replaces it with directions extracted from the target model
via honest_llama (get_top_heads / get_com_directions, scaled by proj_val_std)
and saved with ``save_artifact`` — same shape, so only the construction in the
.xmix preamble changes.
"""

import torch


def build_stub_iti_artifact(
    num_layers:             int = 32,
    num_heads_total:        int = 32,
    head_dim:               int = 128,
    num_heads_to_intervene: int = 48,
    seed:                   int = 42,
) -> dict:
    """Synthetic artifact: `num_heads_to_intervene` random (layer, head) pairs,
    each with a random unit direction. Seeded, so a given seed always yields the
    same head selection — steering is arbitrary but reproducible."""
    g = torch.Generator().manual_seed(seed)
    flat = torch.randperm(num_layers * num_heads_total,
                          generator=g)[:num_heads_to_intervene]

    by_layer: dict[int, list[int]] = {}
    for idx in flat.tolist():
        layer, head = divmod(idx, num_heads_total)
        by_layer.setdefault(layer, []).append(head)

    artifact = {}
    for layer, heads in sorted(by_layer.items()):
        dirs = torch.randn(len(heads), head_dim, generator=g)
        artifact[layer] = {
            "head_ids": torch.tensor(sorted(heads), dtype=torch.int64),
            "dirs": dirs / dirs.norm(dim=-1, keepdim=True),
        }
    return artifact


def save_artifact(artifact: dict, path: str) -> None:
    torch.save(artifact, path)


def load_artifact(path: str) -> dict:
    return torch.load(path, map_location="cpu")
