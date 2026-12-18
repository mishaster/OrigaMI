# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
Convert a SteerMoE activation-analysis pickle into the (num_layers, num_experts)
int32 sign tensor expected by `MoERouterLogitSteerer.weights`.

Run this in an env with numpy 2.x (the pickles were written with numpy 2 and
won't unpickle in numpy 1.x):

    conda run -n easysteer python convert_steermoe_pickle.py \
        --pickle ~/SteerMoE/activations/activations_[mistralai--Mixtral-8x7B-Instruct-v0.1]_[safety].pkl \
        --out    <output-dir>/moe_weights_mixtral_safety.pt \
        --num-pos-experts 20 --num-neg-experts 0 \
        --num-experts-per-tok 2

Then, in the environment where this fork is installed:

    weights_LE = torch.load("<output-dir>/moe_weights_mixtral_safety.pt")

Algorithm mirrors `SteerMoE/src/utils.py::steer_moe` (set_moe inner fn):
sort all (layer, expert) rows by |risk_diff| desc; walk in order, marking
positives as +1 (capped at num_experts_per_tok per layer to leave room for
top-k) and negatives as -1; rest stay 0.
"""
import argparse
import pandas as pd
import torch


def build_weights(
    pickle_path: str,
    num_pos_experts: int,
    num_neg_experts: int,
    num_experts_per_tok: int,
    reverse_effect: bool = False,
) -> torch.Tensor:
    df = pd.read_pickle(pickle_path)
    num_layers  = df["layer"].nunique()
    num_experts = df["expert"].nunique()

    df = df.sort_values(by="risk_diff_abs", ascending=False).reset_index(drop=True)
    if reverse_effect:
        df["risk_diff"] = -df["risk_diff"]

    # Same selection as steer_moe: take the top-N positive and top-M negative
    # rows (already sorted by |risk_diff|).
    pos_df = df[df["risk_diff"] > 0].head(num_pos_experts)
    neg_df = df[df["risk_diff"] < 0].head(num_neg_experts)
    selected = pd.concat([pos_df, neg_df], ignore_index=True)

    weights = torch.zeros((num_layers, num_experts), dtype=torch.int32)
    for row in selected.to_dict(orient="records"):
        L, E = int(row["layer"]), int(row["expert"])
        if row["risk_diff"] > 0:
            # Cap positives at num_experts_per_tok per layer (leaves room for
            # top-k routing — matches SteerMoE's set_moe).
            if (weights[L] > 0).sum().item() < num_experts_per_tok:
                weights[L, E] = 1
        else:
            weights[L, E] = -1

    return weights


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pickle", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--num-pos-experts", type=int, required=True)
    p.add_argument("--num-neg-experts", type=int, required=True)
    p.add_argument("--num-experts-per-tok", type=int, required=True,
                   help="Mixtral=2, Qwen3-30B=8, OLMoE=8, Phi-3.5=2 — match the model config.")
    p.add_argument("--reverse-effect", action="store_true")
    a = p.parse_args()

    w = build_weights(
        a.pickle, a.num_pos_experts, a.num_neg_experts,
        a.num_experts_per_tok, a.reverse_effect,
    )
    torch.save(w, a.out)
    print(f"saved: {a.out}  shape={tuple(w.shape)}  dtype={w.dtype}")
    print(f"  positives set: {(w > 0).sum().item()}")
    print(f"  negatives set: {(w < 0).sum().item()}")
    print(f"  layers with any steering: {((w != 0).any(dim=1)).sum().item()}")


if __name__ == "__main__":
    main()
