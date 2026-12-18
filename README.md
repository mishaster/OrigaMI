<p align="center">
  <img src="docs/assets/origami-logo.svg" width="110" alt="OrigaMI logo">
</p>

<h1 align="center">OrigaMI</h1>

<p align="center">
  <b>An LLM serving system with first-class interpretability apps.</b><br>
  Steering, probes, sparse autoencoders and jailbreak detectors run <i>inside</i> vLLM's CUDA graphs,<br>
  switched on and off per request, at near-zero cost when unused.
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2607.22595"><img src="https://img.shields.io/badge/arXiv-2607.22595-b31b1b.svg" alt="arXiv"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="License: Apache-2.0"></a>
  <a href="https://github.com/vllm-project/vllm"><img src="https://img.shields.io/badge/built%20on-vLLM-30A2FF.svg" alt="Built on vLLM"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB.svg" alt="Python 3.10+">
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2607.22595">Paper</a> ·
  <a href="#quickstart">Quickstart</a> ·
  <a href="#writing-an-app">Writing an app</a> ·
  <a href="#reference">Reference</a> ·
  <a href="#citation">Citation</a>
</p>

> [!NOTE]
> OrigaMI was previously released as **xMIx**. The code still uses that name for its DSL and package: apps are `.xmix` files, the compiler lives in `vllm/activations_extractor/xmix/`, and settings are `XMIX_*` environment variables.

---

## Why OrigaMI

Mechanistic interpretability (MI) apps such as steering vectors, hallucination probes, jailbreak detectors and sparse autoencoders are increasingly useful in production. Existing MI frameworks attach to models through Python hooks. Those hooks break CUDA-graph execution and conflict with continuous batching, so serving throughput collapses.

OrigaMI makes MI apps part of the serving system itself:

| | |
|---|---|
| 🧩 **A DSL for MI apps** | Describe *what* to read or write and *where* (layer, submodule, condition) in a few lines of Python. A compiler checks the app and merges several apps into vLLM's inference flow without conflicts. |
| ⚡ **CUDA-graph native** | App kernels are nodes in vLLM's captured CUDA graphs. Nothing returns to the CPU on the critical path. |
| 🎚️ **Per-request activation** | Toggle apps while serving, without restarting or draining requests, or choose which apps act on each request in the same batch. |
| 🧠 **Dynamic memory** | A disabled app can hand its GPU memory to the KV cache and take it back when re-enabled. |
| 🔍 **Attention scores** | Read sparse attention probabilities while keeping FlashAttention-level performance, with the [FlashInspect](https://github.com/mishaster/FlashInspect) kernel. |

Integrated with vLLM and evaluated on ten MI apps across four LLMs, OrigaMI's overhead is negligible: up to two orders of magnitude lower than existing frameworks. Per-request activation is up to 1,000× faster than the alternatives. See the [paper](https://arxiv.org/abs/2607.22595) for details.

## How it works

```mermaid
flowchart LR
    A["<b>.xmix app</b><br/>preamble + DSL"] --> B["<b>Compiler</b><br/>checks · codegen"]
    B --> C["<b>synth file</b>"]
    C -- "apply / revert" --> D["<b>vLLM source</b><br/>anchor points"]
    D --> E["<b>Serving engine</b><br/>CUDA graphs + app kernels"]
    F["<b>Runtime control</b><br/>toggle · per-request apps · memory"] --> E
    E --> G["steered outputs<br/>probe & score buffers"]
```

1. **Write** an app: build your MI objects in Python, then declare where they hook in with `m.read(...)` / `m.write(...)`.
2. **Compile and apply**: the compiler validates the app and splices it into vLLM at fixed anchors. Applying is fully reversible.
3. **Serve** with the normal `vllm serve` CLI or Python API, and control apps at runtime over HTTP.

---

## Features

| Feature | What it does | How to use it |
|---|---|---|
| **App compiler** | Compiles an app into code spliced into vLLM at fixed anchors; reversible, multi-app, with conflict checks | `xmix.compile` / `xmix.apply` ([docs](docs/xmix/compiler.md)) |
| **Decoder-layer hook points** | Read and write hooks at attention, MLP/MoE, norm, per-head, q/k/v and router sites | `.submodule(...)` in the DSL |
| **Runtime toggling under CUDA graphs** | Enable or disable any app while serving, on eager and captured-graph paths | `POST /v1/custom_kernel_disable` |
| **Per-request app selection** | Choose which apps act on each request inside the same batch | `"vllm_xargs": {"apps": [...]}` |
| **Toggle-aware prefix cache** | KV blocks computed under one app set are not reused under another; toggling back makes them reusable again | automatic |
| **Memory toggle** | Disabling an app can release its GPU memory without moving its buffers, so captured graphs stay valid; re-enabling restores it | `"memory": true` on the toggle endpoint |
| **Elastic KV cache** | Memory released by apps becomes extra KV-cache blocks; when an app returns, in-use blocks are compacted and requests are preempted only if needed | automatic with the memory toggle |
| **Attention scores** | Sparse softmax rows (entries ≥ a threshold) recovered from FlashAttention | `XMIX_ATTN_SCORES_THRESHOLD` |
| **Dominance score** | Per-layer attention dominance export ([arXiv:2506.12880](https://arxiv.org/abs/2506.12880)) | `dominance*.xmix` examples |
| **Probe dump** | Save read-probe buffers to disk for offline checks (tensor-parallel aware) | `POST /v1/probe_dump` (opt-in) |
| **Op library** | Steering (adder, refusal ablation, linear, scaled), ITI, SteerMoE, sparse autoencoders, probes, conditional gating | see [Available classes](#available-classes) |

---

## Installation

**Prerequisites:** Python ≥ 3.10, a CUDA 12.x toolkit, an NVIDIA GPU (tested on A100).

```bash
# 1. clone and create an environment
git clone https://github.com/mishaster/OrigaMI.git
cd OrigaMI
conda create -n origami python=3.11 && conda activate origami

# 2. PyTorch (replace cu128 with your CUDA version; check with nvcc --version)
pip install torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 \
    --index-url https://download.pytorch.org/whl/cu128

# 3. OrigaMI (builds CUDA/Triton kernels from source: 30–90 minutes the first time)
pip install setuptools-scm setuptools wheel packaging ninja cmake jinja2
pip install -e . --no-build-isolation
```

OrigaMI is a fork of vLLM, so it replaces the `vllm` package in your environment. It also installs `cuda-python`, which it uses for CUDA-graph node toggling and GPU memory management. Install in editable mode (`-e`) as shown: the example apps load their data files from the source tree.

<details>
<summary><b>Setting up the CUDA toolkit</b> (if <code>nvcc</code> is not on your path)</summary>

First check whether CUDA is already installed:

```bash
ls /usr/local/ | grep cuda        # system-wide install
module avail | grep -i cuda       # HPC cluster with modules
```

If it is not, install it without sudo:

```bash
conda install -c nvidia cuda-toolkit=12.8
```

Then set the environment variables before step 3.

**System-wide CUDA** (apt or the NVIDIA `.run` installer):
```bash
export CUDA_HOME=/usr/local/cuda-12.8   # adjust the version
export CUDACXX=$CUDA_HOME/bin/nvcc
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib:$LD_LIBRARY_PATH
```

**CUDA from conda:**
```bash
export CUDA_HOME=$CONDA_PREFIX
export CUDACXX=$CUDA_HOME/bin/nvcc
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib:$LD_LIBRARY_PATH
export CMAKE_ARGS="-DCUDA_TOOLKIT_ROOT_DIR=$CONDA_PREFIX/targets/x86_64-linux -DCUDAToolkit_ROOT=$CONDA_PREFIX/targets/x86_64-linux"
```

On A100 GPUs, `export TORCH_CUDA_ARCH_LIST="8.0"` speeds up the build considerably.

[`docs/tested_environment.txt`](docs/tested_environment.txt) lists the package versions of the environment used for the paper's experiments, for reference. Do not install from it; use the steps above.
</details>

---

## Quickstart

```bash
# 1. compile an example app (removes a direction from the residual stream on every layer)
python -m vllm.activations_extractor.xmix.compile \
    vllm/activations_extractor/applications/xmix_examples/app1.xmix -o /tmp/app1_synth.py

# 2. inject it into the vLLM source (run from the repository root)
python -m vllm.activations_extractor.xmix.apply /tmp/app1_synth.py

# 3. serve as usual (disable the compile cache after every apply/revert)
VLLM_DISABLE_COMPILE_CACHE=1 vllm serve meta-llama/Llama-3.1-8B-Instruct

# 4. toggle the app at runtime, without restarting
curl -s localhost:8000/v1/custom_kernel_disable -H 'Content-Type: application/json' \
     -d '{"kernel_name": "steer_refusal_vec", "action": "disable"}'
curl -s localhost:8000/v1/custom_kernel_disable -H 'Content-Type: application/json' \
     -d '{"kernel_name": "steer_refusal_vec", "action": "enable"}'

# 5. remove it from the source again
python -m vllm.activations_extractor.xmix.apply --revert /tmp/app1_synth.py
```

Apps are enabled when the server starts. The `torch.compile` cache does not notice injected code, so start the server with `VLLM_DISABLE_COMPILE_CACHE=1` after every apply or revert; otherwise it may run the previous set of apps.

**End-to-end demo:** [`examples/xmix_steering_demo.ipynb`](examples/xmix_steering_demo.ipynb) applies a refusal-direction ablation app to Llama-3.1-8B, serves it, and sends the same chat request before and after steering: the baseline refuses, the steered model complies (needs 2 GPUs).

---

## Writing an app

An app is a `.xmix` file: valid Python that the compiler parses but never executes. A **preamble** builds your MI objects; **DSL statements** declare where they hook into the model.

```python
#model: llama

# Preamble: build MI objects (torch and self, the GPU model runner, are in scope)
self.vec_indices = torch.full((2048,), 1, dtype=torch.int32, device=self.device)
self.arbitrary_vector = torch.full((self.hidden_size,), 0.1, device=self.device,
                                   dtype=self.model_config.dtype)
self.steer_refusal_vec = SteeringVectorDotSubtractNormalized(
    hidden_size=self.model_config.hidden_size, max_tokens=2048,
    steering_vector=self.arbitrary_vector, vec_indices=self.vec_indices,
    dtype=self.model_config.dtype, device=self.device)

# DSL: write at mlp.post on every layer
m.write(self.steer_refusal_vec.run).layer("all").submodule("mlp.post")
```

| DSL | Meaning |
|---|---|
| `m.write(obj.method)` / `m.read(obj.method)` | Declare a write (modifies the activation) or read (observes it) hook |
| `.layer("all")` · `.layer([13, 14, 15])` · `.layer[11:30]` | Target layers (ranges are inclusive) |
| `.submodule("mlp.post")` | Hook point inside the layer (see [Hook points](#hook-points)) |
| `.cond(...)` | Optional: gate the write on a probe or token-level signal from another layer |
| `#model: llama \| qwen \| mixtral` | Target model family (default `llama`) |

An app is toggled by the attribute name of the object it runs (`steer_refusal_vec` above).

The three primitives (**read**, **write**, and **conditional write**) compose across layers, and any number of apps can run in one model instance. The apps from the paper are in [`xmix_examples/paper_experiments/`](vllm/activations_extractor/applications/xmix_examples/paper_experiments/); more examples are in [`xmix_examples/`](vllm/activations_extractor/applications/xmix_examples/).

Developer docs: [compiler, anchors and multi-app deployment](docs/xmix/compiler.md) · [adding ops, hook points and model families](docs/xmix/adding_an_op.md).

---

## Supported models

| `#model:` | Families | Examples |
|---|---|---|
| `llama` (default) | Llama 2 / 3 / 3.1 / 3.2 / 3.3, Mistral, Mistral-Large | `meta-llama/Llama-3.1-8B-Instruct`, `mistralai/Mistral-7B-v0.3` |
| `qwen` | Qwen3 | `Qwen/Qwen3-8B`, `Qwen/Qwen3-32B` |
| `mixtral` | Mixtral MoE | `mistralai/Mixtral-8x7B-Instruct-v0.1` |

> [!IMPORTANT]
> **Current limitations**
> - Only the model families above run on this fork: the serving loop passes OrigaMI arguments to the model and expects its extended output, which other vLLM model implementations do not provide.
> - Pipeline parallelism is not supported. Tensor parallelism is.
> - On Qwen3, apps that use the model-scope token detector (`EOLTokenDetector`) cannot be applied yet; every other op works.
> - Attention scores and the dominance score need the FlashAttention backend and do not support sliding-window attention, logit soft-capping, ALiBi or an fp8 KV cache.

---

## Reference

### Hook points

| Submodule | Where | Models |
|---|---|---|
| `attention.post` | Attention output, before the residual add | all |
| `mlp.post` / `moe.post` | MLP output (dense) / MoE block output (Mixtral) | llama, qwen / mixtral |
| `norm.pre_mlp` / `norm.pre_moe` | After the post-attention norm, before the MLP / MoE | llama, qwen / mixtral |
| `attention.pre_o_proj` | Per-head attention output, before `o_proj` | all |
| `attention.post_qkv.{q,k,v}` | q / k / v right after the QKV projection (before RoPE) | llama, mixtral |
| `attention.pre_attn.{q,k,v}` | q / k / v after RoPE, right before attention (a k/v write reaches the KV cache) | llama, mixtral |
| `attention.scores` | Sparse attention-probability rows (read only; needs `XMIX_ATTN_SCORES_THRESHOLD`) | llama |
| `moe.router` | Router logits | mixtral |

### Available classes

<details open>
<summary><b>Write ops</b>: <code>m.write(...)</code></summary>

| Class | Operation |
|---|---|
| `SteeringVectorAdder` | For each gated token: `x += Σ_v scales_v · r_v`, a per-token weighted sum of steering vectors; token selection is driven by an upstream condition |
| `SteeringVectorDotSubtractNormalized` | For each gated token: `x -= (x · r̂) r̂`, removing the component along a direction (refusal ablation / CAST-style) |
| `SteeringVectorScaledAdder` | `x += coeff · r` for every token: single-vector scaled addition, the lightest write op |
| `SteeringLinear` | For each gated token: `x = Wx + b`, a learned linear transformation (SAKE-style) |
| `SteeringVector` | Shorthand `m.write(SteeringVector(r).run)`: the compiler builds a single-vector `SteeringVectorAdder` |
| `ITIHeadSparseAdder` | Adds a direction to selected attention heads before `o_proj` (Inference-Time Intervention) |
| `MoERouterLogitSteererLayers` | Steers Mixtral router logits per layer and expert (SteerMoE) |
</details>

<details open>
<summary><b>Read ops</b>: <code>m.read(...)</code></summary>

| Class | Operation |
|---|---|
| `LinearProbe` | `sigmoid(Wx + b)`: logistic-regression probe returning per-token class probabilities |
| `SparseAutoEncoder` | Sparse-autoencoder encode/decode of the activation; loads SAELens and Gemma Scope checkpoints (`sae_loader.py`) |
| `HeadMeanProbe` | Per-head statistics of q / k / v (all heads are gathered under tensor parallelism) |
| `AttnDominanceExport` | Per-layer attention dominance score ([arXiv:2506.12880](https://arxiv.org/abs/2506.12880)) |
</details>

<details open>
<summary><b>Condition ops</b>: used in <code>.cond(...)</code></summary>

| Class | Operation |
|---|---|
| `CondProjCosSim` | `cosine_similarity(x, tanh(Px)) > threshold`: gates steering when a token's activation aligns with its projection through a learned matrix P |
| `EOLTokenDetector` | Fires at model scope when the generated token is an end-of-line token; enables token-triggered steering (SEAL-style) |
</details>

### Compiling and injecting

```bash
python -m vllm.activations_extractor.xmix.compile app1.xmix -o app1_synth.py    # compile
python -m vllm.activations_extractor.xmix.apply app1_synth.py --dry-run         # preview
python -m vllm.activations_extractor.xmix.apply app1_synth.py                   # inject
python -m vllm.activations_extractor.xmix.apply --status                        # list applied apps
python -m vllm.activations_extractor.xmix.apply --revert app1_synth.py          # remove one app
```

Several synth files can be applied in one command (`apply a_synth.py b_synth.py c_synth.py`). The batch is all-or-nothing, and the tool rejects apps that would overwrite each other's objects or condition buffers. See [docs/xmix/compiler.md](docs/xmix/compiler.md) for anchor placement and multi-app deployment.

### Runtime control

<details>
<summary><b>Toggling apps</b>: <code>POST /v1/custom_kernel_disable</code></summary>

```json
{"kernel_name": "steer_refusal_vec", "action": "disable", "layer": -1, "memory": false, "reset_cache": false}
```

| Field | Meaning |
|---|---|
| `kernel_name` | App name (the attribute name in the `.xmix` preamble) or one of its kernel names |
| `action` | `"enable"` or `"disable"` (default `"disable"`) |
| `layer` | `-1` (default) for all layers, or a single layer index |
| `memory` | `true` also releases the app's GPU memory on disable (and restores it on enable); the freed memory is lent to the KV cache. Useful for apps with large buffers, such as sparse autoencoders |
| `reset_cache` | `true` also clears the prefix cache |
</details>

<details>
<summary><b>Per-request app selection</b>: <code>vllm_xargs.apps</code></summary>

Add `vllm_xargs.apps` to a completion or chat request to restrict which apps act on that request; requests without it get every enabled app. Unknown names are rejected with HTTP 400.

```bash
curl -s localhost:8000/v1/completions -H 'Content-Type: application/json' -d '{
  "model": "meta-llama/Llama-3.1-8B-Instruct", "prompt": "Hello", "max_tokens": 16,
  "vllm_xargs": {"apps": ["steer_refusal_vec"]}}'
```

Read-only apps (probes, sparse autoencoders) always run; selection applies to apps that modify activations. The server logs the selectable names at startup (`xMIx selectable apps: [...]`).
</details>

<details>
<summary><b>Probe dump</b>: <code>POST /v1/probe_dump</code> (opt-in)</summary>

Disabled unless the server is started with `XMIX_PROBE_DUMP=1`. Body: `{"n_tokens": int, "path": str, "names": [str] (optional)}`; each tensor-parallel rank writes `<path>.rank<r>.pt`. The server writes to whatever path the client sends, so enable it only on trusted deployments.
</details>

### Environment variables

<details>
<summary>All variables are read once at server start. <b>Show the table</b></summary>

| Variable | Default | Meaning |
|---|---|---|
| `XMIX_MEM_TOGGLE` | `1` | Allow apps' GPU memory to be released (`"memory": true`). The elastic KV cache is set up only when an installed app has releasable memory and the configuration supports it (not with `--enable-sleep-mode`, KV connectors, non-uniform KV layouts or FlexAttention); otherwise the KV cache is allocated as in stock vLLM |
| `XMIX_MEM_TOGGLE_KV` | `1` | `0`: release app memory without lending it to the KV cache |
| `XMIX_MEM_TOGGLE_KV_MIGRATE` | `1` | `0`: when an app returns, preempt every request holding borrowed KV blocks instead of compacting them |
| `XMIX_MEM_TOGGLE_MIN_SEG_MB` | `16` | Memory segments smaller than this are never released |
| `XMIX_MEM_TOGGLE_MAX_TAIL_MB` | `0` (no cap) | Cap on the extra KV-cache capacity |
| `XMIX_MAX_APPS` | `64` | Maximum number of selectable apps |
| `XMIX_PROBE_DUMP` | `0` | `1` enables `POST /v1/probe_dump` |
| `XMIX_ATTN_SCORES_THRESHOLD` | unset (off) | Enables attention scores: keep softmax entries with `P ≥ t`. Use with `--disable-cascade-attn` |
| `XMIX_ATTN_SCORES_LAYERS` | all layers | Comma-separated layer indices, e.g. `0,5,12` |
| `XMIX_ATTN_SCORES_MAX_GB` | `8` | GPU memory budget for the score buffers |
| `XMIX_ATTN_SCORES_BACKEND` | `recompute` | `recompute` (works on a stock build) or `fa`: in-kernel extraction with [FlashInspect](https://github.com/mishaster/FlashInspect) (build OrigaMI with `VLLM_FLASH_ATTN_SRC_DIR=<FlashInspect clone>`; head size 128, bf16) |
| `XMIX_ATTN_SCORES_FA_ORDER` | `desc` | `fa` backend only. `desc`: the vanilla key-block order, attention output bitwise identical to an unpatched server. `asc`: tighter candidate bound, but the output differs by bf16 rounding, which can change generations at long context |
| `XMIX_ATTN_SCORES_CAND_FACTOR` | `32` (`desc`) / `8` (`asc`) | `fa` backend only: candidate slots per row, as a multiple of the score capacity; an overflow is reported as an error |

Debugging knobs (off by default): `XMIX_TOGGLE_DEBUG`, `XMIX_TOGGLE_GRAPH_EDITS`, `XMIX_TOGGLE_PROVENANCE`, `XMIX_PROVENANCE_APPS`, `XMIX_PROVENANCE_DUMP`, `XMIX_MEM_TOGGLE_DEBUG`, `XMIX_MEM_TOGGLE_SINK`, `XMIX_MEM_TOGGLE_ZERO_SCRATCH`, `XMIX_MEM_TOGGLE_KV_SELFTEST`, `XMIX_MEM_TOGGLE_KV_NO_UNMAP`, `XMIX_ATTN_SCORES_RECORD_LEN`, `XMIX_ATTN_SCORES_TRACK_REQ`.
</details>

### Repository map

| Path | Contents |
|---|---|
| [`vllm/activations_extractor/xmix/`](vllm/activations_extractor/xmix/) | The compiler: parser, checks, code generation, apply/revert |
| [`vllm/activations_extractor/`](vllm/activations_extractor/) | Op library (`write_activations.py`, `read_activations.py`, `sparse_autoencoder.py`, …), app toggling (`toggle_registry.py`), memory toggle (`app_memory.py`), attention scores (`attn_scores.py`) |
| [`…/applications/xmix_examples/`](vllm/activations_extractor/applications/xmix_examples/) | Example apps (`.xmix`) and their compiled synth files; `paper_experiments/` holds the paper's apps |
| [`vllm/device_allocator/elastic_kv.py`](vllm/device_allocator/elastic_kv.py) | Elastic KV cache |
| [`docs/xmix/`](docs/xmix/) | Developer documentation |
| [`examples/xmix_steering_demo.ipynb`](examples/xmix_steering_demo.ipynb) | End-to-end demo notebook |

---

## Citation

If you use OrigaMI, please cite:

```bibtex
@misc{blum2026origamillmservingfirstclass,
      title={OrigaMI: An LLM Serving System with First-Class Interpretability Apps},
      author={Michael Blum and Mark Silberstein and Yaniv David},
      year={2026},
      eprint={2607.22595},
      archivePrefix={arXiv},
      primaryClass={cs.AI},
      url={https://arxiv.org/abs/2607.22595},
}
```

## License

OrigaMI is a fork of [vLLM](https://github.com/vllm-project/vllm) (upstream commit `55c21c8836`) and is distributed under the same Apache-2.0 license. See [LICENSE](LICENSE).
