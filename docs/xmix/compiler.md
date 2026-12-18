# xMIx compiler: compile, apply and revert

An xMIx app is written in a `.xmix` file, compiled into a *synth* file, and the
synth file is spliced into the vLLM source at fixed landmarks called **anchors**.
Applying is reversible: every injected block is wrapped in sentinels and can be
removed again without touching any other code.

All commands run from the repository root.

## Anchors

Positions are never given as line numbers (they drift). Instead, each model
family in `vllm/activations_extractor/xmix/spec.py` maps an anchor *name* to a
*file*:

```python
"anchors": {
    "runner_setup":    "vllm/v1/worker/gpu_model_runner.py",
    "runner_postload": "vllm/v1/worker/gpu_model_runner.py",
    "model_construct": "vllm/model_executor/models/llama.py",
    "model_forward":   "vllm/model_executor/models/llama.py",
},
```

The exact position inside the file is the line holding the comment
`# xmix:anchor <name>`. The apply tool inserts the block right after that
comment, at the comment's indentation. Move the comment and the insertion
point moves with it.

| Anchor | File | Purpose |
|---|---|---|
| `runner_setup` | `gpu_model_runner.py` | Construct app objects once (in `GPUModelRunner.__init__`) |
| `runner_postload` | `gpu_model_runner.py` | After `load_model`: register apps and install hooks |
| `model_construct` | model file (`llama.py`, `mixtral.py`) | Construct model-scope objects such as the token detector |
| `model_forward` | model file | Inside the decoder-layer loop of `Model.forward` |

The anchors are already placed in `gpu_model_runner.py`, `llama.py` and
`mixtral.py`. `qwen3.py` does not have the two model-level anchors yet, so apps
that use a model-scope condition (the token detector) cannot target Qwen3;
all other apps can.

`model_forward` must sit **inside** the `for idx, layer in enumerate(...)` loop,
because the injected call uses the loop variables `idx` and `input_ids`:

```python
for idx, layer in enumerate(...):
    # xmix:anchor model_forward
    ...
```

becomes, after apply:

```python
for idx, layer in enumerate(...):
    # xmix:anchor model_forward
    # xmix:begin app2 model_forward
    if idx == 0 and self.token_detector is not None:
        self.token_detector(input_ids)
    # xmix:end app2 model_forward
    ...
```

A model-scope condition (declared with
`.cond(self.token_detector.gates("input_map").layer("model"))`) produces three
blocks automatically, with nothing extra in the `.xmix` file:

1. `model_construct`: the detector's construction;
2. `model_forward`: the per-forward call;
3. `runner_postload`: wiring its output buffer to the gated app.

## Commands

```bash
# 1. compile: writes the synth file with its XMIX-APPLY tags
python -m vllm.activations_extractor.xmix.compile \
    vllm/activations_extractor/applications/xmix_examples/app2.xmix -o app2_synth.py

# 2. preview the injection without writing anything
python -m vllm.activations_extractor.xmix.apply app2_synth.py --dry-run

# 3. apply (several synth files may be given; the batch is all-or-nothing)
python -m vllm.activations_extractor.xmix.apply app2_synth.py

# list what is currently injected
python -m vllm.activations_extractor.xmix.apply --status
```

The app id is the synth file name without `_synth` (`app2_synth.py` → `app2`).
The synth file lists the target of every block in its tags, for example:

```
# >>> XMIX-APPLY file=vllm/v1/worker/gpu_model_runner.py anchor=runner_setup <<<
# >>> XMIX-APPLY file=vllm/model_executor/models/llama.py anchor=model_construct <<<
```

Apply refuses two apps that construct the same runner attribute or drive the
same gate buffer. If an anchor comment is missing, it stops with
`aborting (nothing written) — missing: ...` and changes nothing.

After applying or reverting, start the server with
`VLLM_DISABLE_COMPILE_CACHE=1`: the torch.compile cache does not notice hook
changes and would otherwise run the previous app set.

## Reverting

```bash
# remove exactly one app's blocks (targets taken from its synth file)
python -m vllm.activations_extractor.xmix.apply --revert app2_synth.py

# or by app id
python -m vllm.activations_extractor.xmix.apply --revert --app app2

# or strip every xMIx block from every known target file
python -m vllm.activations_extractor.xmix.apply --revert
```

Revert deletes only the `# xmix:begin … / # xmix:end …` regions; the anchor
comments and all other code stay. `git checkout` of the target files is a valid
fallback.

## Other model families

Declare the model at the top of the `.xmix` file (default `llama`):

```
#model: mixtral
```

The compiler then resolves the model-level anchors to that family's file:

| `#model:` | Architecture | Model file |
|---|---|---|
| `llama` | `LlamaForCausalLM` (Llama, Mistral, Mistral-Large) | `llama.py` |
| `qwen` | `Qwen3ForCausalLM` | `qwen3.py` |
| `mixtral` | `MixtralForCausalLM` | `mixtral.py` |

`runner_setup` and `runner_postload` stay in `gpu_model_runner.py` for every
family. Adding a family is a `SPEC["models"]` entry plus the anchor comments in
its model file (see [adding_an_op.md](adding_an_op.md), case G).
