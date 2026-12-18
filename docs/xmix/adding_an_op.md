# Adding a new op to the xMIx compiler

The compiler is data-driven through a single file,
`vllm/activations_extractor/xmix/spec.py`. In the common case you edit two
files:

1. the module that defines your class (`write_activations.py`,
   `read_activations.py` or `cond_kernels.py` under
   `vllm/activations_extractor/`);
2. `spec.py`, to register the class in `SPEC`.

Then use it from a `.xmix` file. `parser.py`, `apply.py`, `compile.py`,
`__init__.py`, `ir.py` and `errors.py` do not change when you add a class;
`codegen.py` changes only for a synthesized op (case B).

## Which case applies?

| Case | What you are adding | Files |
|---|---|---|
| A | A steering/probe class built in the `.xmix` preamble and referenced by variable: `m.write(self.x.run)…` | `spec.py` |
| B | An op the compiler constructs from symbolic args: `m.write(MyOp(arg1).run)…` | `spec.py` + `codegen.py` |
| C | A per-layer condition: `.cond(self.x.gates("buf").layer([..]).submodule(..))` | `spec.py` |
| D | A model-scope class that runs inside `model.forward` (like the token detector) | `spec.py` + anchors |
| E | A probe used as `.cond(MyProbe.compareOp(a, b)…)` | `spec.py` + bridge function |
| F | A new layer hook point | `spec.py` submodules (+ model setter) |
| G | A new model family | `spec.py` models (+ anchors) |

Cases combine; for example a new steering class at a new hook point is A + F.

## Case A: variable-referenced op (the everyday case)

```
self.x = MyClass(arg1=..., arg2=...)
m.write(self.x.run).layer[10:20].submodule("mlp.post")
```

**1. Define the class**, for example in `write_activations.py`: a constructor,
a `run(...)` method (the callable the hook installs), and registered
buffers/parameters so addresses stay stable under CUDA graphs. Copy the
pattern of `SteeringVectorAdder` or `SteeringVectorScaledAdder`.

**2. Register it** under `SPEC["ops"]`:

```python
"MyClass": OpSpec(
    cls_path="vllm.activations_extractor.write_activations.MyClass",
    flag="w",            # "w" = write hook, "r" = read hook
    arity=0,             # 0 = built by the user (variable-ref); >0 = synthesized (case B)
    method="run",        # the method the hook installs
    build_kind=None,     # None = no synthesis
    # mirror the constructor: MyClass(arg1, arg2, max_tokens, dtype)
    args={
        "arg1": None,                         # None   = required (compile error if omitted)
        "arg2": None,
        "max_tokens": "2048",                 # string = optional default, injected verbatim
        "dtype": "self.model_config.dtype",   # defaults may be runtime expressions
    },
    kinds=("hidden",),     # activation kinds accepted: "hidden", "heads" (pre_o_proj), "qkv"
    gates=("input_map",),  # int32 (max_tokens,) buffers a .cond(...gates("<name>")) may drive;
                           # leave empty if the op cannot be gated
),
```

`args` is required for variable-referenced classes and its order is the
constructor order. The schema is authoritative over the real signature (you may
give a default for an argument the class itself requires). At compile time a
missing required argument or an unknown argument is a located error; omitted
optional arguments get their default.

The compiler also checks, from the same entry:

- `m.write` / `m.read` must match `flag`;
- the submodule's kind must be in `kinds` (for both the op and its condition);
- `.gates("<buf>")` must name one of the op's `gates`, and the condition's and
  the op's `max_tokens` literals must agree;
- a per-layer condition must run before its op (by layer and site order); a
  `.layer("all")` op needs a model-scope condition.

**3. Use it** from a `.xmix` file (construct in the preamble, reference the method).

**Argument count.** Each hook site passes a fixed number of positional
arguments, given by `SPEC["submodules"][<name>]["write_arity" | "read_arity"]`
(`mlp.post`: write 3, read 1). The compiler compares this with the real
signature of `run`:

- equal: installed directly, `layer.set_..._hook(self.x.run, "w")`;
- `run` takes fewer: the compiler emits a trimming lambda;
- `run` takes more: add extra-argument expressions (case B, step 3).

## Case B: synthesized op

```
m.write(MyOp(arg1).run)...
```

1. Define the class as in case A.
2. Register it in `SPEC["ops"]` with `arity` = number of symbolic DSL arguments
   and a builder name (no `args` schema, since the user does not construct it):

   ```python
   "MyOp": OpSpec(cls_path="...MyOp", flag="w", arity=1, method="run",
                  build_kind="my_builder"),
   ```

3. In `codegen.py`, write an emitter that returns the construction lines and
   register it; if `run()` needs trailing arguments the hook site does not pass,
   add them to `_EXTRA_ARG_EXPRS`:

   ```python
   def _emit_my_builder(cls_name, var, args, i) -> list[str]:
       ...  # lines that build `var`

   _OP_EMITTERS = {"steering_vector_adder": _emit_steering_vector_adder,
                   "my_builder": _emit_my_builder}
   _EXTRA_ARG_EXPRS = {"MyOp": lambda var: (f"{var}.r", ...)}
   ```

## Case C: per-layer condition

```
self.cond = MyCond(...)
m.write(self.x.run)...cond(self.cond.gates("input_map").layer([12]).submodule("mlp.post"))
```

1. Define the class: a `run(...)` read method plus a method that wires its
   output buffer (for example `set_output_buffers`).
2. Register it under `SPEC["cond_instances"]`:

   ```python
   "MyCond": {
       "cls_path": "...MyCond",
       "flag": "r",
       "method": "run",                  # installed as the read hook
       "plug_fn": "set_output_buffers",  # the wiring method
       "plug_kind": "out_bool",          # keyword name, or None for positional fn([target])
       "scope": "layer",
       "args": {"arg1": None, "threshold": None, "max_tokens": "2048"},  # required
   }
   ```

## Case D: model-scope class (runs in `model.forward`)

```
#token_detector: init
self.det = MyDetector(...)
#token_detector: end
m.write(self.x.run)...cond(self.det.gates("input_map").layer("model"))
```

1. Define the class: constructor, the per-forward call, and a buffer-wiring method.
2. Register it under `SPEC["cond_instances"]` with `scope="model"`:

   ```python
   "MyDetector": {
       "cls_path": "...MyDetector",
       "flag": "r", "method": "run",
       "plug_fn": "set_output_buffers",
       "plug_kind": None,                # positional list fn([target])
       "scope": "model",
       "model_attr": "token_detector",   # self.model.model.<attr> called in forward
       "args": {"eol_token_ids": None, "vocab_size": "self.vocab_size",
                "max_tokens": "2048", "device": "self.device"},
       "dest": "model file — model construction (e.g. init_token_detector)",
       "run_dest": "model file — Model.forward (injected at the model_forward anchor)",
       "dest_anchor": "model_construct",  # where construction is injected
       "run_anchor": "model_forward",     # where the per-forward call is injected
       "run_call": (
           "if idx == 0 and self.{attr} is not None:",
           "    self.{attr}(input_ids)",
       ),
   }
   ```

3. Add a new anchor name under `SPEC["models"][<model>]["anchors"]` only if you
   need one beyond `model_construct` / `model_forward`, and place the anchor
   comments in the model file (see [compiler.md](compiler.md)).

## Case E: condition probe op

```
.cond(MyProbe.compareOp(a, b)...)
```

1. Define the probe class.
2. Register it under `SPEC["cond_ops"]`:

   ```python
   "MyProbe": {
       "cls_path": "...MyProbe", "flag": "r", "arity": 2, "method": "run",
       "compares": {
           "biggerThan": CompareSpec(builder_path="pkg.module.factory",
                                     ctor_kind="probe_threshold_mask", arity=2),
       },
   }
   ```

3. Provide the bridge factory at `builder_path` with the contract
   `factory(probe, threshold, target_buffer) -> hook_callable`. With
   `builder_path=None` the probe runs read-only and the compiler warns.

## Case F: new hook point

1. The layer must have the setter (for example `set_post_xxx_hook`) and call the
   hooks at that point in its forward. Hook slots are chains: keep one list per
   direction, append through `toggle_registry.chain_hook` (so the install block,
   which re-runs on every warm-up/capture dummy run, stays idempotent and the
   captured graph matches eager execution), and run all read hooks before all
   write hooks in install order. `LlamaDecoderLayer` is the reference.
2. Register it under `SPEC["submodules"]`:

   ```python
   "my.point": {
       "setter": "set_post_xxx_hook",
       "write_arity": N,   # positional args passed to a write hook here
       "read_arity": M,    # positional args passed to a read hook here
       "kind": "hidden",   # matched against OpSpec.kinds
       "rank": R,          # order inside one decoder layer:
                           # post_qkv 0 < pre_attn 1 < pre_o_proj 2 <
                           # attention.post 3 < norm.pre_mlp 4 < mlp.post 5
       "models": ("llama",),  # optional: families whose layer has the setter
   },
   ```

## Case G: new model family

```python
"mymodel": {
    "arch": "MyModelForCausalLM",
    "layers_attr": "model.layers",
    "layer_idx_attr": "self_attn.layer_idx",
    "anchors": {
        "runner_setup":    "vllm/v1/worker/gpu_model_runner.py",
        "runner_postload": "vllm/v1/worker/gpu_model_runner.py",
        "model_construct": "vllm/model_executor/models/mymodel.py",
        "model_forward":   "vllm/model_executor/models/mymodel.py",
    },
},
```

Declare it in the `.xmix` file with `#model: mymodel` and place the anchor
comments in that model's file. The model's decoder layers also need the hook
setters of the submodules you want to use (case F).

## Verify

1. Compile a `.xmix` file that uses the class; it must exit 0, and the printed
   code must be valid Python (it is parsed, never executed):

   ```bash
   python -m vllm.activations_extractor.xmix.compile your.xmix
   ```

2. Omitting a required argument must fail with
   `<Class>: missing required argument(s): <name>`.
3. A misspelled argument must fail with
   `unknown argument '<x>' for <Class>`, followed by the list of valid names.
4. For cases D, F and G, preview the injection:

   ```bash
   python -m vllm.activations_extractor.xmix.apply your_synth.py --dry-run
   ```

5. Run the compiler tests: `pytest vllm/activations_extractor/test_xmix_compiler.py`.
