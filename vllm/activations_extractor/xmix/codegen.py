# SPDX-License-Identifier: Apache-2.0
"""Phase B (codegen): lower validated xmix IR into synthesized Python source.

This stage does NOT touch a live model. It translates the validated statements
into a readable block of Python — object construction (fully expanded) plus the
per-layer install loop — that belongs at the matching points in the runtime
code. The user inspects this text before we wire it into ``gpu_model_runner``.

Generated code references the DSL's symbolic names (``arg1``, ``cond_arg1`` ...)
and a few registry-convention names (``_max_tokens``, ``_cond_bias``,
``_steered_tokens_num``) as *bare names assumed in scope* at the insertion
point. A header comment lists every assumed-in-scope name.

Every emitted app is toggleable at runtime: hooks install ``make_hook(app_key)``
dispatchers (an opaque custom op that re-checks the toggle registry each
non-replay forward), the op's real method is registered via ``register_app``,
and ``POST /v1/custom_kernel_disable`` matches the app_key exactly or any
kernel-name alias from ``SPEC``'s per-op ``kernels`` table by substring.
The app_key is the instance attribute name (``self.steer_refusal_vec`` ->
``"steer_refusal_vec"``); compiler-synthesized instances get
``"<file-stem>_sv<N>"`` / ``"<file-stem>_cond<N>"``.
"""

from __future__ import annotations

import re
from pathlib import Path

from vllm.activations_extractor.xmix.errors import XmixError
from vllm.activations_extractor.xmix.ir import OpKind, Statement
from vllm.activations_extractor.xmix.parser import parse_and_validate
from vllm.activations_extractor.xmix.spec import SPEC

# Registry-convention names the generated code assumes are in scope.
_MAX_TOKENS = "_max_tokens"
_COND_BIAS = "_cond_bias"
_STEERED_TOKENS_NUM = "_steered_tokens_num"

# The generated INSTALL code lives in a gpu_model_runner method, where ``self``
# is the runner and ``self.model.model`` is the inner (decoder) model that owns
# the layers and the model-scope detector.
_INNER_MODEL = "self.model.model"


def compile_xmix(path: str) -> str:
    """Parse + validate an .xmix file and return synthesized Python source."""
    result = parse_and_validate(path)
    return generate(result.statements, source_name=path,
                    preamble=result.preamble, model=result.model)


class _Sink:
    """Accumulates emitted lines, prefixing a machine-readable ``XMIX-APPLY`` tag
    plus a human ``DESTINATION`` banner whenever the destination changes (so a run
    of same-destination lines shares one tag). The apply tool keys on the
    ``XMIX-APPLY`` line; the banner/note are for the reader. Lines added without a
    preceding ``.to(...)`` are destination-neutral (e.g. the DSL echo comment).

    A *destination descriptor* is a dict ``{"label", "file", "anchor", "note"?}``:
    ``label``/``note`` are display text; ``file``/``anchor`` are the apply target.
    """

    def __init__(self) -> None:
        self.lines: list[str] = []
        self._cur: tuple[str, str] | None = None

    def to(self, dest: dict) -> None:
        key = (dest["file"], dest["anchor"])
        if key != self._cur:
            self.lines.append("")
            self.lines.append(
                f"# >>> XMIX-APPLY file={dest['file']} anchor={dest['anchor']} <<<")
            self.lines.append(f"# >>> DESTINATION: {dest['label']} <<<")
            if dest.get("note"):
                self.lines.append(f"#     (executes at: {dest['note']})")
            self._cur = key

    def add(self, *lines: str) -> None:
        self.lines.extend(lines)


def _dest(anchor: str, model: str) -> dict:
    """Runner destination descriptor: label from SPEC["destinations"], concrete
    file resolved per-model from SPEC["models"][model]["anchors"]."""
    return {
        "label": SPEC["destinations"][anchor],
        "anchor": anchor,
        "file": SPEC["models"][model]["anchors"][anchor],
    }


def _model_dest(cspec: dict, model: str) -> dict:
    """Model-scope construction descriptor for a cond instance (e.g. the token
    detector): file resolved per-model from the instance's ``dest_anchor``."""
    anchor = cspec["dest_anchor"]
    return {
        "label": cspec["dest"],
        "anchor": anchor,
        "file": SPEC["models"][model]["anchors"][anchor],
        "note": cspec.get("run_dest"),
    }


def generate(statements: list[Statement], source_name: str = "<xmix>",
             preamble: tuple = (), model: str | None = None) -> str:
    """Translate validated statements (+ verbatim preamble) into Python source.

    ``model`` selects which per-model file each apply-anchor resolves to (from
    SPEC["models"]); defaults to SPEC["default_model"]."""
    model = model or SPEC["default_model"]
    setup = _Sink()
    install = _Sink()
    # register_app/make_hook are imported in gpu_model_runner (the install
    # destination); torch covers the emitted torch.ops.vllm.app_hook run-call.
    assumed: set[str] = {"torch", "register_app", "make_hook", "app_bit"}
    # File-stem prefix for invented app_keys of compiler-synthesized instances.
    stem = re.sub(r"\W+", "_", Path(source_name).stem).strip("_") or "xmix"
    # app_key -> (kernels literal, registry fn expr): dedupes register_app
    # emission per key; a key re-registered with a different fn is an error.
    registered: dict[str, tuple[str, str]] = {}

    # Preamble assignments that build a model-scope cond instance belong in a
    # different destination (the model file). Map their reference -> class.
    model_bound = {
        s.cond.instance_expr: s.cond.cond_cls
        for s in statements
        if s.cond is not None and s.cond.model_level and s.cond.instance_expr
    }

    if preamble:
        setup.add("", "# --- user preamble (verbatim) ---")
        for seg in preamble:
            # A `#token_detector: init` block routes the whole block (imports +
            # custom token logic + construction) to the model destination;
            # otherwise a lone model-scope construction line is routed by target.
            cls = seg.block_cls or next(
                (model_bound[t] for t in seg.targets if t in model_bound), None)
            if cls is not None:
                setup.to(_model_dest(SPEC["cond_instances"][cls], model))
            else:
                setup.to(_dest("runner_setup", model))
            setup.add(*seg.text.splitlines())

    for i, stmt in enumerate(statements):
        _emit_statement(i, stmt, setup, install, assumed, model, stem,
                        registered)

    header = [
        f"# xmix synthesized from {source_name}  (model: {model})",
        "# assumes in scope: " + ", ".join(sorted(assumed)),
        "# every app is toggleable via POST /v1/custom_kernel_disable "
        "(app_key or kernel alias)",
        "#",
        "# Excerpts are grouped by destination. Each '# >>> XMIX-APPLY file=… "
        "anchor=… <<<'",
        "# tag is read by the apply tool to splice the block below it at that "
        "anchor;",
        "# the '# >>> DESTINATION: … <<<' banner is the human-readable label.",
    ]
    # Footprint tags: the per-layer hook slots this file occupies (informational:
    # hooks chain per slot, so overlap is allowed). Defines/gates tags name the
    # runner attributes and gate sinks this file claims; the apply tool refuses
    # two apps that define the same name or drive the same sink.
    header += _footprint_tags(statements)
    header += _defines_tags(statements, preamble)
    header += _gates_tags(statements)
    lines = header + ["", "# === SETUP (construct once — see destinations) ==="]
    lines += setup.lines
    lines += ["", "# === INSTALL (after load_model) ==="]
    lines += install.lines
    return "\n".join(lines) + "\n"


def _footprint_tags(statements: list[Statement]) -> list[str]:
    """One ``# >>> XMIX-FOOTPRINT … <<<`` per per-layer hook slot occupied: the
    steering op, plus a per-layer cond's read hook. Model-scope conds occupy no
    per-layer slot and are skipped."""
    tags: list[str] = []
    for stmt in statements:
        flag = SPEC["ops"][stmt.op_name].flag
        tags.append(_footprint_tag(flag, stmt.submodule, stmt.layers,
                                   stmt.all_layers))
        cond = stmt.cond
        if cond is not None and not cond.model_level:
            tags.append(_footprint_tag(_cond_flag(cond), cond.submodule,
                                       cond.layers, False))
    return tags


def _footprint_tag(flag: str, submodule: str, layers: tuple[int, ...],
                   all_layers: bool) -> str:
    spec = "all" if all_layers else ",".join(str(x) for x in sorted(layers))
    return (f"# >>> XMIX-FOOTPRINT flag={flag} submodule={submodule} "
            f"layers={spec} <<<")


def _defines_tags(statements: list[Statement], preamble: tuple) -> list[str]:
    """One ``# >>> XMIX-DEFINES name=… <<<`` per name this file binds in the
    shared runner scope: every preamble assignment target (``self.x``) plus the
    locals the synthesized paths introduce (``sv_<i>``, ``lp_<i>``, …). Two
    applied apps binding the same name would silently share one object."""
    names: list[str] = []
    for seg in preamble:
        names.extend(seg.targets)
    for i, stmt in enumerate(statements):
        if stmt.instance_expr is None:
            names.append(f"sv_{i}")
            op_spec = SPEC["ops"][stmt.op_name]
            if op_spec.build_kind is not None:
                names.extend(_OP_LOCALS[op_spec.build_kind](i))
        cond = stmt.cond
        if cond is not None and cond.instance_expr is None \
                and not cond.model_level:
            names.extend((f"lp_{i}", f"cond_{i}"))
    return [f"# >>> XMIX-DEFINES name={n} <<<" for n in dict.fromkeys(names)]


def _gates_tags(statements: list[Statement]) -> list[str]:
    """One ``# >>> XMIX-GATES sink=… <<<`` per gate sink a condition drives
    (``<steerer>.<buffer>``). Two conditions on one sink overwrite each other's
    mask, so the apply tool refuses it across apps."""
    sinks: list[str] = []
    for i, stmt in enumerate(statements):
        cond = stmt.cond
        if cond is None or cond.gate_buffer is None:
            continue
        steer_var = stmt.instance_expr or f"sv_{i}"
        sinks.append(f"{steer_var}.{cond.gate_buffer}")
    return [f"# >>> XMIX-GATES sink={s} <<<" for s in dict.fromkeys(sinks)]


# ──────────────────────────────────────────────────────────────────────────
# per-statement emission
# ──────────────────────────────────────────────────────────────────────────

# Sentinel recorded in ``registered`` for per-layer apps, whose register_app
# calls are emitted inside the install loop (one key per layer).
_PER_LAYER = ("<per-layer>", "<per-layer>")


def _app_key(stmt: Statement, i: int, stem: str) -> str:
    """Toggle-registry key: the instance attribute name for hand-built ops
    (``self.steer_refusal_vec`` -> ``"steer_refusal_vec"``), an invented
    ``<stem>_sv<i>`` for compiler-synthesized ones."""
    if stmt.instance_expr is not None:
        return stmt.instance_expr.rpartition(".")[2]
    return f"{stem}_sv{i}"


def _cond_key_and_kernels(cond, i: int, stem: str) -> tuple[str, tuple]:
    """Toggle key + kernel aliases for a per-layer cond's read hook."""
    if cond.instance_expr is not None:
        key = cond.instance_expr.rpartition(".")[2]
        kernels = tuple(
            SPEC["cond_instances"][cond.cond_cls].get("kernels", ()))
    else:
        key = f"{stem}_cond{i}"
        kernels = tuple(SPEC["cond_ops"][cond.probe_op].get("kernels", ()))
    return key, kernels


def _emit_register(sink: _Sink, registered: dict, app_key: str,
                   kernels: tuple, fn_expr: str, loc) -> None:
    """Emit ``register_app(...)`` once per app_key (dedup on identical
    re-registration; conflicting fn for the same key is a compile error)."""
    entry = (repr(list(kernels)), fn_expr)
    prev = registered.get(app_key)
    if prev == entry:
        return
    if prev is not None:
        raise XmixError(
            loc,
            f"toggle app_key '{app_key}' registered twice with different "
            f"callables ({prev[1]} vs {fn_expr}); rename one instance")
    registered[app_key] = entry
    sink.add(f'register_app("{app_key}",')
    sink.add(f"    {entry[0]},")
    sink.add(f"    {fn_expr})")


def _emit_statement(i: int, stmt: Statement, setup: _Sink,
                    install: _Sink, assumed: set[str], model: str,
                    stem: str, registered: dict) -> None:
    op_spec = SPEC["ops"][stmt.op_name]
    sub_spec = SPEC["submodules"][stmt.submodule]
    cls_name = _cls_name(op_spec.cls_path)
    app_key = _app_key(stmt, i, stem)

    # ── SETUP: construct the steerer ──────────────────────────────────────
    if stmt.instance_expr is not None:
        # Hand-written instance: built in the preamble, referenced directly.
        steer_var = stmt.instance_expr
    else:
        assumed.add(cls_name)
        for a in stmt.args:
            assumed.add(a)
        steer_var = f"sv_{i}"
        assumed.add("app_memory_pool")
        setup.to(_dest("runner_setup", model))
        setup.add(f'# toggle app_key: "{app_key}"')
        # XMIX_MEM_TOGGLE: construct inside the app's cuMem pool (no-op
        # context when the feature is off) so its buffers are releasable.
        setup.add(f'with app_memory_pool("{app_key}"):')
        setup.add(*("    " + line for line in
                    _emit_op_build(op_spec, cls_name, steer_var, stmt.args, i)))

    # ── SETUP: construct cond probe + bridge ──────────────────────────────
    # Model-scope conds (e.g. the token detector) wire entirely in INSTALL; they
    # also need their forward run-call injected into the model file.
    cond_var = None
    if stmt.cond is not None and not stmt.cond.model_level:
        cond_var = _emit_cond_setup(i, stmt, steer_var, setup, assumed, model,
                                    stem)
    elif stmt.cond is not None and stmt.cond.model_level:
        _emit_model_run(stmt.cond, setup, model)

    # ── INSTALL: registry entries + per-layer loop ────────────────────────
    # The installed callable is a make_hook(app_key) dispatcher: an opaque
    # custom op that re-checks the toggle registry on every non-replay forward
    # (a plain flag inside the traced forward would be frozen by the no-guards
    # compile). The op's real method goes into register_app as the registry
    # fn, adapted to arity 1 (extras bound at registration).
    method_arity = _method_arity(stmt.op_name, op_spec.method)
    extras = _extra_arg_exprs(stmt.op_name, steer_var)
    per_layer = "idx" in extras
    guard = _op_has_layer_guard(stmt.op_name)
    installer = _op_has_installer(stmt.op_name)
    full = op_spec.tp_view == "full"
    if full:
        _check_full_view(stmt, op_spec, sub_spec, guard)
        assumed.add("full_view")

    install.to(_dest("runner_postload", model))
    install.add("")
    # The DSL echo comment documents the whole statement at its install site.
    install.add(*_dsl_comment(stmt))
    if not per_layer:
        fn_expr = _reconcile_expr(
            f"{steer_var}.{op_spec.method}", method_arity, 1, extras, assumed)
        if full:
            # Head geometry is identical across layers; any layer's attn will do.
            fn_expr = (f"full_view({fn_expr}, {_INNER_MODEL}.layers[0]."
                       f"{sub_spec['owner']}, \"{sub_spec['tensor']}\")")
        _emit_register(install, registered, app_key, op_spec.kernels, fn_expr,
                       stmt.loc)
        hook_expr = f'make_hook("{app_key}")'
    else:
        # The registry fn needs the loop-local layer index: registration moves
        # inside the loop with per-layer keys (base app_key kept as an alias so
        # one request matching it toggles every layer).
        if registered.setdefault(app_key, _PER_LAYER) is not _PER_LAYER:
            raise XmixError(
                stmt.loc,
                f"toggle app_key '{app_key}' registered twice with different "
                f"callables; rename one instance")
        hook_expr = f'make_hook(f"{app_key}_l{{idx}}")'
    if stmt.cond is not None and not stmt.cond.model_level:
        # The cond's read hook is installed inside the loop below; register it
        # up here so the register_app line sits outside the loop body.
        cond_key, cond_kernels = _cond_key_and_kernels(stmt.cond, i, stem)
        _emit_register(install, registered, cond_key, cond_kernels, cond_var,
                       stmt.loc)
    where = "ALL layers" if stmt.all_layers else f"layers {list(stmt.layers)}"
    install.add(f"# steer {stmt.op_name} on {where} "
                f"at '{stmt.submodule}' (flag '{op_spec.flag}')")
    install.add(f"for layer in {_INNER_MODEL}.layers:")
    # Most hooks are set on the decoder layer; a submodule may declare an "owner"
    # attribute to be set on instead (e.g. attention.pre_o_proj lives on
    # layer.self_attn, since that is where its activation exists).
    recv = f"layer.{sub_spec['owner']}" if sub_spec.get("owner") else "layer"
    if stmt.all_layers and not guard and not per_layer and not installer:
        install.add(f"    {recv}.{sub_spec['setter']}({hook_expr}, "
                    f"\"{op_spec.flag}\")")
    else:
        install.add("    idx = layer.self_attn.layer_idx")
        tests = []
        if not stmt.all_layers:
            tests.append(f"idx in {_tuple_literal(stmt.layers)}")
        if guard:
            # Skip layers this op has no work for on THIS rank: under TP a rank
            # may own none of a layer's heads, and a grid dimension of 0 is
            # illegal. Ranks may safely disagree here only because such ops
            # perform no collective.
            tests.append(f"{steer_var}.steers_layer(idx)")
        pad = "    "
        if tests:
            install.add(f"    if {' and '.join(tests)}:")
            pad = "        "
        if per_layer:
            kern_literal = repr(list(op_spec.kernels) + [app_key])
            install.add(f'{pad}register_app(f"{app_key}_l{{idx}}",')
            install.add(f"{pad}    {kern_literal},")
            layer_fn = f"lambda x, _i=idx: {steer_var}.{op_spec.method}(x, _i)"
            if full:
                layer_fn = (f"full_view({layer_fn}, {recv}, "
                            f"\"{sub_spec['tensor']}\")")
            install.add(f"{pad}    {layer_fn})")
        if installer:
            # The op reaches into the layer itself (e.g. to attach a producer
            # to its attention impl) before its hook is set; see
            # _op_has_installer.
            install.add(f"{pad}{steer_var}.install_layer(layer)")
        install.add(f"{pad}{recv}.{sub_spec['setter']}({hook_expr}, "
                    f"\"{op_spec.flag}\")")
    if stmt.cond is not None:
        if stmt.cond.model_level:
            _emit_model_cond_install(stmt.cond, steer_var, install, model,
                                     registered)
        else:
            cond_sub = SPEC["submodules"][stmt.cond.submodule]
            install.add(f"    if idx in {_tuple_literal(stmt.cond.layers)}:")
            install.add(f"        layer.{cond_sub['setter']}"
                        f"(make_hook(\"{cond_key}\"), "
                        f"\"{_cond_flag(stmt.cond)}\")")
    # Per-request selection: one bit per app (the base app_key, shared by the
    # per-layer registry keys), read by the op's kernels from the runner's
    # packed app_mask. Emitted once per statement, after the install loop.
    if op_spec.app_gated:
        install.add(f'{steer_var}.set_app_bit(app_bit("{app_key}"), '
                    f'self.app_mask.gpu)')


def _emit_model_cond_install(cond, steer_var: str, install: _Sink,
                             model: str, registered: dict) -> None:
    """Model-scope cond (e.g. the token detector): wire its output buffer to the
    steerer's gate buffer, outside the per-layer loop.

    The detector is constructed in the model file (model_construct anchor) and
    invoked there (model_forward anchor) through vllm::app_hook, so the model
    already owns it — here we register it in the toggle registry (app_key =
    model_attr, matching the run-call) and wire its sink. The plug call uses a
    positional list when plug_kind is None (set_output_buffers([..])), else
    the kwarg form.
    """
    cspec = SPEC["cond_instances"][cond.cond_cls]
    plug_fn = cond.plug_fn or cspec["plug_fn"]
    model_attr = cspec["model_attr"]
    target = f"{steer_var}.{cond.gate_buffer}"
    model_ref = f"{_INNER_MODEL}.{model_attr}"
    run_dest = cspec.get("run_dest", "model scope")
    install.to(_dest("runner_postload", model))
    install.add("")
    install.add(f"# token-gate: {cond.cond_cls} runs at model scope "
                f"({run_dest}); drives {target}")
    _emit_register(install, registered, model_attr,
                   tuple(cspec.get("kernels", ())), model_ref,
                   getattr(cond, "loc", None))
    install.add(f"{model_ref}.{_plug_call(plug_fn, cond, cspec, target)}")


def _emit_model_run(cond, setup: _Sink, model: str) -> None:
    """Emit the model-scope detector's forward run-call (e.g. the EOL detector's
    ``if idx == 0 …`` invocation) as its own region, targeting the model file's
    ``run_anchor`` (inside Model.forward). Implicit: any model-scope cond whose
    class declares a ``run_call`` gets this. Template ``{attr}`` -> model_attr."""
    cspec = SPEC["cond_instances"][cond.cond_cls]
    run_call = cspec.get("run_call")
    if not run_call:
        return
    anchor = cspec["run_anchor"]
    attr = cspec["model_attr"]
    setup.to({
        "label": f"model file — {cond.cond_cls}.forward run-site (in the layer loop)",
        "anchor": anchor,
        "file": SPEC["models"][model]["anchors"][anchor],
    })
    setup.add(f"# run {cond.cond_cls} once per forward")
    setup.add(*(line.format(attr=attr) for line in run_call))


def _plug_call(plug_fn: str, cond, cspec: dict, target: str) -> str:
    """Render the buffer-wiring call: positional ``fn([t])`` when plug_kind is
    None, else the kwarg ``fn(kind=[t])`` form."""
    plug_kind = cond.plug_kind or cspec["plug_kind"]
    if plug_kind is None:
        return f"{plug_fn}([{target}])"
    return f"{plug_fn}({plug_kind}=[{target}])"


def _cond_flag(cond) -> str:
    if cond.instance_expr is not None:
        return SPEC["cond_instances"][cond.cond_cls]["flag"]
    return SPEC["cond_ops"][cond.probe_op]["flag"]


def _emit_cond_setup(i: int, stmt: Statement, steer_var: str,
                     setup: _Sink, assumed: set[str], model: str,
                     stem: str) -> str:
    cond = stmt.cond
    # Ordering (cond before steerer, by (layer, site rank)) is checked in the
    # parser's _check_semantics pass.
    if cond.instance_expr is not None:
        return _emit_cond_instance_setup(cond, steer_var, setup, model)

    cspec = SPEC["cond_ops"][cond.probe_op]
    probe_cls = _cls_name(cspec["cls_path"])
    assumed.add(probe_cls)
    assumed.update({cond.args[0], cond.args[1], _COND_BIAS, _MAX_TOKENS})
    # The bridge function name (compare op) is user-defined; assume in scope.
    assumed.add(cond.compare_op)

    probe_var = f"lp_{i}"
    cond_var = f"cond_{i}"
    weights, threshold = cond.args[0], cond.args[1]
    setup.to(_dest("runner_setup", model))
    setup.add(f'# toggle app_key: "{stem}_cond{i}"')
    setup.add(f"{probe_var} = {probe_cls}({weights}, {_COND_BIAS}, "
              f"{_MAX_TOKENS})")
    setup.add(f"{cond_var} = {cond.compare_op}({probe_var}, {threshold}, "
              f"sv_{i}.input_map)   # user-defined probs->mask bridge")
    return cond_var


def _emit_cond_instance_setup(cond, steer_var: str, setup: _Sink,
                              model: str) -> str:
    """Gates form: emit the plug wiring; return the condition read-hook expr.

    The plug function and sink-kind come from SPEC["cond_instances"] for the
    condition's class, unless overridden per-statement via .gates(.., via=, kind=).
    The condition instance and steerer are bare names built in the preamble.
    """
    cspec = SPEC["cond_instances"][cond.cond_cls]
    plug_fn = cond.plug_fn or cspec["plug_fn"]
    target = f"{steer_var}.{cond.gate_buffer}"
    setup.to(_dest("runner_setup", model))
    setup.add(
        f"{cond.instance_expr}.{_plug_call(plug_fn, cond, cspec, target)}"
        f"   # gate: {cond.cond_cls} output drives {target}")
    return f"{cond.instance_expr}.{cond.method}"


# ──────────────────────────────────────────────────────────────────────────
# op-specific SETUP emitters (keyed by OpSpec.build_kind)
# ──────────────────────────────────────────────────────────────────────────

def _emit_op_build(op_spec, cls_name: str, var: str, args: tuple[str, ...],
                   i: int) -> list[str]:
    if op_spec.build_kind is None:
        return [f"{var} = {cls_name}({', '.join(args)})"]
    return _OP_EMITTERS[op_spec.build_kind](cls_name, var, args, i)


def _steering_vector_adder_locals(i: int) -> tuple[str, ...]:
    """Scratch names the steering-vector emitter binds in the runner scope
    (also reported as XMIX-DEFINES so apps cannot collide on them)."""
    return (f"_r{i}", f"_max_vecs{i}", f"_hidden{i}", f"_scales{i}",
            f"_vec_indices{i}", f"_n_vecs_per_token{i}")


def _emit_steering_vector_adder(cls_name: str, var: str,
                                args: tuple[str, ...], i: int) -> list[str]:
    """Fully-expanded raw-torch construction for a single steering vector."""
    src = args[0]
    r, mv, h, scales, vi, npt = _steering_vector_adder_locals(i)
    return [
        f"{r} = {src}.unsqueeze(0) if {src}.ndim == 1 else {src}",
        f"{mv}, {h} = {r}.shape",
        f"{scales} = torch.ones(({_MAX_TOKENS}, {mv}), dtype={r}.dtype, "
        f"device={r}.device)",
        f"{vi} = torch.arange({mv}, dtype=torch.int32, device={r}.device)"
        f".repeat({_MAX_TOKENS}, 1)",
        f"{npt} = torch.full(({_MAX_TOKENS},), {mv}, dtype=torch.int32, "
        f"device={r}.device)",
        f"{var} = {cls_name}({r}, {scales}, {vi}, {npt})",
    ]


_OP_EMITTERS = {
    "steering_vector_adder": _emit_steering_vector_adder,
}
# build_kind -> locals the emitter binds (keep in step with _OP_EMITTERS).
_OP_LOCALS = {
    "steering_vector_adder": _steering_vector_adder_locals,
}

# Per-op source expressions for the trailing args the registry fn must bind
# beyond the single activation arg (the values the hook call sites used to
# pass). All are persistent runner attributes, so binding them at registration
# is cudagraph-address-safe. The literal "idx" marks a per-layer op: its value
# is the loop-local layer index, so registration happens inside the install
# loop with per-layer keys.
_RUNNER_STEER_ARGS = ("self.steering_vectors", "self.steered_tokens_num")
_EXTRA_ARG_EXPRS = {
    "SteeringVector": lambda var: _RUNNER_STEER_ARGS,
    "SteeringVectorAdder": lambda var: _RUNNER_STEER_ARGS,
    "SteeringVectorDotSubtractNormalized": lambda var: _RUNNER_STEER_ARGS,
    "SteeringVectorScaledAdder": lambda var: _RUNNER_STEER_ARGS,
    "SteeringLinear": lambda var: _RUNNER_STEER_ARGS,
    "ITIHeadSparseAdder": lambda var: ("idx",),
    "HeadMeanProbe": lambda var: ("idx",),
    "MoERouterLogitSteererLayers": lambda var: ("idx",),
    "AttnDominanceExport": lambda var: ("idx",),
}


def _extra_arg_exprs(op_name: str, var: str) -> tuple[str, ...]:
    return _EXTRA_ARG_EXPRS.get(op_name, lambda v: ())(var)


# ──────────────────────────────────────────────────────────────────────────
# arity reconciliation (emits a callable *expression*)
# ──────────────────────────────────────────────────────────────────────────

def _reconcile_expr(method_expr: str, method_arity: int, site_arity: int,
                    extra: tuple[str, ...], assumed: set[str]) -> str:
    if method_arity == site_arity:
        return method_expr
    params = [f"_a{j}" for j in range(site_arity)]
    if method_arity > site_arity:
        need = method_arity - site_arity
        if len(extra) != need:
            raise XmixError(
                None,
                f"cannot adapt {method_expr}: site passes {site_arity} arg(s), "
                f"method needs {method_arity}; {need} extra expr(s) required "
                f"but {len(extra)} provided")
        for e in extra:
            if not e.startswith("_a") and "." not in e:
                assumed.add(e)
        call_args = params + list(extra)
        return f"lambda {', '.join(params)}: {method_expr}({', '.join(call_args)})"
    # method_arity < site_arity: drop the surplus site args.
    call_args = params[:method_arity]
    return f"lambda {', '.join(params)}: {method_expr}({', '.join(call_args)})"


# ──────────────────────────────────────────────────────────────────────────
# small helpers
# ──────────────────────────────────────────────────────────────────────────

def _cls_name(dotted: str) -> str:
    return dotted.rpartition(".")[2]


def _tuple_literal(xs: tuple[int, ...]) -> str:
    # always a tuple, even for a single element
    inner = ", ".join(str(x) for x in xs)
    return f"({inner},)" if len(xs) == 1 else f"({inner})"


def _method_arity(op_name: str, method: str) -> int:
    """Resolve the real positional arity of an op's installed method.

    Falls back to a known table when the class cannot be imported in a
    torch-free context; for v1 we import lazily and introspect.
    """
    import importlib
    import inspect

    spec = SPEC["ops"][op_name]
    module_path, _, name = spec.cls_path.rpartition(".")
    cls = getattr(importlib.import_module(module_path), name)
    fn = getattr(cls, method)
    sig = inspect.signature(fn)
    positional = (inspect.Parameter.POSITIONAL_ONLY,
                  inspect.Parameter.POSITIONAL_OR_KEYWORD)
    n = sum(1 for p in sig.parameters.values() if p.kind in positional)
    # unbound function includes 'self' — subtract it
    return n - 1


def _op_has_layer_guard(op_name: str) -> bool:
    """True when an op declares ``steers_layer(layer_idx) -> bool``.

    Such ops have per-layer, per-rank work: the install site must ask before
    setting the hook (see _emit_statement). Ops without the method install
    unconditionally, so their emitted text is unchanged.

    Import errors propagate deliberately: swallowing one would silently drop the
    guard, and the failure would resurface much later as a zero-sized Triton
    grid. _method_arity imports the same class without a guard and runs first,
    so there is no torch-free path this could protect anyway.
    """
    import importlib

    spec = SPEC["ops"][op_name]
    module_path, _, name = spec.cls_path.rpartition(".")
    cls = getattr(importlib.import_module(module_path), name)
    return hasattr(cls, "steers_layer")


def _op_has_installer(op_name: str) -> bool:
    """True when an op declares ``install_layer(layer) -> None``.

    Such ops need the decoder layer object at install time, beyond setting a
    hook on it -- e.g. the dominance export attaches its score producer to the
    layer's attention impl and registers it as its own app node. The install
    loop calls it once per installed layer, before the hook setter; it must be
    idempotent, since the loop re-runs on every ``_dummy_run``. Ops without
    the method are unaffected.
    """
    import importlib

    spec = SPEC["ops"][op_name]
    module_path, _, name = spec.cls_path.rpartition(".")
    cls = getattr(importlib.import_module(module_path), name)
    return hasattr(cls, "install_layer")


def _check_full_view(stmt: Statement, op_spec, sub_spec: dict,
                     guard: bool) -> None:
    """Reject tp_view="full" uses the all-gather cannot serve.

    Write ops edit their local heads in place and never need the gather. The
    gather is a collective, so it must run on every rank at every hooked layer:
    a per-rank layer guard (steers_layer) would let ranks disagree and deadlock.
    """
    if op_spec.flag != "r":
        raise XmixError(
            stmt.loc,
            f"{stmt.op_name}: tp_view='full' is for read ops only; write ops "
            f"edit their local heads in place")
    if "tensor" not in sub_spec:
        raise XmixError(
            stmt.loc,
            f"{stmt.op_name}: tp_view='full' needs a head-sharded q/k/v "
            f"submodule, not '{stmt.submodule}'",
            alternatives=[s for s, v in SPEC["submodules"].items()
                          if "tensor" in v])
    if guard:
        raise XmixError(
            stmt.loc,
            f"{stmt.op_name}: tp_view='full' cannot combine with a per-rank "
            f"layer guard (steers_layer): the all-gather must run on every rank")


def _dsl_comment(stmt: Statement) -> list[str]:
    """Echo the original DSL statement as a comment (best-effort reconstruct)."""
    verb = "write" if stmt.op == OpKind.WRITE else "read"
    if stmt.instance_expr is not None:
        op_part = f"{stmt.instance_expr}.{stmt.method}"
    else:
        op_part = f"{stmt.op_name}({', '.join(stmt.args)}).{stmt.method}"
    layer_part = '.layer("all")' if stmt.all_layers \
        else f".layers({list(stmt.layers)})"
    head = (f"# {stmt.loc.file}:{stmt.loc.line}  m.{verb}({op_part})"
            f"{layer_part}.submodule(\"{stmt.submodule}\")")
    if stmt.cond is None:
        return [head]
    c = stmt.cond
    if c.instance_expr is not None:
        gate_args = f'"{c.gate_buffer}"'
        if c.plug_fn is not None:
            gate_args += f', via="{c.plug_fn}"'
        if c.plug_kind is not None:
            gate_args += f', kind="{c.plug_kind}"'
        cond_expr = f"{c.instance_expr}.gates({gate_args})"
    else:
        cond_expr = f"{c.probe_op}.{c.compare_op}({', '.join(c.args)})"
    if c.model_level:
        tail = '.layer("model")'
    else:
        tail = f".layer({list(c.layers)}).submodule(\"{c.submodule}\")"
    cont = f"#               .cond({cond_expr}{tail})"
    return [head, cont]
