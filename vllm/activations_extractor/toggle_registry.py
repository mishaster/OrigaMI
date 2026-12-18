# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""On-demand enable/disable of planted app kernels on the eager/compiled path.

The model forward is compiled with guards dropped
(TorchCompileWithNoGuardsWrapper), so a plain Python flag inside the traced
layer forward would be frozen at trace time. Instead, hook dispatch goes
through an opaque custom op (same pattern as vllm.attention's
maybe_calc_kv_scales): Dynamo does not trace into it, so its body runs as
real Python on every non-replay forward and can consult the live registry.
On FULL cudagraph replays the body does not run at all; toggling there is
handled by cuGraphNodeSetEnabled in CUDAGraphWrapper.
"""

import os
from collections.abc import Callable, Iterable
from typing import Any

import numpy as np
import torch

from vllm.utils.torch_utils import direct_register_custom_op

# ── Per-request app selection ─────────────────────────────────────────────
# A request may name the apps allowed to act on it (vllm_xargs.apps). Each
# selectable app owns one bit; the runner keeps a packed per-token mask
# app_mask[row, word] (int64) and every gated kernel tests its bit for the row
# it is about to touch. Bits are handed out in install order (runner_postload),
# which is identical on every TP rank. XMIX_MAX_APPS sets the cap; N_WORDS is
# the number of int64 words per mask row.
MAX_APPS = int(os.environ.get("XMIX_MAX_APPS", "64"))
N_WORDS = (MAX_APPS + 63) // 64
_BITS: dict[str, int] = {}  # selectable app name -> bit index


def app_bit(name: str) -> int:
    """Get-or-allocate the request-selection bit of ``name`` (idempotent, so
    the repeated runner_postload installs keep the same bit)."""
    bit = _BITS.get(name)
    if bit is None:
        if len(_BITS) >= MAX_APPS:
            raise RuntimeError(
                f"XMIX_MAX_APPS={MAX_APPS} exceeded by app {name!r}; raise it")
        bit = _BITS[name] = len(_BITS)
    return bit


def app_names() -> list[str]:
    """Names a request may put in vllm_xargs.apps (the apps holding a bit)."""
    return sorted(_BITS)


def _parse_apps(apps: Any) -> list[str]:
    if isinstance(apps, str):
        return [a.strip() for a in apps.split(",") if a.strip()]
    if isinstance(apps, (list, tuple)) and all(isinstance(a, str) for a in apps):
        return list(apps)
    raise ValueError(
        "vllm_xargs.apps must be a list of app names (or a comma-separated "
        f"string), got {apps!r}")


def request_mask(apps: Any) -> np.ndarray:
    """(N_WORDS,) int64 mask row for a request: all bits set when ``apps`` is
    None (every enabled app acts), else exactly the selected apps' bits.
    Unknown names are ignored here (the API server has already rejected
    them); built in uint64 so bit 63 does not overflow."""
    if apps is None:
        return np.full(N_WORDS, -1, dtype=np.int64)
    words = np.zeros(N_WORDS, dtype=np.uint64)
    for name in _parse_apps(apps):
        bit = _BITS.get(name)
        if bit is not None:
            w, s = divmod(bit, 64)
            words[w] |= np.uint64(1) << np.uint64(s)
    return words.view(np.int64)


# Installed in the API-server process from the workers' app_names() so request
# validation can reject unknown apps with a 400. None = not installed (offline
# LLM use, same process as the workers): fall back to _BITS.
_KNOWN_APPS: set[str] | None = None


def set_known_app_names(names: Iterable[str]) -> None:
    global _KNOWN_APPS
    _KNOWN_APPS = set(names)


# Engine-side view of the write apps (the apps holding a selection bit) and
# their global toggle state, installed once by EngineCore from the workers'
# write_app_aliases(). The prefix-cache key is the EFFECTIVE write-app set of
# a request, so it needs both without an RPC on the hashing path. None =
# unknown (fetch not done, offline tests): app_selection_key then hashes the
# literal selection, as before.
_WRITE_APPS: dict[str, list[str]] | None = None  # app_key -> toggle aliases
_APP_STATE: dict[str, str] = {}  # app_key -> "disabled" | "partial"; absent = on


def write_app_aliases() -> dict[str, list[str]]:
    """Worker side: for every write app, the registry keys and kernel aliases
    a /v1/custom_kernel_disable request may use to reach it (per-layer apps
    register as <key>_l<idx> with the base key among their aliases)."""
    out: dict[str, list[str]] = {}
    for name in _BITS:
        aliases: list[str] = []
        for key, entry in _APPS.items():
            if _matches(name, key, entry):
                aliases.extend(kn for kn in [key, *entry["kernel_names"]]
                               if kn not in aliases)
        out[name] = aliases
    return out


def set_write_apps(aliases: dict[str, list[str]] | None) -> None:
    global _WRITE_APPS
    _WRITE_APPS = None if aliases is None else dict(aliases)
    _APP_STATE.clear()


def note_app_toggle(kernel_name: str, enabled: bool, layer: int = -1) -> None:
    """Mirror a global toggle into the per-app key state (idempotent).

    layer == -1 sets the app enabled/disabled outright; a per-layer toggle
    makes it "partial" (its own key variant), except enabling a layer of an
    already-enabled app, which is a no-op. Names matching no write app (raw
    kernel names, read-only apps) are ignored: they do not change the K/V.
    """
    if _WRITE_APPS is None:
        return
    for app_key, aliases in _WRITE_APPS.items():
        if not _matches(kernel_name, app_key, {"kernel_names": aliases}):
            continue
        if layer == -1:
            if enabled:
                _APP_STATE.pop(app_key, None)
            else:
                _APP_STATE[app_key] = "disabled"
        elif not (enabled and app_key not in _APP_STATE):
            _APP_STATE[app_key] = "partial"


def effective_app_key(
    extra_args: dict[str, Any] | None,
    write_apps: dict[str, list[str]] | set[str] | None,
    state: dict[str, str],
) -> str | None:
    """Pure key builder: the write apps that will act on a request, or None
    when it hashes like upstream vLLM (nothing acts, or no write apps)."""
    selected = (None if not extra_args or "apps" not in extra_args
                else set(_parse_apps(extra_args["apps"])))
    if write_apps is None:  # unknown registry: literal selection, as before
        return None if selected is None else "xmix_apps=" + ",".join(sorted(selected))
    names = set(write_apps) if selected is None else selected & set(write_apps)
    parts: list[str] = []
    for n in sorted(names):
        s = state.get(n)
        if s == "disabled":
            continue
        parts.append(n if s is None else f"{n}~{s}")
    # Future per-request steering params (strength, vector id) join `parts`.
    return "xmix_apps=" + ",".join(parts) if parts else None


def app_selection_key(extra_args: dict[str, Any] | None) -> str | None:
    """Canonical prefix-cache key of the write apps that act on a request:
    vllm_xargs.apps (or every write app when absent) minus the globally
    disabled ones, or None when nothing acts.

    Write apps change the hidden states and hence the K/V written to the
    cache, so a block computed under one effective set must never be reused
    by a request with another; the scheduler folds this into the block hash
    next to the LoRA name and cache_salt. A global toggle therefore changes
    the hash of later requests instead of requiring a cache flush.
    """
    return effective_app_key(extra_args, _WRITE_APPS, _APP_STATE)


def validate_app_selection(extra_args: dict[str, Any] | None) -> None:
    """Raise ValueError if extra_args['apps'] is malformed or names an app
    that is not selectable. No-op when the key is absent."""
    if not extra_args or "apps" not in extra_args:
        return
    names = _parse_apps(extra_args["apps"])
    known = _KNOWN_APPS if _KNOWN_APPS is not None else set(_BITS)
    unknown = [n for n in names if n not in known]
    if unknown:
        raise ValueError(
            f"unknown app(s) in vllm_xargs.apps: {unknown}; selectable apps: "
            f"{sorted(known)}")


class AppBitMixin:
    """Per-request gate for a steering op: the op reads bit ``app_bit`` of the
    runner's packed ``app_mask`` for every row it touches.

    Until set_app_bit is called the op is ungated: a one-element all-ones word
    with row stride 0, so every row reads the same word and the kernel behaves
    exactly as before (unit tests, hand-wired installs). Plain attributes, not
    parameters: the kernels run inside the opaque vllm::app_hook body, so
    Dynamo never sees them, and the runner mask has a fixed address.
    """

    def _init_app_bit(self, device) -> None:
        self.app_mask = torch.full((1,), -1, dtype=torch.int64, device=device)
        self.app_mask_stride = 0
        self.app_word = 0
        self.app_bitmask = 1

    def set_app_bit(self, bit: int, mask: torch.Tensor) -> None:
        assert mask.ndim == 2 and mask.dtype == torch.int64, \
            f"app_mask must be (max_tokens, N_WORDS) int64, got {mask.shape} {mask.dtype}"
        self.app_mask = mask
        self.app_mask_stride = mask.shape[1]
        self.app_word, shift = divmod(bit, 64)
        # Single-bit int64 test mask (an AND, not a shift: Triton specializes
        # small int args, so a shift amount cannot be cast in-kernel). Bit 63
        # is the sign bit, so it is expressed as the negative int64.
        self.app_bitmask = (1 << shift) - ((1 << 64) if shift == 63 else 0)

    def _gate_args(self) -> tuple[torch.Tensor, int, int, int]:
        """(app_mask_ptr, app_mask_stride, app_word, app_bitmask) kernel args."""
        return (self.app_mask, self.app_mask_stride, self.app_word,
                self.app_bitmask)


def ungated_app_mask(device) -> tuple[torch.Tensor, int, int, int]:
    """Gate args for a free-function kernel launch with no op instance."""
    return (torch.full((1,), -1, dtype=torch.int64, device=device), 0, 0, 1)

# app_key -> {"fn": Callable[[Tensor], Any], "enabled": bool,
#             "kernel_names": list[str]}
_APPS: dict[str, dict[str, Any]] = {}


def register_app(
    app_key: str, kernel_names: list[str], fn: Callable[[torch.Tensor], Any]
) -> None:
    """Register (or overwrite) an app under ``app_key``.

    ``kernel_names`` are the substrings accepted by /v1/custom_kernel_disable
    for this app - keep them in sync with the names used on the cudagraph
    node-toggling path. Idempotent by key: _dummy_run re-installs hooks on
    every call (including runtime execute_dummy_batch), so re-registration
    preserves the current enabled state instead of resetting it.
    """
    prev = _APPS.get(app_key)
    _APPS[app_key] = {
        "fn": fn,
        "enabled": prev["enabled"] if prev is not None else True,
        "kernel_names": list(kernel_names),
    }
    # XMIX_MEM_TOGGLE: a bound-method fn (e.g. self.sae_20.run) names the
    # module whose buffers live in the app's cuMem pool; attach is idempotent
    # and a no-op when the feature is off.
    mod = getattr(fn, "__self__", None)
    if isinstance(mod, torch.nn.Module):
        from vllm.activations_extractor.app_memory import attach
        attach(app_key, mod)


def _matches(kernel_name: str, app_key: str, entry: dict[str, Any]) -> bool:
    """Request-name match rule: app_key exactly, or any kernel-name alias with
    the same forgiving substring semantics as the cudagraph node walker (both
    directions, so short aliases match long request names and vice versa)."""
    return kernel_name == app_key or any(
        kernel_name in kn or kn in kernel_name
        for kn in entry["kernel_names"]
    )


def set_enabled(kernel_name: str, enabled: bool) -> bool:
    """Flip the eager gate for every app matching ``kernel_name``.

    Returns True if any app matched.
    """
    matched = False
    for app_key, entry in _APPS.items():
        if _matches(kernel_name, app_key, entry):
            entry["enabled"] = enabled
            matched = True
    return matched


def resolve_kernel_names(kernel_name: str) -> list[str]:
    """Expand a toggle request into the kernel names to match against
    cudagraph nodes.

    A request matching one or more apps (by app_key or alias - e.g. the
    ``"steer_refusal_vec"`` an xmix-generated config sends) resolves to those
    apps' full kernel-alias lists, so graph-path node disabling covers the
    whole app just like the eager gate does. A request matching no app is
    passed through unchanged, so arbitrary kernel names still reach the node
    walker.
    """
    names: list[str] = []
    for app_key, entry in _APPS.items():
        if _matches(kernel_name, app_key, entry):
            names.extend(kn for kn in entry["kernel_names"]
                         if kn not in names)
    return names or [kernel_name]


# graph_ptr -> app_key -> [(CUgraphNode, node_type_int, kernel_name)]: which
# nodes of a captured CUDA graph were launched from inside each app's fn.
# Recorded by provenance during capture (bracketing fn(x) with node
# snapshots), so it covers every kernel an app launches - cuBLAS/aten
# included - without declaring any kernel names, and can never touch model
# kernels that happen to share a cuBLAS name. Type and name are recorded so
# misattribution (a foreign node leaking into the bracket) is visible in the
# dump and classes of nodes can be excluded from disabling.
_APP_GRAPH_NODES: dict[int, dict[str, list]] = {}

# Bisect/diagnostic knobs for the provenance path (read once at import):
#   XMIX_TOGGLE_PROVENANCE=kernels  disable recorded KERNEL nodes only
#                                    (default; leaves memset/memcpy enabled)
#                          =full     also disable recorded memset/memcpy
#                                    nodes - KNOWN TO WEDGE THE GPU under
#                                    steady-state traffic (silent hang,
#                                    shm_broadcast stall); bisected 08/2026.
#                                    Keep only for experiments.
#                          =off      no provenance-based disabling
#   XMIX_PROVENANCE_APPS=a,b        only these app_keys get provenance
#                                    disabling (empty = all)
#   XMIX_PROVENANCE_DUMP=1          print every recorded node (app, type,
#                                    kernel name) at capture time
import os

_PROV_MODE = os.environ.get("XMIX_TOGGLE_PROVENANCE", "kernels").lower()
_PROV_APPS = {a for a in os.environ.get("XMIX_PROVENANCE_APPS", "").split(",")
              if a}
_PROV_DUMP = os.environ.get("XMIX_PROVENANCE_DUMP", "0") == "1"


def _graph_nodes(drv, graph):
    err, _, num = drv.cuGraphGetNodes(graph)
    if int(err) != 0 or num == 0:
        return []
    err, nodes, _ = drv.cuGraphGetNodes(graph, num)
    return list(nodes) if int(err) == 0 else []


def _node_kernel_name(drv, node) -> str:
    try:
        err, params = drv.cuGraphKernelNodeGetParams(node)
        if int(err) != 0 or params is None:
            return "?"
        err, name = drv.cuFuncGetName(params.func)
        if int(err) != 0:
            return "?"
        return name.decode("utf-8") if isinstance(name, bytes) else str(name)
    except Exception:
        return "?"


def _run_and_record(entry: dict[str, Any], app_key: str,
                    x: torch.Tensor) -> None:
    """Run fn during capture and attribute the graph nodes it added.

    Falls back to a plain fn(x) on any driver-API hiccup so capture is never
    broken; the name-alias toggle path still covers declared kernels then.
    """
    graph = None
    before: set[int] = set()
    try:
        from cuda.bindings import driver as drv
        stream = torch.cuda.current_stream().cuda_stream
        info = drv.cuStreamGetCaptureInfo(stream)
        if int(info[0]) == 0:
            graph = info[3]
            before = {int(n) for n in _graph_nodes(drv, graph)}
    except Exception:
        graph = None
    entry["fn"](x)
    if graph is None:
        return
    try:
        # Record node types cuGraphNodeSetEnabled supports (kernel, memset,
        # memcpy); capture-time allocations add mem-alloc/free nodes that must
        # not be toggled. Kernel names recorded for the dump / diagnostics.
        t_kernel = drv.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL
        togglable = {
            t_kernel,
            drv.CUgraphNodeType.CU_GRAPH_NODE_TYPE_MEMSET,
            drv.CUgraphNodeType.CU_GRAPH_NODE_TYPE_MEMCPY,
        }
        new = []
        for n in _graph_nodes(drv, graph):
            if int(n) in before:
                continue
            err, ntype = drv.cuGraphNodeGetType(n)
            if int(err) != 0 or ntype not in togglable:
                continue
            if ntype == t_kernel:
                name = _node_kernel_name(drv, n)
            else:
                # XMIX_MEM_TOGGLE: memset/memcpy nodes stay enabled in the
                # default `kernels` provenance mode, so any app segment they
                # touch must never be unmapped. Record their address ranges;
                # the description shows up in the XMIX_PROVENANCE_DUMP line.
                name = _record_mem_node_range(drv, n, ntype, app_key)
            new.append((n, int(ntype), name))
        per_app = _APP_GRAPH_NODES.setdefault(int(graph), {})
        per_app.setdefault(app_key, []).extend(new)
        if _PROV_DUMP:
            desc = ", ".join(f"type={t} {nm}" for _, t, nm in new)
            print(f"[prov] graph=0x{int(graph):x} app={app_key} "
                  f"+{len(new)} node(s): [{desc}]", flush=True)
    except Exception:
        pass


def _record_mem_node_range(drv, node, ntype, app_key: str) -> str:
    """Conservative device address ranges written/read by a memset or memcpy
    graph node, handed to app_memory so overlapping segments stay mapped.
    Returns a short description for the provenance dump."""
    try:
        from vllm.activations_extractor.app_memory import record_mem_node_range
        if ntype == drv.CUgraphNodeType.CU_GRAPH_NODE_TYPE_MEMSET:
            err, p = drv.cuGraphMemsetNodeGetParams(node)
            if int(err) != 0:
                return "memset ?"
            row = max(int(p.pitch), int(p.width) * int(p.elementSize))
            n = row * max(int(p.height), 1)
            record_mem_node_range(app_key, int(p.dst), int(p.dst) + n)
            return f"memset dst={int(p.dst):#x}+{n:#x}"
        err, p = drv.cuGraphMemcpyNodeGetParams(node)
        if int(err) != 0:
            return "memcpy ?"
        rows = max(int(p.Height), 1) * max(int(p.Depth), 1)
        parts = []
        for label, base, pitch in (("dst", int(p.dstDevice), int(p.dstPitch)),
                                   ("src", int(p.srcDevice), int(p.srcPitch))):
            if base:
                n = max(pitch, int(p.WidthInBytes)) * rows
                record_mem_node_range(app_key, base, base + n)
                parts.append(f"{label}={base:#x}+{n:#x}")
        return "memcpy " + " ".join(parts)
    except Exception:
        return "mem-node ?"


def get_graph_node_states(graph_ptr: int) -> list[tuple[Any, bool, str, str]]:
    """(node, enabled, app_key, kernel_name) for every recorded app node of
    the given captured graph that the current XMIX_TOGGLE_PROVENANCE mode and
    XMIX_PROVENANCE_APPS filter allow, reflecting the registry's current
    enabled flags. Consumed by CUDAGraphWrapper before replay."""
    if _PROV_MODE in ("off", "0"):
        return []
    per_app = _APP_GRAPH_NODES.get(graph_ptr)
    if not per_app:
        return []
    states: list[tuple[Any, bool, str, str]] = []
    for app_key, recs in per_app.items():
        if _PROV_APPS and app_key not in _PROV_APPS:
            continue
        entry = _APPS.get(app_key)
        if entry is None:
            continue
        for node, ntype, name in recs:
            if _PROV_MODE == "kernels" and ntype != 0:  # 0 = KERNEL
                continue
            states.append((node, entry["enabled"], app_key, name))
    return states


def app_hook(x: torch.Tensor, app_key: str) -> None:
    entry = _APPS.get(app_key)
    if entry is None:
        return
    # Capture guard: the kernels must land in the captured graph even if a
    # disable arrived before capture, or later graph-path re-enables would
    # have no nodes to toggle. While capturing, also record which graph nodes
    # this app contributes so toggles can disable them all by handle.
    if torch.cuda.is_current_stream_capturing():
        _run_and_record(entry, app_key, x)
    elif entry["enabled"]:
        entry["fn"](x)


def app_hook_fake(x: torch.Tensor, app_key: str) -> None:
    return


direct_register_custom_op(
    op_name="app_hook",
    op_func=app_hook,
    # x is mutated by write hooks; declaring it also keeps this None-returning
    # op from being DCE'd for read hooks (maybe_calc_kv_scales pattern).
    mutates_args=["x"],
    fake_impl=app_hook_fake,
)


def make_hook(app_key: str) -> Callable[..., torch.Tensor]:
    """Drop-in replacement for the bound ``.run`` methods installed via the
    layer hook setters. ``(x, *args)`` absorbs every existing call signature
    (llama passes extra steering args, qwen2 and read hooks pass only x);
    returns ``x`` so ``hidden_states = hook(...)`` call sites are unchanged.
    """

    def hook(x: torch.Tensor, *args) -> torch.Tensor:
        torch.ops.vllm.app_hook(x, app_key)
        return x

    # Identity for chain_hook: two make_hook closures for one key are the same
    # install (the registry is keyed by app_key), so re-installs dedupe on it.
    hook.app_key = app_key
    return hook


def chain_hook(hooks: list, probe: Callable) -> None:
    """Append ``probe`` to a layer's hook chain unless an equivalent hook is
    already there. Setters on the decoder layers route through this so the
    xmix install block, which re-runs on every ``_dummy_run`` (profile run,
    each cudagraph capture, runtime dummy batches), leaves the chain unchanged
    after the first pass: the forward then unrolls the same fixed sequence of
    ``app_hook`` ops in eager and captured runs alike.

    Equivalence: same ``app_key`` for make_hook closures, else ``==`` (bound
    methods compare equal for the same instance and function).
    """
    key = getattr(probe, "app_key", None)
    for h in hooks:
        if h == probe or (key is not None
                          and getattr(h, "app_key", None) == key):
            return
    hooks.append(probe)


def full_view(
    fn: Callable[[torch.Tensor], Any], attn: torch.nn.Module, tensor: str
) -> Callable[[torch.Tensor], torch.Tensor]:
    """Registry fn for a read probe that needs every attention head under TP.

    Between qkv_proj and self.attn, q/k/v are head-sharded: each rank holds only
    its own heads. This all-gathers them, runs ``fn`` on the full tensor and
    returns the local ``x`` untouched (read-only: nothing is copied back).

    The gather lives here, inside the fn app_hook runs, not at the model call
    site: a disabled app then skips it on the eager path, and on the graph path
    its NCCL node is recorded under the app and disabled with it. That is safe
    only because a toggle reaches every rank at the same step (collective_rpc
    is sequenced with execute_model), and only if the hook is installed on the
    same layers on every rank - otherwise the collective deadlocks.
    """
    from vllm.distributed import (get_tensor_model_parallel_world_size,
                                  get_tp_group,
                                  tensor_model_parallel_all_gather)

    assert tensor in ("q", "k", "v"), f"unknown attention tensor {tensor!r}"
    tp_size = get_tensor_model_parallel_world_size()
    # With fewer KV heads than ranks, each KV head is replicated on a group of
    # `replicas` consecutive ranks (shard_rank = tp_rank // replicas in
    # QKVParallelLinear), so the gather returns every KV head `replicas` times.
    replicas = 1
    if tensor != "q":
        replicas = max(1, tp_size // attn.total_num_kv_heads)
    # Gather through vLLM's own NCCL wrapper, like every collective vLLM itself
    # issues under cudagraph capture (CudaCommunicator.all_reduce/all_gatherv).
    # tensor_model_parallel_all_gather is not overridden for CUDA and falls back
    # to torch.distributed's ProcessGroupNCCL: an internal NCCL stream joined to
    # the capture stream by events, plus per-call Work objects polled by a
    # watchdog thread. pynccl is one ncclAllGather on the current stream.
    comm = getattr(get_tp_group(), "device_communicator", None)
    pynccl = getattr(comm, "pynccl_comm", None)
    if pynccl is not None and pynccl.disabled:
        pynccl = None

    def run(x: torch.Tensor) -> torch.Tensor:
        if tp_size == 1:
            fn(x)
            return x
        width = x.shape[-1]
        local = x.contiguous().view(-1, width)
        n = local.shape[0]
        if pynccl is not None:
            # ncclAllGather lays ranks out one after another: (tp, n, width).
            gathered = torch.empty((tp_size, n, width), dtype=x.dtype,
                                   device=x.device)
            pynccl.all_gather(gathered, local)
            full = gathered.permute(1, 0, 2).reshape(n, tp_size * width)
        else:
            full = tensor_model_parallel_all_gather(local, -1)
        if replicas > 1:
            full = full.view(n, tp_size, width)[:, ::replicas].reshape(
                n, (tp_size // replicas) * width)
        fn(full)
        return x

    return run
