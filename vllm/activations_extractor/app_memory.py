# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Memory toggling for CUDA-graph apps (XMIX_MEM_TOGGLE=1).

A kernel toggle (cuGraphNodeSetEnabled) leaves an app's buffers resident. This
module makes those buffers releasable WITHOUT moving them: apps are built inside
a tagged CuMemAllocator pool, so every buffer lives in a cuMem segment whose
virtual address is reserved for the process lifetime while its physical pages
can be unmapped (`release`) and mapped back at the same address (`restore`).
The captured graphs keep pointing at valid virtual addresses; the kernels that
would touch them are disabled first.

Segment policy (torch's caching allocator packs tensors into segments: <=1 MiB
tensors share 2 MiB segments, 1-10 MiB share 20 MiB segments, larger ones get
their own):
  * size < XMIX_MEM_TOGGLE_MIN_SEG_MB      -> keep_mapped (small control tensors
    such as vec_indices may be written by other apps' condition kernels)
  * no known module tensor inside           -> keep_mapped (unknown owner)
  * intersects a recorded memset/memcpy node -> keep_mapped unless SINK is on
  * holds any nn.Parameter                  -> backup (pinned host copy)
  * holds buffers only                      -> drop (contents are scratch)

Env knobs (read once at import):
  XMIX_MEM_TOGGLE=0             master switch (default on). The elastic KV
                                 tail is only built when an app has
                                 reclaimable memory and the setup supports it
                                 (Worker._init_elastic_kv); otherwise the KV
                                 cache is allocated exactly as in stock vLLM
  XMIX_MEM_TOGGLE_KV=0          app release/restore only, no KV tail growth
  XMIX_MEM_TOGGLE_SINK=1        alias one shared 2 MiB physical page over every
                                 released segment so a stray write lands in
                                 garbage instead of faulting (tools/test_vmm_toggle.py c)
  XMIX_MEM_TOGGLE_MIN_SEG_MB=16 segments below this are never released
  XMIX_MEM_TOGGLE_MAX_TAIL_MB   cap on the KV tail capacity
  XMIX_MEM_TOGGLE_ZERO_SCRATCH=1 zero dropped segments on restore (debug)
  XMIX_MEM_TOGGLE_DEBUG=1       per-rank prints around every map/unmap/backup
  XMIX_MEM_TOGGLE_KV_SELFTEST=1 map/write/unmap the whole KV tail at startup
  XMIX_MEM_TOGGLE_KV_MIGRATE=0  shrink the tail by preempting every request
                                 holding a tail block (default 1: copy in-use
                                 tail blocks into free base blocks and preempt,
                                 youngest first, only to make room)
"""

import dataclasses
import os
from contextlib import contextmanager, nullcontext
from typing import Any

import torch

from vllm.logger import init_logger

logger = init_logger(__name__)

MiB = 1024 * 1024

ENABLED = os.environ.get("XMIX_MEM_TOGGLE", "1") == "1"
KV_ENABLED = ENABLED and os.environ.get("XMIX_MEM_TOGGLE_KV", "1") == "1"
SINK = os.environ.get("XMIX_MEM_TOGGLE_SINK", "0") == "1"
MIN_SEG = int(os.environ.get("XMIX_MEM_TOGGLE_MIN_SEG_MB", "16")) * MiB
MAX_TAIL = int(os.environ.get("XMIX_MEM_TOGGLE_MAX_TAIL_MB", "0")) * MiB
ZERO_SCRATCH = os.environ.get("XMIX_MEM_TOGGLE_ZERO_SCRATCH", "0") == "1"
DEBUG = os.environ.get("XMIX_MEM_TOGGLE_DEBUG", "0") == "1"
KV_SELFTEST = os.environ.get("XMIX_MEM_TOGGLE_KV_SELFTEST", "0") == "1"
# Bisect aid: shrink the pool (scheduler + block-table clamp) but keep the
# tail's physical pages mapped. A crash that disappears with this set means
# something still references tail memory after a shrink.
KV_NO_UNMAP = os.environ.get("XMIX_MEM_TOGGLE_KV_NO_UNMAP", "0") == "1"
KV_MIGRATE = os.environ.get("XMIX_MEM_TOGGLE_KV_MIGRATE", "1") == "1"

GRAN = 2 * MiB  # cuMem minimum granularity on A100/H100; asserted at first use


def enabled() -> bool:
    return ENABLED


def _dbg(msg: str) -> None:
    if DEBUG:
        from vllm.distributed.parallel_state import get_tensor_model_parallel_rank
        try:
            rank = get_tensor_model_parallel_rank()
        except Exception:
            rank = "?"
        print(f"[mem-toggle rank{rank}] {msg}", flush=True)


# ── driver helpers ──────────────────────────────────────────────────────────

def _drv():
    from cuda.bindings import driver as cu
    return cu


def check(err: Any, what: str) -> None:
    if isinstance(err, tuple):
        err = err[0]
    if int(err) != 0:
        raise RuntimeError(f"{what} failed: {err}")


def ensure_context(device_index: int) -> None:
    """Mirror csrc/cumem_allocator.cpp ensure_context: cuda-python calls need
    the thread to hold torch's primary context."""
    cu = _drv()
    err, ctx = cu.cuCtxGetCurrent()
    check(err, "cuCtxGetCurrent")
    if int(ctx) == 0:
        err, dev = cu.cuDeviceGet(device_index)
        check(err, "cuDeviceGet")
        err, ctx = cu.cuDevicePrimaryCtxRetain(dev)
        check(err, "cuDevicePrimaryCtxRetain")
        check(cu.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")


def alloc_prop(device_index: int):
    cu = _drv()
    prop = cu.CUmemAllocationProp()
    prop.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = device_index
    return prop


def granularity(device_index: int) -> int:
    cu = _drv()
    err, gran = cu.cuMemGetAllocationGranularity(
        alloc_prop(device_index),
        cu.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM)
    check(err, "cuMemGetAllocationGranularity")
    return int(gran)


def set_access(ptr: int, size: int, device_index: int) -> None:
    cu = _drv()
    desc = cu.CUmemAccessDesc()
    desc.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    desc.location.id = device_index
    desc.flags = cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    check(cu.cuMemSetAccess(cu.CUdeviceptr(ptr), size, [desc], 1),
          "cuMemSetAccess")


def is_mapped(ptr: int, device_index: int) -> bool:
    """True if the device can access `ptr` (i.e. physical memory is mapped).
    cuMemGetAccess fails on a reserved-but-unmapped address, so this is a
    safe probe that never touches the memory."""
    cu = _drv()
    loc = cu.CUmemLocation()
    loc.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    loc.id = device_index
    err, flags = cu.cuMemGetAccess(loc, cu.CUdeviceptr(ptr))
    return int(err) == 0 and int(flags) != 0


def _check_mapped(ptr: int, size: int, device_index: int, expect: bool,
                  what: str) -> None:
    """csrc/cumem_allocator.cpp keeps a sticky global error_code: after any
    failed driver call, create_and_map / unmap_and_release silently return
    early. Verify the mapping state ourselves so a failure surfaces at the
    toggle instead of as an illegal address on the next replay."""
    for off in (0, size - GRAN):
        got = is_mapped(ptr + off, device_index)
        if got != expect:
            raise RuntimeError(
                f"mem-toggle: {what} left {ptr + off:#x} "
                f"{'mapped' if got else 'UNMAPPED'} (expected "
                f"{'mapped' if expect else 'unmapped'}); check the worker "
                "stderr for a 'CUDA Error:' line from cumem_allocator.cpp")


# ── sink page (optional) ────────────────────────────────────────────────────

_SINK_HANDLE = None


def _sink_handle(device_index: int):
    global _SINK_HANDLE
    if _SINK_HANDLE is None:
        cu = _drv()
        err, h = cu.cuMemCreate(GRAN, alloc_prop(device_index), 0)
        check(err, "cuMemCreate(sink)")
        _SINK_HANDLE = h
    return _SINK_HANDLE


def _map_sink(ptr: int, size: int, device_index: int) -> None:
    cu = _drv()
    h = _sink_handle(device_index)
    for off in range(0, size, GRAN):
        check(cu.cuMemMap(cu.CUdeviceptr(ptr + off), GRAN, 0, h, 0),
              "cuMemMap(sink)")
    set_access(ptr, size, device_index)


def _unmap_sink(ptr: int, size: int) -> None:
    cu = _drv()
    check(cu.cuMemUnmap(cu.CUdeviceptr(ptr), size), "cuMemUnmap(sink)")


# ── app registry ────────────────────────────────────────────────────────────

@dataclasses.dataclass
class _Segment:
    ptr: int
    size: int
    handle: tuple          # CuMemAllocator HandleType (device, size, ptr, p_memHandle)
    policy: str            # keep_mapped | backup | drop
    tensors: list[str]
    released: bool = False
    backup: torch.Tensor | None = None


@dataclasses.dataclass
class _App:
    app_key: str
    tag: str
    module: torch.nn.Module
    segments: list[_Segment] | None = None   # classified lazily
    released: bool = False


_APPS: dict[str, _App] = {}

# app_key -> [(lo, hi)] device address ranges touched by memset/memcpy nodes
# that provenance recorded for the app (filled by toggle_registry).
_MEM_NODE_RANGES: dict[str, list[tuple[int, int]]] = {}


def record_mem_node_range(app_key: str, lo: int, hi: int) -> None:
    if hi > lo:
        _MEM_NODE_RANGES.setdefault(app_key, []).append((lo, hi))


@contextmanager
def app_memory_pool(app_key: str):
    """Build an app's tensors inside its own tagged cuMem pool.

    No-op unless XMIX_MEM_TOGGLE=1. Wrap only the constructor; temporaries
    created inside and freed before exit are released by use_memory_pool."""
    if not ENABLED:
        with nullcontext():
            yield
        return
    from vllm.device_allocator.cumem import CuMemAllocator
    with CuMemAllocator.get_instance().use_memory_pool(tag=f"app:{app_key}"):
        yield


def attach(app_key: str, module: torch.nn.Module) -> None:
    """Register `module` as the owner of the `app:<app_key>` pool. Idempotent."""
    if not ENABLED:
        return
    prev = _APPS.get(app_key)
    if prev is not None:
        if prev.module is not module:
            logger.warning("mem-toggle: app %s re-attached to a different "
                           "module; keeping the first", app_key)
        return
    _APPS[app_key] = _App(app_key=app_key, tag=f"app:{app_key}", module=module)


def _module_tensors(module: torch.nn.Module) -> list[tuple[str, torch.Tensor, bool]]:
    out: list[tuple[str, torch.Tensor, bool]] = []
    for name, p in module.named_parameters():
        out.append((name, p, True))
    for name, b in module.named_buffers():
        if b is not None:
            out.append((name, b, False))
    return out


def _classify(app: _App) -> list[_Segment]:
    if app.segments is not None:
        return app.segments
    from vllm.device_allocator.cumem import CuMemAllocator
    alloc = CuMemAllocator.get_instance()
    tensors = _module_tensors(app.module)
    seen: set[str] = set()
    segs: list[_Segment] = []
    for ptr, data in alloc.pointer_to_data.items():
        if data.tag != app.tag:
            continue
        size = data.handle[1]
        lo, hi = ptr, ptr + size
        inside: list[str] = []
        has_param = False
        for name, t, is_param in tensors:
            tp = t.data_ptr()
            if t.numel() > 0 and lo <= tp and tp + t.numel() * t.element_size() <= hi:
                inside.append(name)
                seen.add(name)
                has_param |= is_param
        if size < MIN_SEG:
            policy = "keep_mapped"
        elif not inside:
            policy = "keep_mapped"
            logger.warning("mem-toggle: app %s segment %#x (%d MiB) holds no "
                           "registered tensor; keeping it mapped",
                           app.app_key, ptr, size // MiB)
        elif has_param:
            policy = "backup"
        else:
            policy = "drop"
        segs.append(_Segment(ptr=ptr, size=size, handle=data.handle,
                             policy=policy, tensors=inside))
    missing = [n for n, _, _ in tensors if n not in seen]
    if missing:
        logger.warning("mem-toggle: app %s tensors built outside its pool "
                       "(not releasable): %s", app.app_key, ", ".join(missing))
    app.segments = segs
    for s in segs:
        _dbg(f"{app.app_key} seg {s.ptr:#x} {s.size // MiB} MiB {s.policy} "
             f"[{','.join(s.tensors)}]")
    return segs


def _touched_by_mem_node(app: _App, s: _Segment) -> bool:
    """Memset/memcpy graph nodes stay enabled in `kernels` provenance mode, so
    a segment they touch must stay mapped (unless the sink page backs it).
    Known only after capture, hence checked at release time, not at
    classification; reclaimable_bytes() is therefore an upper bound."""
    if SINK:
        return False
    lo, hi = s.ptr, s.ptr + s.size
    return any(a < hi and b > lo
               for a, b in _MEM_NODE_RANGES.get(app.app_key, []))


def reclaimable_bytes(app_key: str) -> int:
    app = _APPS.get(app_key)
    if app is None:
        return 0
    return sum(s.size for s in _classify(app) if s.policy != "keep_mapped")


def total_reclaimable_bytes() -> int:
    total = sum(reclaimable_bytes(k) for k in _APPS)
    if MAX_TAIL:
        total = min(total, MAX_TAIL)
    return total


def is_released(app_key: str) -> bool:
    app = _APPS.get(app_key)
    return app is not None and app.released


def release(app_key: str) -> int:
    """Back up weights, then unmap+release every reclaimable segment of the
    app. Caller must have disabled the app's kernels and synchronized the
    device. Returns the number of bytes released (0 if already released)."""
    app = _APPS.get(app_key)
    if app is None:
        raise KeyError(f"mem-toggle: app {app_key!r} has no attached module")
    if app.released:
        return 0
    from vllm.device_allocator.cumem import libcudart, unmap_and_release
    from vllm.utils.platform_utils import is_pin_memory_available
    freed = 0
    for s in _classify(app):
        if s.policy == "keep_mapped" or s.released:
            continue
        if _touched_by_mem_node(app, s):
            logger.warning("mem-toggle: app %s segment %#x (%d MiB, %s) is "
                           "touched by a memset/memcpy graph node; keeping it "
                           "mapped (XMIX_MEM_TOGGLE_SINK=1 would release it)",
                           app_key, s.ptr, s.size // MiB, ",".join(s.tensors))
            continue
        dev = s.handle[0]
        if s.policy == "backup":
            cpu = torch.empty(s.size, dtype=torch.uint8, device="cpu",
                              pin_memory=is_pin_memory_available())
            libcudart.cudaMemcpy(cpu.data_ptr(), s.ptr, s.size)
            s.backup = cpu
        unmap_and_release(s.handle)
        _check_mapped(s.ptr, s.size, dev, False, f"release of {s.tensors}")
        if SINK:
            _map_sink(s.ptr, s.size, dev)
            _check_mapped(s.ptr, s.size, dev, True, f"sink map of {s.tensors}")
        s.released = True
        freed += s.size
        _dbg(f"released {app_key} seg {s.ptr:#x} {s.size // MiB} MiB ({s.policy})")
    app.released = True
    return freed


def restore(app_key: str) -> int:
    """Map every released segment back at its original address and copy the
    weights back. Caller enables the app's kernels AFTER this returns."""
    app = _APPS.get(app_key)
    if app is None:
        raise KeyError(f"mem-toggle: app {app_key!r} has no attached module")
    if not app.released:
        return 0
    from vllm.device_allocator.cumem import create_and_map, libcudart
    cu = _drv()
    restored = 0
    for s in app.segments or []:
        if not s.released:
            continue
        if SINK:
            _unmap_sink(s.ptr, s.size)
        create_and_map(s.handle)
        _check_mapped(s.ptr, s.size, s.handle[0], True, f"restore of {s.tensors}")
        if s.backup is not None:
            libcudart.cudaMemcpy(s.ptr, s.backup.data_ptr(), s.size)
            s.backup = None
        elif ZERO_SCRATCH:
            check(cu.cuMemsetD8(cu.CUdeviceptr(s.ptr), 0, s.size), "cuMemsetD8")
        s.released = False
        restored += s.size
        _dbg(f"restored {app_key} seg {s.ptr:#x} {s.size // MiB} MiB ({s.policy})")
    app.released = False
    return restored


def resolve_app_key(name: str) -> str:
    """Exact app key, or a unique registry match (app_key or kernel alias)."""
    if name in _APPS:
        return name
    from vllm.activations_extractor.toggle_registry import _APPS as REG, _matches
    hits = [k for k, e in REG.items() if _matches(name, k, e)]
    if len(hits) != 1:
        raise KeyError(f"mem-toggle: {name!r} matches {hits or 'no'} app(s); "
                       f"pass an exact app_key")
    return hits[0]
