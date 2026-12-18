#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""Standalone checks for the driver-level assumptions behind XMIX_MEM_TOGGLE.

No vLLM import. Runs on one GPU in a few seconds:

    python tools/test_vmm_toggle.py            # all three checks
    python tools/test_vmm_toggle.py a b        # a subset

(a) reserve VA, map part of it, wrap it as a torch tensor WITHOUT copying
    (data_ptr must equal the reserved address), unmap the tail, remap it at
    the same address, read back.
(b) capture a CUDA graph whose kernels write into a VMM-backed tensor, disable
    the kernel nodes on the instantiated exec, UNMAP the memory, replay (must
    not fault), remap, re-enable, replay, verify the write landed.
(c) sink aliasing: map ONE 2 MiB physical handle at 8 consecutive granules of
    a 16 MiB VA range, write the whole range from a kernel, confirm every
    granule shows the same bytes (i.e. aliasing works and stray writes into a
    "released" range are harmless).

Each check prints PASS/FAIL. (a) failing means the Python-only allocator
path is not viable (fall back to C++ entry points in csrc/cumem_allocator.cpp).
(c) failing means XMIX_MEM_TOGGLE_SINK must stay off.
"""

import sys

import torch
from cuda.bindings import driver as cu

MiB = 1024 * 1024


def check(err, what: str):
    if isinstance(err, tuple):
        err = err[0]
    if int(err) != 0:
        raise RuntimeError(f"{what} failed: {err}")


def ensure_context(dev_idx: int):
    err, ctx = cu.cuCtxGetCurrent()
    check(err, "cuCtxGetCurrent")
    if int(ctx) == 0:
        err, dev = cu.cuDeviceGet(dev_idx)
        check(err, "cuDeviceGet")
        err, ctx = cu.cuDevicePrimaryCtxRetain(dev)
        check(err, "cuDevicePrimaryCtxRetain")
        check(cu.cuCtxSetCurrent(ctx), "cuCtxSetCurrent")


def alloc_prop(dev_idx: int):
    prop = cu.CUmemAllocationProp()
    prop.type = cu.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
    prop.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    prop.location.id = dev_idx
    return prop


def granularity(dev_idx: int) -> int:
    err, gran = cu.cuMemGetAllocationGranularity(
        alloc_prop(dev_idx),
        cu.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_MINIMUM)
    check(err, "cuMemGetAllocationGranularity")
    return int(gran)


def set_access(ptr: int, size: int, dev_idx: int):
    desc = cu.CUmemAccessDesc()
    desc.location.type = cu.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
    desc.location.id = dev_idx
    desc.flags = cu.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
    check(cu.cuMemSetAccess(cu.CUdeviceptr(ptr), size, [desc], 1),
          "cuMemSetAccess")


def create_map(ptr: int, size: int, dev_idx: int):
    err, h = cu.cuMemCreate(size, alloc_prop(dev_idx), 0)
    check(err, "cuMemCreate")
    check(cu.cuMemMap(cu.CUdeviceptr(ptr), size, 0, h, 0), "cuMemMap")
    set_access(ptr, size, dev_idx)
    return h


def unmap_release(ptr: int, size: int, h):
    check(cu.cuMemUnmap(cu.CUdeviceptr(ptr), size), "cuMemUnmap")
    check(cu.cuMemRelease(h), "cuMemRelease")


class _CAI:
    """Zero-copy bridge: torch.as_tensor() reads __cuda_array_interface__."""

    def __init__(self, ptr: int, nbytes: int):
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|i1",
            "data": (ptr, False),
            "strides": None,
            "version": 2,
        }


def wrap(ptr: int, nbytes: int, dev_idx: int) -> torch.Tensor:
    t = torch.as_tensor(_CAI(ptr, nbytes), device=torch.device("cuda", dev_idx))
    assert t.data_ptr() == ptr, (
        f"torch copied instead of aliasing: {t.data_ptr():#x} != {ptr:#x}")
    assert t.numel() == nbytes and t.dtype == torch.int8
    return t


def test_a(dev_idx: int):
    gran = granularity(dev_idx)
    total, base = 64 * MiB, 32 * MiB
    assert total % gran == 0 and base % gran == 0
    err, va = cu.cuMemAddressReserve(total, 0, 0, 0)
    check(err, "cuMemAddressReserve")
    va = int(va)
    h_base = create_map(va, base, dev_idx)
    t = wrap(va, total, dev_idx)          # view spans the UNMAPPED tail too
    t[:base].fill_(7)
    torch.cuda.synchronize()
    assert int(t[base - 1]) == 7
    # map tail, write, unmap, remap at the same address, read
    h_tail = create_map(va + base, total - base, dev_idx)
    t[base:].fill_(9)
    torch.cuda.synchronize()
    assert int(t[total - 1]) == 9
    unmap_release(va + base, total - base, h_tail)
    torch.cuda.synchronize()
    h_tail = create_map(va + base, total - base, dev_idx)
    t[base:].fill_(11)
    torch.cuda.synchronize()
    assert int(t[total - 1]) == 11 and int(t[base - 1]) == 7
    assert t.data_ptr() == va
    unmap_release(va + base, total - base, h_tail)
    unmap_release(va, base, h_base)
    del t
    check(cu.cuMemAddressFree(cu.CUdeviceptr(va), total), "cuMemAddressFree")
    print("PASS (a) reserve/map/wrap/unmap/remap at a fixed address")


def _exec_kernel_nodes(graph: torch.cuda.CUDAGraph):
    raw = cu.CUgraph(graph.raw_cuda_graph())
    err, _, n = cu.cuGraphGetNodes(raw)
    check(err, "cuGraphGetNodes")
    err, nodes, _ = cu.cuGraphGetNodes(raw, n)
    check(err, "cuGraphGetNodes")
    out = []
    for node in nodes:
        err, ntype = cu.cuGraphNodeGetType(node)
        if int(err) == 0 and ntype == cu.CUgraphNodeType.CU_GRAPH_NODE_TYPE_KERNEL:
            out.append(node)
    return out


def test_b(dev_idx: int):
    gran = granularity(dev_idx)
    size = 16 * MiB
    assert size % gran == 0
    err, va = cu.cuMemAddressReserve(size, 0, 0, 0)
    check(err, "cuMemAddressReserve")
    va = int(va)
    h = create_map(va, size, dev_idx)
    t = wrap(va, size, dev_idx)
    t.zero_()
    # an ordinary torch buffer that stays mapped, to prove the graph still runs
    other = torch.zeros(1024, dtype=torch.int8, device=f"cuda:{dev_idx}")
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        t.fill_(1)            # warm up kernels outside capture
        other.fill_(1)
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph(keep_graph=True)
    with torch.cuda.graph(g):
        t.fill_(5)
        other.fill_(5)
    g.replay()
    torch.cuda.synchronize()
    assert int(t[-1]) == 5 and int(other[-1]) == 5
    if not _has_exec(g):
        g.instantiate()
    exec_ = cu.CUgraphExec(g.raw_cuda_graph_exec())
    # Kernel args are opaque here, so disable every kernel node (both fills);
    # the point is that a disabled node over unmapped memory does not fault.
    vmm_nodes = _exec_kernel_nodes(g)
    assert vmm_nodes, "no kernel nodes found in the captured graph"
    for node in vmm_nodes:
        check(cu.cuGraphNodeSetEnabled(exec_, node, 0), "cuGraphNodeSetEnabled")
    torch.cuda.synchronize()
    unmap_release(va, size, h)
    g.replay()                 # nodes disabled: must not touch unmapped memory
    torch.cuda.synchronize()
    h = create_map(va, size, dev_idx)
    t.zero_()
    other.zero_()
    torch.cuda.synchronize()
    for node in vmm_nodes:
        check(cu.cuGraphNodeSetEnabled(exec_, node, 1), "cuGraphNodeSetEnabled")
    g.replay()
    torch.cuda.synchronize()
    assert int(t[-1]) == 5 and int(other[-1]) == 5, "re-enabled replay lost writes"
    del g
    unmap_release(va, size, h)
    del t
    check(cu.cuMemAddressFree(cu.CUdeviceptr(va), size), "cuMemAddressFree")
    print("PASS (b) disabled node + unmapped buffer replays; remap + enable restores")


def _has_exec(g: torch.cuda.CUDAGraph) -> bool:
    try:
        g.raw_cuda_graph_exec()
        return True
    except Exception:
        return False


def test_c(dev_idx: int):
    gran = granularity(dev_idx)
    n_gran = 8
    size = n_gran * gran
    err, va = cu.cuMemAddressReserve(size, 0, 0, 0)
    check(err, "cuMemAddressReserve")
    va = int(va)
    err, sink = cu.cuMemCreate(gran, alloc_prop(dev_idx), 0)
    check(err, "cuMemCreate(sink)")
    for i in range(n_gran):
        check(cu.cuMemMap(cu.CUdeviceptr(va + i * gran), gran, 0, sink, 0),
              f"cuMemMap(sink @ granule {i})")
    set_access(va, size, dev_idx)
    t = wrap(va, size, dev_idx)
    # write a ramp across the whole range; with aliasing every granule ends up
    # holding whatever the LAST writer put there, so all granules must match.
    t.view(n_gran, gran).copy_(
        torch.arange(n_gran, dtype=torch.int8, device=t.device)
        .view(n_gran, 1).expand(n_gran, gran))
    torch.cuda.synchronize()
    first = t[:gran].clone()
    same = all(bool(torch.equal(first, t[i * gran:(i + 1) * gran]))
               for i in range(n_gran))
    assert same, "granules differ: the sink handle was NOT aliased"
    check(cu.cuMemUnmap(cu.CUdeviceptr(va), size), "cuMemUnmap")
    check(cu.cuMemRelease(sink), "cuMemRelease")
    del t
    check(cu.cuMemAddressFree(cu.CUdeviceptr(va), size), "cuMemAddressFree")
    print(f"PASS (c) one {gran // MiB} MiB handle aliased over {n_gran} granules")


def main():
    which = sys.argv[1:] or ["a", "b", "c"]
    dev_idx = torch.cuda.current_device()
    torch.cuda.init()
    torch.zeros(1, device=f"cuda:{dev_idx}")   # make torch create its context
    ensure_context(dev_idx)
    print(f"device {dev_idx}: {torch.cuda.get_device_name(dev_idx)}, "
          f"granularity {granularity(dev_idx) // MiB} MiB")
    failed = False
    for name in which:
        fn = {"a": test_a, "b": test_b, "c": test_c}[name]
        try:
            fn(dev_idx)
        except Exception as e:  # noqa: BLE001
            failed = True
            print(f"FAIL ({name}) {type(e).__name__}: {e}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
