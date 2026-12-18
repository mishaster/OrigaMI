# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Elastic KV-cache tensors for XMIX_MEM_TOGGLE (pure cuda-python, no C++).

Each per-layer KV tensor reserves virtual address space for BASE + CAP blocks
but physically backs only BASE at startup; the CAP tail is mapped in
growth-unit chunks when apps release memory (see activations_extractor/
app_memory.py) and unmapped when they take it back. The torch tensor spans
the whole reservation, so the per-layer view carries BASE+CAP blocks and the
captured attention kernels keep one fixed base pointer; the scheduler decides
which block ids are backed.

Layout matters: the backend views the raw bytes in ITS memory order, e.g.
FlashAttention's (2, num_blocks, block, heads, dim) puts every K block in the
first half of the buffer and every V block in the second half. A block is
therefore not one contiguous page; it is `stripes` pieces of page/stripes
bytes, one per leading dimension before num_blocks. The region is laid out
as `stripes` equal stripes, each with its own mapped base part and its own
elastic tail:

    stripe k: [k*S, k*S + base*pb)                 mapped at startup
              [k*S + base*pb, k*S + (base+cap)*pb) elastic tail
    S = (base+cap)*pb, pb = page // stripes

Unmapping "the end of the buffer" instead would unmap the V half of the last
`cap` BASE blocks (found the hard way under load).
"""

import math

import torch

from vllm.activations_extractor.app_memory import (
    GRAN,
    KV_NO_UNMAP,
    MiB,
    alloc_prop,
    check,
    ensure_context,
    granularity,
    set_access,
)
from vllm.logger import init_logger

logger = init_logger(__name__)


def unit_blocks(page: int, stripes: int = 1) -> int:
    """Smallest block count whose per-stripe byte size is a multiple of GRAN."""
    pb = page // stripes
    assert pb * stripes == page, (page, stripes)
    return math.lcm(GRAN, pb) // pb


def conservative_unit_blocks(page: int) -> int:
    """Growth unit valid for 1- and 2-stripe layouts (the 2-stripe unit is a
    multiple of the 1-stripe one). Used where the backend is not known yet
    (kv_cache_utils.get_num_blocks, Worker._init_elastic_kv)."""
    return unit_blocks(page, 2) if page % 2 == 0 else unit_blocks(page, 1)


class _CAI:
    """Zero-copy bridge: torch.as_tensor() ingests __cuda_array_interface__
    and keeps a reference to this object in the tensor's deleter."""

    def __init__(self, ptr: int, nbytes: int):
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|i1",
            "data": (ptr, False),
            "strides": None,
            "version": 2,
        }


class ElasticRegion:
    """One VA reservation of (base+cap) blocks laid out in `stripes`."""

    def __init__(self, device_index: int, page: int, base_blocks: int,
                 cap_blocks: int, stripes: int):
        from cuda.bindings import driver as cu
        self.cu = cu
        self.device_index = device_index
        self.page = page
        self.stripes = stripes
        self.pb = page // stripes                       # bytes per block per stripe
        self.base_blocks = base_blocks
        self.cap_blocks = cap_blocks
        self.stripe_len = (base_blocks + cap_blocks) * self.pb
        self.base_len = base_blocks * self.pb
        self.unit_blocks = unit_blocks(page, stripes)
        self.unit_len = self.unit_blocks * self.pb      # per stripe, GRAN-aligned
        self.mapped_tail_blocks = 0
        self.tail_handles: list[list] = [[] for _ in range(stripes)]
        assert self.base_len % GRAN == 0, (
            f"base {base_blocks} blocks x {self.pb} B is not {GRAN}-aligned")
        assert cap_blocks % self.unit_blocks == 0, (cap_blocks, self.unit_blocks)
        ensure_context(device_index)
        assert granularity(device_index) == GRAN, granularity(device_index)
        total = self.stripe_len * stripes
        err, va = cu.cuMemAddressReserve(total, 0, 0, 0)
        check(err, "cuMemAddressReserve")
        self.va = int(va)
        self.base_handles = []
        for k in range(stripes):
            ptr = self.va + k * self.stripe_len
            err, h = cu.cuMemCreate(self.base_len, alloc_prop(device_index), 0)
            check(err, f"cuMemCreate(base stripe {k})")
            check(cu.cuMemMap(cu.CUdeviceptr(ptr), self.base_len, 0, h, 0),
                  f"cuMemMap(base stripe {k})")
            set_access(ptr, self.base_len, device_index)
            check(cu.cuMemsetD8(cu.CUdeviceptr(ptr), 0, self.base_len),
                  "cuMemsetD8(base)")
            self.base_handles.append(h)
        self.tensor = torch.as_tensor(
            _CAI(self.va, total), device=torch.device("cuda", device_index))
        assert self.tensor.data_ptr() == self.va, (
            f"torch copied the KV region: {self.tensor.data_ptr():#x} != {self.va:#x}")
        assert self.tensor.numel() == total and self.tensor.dtype == torch.int8

    def _tail_ptr(self, k: int, mapped_blocks: int) -> int:
        return self.va + k * self.stripe_len + self.base_len + mapped_blocks * self.pb

    def map_tail(self, n_blocks: int) -> None:
        cu = self.cu
        assert n_blocks % self.unit_blocks == 0, (n_blocks, self.unit_blocks)
        assert self.mapped_tail_blocks + n_blocks <= self.cap_blocks
        while n_blocks > 0:
            for k in range(self.stripes):
                ptr = self._tail_ptr(k, self.mapped_tail_blocks)
                err, h = cu.cuMemCreate(self.unit_len,
                                        alloc_prop(self.device_index), 0)
                check(err, "cuMemCreate(tail)")
                check(cu.cuMemMap(cu.CUdeviceptr(ptr), self.unit_len, 0, h, 0),
                      "cuMemMap(tail)")
                set_access(ptr, self.unit_len, self.device_index)
                self.tail_handles[k].append(h)
            self.mapped_tail_blocks += self.unit_blocks
            n_blocks -= self.unit_blocks

    def unmap_tail(self, n_blocks: int) -> None:
        cu = self.cu
        assert n_blocks % self.unit_blocks == 0, (n_blocks, self.unit_blocks)
        assert n_blocks <= self.mapped_tail_blocks
        while n_blocks > 0:
            self.mapped_tail_blocks -= self.unit_blocks
            for k in range(self.stripes):
                h = self.tail_handles[k].pop()
                ptr = self._tail_ptr(k, self.mapped_tail_blocks)
                check(cu.cuMemUnmap(cu.CUdeviceptr(ptr), self.unit_len),
                      "cuMemUnmap(tail)")
                check(cu.cuMemRelease(h), "cuMemRelease(tail)")
            n_blocks -= self.unit_blocks

    def tail_views(self) -> list[torch.Tensor]:
        """The mapped tail bytes of every stripe (for the self-test)."""
        out = []
        for k in range(self.stripes):
            lo = k * self.stripe_len + self.base_len
            out.append(self.tensor[lo:lo + self.mapped_tail_blocks * self.pb])
        return out

    def __del__(self):
        cu = getattr(self, "cu", None)
        if cu is None or not hasattr(self, "va"):
            return
        try:
            self.unmap_tail(self.mapped_tail_blocks)
            for k, h in enumerate(self.base_handles):
                cu.cuMemUnmap(cu.CUdeviceptr(self.va + k * self.stripe_len),
                              self.base_len)
                cu.cuMemRelease(h)
            cu.cuMemAddressFree(cu.CUdeviceptr(self.va),
                                self.stripe_len * self.stripes)
        except Exception:
            pass


class ElasticKVCache:
    """All elastic per-layer regions of one worker plus the block arithmetic.

    page: bytes per block per tensor; cap_blocks: tail capacity (a multiple of
    conservative_unit_blocks(page)); unit_blocks: the growth step, the lcm of
    the regions' per-layout units (known once regions exist).
    """

    def __init__(self, device_index: int, page: int, base_blocks: int,
                 cap_blocks: int):
        self.device_index = device_index
        self.page = page
        self.base_blocks = base_blocks
        self.cap_blocks = cap_blocks
        self.mapped_tail_blocks = 0
        self.regions: list[ElasticRegion] = []
        self.unit_blocks = 1

    def new_region(self, stripes: int) -> torch.Tensor:
        r = ElasticRegion(self.device_index, self.page, self.base_blocks,
                          self.cap_blocks, stripes)
        self.regions.append(r)
        self.unit_blocks = math.lcm(self.unit_blocks, r.unit_blocks)
        assert self.cap_blocks % self.unit_blocks == 0, (
            self.cap_blocks, self.unit_blocks)
        return r.tensor

    # mapped_tail_blocks is the LOGICAL tail (what the scheduler may use);
    # regions track their physical mapping, which only differs under the
    # XMIX_MEM_TOGGLE_KV_NO_UNMAP bisect knob (pages are then kept mapped).
    def map_tail(self, n_blocks: int) -> int:
        assert n_blocks % self.unit_blocks == 0, (n_blocks, self.unit_blocks)
        torch.cuda.synchronize()
        target = self.mapped_tail_blocks + n_blocks
        for r in self.regions:
            if r.mapped_tail_blocks < target:
                r.map_tail(target - r.mapped_tail_blocks)
        self.mapped_tail_blocks = target
        return self.mapped_tail_blocks

    def unmap_tail(self, n_blocks: int) -> int:
        assert n_blocks % self.unit_blocks == 0, (n_blocks, self.unit_blocks)
        torch.cuda.synchronize()
        self.mapped_tail_blocks -= n_blocks
        if not KV_NO_UNMAP:
            for r in self.regions:
                if r.mapped_tail_blocks > self.mapped_tail_blocks:
                    r.unmap_tail(r.mapped_tail_blocks - self.mapped_tail_blocks)
        return self.mapped_tail_blocks

    def copy_blocks(self, src: list[int], dst: list[int]) -> None:
        """Copy whole blocks src[i] -> dst[i] in every region and stripe.
        The tail shrink uses it to re-home in-use tail blocks while the tail
        is still mapped. Runs on the current stream; unmap_tail synchronizes
        before it unmaps, so the copies land first."""
        if not src:
            return
        assert len(src) == len(dst), (len(src), len(dst))
        hi = self.base_blocks + self.mapped_tail_blocks
        assert max(src) < hi and 0 < min(dst) and max(dst) < hi, (
            hi, max(src), min(dst), max(dst))
        assert not set(src) & set(dst), "source and destination blocks overlap"
        dev = torch.device("cuda", self.device_index)
        s = torch.tensor(src, dtype=torch.long, device=dev)
        d = torch.tensor(dst, dtype=torch.long, device=dev)
        for r in self.regions:
            for k in range(r.stripes):
                lo = k * r.stripe_len
                blocks = r.tensor[lo:lo + r.stripe_len].view(-1, r.pb)
                blocks.index_copy_(0, d, blocks.index_select(0, s))

    def info(self) -> dict:
        return {
            "base_blocks": self.base_blocks,
            "cap_blocks": self.cap_blocks,
            "unit_blocks": self.unit_blocks,
            "mapped_tail_blocks": self.mapped_tail_blocks,
            "page": self.page,
            "n_tensors": len(self.regions),
            "stripes": sorted({r.stripes for r in self.regions}),
            "gran": GRAN,
        }

    def selftest(self) -> None:
        """Map the whole tail, write every stripe's tail through the torch
        views, unmap. Also writes the LAST base block of every stripe, which
        is exactly what a wrong layout would have left unmapped."""
        if self.cap_blocks == 0:
            logger.info("elastic KV selftest: cap is 0, nothing to test")
            return
        self.map_tail(self.cap_blocks)
        for r in self.regions:
            for k in range(r.stripes):
                lo = k * r.stripe_len + (r.base_blocks - 1) * r.pb
                r.tensor[lo:lo + r.pb].fill_(2)
            for v in r.tail_views():
                v.fill_(1)
        torch.cuda.synchronize()
        ok = all(int(v[-1]) == 1 for r in self.regions for v in r.tail_views())
        self.unmap_tail(self.cap_blocks)
        for r in self.regions:
            for k in range(r.stripes):
                lo = k * r.stripe_len + (r.base_blocks - 1) * r.pb
                r.tensor[lo:lo + r.pb].fill_(3)     # base must still be mapped
        torch.cuda.synchronize()
        assert ok, "elastic KV selftest: tail write did not land"
        logger.info("elastic KV selftest ok: %d tensors x %d tail blocks "
                    "(%.2f GiB) mapped, written, unmapped; base edge writable",
                    len(self.regions), self.cap_blocks,
                    len(self.regions) * self.cap_blocks * self.page / 1024**3)


def describe(kv: ElasticKVCache) -> str:
    n = len(kv.regions)
    return (f"elastic KV: base={kv.base_blocks} cap={kv.cap_blocks} "
            f"unit={kv.unit_blocks} page={kv.page} tensors={n} "
            f"stripes={kv.info()['stripes']} "
            f"tail_cap_bytes={kv.cap_blocks * kv.page * n} "
            f"({kv.cap_blocks * kv.page * n / MiB:.0f} MiB)")
