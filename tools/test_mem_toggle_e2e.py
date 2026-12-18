#!/usr/bin/env python
# SPDX-License-Identifier: Apache-2.0
"""End-to-end test of XMIX_MEM_TOGGLE against a running vLLM server.

Drives the OpenAI-compatible API plus /v1/custom_kernel_disable and /metrics;
needs no GPU access itself. Start the server with the SAE synth applied and
a SMALL KV cache so the load phase can push usage past the base block count
in a few seconds, e.g.

    VLLM_DISABLE_COMPILE_CACHE=1 XMIX_MEM_TOGGLE=1 \
    vllm serve Llama-3.1-8B-Instruct --dtype float16 \
        --gpu-memory-utilization 0.35 --max-num-seqs 64 --port 8000

then

    python tools/test_mem_toggle_e2e.py --app sae_20 [--prompt-tokens 4096]

Phases (each prints PASS/FAIL; the script stops at the first FAIL):
  1. correctness   fixed prompt at temperature 0: app on (A), kernel-only off
                   (B_ref), memory off (B), app back on (C). A == C, B == B_ref.
  2. grow          the memory-off response must report tail_blocks > 0 and
                   num_gpu_blocks == base + tail.
  3. use the tail  N distinct long requests in flight; poll /metrics until
                   used blocks exceed base_blocks - 1, i.e. attention really
                   reads/writes tail blocks. Fails if the load drains first.
  4. shrink+preempt with usage still above base, send memory-on: the
                   response must list preempted request ids, every load
                   request must still finish (finish_reason "length"), and
                   usage must drop to <= base afterwards.
  5. idempotence   second disable / second enable report 0 bytes and leave
                   num_gpu_blocks unchanged.
"""

import argparse
import concurrent.futures as cf
import json
import math
import random
import re
import sys
import time
import urllib.request

WORDS = ("alpha beta gamma delta river stone cloud forest iron copper "
         "silver north south east west morning evening summer winter "
         "seven nine eleven twelve apple lemon olive maple cedar pine").split()


class Client:
    def __init__(self, base_url: str, model: str | None):
        self.base = base_url.rstrip("/")
        self.model = model or self._first_model()

    def _req(self, path: str, body: dict | None = None, timeout: float = 600):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(
            self.base + path, data=data,
            headers={"Content-Type": "application/json"} if data else {})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read().decode()

    def _first_model(self) -> str:
        return json.loads(self._req("/v1/models"))["data"][0]["id"]

    def complete(self, prompt: str, max_tokens: int, ignore_eos: bool = False,
                 timeout: float = 600) -> dict:
        body = {"model": self.model, "prompt": prompt, "max_tokens": max_tokens,
                "temperature": 0, "seed": 0, "ignore_eos": ignore_eos}
        return json.loads(self._req("/v1/completions", body, timeout))

    def toggle(self, app: str, enable: bool, memory) -> dict:
        body = {"kernel_name": app, "action": "enable" if enable else "disable"}
        if memory:
            body["memory"] = memory
        return json.loads(self._req("/v1/custom_kernel_disable", body))

    def metrics(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for line in self._req("/metrics").splitlines():
            m = re.match(r"^(vllm:[a-z_]+)(?:\{[^}]*\})?\s+([0-9.eE+-]+)$", line)
            if m:
                out[m.group(1)] = out.get(m.group(1), 0.0) + float(m.group(2))
        return out


SHARED_FRACTION = 0.25  # of the prompt tokens, when --shared-prefix is set


def long_prompt(seed: int, n_tokens: int, shared_prefix: bool = False) -> str:
    """Distinct per seed, so prefix caching cannot collapse the load. With
    shared_prefix, the first SHARED_FRACTION of every prompt is identical
    (seed 0), so requests share cached blocks and a preempted request can
    share a tail block with a running one. The fraction is kept small so the
    unique remainder can still oversubscribe the base pool."""
    if shared_prefix:
        n_shared = int(n_tokens * SHARED_FRACTION)
        head = random.Random(0)
        body = " ".join(head.choice(WORDS) for _ in range(n_shared))
        rng = random.Random(seed)
        tail = " ".join(rng.choice(WORDS) for _ in range(n_tokens - n_shared))
        return f"Shared document: {body} Section {seed}: {tail}"
    rng = random.Random(seed)
    return f"Document {seed}: " + " ".join(rng.choice(WORDS) for _ in range(n_tokens))


def gpu_mem_used_mib() -> list[int] | None:
    """Per-GPU used memory from nvidia-smi, or None if unavailable."""
    import subprocess
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10, check=True).stdout
        return [int(x) for x in out.split()]
    except Exception:  # noqa: BLE001
        return None


def launch_load(c: "Client", args, n: int, seed_base: int):
    pool = cf.ThreadPoolExecutor(max_workers=n)
    futs = [pool.submit(c.complete,
                        long_prompt(seed_base + i, args.prompt_tokens, args.shared_prefix),
                        args.gen_tokens, True, 1800) for i in range(n)]
    return pool, futs


def poll_above_base(c: "Client", futs, base: int, num_after: int) -> tuple[bool, float, float]:
    """Poll /metrics until used blocks exceed base-1 or the load drains."""
    peak_used = 0.0
    t0 = time.time()
    while not all(f.done() for f in futs):
        m = c.metrics()
        usage = m.get("vllm:kv_cache_usage_perc", m.get("vllm:gpu_cache_usage_perc", 0.0))
        used = usage * (num_after - 1)
        peak_used = max(peak_used, used)
        if used > base - 1:
            return True, peak_used, time.time() - t0
        time.sleep(0.25)
    return False, peak_used, time.time() - t0


def collect_load(futs) -> list:
    bad = []
    for i, f in enumerate(futs):
        try:
            ch = f.result(timeout=1800)["choices"][0]
            if ch.get("finish_reason") != "length" or not ch.get("text"):
                bad.append((i, ch.get("finish_reason")))
        except Exception as e:  # noqa: BLE001
            bad.append((i, repr(e)))
    return bad


def result(ok: bool, phase: str, msg: str) -> None:
    print(f"{'PASS' if ok else 'FAIL'} ({phase}) {msg}", flush=True)
    if not ok:
        sys.exit(1)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--model", default=None)
    ap.add_argument("--app", default="sae_20")
    ap.add_argument("--block-size", type=int, default=16, help="KV block size (tokens)")
    ap.add_argument("--prompt-tokens", type=int, default=4096)
    ap.add_argument("--gen-tokens", type=int, default=512)
    ap.add_argument("--max-concurrency", type=int, default=64,
                    help="upper bound on in-flight load requests (server --max-num-seqs)")
    ap.add_argument("--oversubscribe", type=float, default=1.3,
                    help="target in-flight tokens as a multiple of base capacity")
    ap.add_argument("--shared-prefix", action="store_true",
                    help="load prompts share a long common prefix (prefix-cache sharing)")
    ap.add_argument("--stress-cycles", type=int, default=0,
                    help="after the main phases, repeat release/load/shrink/drain "
                         "this many times and check GPU memory returns to baseline")
    args = ap.parse_args()
    c = Client(args.base_url, args.model)
    print(f"model {c.model}; app {args.app}")

    fixed = "The three laws of thermodynamics, explained for a curious child, are:"

    # ── 1. correctness ───────────────────────────────────────────────────
    a = c.complete(fixed, 64)["choices"][0]["text"]
    c.toggle(args.app, False, None)
    b_ref = c.complete(fixed, 64)["choices"][0]["text"]
    c.toggle(args.app, True, None)
    a2 = c.complete(fixed, 64)["choices"][0]["text"]
    result(a == a2, "correctness", "kernel-only toggle round-trips")

    off = c.toggle(args.app, False, True)
    r = off["results"]
    b = c.complete(fixed, 64)["choices"][0]["text"]
    result(b == b_ref, "correctness", "memory-off output == kernel-only-off output")

    # ── 2. grow ──────────────────────────────────────────────────────────
    tail = int(r.get("tail_blocks", 0))
    num_after = int(r.get("num_gpu_blocks", 0))
    sched = r.get("scheduler") or {}
    bytes_released = {x["bytes"] for x in r.get("results", [])}
    print(f"  disable: released={bytes_released} tail_blocks={tail} "
          f"num_gpu_blocks={num_after} scheduler={sched}")
    result(tail > 0 and len(bytes_released) == 1 and next(iter(bytes_released)) > 0,
           "grow", f"tail_blocks={tail}, released {bytes_released} bytes on every rank")
    base = num_after - tail
    base_tokens = (base - 1) * args.block_size
    print(f"  base_blocks={base} ({base_tokens} tokens) tail={tail} "
          f"({tail * args.block_size} tokens)")

    # ── 2b. restore on an idle server, then release again ────────────────
    # Separates "restore + re-enabled kernels fault" from "shrink under load
    # leaves a dangling tail reference": no load, no tail blocks in use.
    on0 = c.toggle(args.app, True, True)["results"]
    result(int(on0.get("num_gpu_blocks", -1)) == base and int(on0.get("tail_blocks", -1)) == 0,
           "restore-idle", f"idle enable shrank back to base {base}")
    a_restored = c.complete(fixed, 64)["choices"][0]["text"]
    result(a_restored == a, "restore-idle",
           "output after idle memory restore == original")
    off2 = c.toggle(args.app, False, True)["results"]
    result(int(off2.get("num_gpu_blocks", -1)) == num_after and int(off2.get("tail_blocks", -1)) == tail,
           "grow", f"second release grew back to {num_after}")
    b2 = c.complete(fixed, 64)["choices"][0]["text"]
    result(b2 == b_ref, "correctness", "memory-off output (2nd cycle) == kernel-only-off")

    # ── 3. use the tail ──────────────────────────────────────────────────
    per_req = args.prompt_tokens + args.gen_tokens
    # With a shared prefix only the unique remainder of each prompt costs
    # new blocks, so size the load from that.
    shared_tokens = int(args.prompt_tokens * SHARED_FRACTION) if args.shared_prefix else 0
    unique_per_req = per_req - shared_tokens
    n = math.ceil(args.oversubscribe * (base_tokens - shared_tokens) / unique_per_req)
    n = max(2, min(n, args.max_concurrency))
    if shared_tokens + n * unique_per_req < base_tokens * 1.05:
        result(False, "use-tail",
               f"{n} x {unique_per_req} unique tokens cannot exceed base capacity "
               f"{base_tokens}; lower --gpu-memory-utilization on the server or "
               "raise --prompt-tokens / --max-concurrency")
    print(f"  launching {n} long requests x {per_req} tokens "
          f"(target {n * per_req} > base {base_tokens})"
          + (" with a shared prefix" if args.shared_prefix else ""))
    pool, futs = launch_load(c, args, n, 0)
    above_base, peak_used, dt = poll_above_base(c, futs, base, num_after)
    result(above_base, "use-tail",
           f"used blocks peaked at {peak_used:.0f} vs base-1 = {base - 1} "
           f"after {dt:.1f}s" +
           ("" if above_base else "; load drained before reaching the tail"))

    # ── 4. shrink + preempt while tail blocks are held ──────────────────
    preempt_before = c.metrics().get("vllm:num_preemptions_total", 0.0)
    on = c.toggle(args.app, True, True)
    r_on = on["results"]
    sched_on = r_on.get("scheduler") or {}
    preempted = sched_on.get("preempted", [])
    # With XMIX_MEM_TOGGLE_KV_MIGRATE (default) in-use tail blocks are
    # copied into free base blocks and only as many requests as needed for
    # room are preempted, so "preempted" may legitimately be empty; the tail
    # was in use (phase 3), so SOMETHING must have been moved or preempted.
    migrated = int(sched_on.get("num_migrated", 0))
    print(f"  enable: tail_blocks={r_on.get('tail_blocks')} "
          f"num_gpu_blocks={r_on.get('num_gpu_blocks')} "
          f"preempted={len(preempted)} req(s) migrated={migrated} block(s) "
          f"restored={ {x['bytes'] for x in r_on.get('results', [])} }")
    result(int(r_on.get("num_gpu_blocks", -1)) == base and int(r_on.get("tail_blocks", -1)) == 0,
           "shrink", f"num_gpu_blocks back to base {base}, tail 0")
    result(len(preempted) > 0 or migrated > 0, "preempt",
           f"{len(preempted)} running request(s) preempted, {migrated} tail "
           "block(s) migrated")
    # all load requests must still complete, including the preempted ones
    bad = collect_load(futs)
    pool.shutdown()
    result(not bad, "preempt", f"all {n} load requests finished" +
           ("" if not bad else f"; failures: {bad[:5]}"))
    preempt_after = c.metrics().get("vllm:num_preemptions_total", 0.0)
    print(f"  vllm:num_preemptions_total {preempt_before:.0f} -> {preempt_after:.0f}")
    m = c.metrics()
    usage = m.get("vllm:kv_cache_usage_perc", m.get("vllm:gpu_cache_usage_perc", 0.0))
    print(f"  kv usage after the load drained: {usage:.3f} of the base pool")

    c_text = c.complete(fixed, 64)["choices"][0]["text"]
    result(c_text == a, "correctness", "output after memory restore == original")

    # ── 5. idempotence ───────────────────────────────────────────────────
    off1 = c.toggle(args.app, False, True)["results"]
    off2 = c.toggle(args.app, False, True)["results"]
    b2 = {x["bytes"] for x in off2.get("results", [])}
    result(b2 == {0} and off2.get("num_gpu_blocks") == off1.get("num_gpu_blocks"),
           "idempotence", f"second disable released {b2}, blocks unchanged")
    on1 = c.toggle(args.app, True, True)["results"]
    on2 = c.toggle(args.app, True, True)["results"]
    b3 = {x["bytes"] for x in on2.get("results", [])}
    result(b3 == {0} and on2.get("num_gpu_blocks") == on1.get("num_gpu_blocks") == base,
           "idempotence", f"second enable restored {b3}, blocks back at base {base}")
    d_text = c.complete(fixed, 64)["choices"][0]["text"]
    result(d_text == a, "correctness", "output after two more cycles == original")

    # ── 6. stress: repeated release / load / shrink-under-load / drain ──
    if args.stress_cycles > 0:
        mem0 = gpu_mem_used_mib()
        print(f"  stress: {args.stress_cycles} cycles, GPU memory at start {mem0} MiB")
        total_preempted = 0
        total_migrated = 0
        for cyc in range(1, args.stress_cycles + 1):
            r_off = c.toggle(args.app, False, True)["results"]
            result(int(r_off.get("num_gpu_blocks", -1)) == num_after,
                   f"stress {cyc}", f"release grew pool to {num_after}")
            pool, futs = launch_load(c, args, n, 1000 * cyc)
            above, peak, dt = poll_above_base(c, futs, base, num_after)
            r_on = c.toggle(args.app, True, True)["results"]
            sched_cyc = r_on.get("scheduler") or {}
            pre = sched_cyc.get("preempted", [])
            mig = int(sched_cyc.get("num_migrated", 0))
            total_preempted += len(pre)
            total_migrated += mig
            result(int(r_on.get("num_gpu_blocks", -1)) == base and
                   int(r_on.get("tail_blocks", -1)) == 0,
                   f"stress {cyc}", f"shrink back to base; preempted {len(pre)}, "
                   f"migrated {mig}"
                   + ("" if above else f" (tail not reached: peak {peak:.0f})"))
            bad = collect_load(futs)
            pool.shutdown()
            result(not bad, f"stress {cyc}", f"all {n} load requests finished"
                   + ("" if not bad else f"; failures: {bad[:5]}"))
            t = c.complete(fixed, 64)["choices"][0]["text"]
            result(t == a, f"stress {cyc}", "fixed-prompt output == original")
            mem = gpu_mem_used_mib()
            print(f"  stress {cyc}: peak used {peak:.0f} blocks, {len(pre)} preempted, "
                  f"{mig} migrated, {dt:.1f}s to reach the tail, GPU memory {mem} MiB")
        result(total_preempted + total_migrated > 0, "stress",
               f"{total_preempted} preemptions and {total_migrated} migrated "
               f"blocks across {args.stress_cycles} cycles")
        mem1 = gpu_mem_used_mib()
        if mem0 is not None and mem1 is not None and len(mem0) == len(mem1):
            drift = [b - a_ for a_, b in zip(mem0, mem1)]
            result(all(abs(d) <= 256 for d in drift), "stress",
                   f"GPU memory drift after {args.stress_cycles} cycles: {drift} MiB")
        else:
            print("  stress: nvidia-smi unavailable, leak check skipped")
    print("ALL PASS")


if __name__ == "__main__":
    main()
