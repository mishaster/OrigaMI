# Testing the xMIx `attention.scores` path

This documents the tests for the sparse attention-score extraction
(`vllm/activations_extractor/attn_scores.py`): after every layer's
FlashAttention call, a Triton kernel takes the log-sum-exp (LSE) FlashAttention
already returns, recomputes `S = Q Kᵀ` from Q and the paged K cache, turns it
into exact probabilities `P = exp(S − lse)` in registers, and writes only the
entries with `P ≥ t` into fixed-capacity sparse buffers (`cols`, `vals`,
`counts`, at most `⌊1/t⌋` entries per row). Apps read them through the
`attention.scores` hook site.

There are three levels. Each catches a different class of error, and they are
independent of each other.

| Level | What it checks | Needs |
|---|---|---|
| 1. Kernel vs math | the Triton kernel on synthetic data, against a dense fp32 reference | 1 GPU, seconds |
| 2. Self-consistency | the full server path: prefill vs decode, chunked prefill, CUDA graphs vs eager, TP | 1 GPU (2 for TP), ~3 server starts |
| 3. Ground truth | the dumped rows against HuggingFace eager attention (`output_attentions=True`) | 1 GPU with ~35 GB free (fp32) |

All commands below run from the repository root, in the Python environment
where this fork is installed.

---

## Level 1: kernel unit test

```bash
pytest tests/kernels/attention/test_xmix_scores_recompute.py -v
```

What it does: random bf16 Q and a paged K/V cache (block size 16, 32 query
heads, 8 kv heads, head size 128), the LSE from the real FA2 call, and a dense
fp32 softmax reference computed from the same Q/K. Cases:

- `prefill`: four variable-length causal sequences.
- `chunked_prefill`: the same with `seq_len > query_len` (context from cache).
- `chunked_noncausal`: non-causal variant.
- `decode_b2`: `max_seqlen_q == 1` with 2 sequences, which takes FA2's
  GQA-swapped decode path with `num_splits > 1`; validates the `[H, token]` LSE
  layout and the kernel's segmented (atomic) decode variant.
- `decode_b64_padded`: 64 decode sequences plus a trailing zero-length request
  with a padded Q row, which is what full-cudagraph replay presents.

Thresholds `t ∈ {0.05, 0.01, 0}`. Asserts, per (head, row): `counts ≤ cap`,
unique causally valid key indices, set equality with `{P_ref ≥ t}` up to 1%
relative at the threshold, values within `1e-3 + 2e-2·P_ref`, and the full row
at `t = 0`.

Expected: `15 passed`.

---

## Level 2: self-consistency across execution paths

### How the data is collected

The production buffers hold only the *last forward's* rows, indexed by batch
token, and a decode step overwrites batch row 0. For verification a
**recorder** consumer (`AttnScoresRecorder`, enabled by
`XMIX_ATTN_SCORES_RECORD_LEN`) is installed on the `attention.scores` hook of
every layer. After each forward it copies that forward's rows into a store
indexed by *absolute position in the request*, using the token map. After a
request finishes, the store holds one row per position, like a row of HF's
attention matrix. `POST /v1/probe_dump` (server started with
`XMIX_PROBE_DUMP=1`) saves it to `<path>.rank<r>.pt`.

The recorder assumes **one request in flight**; the script sends requests one
at a time. Never point a benchmark at a server that has the recorder on.

### Run

```bash
cd vllm/activations_extractor/applications/xmix_examples
MODEL=Llama-3.1-8B-Instruct T=0.05 GEN=16 OUT=/tmp/as ./verify_attn_scores.sh
```

Variables (all optional): `MODEL` (local directory, relative to cwd or repo
root, or an HF id), `PROMPT`, `GEN` (tokens to generate, default 16), `T`
(threshold, default 0.05), `REC_LEN` (recorder positions, default 2048),
`CHUNK` (chunked run's `max_num_batched_tokens`, default 64), `RUNS` (extra
runs after base: default `"chunked eager"`, add `tp2` for tensor parallel 2),
`PORT`, `OUT`. Extra arguments are passed to `vllm serve`. Logs land in
`${OUT}_<run>.log`.

The script runs, in order:

1. **base** server (CUDA graphs, compile cache off, prefix caching off).
   Request 1: `PROMPT`, greedy, `GEN` tokens, `return_token_ids`. The recorder
   now holds prefill rows `[0, T)` and one decode row per fed-back token
   `[T, T+GEN−1)`. Dump `_gen`. The exact ids `prompt + generated[:-1]` are
   saved to `${OUT}_ids.json`.
   Request 2: those ids as the prompt, `max_tokens=1`, so prefill recomputes
   every row. Dump `_full`. Both requests are repeated once: `_full2`, `_gen2`.
2. **chunked** server (`--max-num-batched-tokens $CHUNK --max-num-seqs 1`): the
   same ids, dump `_chunked`. (With a prompt shorter than `CHUNK` this is a
   single chunk; use a longer `PROMPT` or smaller `CHUNK` to exercise real
   chunking.)
3. **eager** server (`--enforce-eager`): same ids, dump `_eager`.
4. **tp2** (if in `RUNS`): `--tensor-parallel-size 2`; each rank dumps its own
   heads and the comparer concatenates them in rank order.

Then it runs `compare_attn_scores.py` on the pairs below and prints the HF
commands for level 3.

### What is compared, and what a failure would mean

| Block | Compares | A mismatch means |
|---|---|---|
| run-to-run baseline: full vs full2 | same server, same ids, prefill | nondeterminism in the path; must be bitwise 0 |
| run-to-run baseline: gen vs gen2 (positions ≥ T) | same, decode rows | same; must be bitwise 0 |
| decode rows (gen) vs prefill rows (full) | decode path vs prefill path for the same positions | wrong GQA-decode LSE layout, segmented-kernel slot bug, wrong context offset |
| prompt rows: gen vs full | two prefills of the same prompt rows | batch-shape dependence beyond noise |
| full vs chunked | chunked prefill | wrong `context_len` handling or token map |
| full vs eager | compiled + CUDA graphs vs eager | graph capture/replay or node toggling corrupts rows |
| full vs tp2 | tensor parallel | per-rank head handling |

`compare_attn_scores.py <a> <b> [--pos-start S] [--pos-end E] [--atol 1e-2] [--rtol 5e-2]`
rebuilds each row as a dense presence mask plus values and checks:

- an entry present on **one side only** is accepted only if its probability is
  within the value tolerance of `t` (`t + atol + rtol·t`, i.e. 0.0625 at
  t = 0.05): the other side has it just below `t`;
- an entry **present with value below `t`** (beyond bf16 rounding) is a
  violation: the kernel must never store one;
- **shared entries** must agree to `atol + rtol·P`.

Per layer it prints `shared`, `only_a`, `only_b`, `max|dP| on shared`, and
`OK`/`VIOLATIONS`; up to five offending entries are listed as
`head/pos/key -> value`. Exit status 1 on any violation.

Expected (measured 2026-10-02, Llama-3.1-8B-Instruct, t = 0.05):

- both baselines and full vs chunked: `max|dP| = 0`, no `only_*` entries;
- decode vs prefill and compiled vs eager: `max|dP|` ≤ ~0.02 (≤ 0.035 for
  eager), `only_*` entries all between 0.050 and 0.054, every layer `OK`.

The 0.02 is the model's own bf16 noise: runs on different execution paths
(different GEMM shapes, fused vs unfused kernels) differ from fp32 truth by
that much on the sharpest entries (sink column, diagonal). The default
tolerances are set to that floor; tighten them only for same-server
comparisons.

---

## Level 2b: one tracked request under concurrent load

Level 2 never has more than one request in flight. This level follows one
request while a seeded ShareGPT benchmark load (100 prompts, concurrency 30,
TP=2) runs on the same server, so the scores come from mixed prefill/decode
batches, batch rows that move between steps, and CUDA-graph padding with many
real rows, which is how the benchmarks run.

How: `XMIX_ATTN_SCORES_TRACK_REQ=<substr>` puts the recorder into
tracked-request mode. Each step the runner marks the batch rows whose engine
request id contains the substring (an `x-request-id: X` header becomes the
engine id `cmpl-X-0`; the load uses `--request-id-prefix load-`), and the
recorder's graph-captured gather records only those rows. Exactly one in-flight
request may match (`n=1`); the script uses `-alone`, `-load`, `-full` suffixes
and never overlaps them. Servers run with `VLLM_BATCH_INVARIANT=1` so the
request's rows must not depend on what else is in the batch.

```bash
cd vllm/activations_extractor/applications/xmix_examples
MODEL=Llama-3.1-8B-Instruct T=0.05 GEN=16 TP=2 OUT=/tmp/asl ./verify_attn_scores_under_load.sh
```

Per backend (`BACKENDS="recompute fa"`): (a) the tracked request alone
(`_alone_gen`), (b) the same request while the load is running (`_load_gen`,
dumped mid-load), (c) a prefill of the alone ids after the load (`_alone_full`).

| Block | Compares | A mismatch means |
|---|---|---|
| ids alone vs under load | greedy token ids | batch invariance not holding (not a scores bug) |
| alone vs load, strict `--atol 0` | same request's rows with/without 29 neighbours | rows of another request leaked in, or token-map/row bookkeeping wrong under concurrency |
| alone vs load, default tolerance | same, bf16 band | if strict fails but this passes: invariance imperfect upstream, scores path consistent |
| load_gen vs alone_full | decode under load vs prefill alone | same class as level 2's gen-vs-full |
| recompute vs fa (load_gen) | the two backends under load | kernel-side candidate bookkeeping under split-KV/atomics with many sequences |

Expected: ids identical; strict blocks `max|dP| = 0`, no `only_*`; the rest as
in level 2. A probe dump that fails with "candidate buffer overflow in layers
..." on the `fa` backend is a real sizing finding: the load's long rows
exceeded `cand_cap`; the script defaults `CAND_FACTOR=16`, raise it further.
The HF oracle command for `_fa_load_gen` is printed at the end.

Unit test of the filter alone: `pytest tests/kernels/attention/test_xmix_scores_recorder_track.py`.

---

## Level 3: ground truth against HuggingFace

Uses the dumps and ids from level 2 (`_full`, `_gen`, `_eager`, `_ids.json`).
HF runs the same weights with eager attention and `output_attentions=True` on
exactly the same token ids (no re-tokenization), giving the dense `[H, S, S]`
matrices per layer, the tensor CHARM and LookBack Lens consume.

```bash
cd vllm/activations_extractor/applications/xmix_examples
for d in full gen eager; do
  python compare_attn_scores_hf.py /tmp/as_$d /tmp/as_ids.json \
      --model meta-llama/Llama-3.1-8B-Instruct --dtype float32
done
```

Options: `--dtype float32` (default, ~35 GB; removes the oracle's own bf16
rounding) or `bfloat16` (~20 GB); `--band` (default 0.2), `--atol` (0.02),
`--rtol` (0.05); `--layers 0,5,12` to restrict; keep `S ≤ ~1K` tokens (HF
keeps every attention matrix in memory).

Per layer, head and row it checks that every HF entry `≥ t(1+band)` is present,
every present entry is `≥ t(1−band)` in HF, and values agree to
`atol + rtol·P_hf`. Output per layer:

```
layer 12: kept/row=3.44 strict-set flips=45 missing(>=0.06)=0 extra(<0.04)=0
          max|dP| sink=0.0107 diag=0.00912 other=0.00855 mass kept=0.807 (strict 0.807) OK
```

- `kept/row`: average survivors per row.
- `strict-set flips`: entries on different sides of exactly `t` in HF vs vLLM
  (informational; these are the entries within noise of the threshold).
- `missing` / `extra`: the actual violations under the band.
- `max|dP|` by entry class: sink column (key 0), diagonal (key == position),
  everything else. A kernel bug shows up as `other` being as large as
  `sink`/`diag`, or one dump far worse than the others; bf16 sensitivity shows
  all three similar and small.
- `mass kept` vs `strict`: fraction of the row's probability mass the kept
  entries carry, versus exact thresholding of the true matrix. This is the
  number that says what a given `t` costs an application.

Expected: `missing = extra = 0` in every layer for all three dumps,
`max|dP|` ≤ ~0.02 in every class, `mass kept == strict` to three decimals,
`ok: agrees with HF eager attention within the band`. The `gen` dump covers
the decode path (positions `T .. T+GEN−2`), so it is the one that validates
decode end to end.

---

## Quick re-checks without restarting servers

The dumps are plain files, so any comparison can be rerun on them:

```bash
cd vllm/activations_extractor/applications/xmix_examples
python compare_attn_scores.py /tmp/as_full /tmp/as_full2
python compare_attn_scores.py /tmp/as_gen  /tmp/as_full --pos-start 24   # 24 = prompt_len from the run's output
python compare_attn_scores.py /tmp/as_full /tmp/as_eager
```

---

## Pitfalls

- **One request at a time** with the recorder on; a second concurrent request
  overwrites positions. Exception: tracked-request mode
  (`XMIX_ATTN_SCORES_TRACK_REQ`, level 2b) records only the matching request.
- **Prefix caching off** (`--no-enable-prefix-caching`, the script does this):
  a cached prefix makes the forward partial, and cascade attention produces no
  scores.
- **`VLLM_DISABLE_COMPILE_CACHE=1`** (the script does this): the hook site
  changes the traced graph; a stale compile cache would run the old forward.
- **Model path**: `MODEL` may be a directory relative to the repo root; the
  script resolves it. The served model name equals the resolved path and is
  used in every request.
- **Expected `prompt_tokens`**: the ids file records `prompt_len`; the decode
  rows start there (`--pos-start`).
- **Chunked run with a short prompt** is not chunked; lengthen `PROMPT` or
  lower `CHUNK` (must stay ≥ `max_num_seqs`, which the run sets to 1).
- **Memory for level 3**: the fp32 8B model needs ~35 GB; run it when the
  vLLM servers are stopped (the script stops them).
