#!/usr/bin/env bash
# End-to-end self-consistency check of the xMIx 'attention.scores' path
# (vllm/activations_extractor/attn_scores.py), same recipe as verify_head_mean.sh:
# servers with the recorder on, one request at a time, /v1/probe_dump, compare.
#
# Runs (all on the SAME token ids, taken from the first response):
#   base    CUDA graphs on. Request 1: PROMPT, greedy, GEN tokens -> the recorder
#           holds prefill rows [0, T) and one decode row per fed-back token
#           [T, T+GEN-1). Request 2: those ids as the prompt, max_tokens=1 ->
#           every row recomputed by prefill. Dumps: _gen, _full.
#   chunked --max-num-batched-tokens CHUNK: the ids arrive in chunks.
#   eager   --enforce-eager (no graphs, no compile).
#   tp2     --tensor-parallel-size 2 (opt-in: RUNS="chunked eager tp2").
# Comparisons (compare_attn_scores.py): _gen vs _full on the decode rows
# (decode path vs prefill path) and on the prompt rows, then _full vs every
# other run. Finally prints the HuggingFace oracle command.
#
#   ./verify_attn_scores.sh                       # dumps at /tmp/as_*
#   MODEL=./Llama-3.1-8B-Instruct T=0.05 GEN=16 RUNS="chunked eager" OUT=/tmp/as \
#       PORT=8000 ./verify_attn_scores.sh [extra vllm serve args]
set -euo pipefail

MODEL=${MODEL:-Llama-3.1-8B-Instruct}
# A local checkout given as a relative path: resolve it against the current
# directory, then against the repo root (four levels above this script), so
# the name the server receives is absolute. Anything else is passed through
# unchanged (an HF Hub id).
REPO_ROOT=$(cd "$(dirname "$0")/../../../.." && pwd)
if [[ -d "$MODEL" ]]; then MODEL=$(cd "$MODEL" && pwd)
elif [[ -d "$REPO_ROOT/$MODEL" ]]; then MODEL=$REPO_ROOT/$MODEL
fi
PROMPT=${PROMPT:-"The quick brown fox jumps over the lazy dog. Attention scores tell us which earlier tokens a model looks at, so"}
GEN=${GEN:-16}                 # generated tokens in the base run
T=${T:-0.05}                   # XMIX_ATTN_SCORES_THRESHOLD
REC_LEN=${REC_LEN:-2048}       # XMIX_ATTN_SCORES_RECORD_LEN
CHUNK=${CHUNK:-64}             # max_num_batched_tokens of the chunked run
RUNS=${RUNS:-"chunked eager"}  # extra runs after base
PORT=${PORT:-8000}
OUT=${OUT:-/tmp/as}
READY_TIMEOUT=${READY_TIMEOUT:-1500}
EXTRA_ARGS=("$@")
HERE=$(cd "$(dirname "$0")" && pwd)
BASE=http://localhost:$PORT

stop_server() {
    local pid=$1
    kill -0 "$pid" 2>/dev/null || return 0
    kill -INT "$pid" 2>/dev/null || true
    for _ in $(seq 60); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -0 "$pid" 2>/dev/null && kill -TERM "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
}

wait_ready() {
    local pid=$1 log=$2 waited=0
    until curl -sf "$BASE/health" >/dev/null; do
        if ! kill -0 "$pid" 2>/dev/null; then
            echo "!! server died before becoming ready; last log lines:" >&2
            tail -n 30 "$log" >&2
            exit 1
        fi
        if (( waited >= READY_TIMEOUT )); then
            echo "!! server not ready after ${READY_TIMEOUT}s (log: $log)" >&2
            stop_server "$pid"; exit 1
        fi
        sleep 5; waited=$((waited + 5))
    done
}

start_server() {  # $1 = log, rest = extra vllm serve args; sets $pid
    local log=$1; shift
    XMIX_ATTN_SCORES_THRESHOLD=$T XMIX_ATTN_SCORES_RECORD_LEN=$REC_LEN \
    XMIX_PROBE_DUMP=1 VLLM_DISABLE_COMPILE_CACHE=1 \
        vllm serve "$MODEL" --no-enable-prefix-caching --port "$PORT" \
        "$@" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} >"$log" 2>&1 &
    pid=$!
    trap 'stop_server '"$pid" EXIT
    wait_ready "$pid" "$log"
}

dump() {  # $1 = path, $2 = number of positions to keep
    curl -sf "$BASE/v1/probe_dump" -H 'Content-Type: application/json' \
        -d "{\"n_tokens\": $2, \"path\": \"$1\"}" >/dev/null
    echo "   dumped ${1}.rank*.pt (positions [0, $2))"
}

full_request() {  # prefill of the recorded ids, max_tokens=1
    local body
    body=$(python -c 'import json,sys; ids = json.load(open(sys.argv[2]))["ids"]
print(json.dumps({"model": sys.argv[1], "prompt": ids, "max_tokens": 1, "temperature": 0}))' \
        "$MODEL" "${OUT}_ids.json")
    curl -sf "$BASE/v1/completions" -H 'Content-Type: application/json' -d "$body" >/dev/null
}

# ---- base: generate, then re-prefill the same ids --------------------------
echo "== base: starting server (log: ${OUT}_base.log)"
start_server "${OUT}_base.log"
echo "   ready; request 1: generate $GEN tokens greedily"
body=$(python -c 'import json,sys; print(json.dumps({"model": sys.argv[1], "prompt": sys.argv[2],
    "max_tokens": int(sys.argv[3]), "temperature": 0, "ignore_eos": True, "return_token_ids": True}))' \
    "$MODEL" "$PROMPT" "$GEN")
curl -sf "$BASE/v1/completions" -H 'Content-Type: application/json' -d "$body" >"${OUT}_gen.json"
# Rows computed: prompt [0, T) in prefill, then one per decode step for each
# generated token fed back: [T, T+GEN-1). The last sampled token is never fed
# back, so the recorded ids are prompt + generated[:-1].
python -c 'import json,sys
r = json.load(open(sys.argv[1])); c = r["choices"][0]
p, g = c["prompt_token_ids"], c["token_ids"]
json.dump({"ids": p + g[:-1], "prompt_len": len(p), "generated": len(g), "text": c["text"]},
          open(sys.argv[2], "w"))
print(f"   prompt_tokens={len(p)} generated={len(g)} -> recorded positions={len(p) + len(g) - 1}")' \
    "${OUT}_gen.json" "${OUT}_ids.json"
N=$(python -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["ids"]))' "${OUT}_ids.json")
P=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["prompt_len"])' "${OUT}_ids.json")
dump "${OUT}_gen" "$N"
echo "   request 2: prefill of the same $N ids"
full_request
dump "${OUT}_full" "$N"
# Repeat both on the same server: identical graphs and ids, so these dumps
# differ only by the model's own run-to-run noise (e.g. cuBLAS split-K
# atomics). That is the baseline every later comparison must be read against.
echo "   repeats for the run-to-run baseline"
full_request
dump "${OUT}_full2" "$N"
curl -sf "$BASE/v1/completions" -H 'Content-Type: application/json' -d "$body" >/dev/null
dump "${OUT}_gen2" "$N"
stop_server "$pid"; trap - EXIT

# ---- extra runs: same ids, different execution paths -----------------------
for run in $RUNS; do
    case $run in
        chunked) args=(--max-num-batched-tokens "$CHUNK" --max-num-seqs 1) ;;
        eager)   args=(--enforce-eager) ;;
        tp2)     args=(--tensor-parallel-size 2) ;;
        *) echo "unknown run '$run'" >&2; exit 1 ;;
    esac
    echo "== $run: starting server (log: ${OUT}_${run}.log)"
    start_server "${OUT}_${run}.log" "${args[@]}"
    echo "   ready; prefill of the $N ids"
    full_request
    dump "${OUT}_${run}" "$N"
    stop_server "$pid"; trap - EXIT
done

# ---- compare ----------------------------------------------------------------
echo
echo "== run-to-run baseline: full vs full (same server, same ids)"
python "$HERE/compare_attn_scores.py" "${OUT}_full" "${OUT}_full2" || true
echo
echo "== run-to-run baseline: gen vs gen, decode rows, positions [$P, $N)"
python "$HERE/compare_attn_scores.py" "${OUT}_gen" "${OUT}_gen2" --pos-start "$P" || true
echo
echo "== decode rows (gen) vs prefill rows (full), positions [$P, $N)"
python "$HERE/compare_attn_scores.py" "${OUT}_gen" "${OUT}_full" --pos-start "$P" || true
echo
echo "== prompt rows: gen vs full (both prefill), positions [0, $P)"
python "$HERE/compare_attn_scores.py" "${OUT}_gen" "${OUT}_full" --pos-end "$P" || true
for run in $RUNS; do
    echo
    echo "== full vs $run"
    python "$HERE/compare_attn_scores.py" "${OUT}_full" "${OUT}_${run}" || true
done

echo
echo "== HuggingFace oracle (fp32 needs ~35 GB of GPU memory; --dtype bfloat16 ~20 GB):"
for d in full gen eager; do
    echo "python $HERE/compare_attn_scores_hf.py ${OUT}_$d ${OUT}_ids.json --model $MODEL --dtype float32"
done
