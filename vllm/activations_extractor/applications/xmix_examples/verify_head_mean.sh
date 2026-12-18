#!/usr/bin/env bash
# End-to-end TP-vs-single-GPU check of the full-view q/k/v probes, exactly the
# manual recipe: for each TP size, start `vllm serve` (CUDA graphs on, compile
# cache off, prefix caching off, XMIX_PROBE_DUMP=1), wait for /health, send ONE
# completion request (max_tokens=1), read usage.prompt_tokens, POST
# /v1/probe_dump, stop the server. Then run compare_head_mean.py on the dumps.
#
# Requires head_mean_synth.py (all six probes) to be applied.
#
#   ./verify_head_mean.sh                 # TP 1 and 2, dumps at /tmp/hm_tp{1,2}
#   TP_SIZES="1 2" OUT=/tmp/hm PORT=8000 ./verify_head_mean.sh [extra vllm serve args]
#   PROMPT="..." MODEL=... ./verify_head_mean.sh
set -euo pipefail

MODEL=${MODEL:-meta-llama/Meta-Llama-3.1-8B-Instruct}
PROMPT=${PROMPT:-"The quick brown fox jumps over the lazy dog. Tensor parallelism splits attention heads across GPUs, so"}
TP_SIZES=${TP_SIZES:-"1 2"}
PORT=${PORT:-8000}
OUT=${OUT:-/tmp/hm}
READY_TIMEOUT=${READY_TIMEOUT:-1500}   # seconds to wait for /health (compile + capture)
EXTRA_ARGS=("$@")                       # forwarded verbatim to vllm serve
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

body=$(python -c 'import json,sys; print(json.dumps({"model": sys.argv[1], "prompt": sys.argv[2], "max_tokens": 1, "temperature": 0}))' "$MODEL" "$PROMPT")

paths=()
for tp in $TP_SIZES; do
    path=${OUT}_tp${tp}
    log=${path}.log
    echo "== TP=$tp: starting server (log: $log)"
    XMIX_PROBE_DUMP=1 VLLM_DISABLE_COMPILE_CACHE=1 \
        vllm serve "$MODEL" --dtype float16 --tensor-parallel-size "$tp" \
        --no-enable-prefix-caching --port "$PORT" \
        ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} >"$log" 2>&1 &
    pid=$!
    trap 'stop_server '"$pid" EXIT
    wait_ready "$pid" "$log"
    echo "   ready; sending the prompt once"

    # One request only: a repeat would be a prefix-cache hit (partial forward)
    # if caching were on, and would overwrite rows 0..k with the wrong tokens.
    n=$(curl -sf "$BASE/v1/completions" -H 'Content-Type: application/json' -d "$body" \
        | python -c 'import json,sys; print(json.load(sys.stdin)["usage"]["prompt_tokens"])')
    echo "   prompt_tokens=$n; dumping probes to ${path}.rank*.pt"
    curl -sf "$BASE/v1/probe_dump" -H 'Content-Type: application/json' \
        -d "{\"n_tokens\": $n, \"path\": \"$path\"}" | python -m json.tool

    stop_server "$pid"
    trap - EXIT
    paths+=("$path")
done

echo
echo "== compare"
if (( ${#paths[@]} < 2 )); then
    echo "only one TP size run; nothing to compare (dump at ${paths[0]})"; exit 0
fi
python "$HERE/compare_head_mean.py" "${paths[0]}" "${paths[1]}"
