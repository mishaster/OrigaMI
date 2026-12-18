#!/usr/bin/env bash
# xMIx 'attention.scores' UNDER CONCURRENT LOAD: follow one tracked request
# while a seeded ShareGPT benchmark load runs on the same server, and compare
# its sparse rows with the same request run alone.
#
# Needs the tracked-request recorder (XMIX_ATTN_SCORES_TRACK_REQ): the runner
# records only the batch rows whose request id contains the substring, so the
# other in-flight requests do not overwrite positions. The tracked requests are
# sent with an `x-request-id` header (-> engine id "cmpl-<id>-0").
#
# Per backend (recompute, fa), one server (bf16, TP, batch-invariant mode):
#   (a) tracked request ALONE, REPEAT times: PROMPT, greedy, GEN tokens -> _alone<r>_gen
#       (strict pairwise agreement = the server is bitwise consistent with itself)
#   (b) REPEAT times: start the load; once >= CONC/2 requests are running, send the
#       tracked request again -> _load<r>_gen (dumped while the load runs)
#   (c) after the loads: prefill of the alone ids, max_tokens=1 -> _alone_full
# Comparisons: alone<r> vs alone1 strict; each load<r> vs alone1 strict (prompt
# rows, decode rows), with one summary line per run so run-to-run variation of
# the violation count is visible; load<r> vs load<s> strict; load1 vs alone1 at
# the bf16 tolerance; decode-under-load vs prefill-alone; recompute vs fa under
# load; then the HF oracle command.
#
#   MODEL=Llama-3.1-8B-Instruct T=0.05 GEN=16 TP=2 OUT=/tmp/asl ./verify_attn_scores_under_load.sh [extra vllm serve args]
# Knobs: REPEAT=3, COMPARE_ONLY=1 (rerun only the comparisons on existing dumps),
# BACKENDS="recompute fa", NUM_PROMPTS=100, CONC=30 (< max_num_seqs=32 so the
# tracked request is admitted at once; 32 to also exercise queueing), LOAD_OUT=128
# (load output len), CAND_FACTOR=16 (fa candidate rows; a dump failing with
# "candidate buffer overflow" means raise it), SHAREGPT=<path>.
set -euo pipefail

MODEL=${MODEL:-Llama-3.1-8B-Instruct}
REPO_ROOT=$(cd "$(dirname "$0")/../../../.." && pwd)
if [[ -d "$MODEL" ]]; then MODEL=$(cd "$MODEL" && pwd)
elif [[ -d "$REPO_ROOT/$MODEL" ]]; then MODEL=$REPO_ROOT/$MODEL
fi
PROMPT=${PROMPT:-"The quick brown fox jumps over the lazy dog. Attention scores tell us which earlier tokens a model looks at, so"}
GEN=${GEN:-16}
T=${T:-0.05}
REC_LEN=${REC_LEN:-2048}
TP=${TP:-2}
REPEAT=${REPEAT:-3}
BACKENDS=${BACKENDS:-"recompute fa"}
SHAREGPT=${SHAREGPT:-$REPO_ROOT/ShareGPT_V3_unfiltered_cleaned_split.json}
NUM_PROMPTS=${NUM_PROMPTS:-100}
CONC=${CONC:-30}
LOAD_OUT=${LOAD_OUT:-128}
CAND_FACTOR=${CAND_FACTOR:-16}
TRACK=${TRACK:-xmix-track}
PORT=${PORT:-8000}
OUT=${OUT:-/tmp/asl}
READY_TIMEOUT=${READY_TIMEOUT:-1500}
EXTRA_ARGS=("$@")
HERE=$(cd "$(dirname "$0")" && pwd)
BASE=http://localhost:$PORT
SERVE_ARGS=(--dtype bfloat16 --tensor-parallel-size "$TP" --max-num-seqs 32
            --max-num-batched-tokens 1024 --disable-cascade-attn --no-enable-prefix-caching)
[[ -n "${COMPARE_ONLY:-}" || -f "$SHAREGPT" ]] || { echo "!! ShareGPT file not found: $SHAREGPT (set SHAREGPT=...)" >&2; exit 1; }

pid=""; load_pid=""

stop_server() {
    local p=$1
    [[ -n "$p" ]] || return 0
    kill -0 "$p" 2>/dev/null || return 0
    kill -INT "$p" 2>/dev/null || true
    for _ in $(seq 60); do kill -0 "$p" 2>/dev/null || break; sleep 1; done
    kill -0 "$p" 2>/dev/null && kill -TERM "$p" 2>/dev/null || true
    wait "$p" 2>/dev/null || true
}

stop_load() {
    [[ -n "$load_pid" ]] || return 0
    if kill -0 "$load_pid" 2>/dev/null; then kill "$load_pid" 2>/dev/null || true; fi
    wait "$load_pid" 2>/dev/null || true
    load_pid=""
}

cleanup() { stop_load; stop_server "$pid"; }

wait_ready() {
    local p=$1 log=$2 waited=0
    until curl -sf "$BASE/health" >/dev/null; do
        if ! kill -0 "$p" 2>/dev/null; then
            echo "!! server died before becoming ready; last log lines:" >&2
            tail -n 30 "$log" >&2
            exit 1
        fi
        if (( waited >= READY_TIMEOUT )); then
            echo "!! server not ready after ${READY_TIMEOUT}s (log: $log)" >&2
            exit 1
        fi
        sleep 5; waited=$((waited + 5))
    done
}

start_server() {  # $1 = log, $2 = backend; sets $pid
    local log=$1 backend=$2
    XMIX_ATTN_SCORES_THRESHOLD=$T XMIX_ATTN_SCORES_RECORD_LEN=$REC_LEN \
    XMIX_ATTN_SCORES_BACKEND=$backend XMIX_ATTN_SCORES_TRACK_REQ=$TRACK \
    XMIX_ATTN_SCORES_CAND_FACTOR=$CAND_FACTOR \
    XMIX_PROBE_DUMP=1 VLLM_DISABLE_COMPILE_CACHE=1 \
    VLLM_BATCH_INVARIANT=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
        vllm serve "$MODEL" --port "$PORT" "${SERVE_ARGS[@]}" \
        ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} >"$log" 2>&1 &
    pid=$!
    trap cleanup EXIT
    wait_ready "$pid" "$log"
}

dump() {  # $1 = path, $2 = number of positions to keep, $3 = server log
    if ! curl -sf "$BASE/v1/probe_dump" -H 'Content-Type: application/json' \
            -d "{\"n_tokens\": $2, \"path\": \"$1\"}" >/dev/null; then
        echo "!! probe dump failed for $1; server log says:" >&2
        grep -i "overflow\|Error" "$3" | tail -n 5 >&2 || true
        echo "   (an fa-backend 'candidate buffer overflow' here means the load's rows exceeded" >&2
        echo "    cand_cap: rerun with a larger CAND_FACTOR)" >&2
        exit 1
    fi
    echo "   dumped ${1}.rank*.pt (positions [0, $2))"
}

gen_request() {  # $1 = x-request-id, $2 = output json; uses $body
    curl -sf "$BASE/v1/completions" -H 'Content-Type: application/json' \
        -H "x-request-id: $1" -d "$body" >"$2"
}

save_ids() {  # $1 = completion json, $2 = ids json
    # Rows computed: prompt [0, T) in prefill, then one per decode step for each
    # generated token fed back: [T, T+GEN-1). The last sampled token is never
    # fed back, so the recorded ids are prompt + generated[:-1].
    python -c 'import json,sys
r = json.load(open(sys.argv[1])); c = r["choices"][0]
p, g = c["prompt_token_ids"], c["token_ids"]
json.dump({"ids": p + g[:-1], "prompt_len": len(p), "generated": len(g), "text": c["text"]},
          open(sys.argv[2], "w"))
print(f"   prompt_tokens={len(p)} generated={len(g)} -> recorded positions={len(p) + len(g) - 1}")' \
        "$1" "$2"
}

full_request() {  # $1 = ids json, $2 = x-request-id: prefill of the recorded ids, max_tokens=1
    local fbody
    fbody=$(python -c 'import json,sys; ids = json.load(open(sys.argv[2]))["ids"]
print(json.dumps({"model": sys.argv[1], "prompt": ids, "max_tokens": 1, "temperature": 0}))' \
        "$MODEL" "$1")
    curl -sf "$BASE/v1/completions" -H 'Content-Type: application/json' \
        -H "x-request-id: $2" -d "$fbody" >/dev/null
}

start_load() {  # $1 = log; sets $load_pid
    vllm bench serve --backend vllm --host localhost --port "$PORT" --endpoint /v1/completions \
        --model "$MODEL" --dataset-name sharegpt --dataset-path "$SHAREGPT" \
        --num-prompts "$NUM_PROMPTS" --max-concurrency "$CONC" --seed 0 \
        --sharegpt-output-len "$LOAD_OUT" --ignore-eos --request-id-prefix load- \
        >"$1" 2>&1 &
    load_pid=$!
}

running_requests() {  # prints vllm:num_requests_running from /metrics (0 if unavailable)
    # Fetch completely first: an awk that exits on the first match while curl is still
    # writing fails curl with SIGPIPE, and under `set -e -o pipefail` a failing command
    # substitution exits the whole script silently.
    local page
    page=$(curl -s --max-time 5 "$BASE/metrics" 2>/dev/null || true)
    awk '/^vllm:num_requests_running/ && !done { printf "%d", $2; done = 1 } END { if (!done) printf "0" }' <<<"$page"
}

wait_load_busy() {  # $1 = load log: poll /metrics until >= CONC/2 requests are running
    local target=$(( CONC / 2 )) n
    for _ in $(seq 120); do
        n=$(running_requests)
        if (( n >= target )); then echo "   load running: $n requests in flight"; return 0; fi
        if ! kill -0 "$load_pid" 2>/dev/null; then
            echo "!! load client exited before ramping up (log: $1)" >&2; tail -n 20 "$1" >&2; return 1
        fi
        sleep 1
    done
    echo "!! load did not reach $target running requests within 120s" >&2; return 1
}

body=$(python -c 'import json,sys; print(json.dumps({"model": sys.argv[1], "prompt": sys.argv[2],
    "max_tokens": int(sys.argv[3]), "temperature": 0, "ignore_eos": True, "return_token_ids": True}))' \
    "$MODEL" "$PROMPT" "$GEN")

# ---- per backend: alone xREPEAT, under load xREPEAT, prefill alone -----------
# COMPARE_ONLY=1 skips the servers and only reruns the comparisons on existing dumps.
[[ -n "${COMPARE_ONLY:-}" ]] || for backend in $BACKENDS; do
    OUTB=${OUT}_${backend}
    echo "== [$backend] starting server (TP=$TP, batch-invariant; log: ${OUTB}.log)"
    start_server "${OUTB}.log" "$backend"
    for r in $(seq "$REPEAT"); do
        echo "   (a.$r) tracked request alone: generate $GEN tokens greedily"
        gen_request "${TRACK}-alone$r" "${OUTB}_alone${r}_gen.json"
        save_ids "${OUTB}_alone${r}_gen.json" "${OUTB}_alone${r}_ids.json"
        N=$(python -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["ids"]))' "${OUTB}_alone${r}_ids.json")
        dump "${OUTB}_alone${r}_gen" "$N" "${OUTB}.log"
    done
    N=$(python -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["ids"]))' "${OUTB}_alone1_ids.json")

    for r in $(seq "$REPEAT"); do
        echo "   (b.$r) load: $NUM_PROMPTS ShareGPT prompts at concurrency $CONC (log: ${OUTB}_load${r}.log)"
        start_load "${OUTB}_load${r}.log"
        wait_load_busy "${OUTB}_load${r}.log"
        echo "         tracked request again, under load"
        gen_request "${TRACK}-load$r" "${OUTB}_load${r}_gen.json"
        save_ids "${OUTB}_load${r}_gen.json" "${OUTB}_load${r}_ids.json"
        dump "${OUTB}_load${r}_gen" "$N" "${OUTB}.log"
        echo "         waiting for the load to finish"
        wait "$load_pid" || echo "   (load client exit status $?; see ${OUTB}_load${r}.log)"
        load_pid=""
    done

    echo "   (c) prefill of the alone ids, alone"
    full_request "${OUTB}_alone1_ids.json" "${TRACK}-full"
    dump "${OUTB}_alone_full" "$N" "${OUTB}.log"
    stop_server "$pid"; pid=""; trap - EXIT
done

# ---- compare -----------------------------------------------------------------
first_divergence() {  # $1, $2 = ids json -> prints first differing position (or len)
    python - "$1" "$2" <<'EOF'
import json, sys
a, b = (json.load(open(p))["ids"] for p in sys.argv[1:3])
print(next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b))))
EOF
}

summary() {  # $1 = label, rest = compare_attn_scores.py args: one line per comparison
    local label=$1; shift
    # `|| true`: the compare tool exits 1 on FAILED; that must not abort the script under set -e
    { python "$HERE/compare_attn_scores.py" "$@" 2>&1 || true; } | grep -v "pynvml\|FutureWarning" | awk -v label="$label" '
        BEGIN { dmax = 0 }
        /^  layer/ {
            n++;
            for (i = 1; i <= NF; i++) {
                if ($i == "only_a=") oa += $(i+1); if ($i ~ /^only_a=[0-9]/) { sub("only_a=", "", $i); oa += $i }
                if ($i == "only_b=") ob += $(i+1); if ($i ~ /^only_b=[0-9]/) { sub("only_b=", "", $i); ob += $i }
                if ($i ~ /^VIOLATIONS=/) { sub("VIOLATIONS=", "", $i); v += $i; lv++ }
                if ($i ~ /^shared=/) { s = $(i+1) }
            }
            if (match($0, /max\|dP\| on shared=[0-9.e-]+/)) { d = substr($0, RSTART + 18, RLENGTH - 18); if (d + 0 > dmax) dmax = d + 0 }
        }
        /^ok|^FAILED/ { verdict = $1 }
        END { printf "   %-46s layers=%2d with_violations=%2d violations=%6d only_a=%4d only_b=%4d max|dP|=%-8s %s\n",
                     label, n, lv, v, oa, ob, dmax, verdict }'
}

for backend in $BACKENDS; do
    OUTB=${OUT}_${backend}
    P=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["prompt_len"])' "${OUTB}_alone1_ids.json")
    N=$(python -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["ids"]))' "${OUTB}_alone1_ids.json")
    echo
    echo "== [$backend] single request, repeated: alone<r> vs alone1, strict (atol 0), all positions [0, $N)"
    for r in $(seq 2 "$REPEAT"); do
        cmp -s "${OUTB}_alone1_ids.json" "${OUTB}_alone${r}_ids.json" && ids=same || ids=DIFFER
        summary "alone$r vs alone1 (ids $ids)" "${OUTB}_alone1_gen" "${OUTB}_alone${r}_gen" --pos-end "$N" --atol 0 --rtol 0
    done
    echo "== [$backend] under load, repeated: load<r> vs alone1, strict (atol 0)"
    for r in $(seq "$REPEAT"); do
        if cmp -s "${OUTB}_alone1_ids.json" "${OUTB}_load${r}_ids.json"; then ids=same; PE=$N
        else PE=$(first_divergence "${OUTB}_alone1_ids.json" "${OUTB}_load${r}_ids.json"); ids="DIFFER@$PE"; fi
        summary "load$r prompt rows [0,$P) (ids $ids)" "${OUTB}_alone1_gen" "${OUTB}_load${r}_gen" --pos-end "$P" --atol 0 --rtol 0
        summary "load$r decode rows [$P,$PE)" "${OUTB}_alone1_gen" "${OUTB}_load${r}_gen" --pos-start "$P" --pos-end "$PE" --atol 0 --rtol 0
    done
    echo "== [$backend] under load, pairwise: load<r> vs load<s>, strict, all positions"
    for r in $(seq "$REPEAT"); do for s in $(seq $((r + 1)) "$REPEAT"); do
        summary "load$r vs load$s" "${OUTB}_load${r}_gen" "${OUTB}_load${s}_gen" --atol 0 --rtol 0
    done; done
    echo "== [$backend] load1 vs alone1 at the default (bf16-noise) tolerance; decode-under-load vs prefill-alone"
    summary "load1 vs alone1, default tolerance" "${OUTB}_alone1_gen" "${OUTB}_load1_gen" --pos-end "$N"
    summary "load1 decode rows vs alone_full [$P,$N)" "${OUTB}_load1_gen" "${OUTB}_alone_full" --pos-start "$P" --pos-end "$N"
done

if [[ -f "${OUT}_recompute_load1_gen.rank0.pt" && -f "${OUT}_fa_load1_gen.rank0.pt" ]]; then
    echo
    echo "== cross-backend: recompute vs fa"
    summary "alone1: recompute vs fa (atol 1e-3)" "${OUT}_recompute_alone1_gen" "${OUT}_fa_alone1_gen" --atol 1e-3 --rtol 5e-3
    summary "load1:  recompute vs fa (atol 1e-3)" "${OUT}_recompute_load1_gen" "${OUT}_fa_load1_gen" --atol 1e-3 --rtol 5e-3
fi

echo
echo "== HuggingFace oracle for the fa rows recorded under load (fp32 needs ~35 GB; servers are stopped):"
echo "python $HERE/compare_attn_scores_hf.py ${OUT}_fa_load1_gen ${OUT}_fa_load1_ids.json --model $MODEL --dtype float32"
