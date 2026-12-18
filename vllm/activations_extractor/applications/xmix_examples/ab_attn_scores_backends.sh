#!/usr/bin/env bash
# A/B of the two 'attention.scores' backends on the same model and prompt:
#   recompute  LSE + Triton QK^T recompute (the HF-verified reference path)
#   fa         in-kernel extraction by the patched FA2 split-KV kernel + post-pass
# Runs verify_attn_scores.sh once per backend (each run also does its own
# self-consistency checks), then compares the dumps across backends:
#   - the greedy token ids must be identical (the patched kernel sums key blocks
#     in the other order, which only moves O by bf16 rounding noise)
#   - full/gen/chunked/eager dumps: same sets, |dP| within bf16 storage noise
#
#   MODEL=Llama-3.1-8B-Instruct T=0.05 GEN=16 OUT=/tmp/as ./ab_attn_scores_backends.sh [extra vllm serve args]
# Pass RUNS="chunked eager" etc. exactly as for verify_attn_scores.sh.
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${OUT:-/tmp/as}
RUNS=${RUNS:-"chunked eager"}
export RUNS
ATOL=${ATOL:-1e-3}   # cross-backend tolerance: bf16 value storage (1 ulp = P/256) + fp32 logit noise
RTOL=${RTOL:-5e-3}

for backend in recompute fa; do
    echo "################ backend=$backend -> ${OUT}_${backend}_* ################"
    XMIX_ATTN_SCORES_BACKEND=$backend OUT="${OUT}_${backend}" "$HERE/verify_attn_scores.sh" "$@"
done

echo
echo "################ cross-backend comparison ################"
if cmp -s "${OUT}_recompute_ids.json" "${OUT}_fa_ids.json"; then
    echo "== greedy token ids: identical"
else
    echo "!! greedy token ids differ between backends; the dumps below are on different ids" >&2
    python - "${OUT}_recompute_ids.json" "${OUT}_fa_ids.json" <<'EOF'
import json, sys
a, b = (json.load(open(p)) for p in sys.argv[1:3])
ia, ib = a["ids"], b["ids"]
first = next((i for i, (x, y) in enumerate(zip(ia, ib)) if x != y), min(len(ia), len(ib)))
print(f"   first divergence at position {first} (prompt_len {a['prompt_len']}); recompute text: {a['text']!r}; fa text: {b['text']!r}")
EOF
fi
P=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["prompt_len"])' "${OUT}_recompute_ids.json")
echo
echo "== full (prefill of all ids): recompute vs fa"
python "$HERE/compare_attn_scores.py" "${OUT}_recompute_full" "${OUT}_fa_full" --atol "$ATOL" --rtol "$RTOL" || true
echo
echo "== gen, decode rows (split-KV path + atomics), positions [$P, ...): recompute vs fa"
python "$HERE/compare_attn_scores.py" "${OUT}_recompute_gen" "${OUT}_fa_gen" --pos-start "$P" --atol "$ATOL" --rtol "$RTOL" || true
for run in $RUNS; do
    echo
    echo "== $run: recompute vs fa"
    python "$HERE/compare_attn_scores.py" "${OUT}_recompute_${run}" "${OUT}_fa_${run}" --atol "$ATOL" --rtol "$RTOL" || true
done
echo
echo "== HuggingFace oracle for the fa dumps (fp32 needs ~35 GB of GPU memory):"
for d in full gen eager; do
    echo "python $HERE/compare_attn_scores_hf.py ${OUT}_fa_$d ${OUT}_fa_ids.json --model $(python -c 'import json,sys; print(json.load(open(sys.argv[1])).get("model",""))' "${OUT}_fa_gen.json" 2>/dev/null || echo '<model path>') --dtype float32"
done
