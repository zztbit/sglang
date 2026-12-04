#!/bin/bash
# Benchmark a running server: warm-up, then 3 runs per batch size with the prefix cache flushed, then 5 cold 8K prefills.
# Runs inside the server container, e.g.:  docker exec -i muse-tlx bash -s -- tlx < bench.sh
# usage: bench.sh <label>   env: DATA (/data/ShareGPT_V3_unfiltered_cleaned_split.json), PORT (30000), OUT (/data/results), CONCS, RUNS
set -euo pipefail
LABEL=${1:?usage: bench.sh <label>}
DATA=${DATA:-/data/ShareGPT_V3_unfiltered_cleaned_split.json}
PORT=${PORT:-30000}; OUT=${OUT:-/data/results}; CONCS=${CONCS:-"1 2 4 8 16 32 64"}; RUNS=${RUNS:-3}
cd /tmp   # outside /sgl-workspace, whose sglang/ checkout would shadow the installed package
mkdir -p "$OUT"; export SGLANG_ADMIN_API_KEY=repro
B=(python3 -m sglang.benchmark.serving --backend sglang --base-url "http://127.0.0.1:$PORT" --model /models/mxfp4
   --dataset-name random --dataset-path "$DATA" --request-rate inf)
for C in $CONCS; do
  "${B[@]}" --random-input-len 8192 --random-output-len 128 --random-range-ratio 0.8 \
    --num-prompts $((2*C)) --max-concurrency "$C" --seed 2 > "$OUT/${LABEL}_warm_c$C.log" 2>&1
done
for C in $CONCS; do for R in $(seq 1 "$RUNS"); do
  "${B[@]}" --random-input-len 8192 --random-output-len 1024 --random-range-ratio 0.8 \
    --num-prompts $((4*C)) --warmup-requests $((4*C)) --max-concurrency "$C" --seed 1 --flush-cache \
    --output-file "$OUT/${LABEL}_c${C}_r${R}.jsonl" > "$OUT/${LABEL}_c${C}_r${R}.log" 2>&1
  echo "$LABEL c$C r$R: $(grep 'Median TPOT' "$OUT/${LABEL}_c${C}_r${R}.log" | tr -s ' ')"
done; done
"${B[@]}" --random-input-len 8192 --random-output-len 1 --random-range-ratio 1.0 --num-prompts 5 \
  --max-concurrency 1 --seed 7 --flush-cache --output-file "$OUT/${LABEL}_prefill.jsonl" > "$OUT/${LABEL}_prefill.log" 2>&1
grep 'Median TTFT' "$OUT/${LABEL}_prefill.log"
python3 - "$OUT" "$LABEL" <<'PY'
import glob, json, statistics as st, sys
out, lab = sys.argv[1:]
for c in (1, 2, 4, 8, 16, 32, 64):
    runs = [json.loads(open(f).readlines()[-1]) for f in sorted(glob.glob(f"{out}/{lab}_c{c}_r*.jsonl"))]
    if runs:
        t = [r["median_tpot_ms"] for r in runs]
        print(f"{lab} c={c}: median TPOT {st.median(t):.2f} ms (runs {min(t):.2f}-{max(t):.2f}), "
              f"{st.median(r['output_throughput'] for r in runs) / 8:.1f} tok/s/GPU")
PY
