#!/bin/bash
# Start one configuration of the Muse Spark Open MXFP4 server on 8 GPUs.
# usage: serve.sh stock|control|tlx
# env: MODEL_DIR, DATA_DIR (required); PORT (30000), STOCK_IMAGE, TLX_IMAGE, DOCKER (docker)
set -euo pipefail
CFG=${1:?usage: serve.sh stock|control|tlx}
: "${MODEL_DIR:?set MODEL_DIR to the amd/Muse-Spark-Open-816B-A42B-Quark-MXFP4 checkout}"
: "${DATA_DIR:?set DATA_DIR to the directory holding ShareGPT_V3_unfiltered_cleaned_split.json}"
PORT=${PORT:-30000}; DOCKER=${DOCKER:-docker}
STOCK_IMAGE=${STOCK_IMAGE:-docker.io/lmsysorg/sglang-rocm@sha256:2648b731edd8c2228d4eb636b251fb0dd1fb0124ef817e37f5a9377966cbec58}
TLX_IMAGE=${TLX_IMAGE:-muse-fbtriton-tlx}
# TLX switches (all off by default in SGLang): every TLX kernel of the post; see README.md for the mapping.
TLX_SWITCHES=(
  SGLANG_TLX_MOE_FRONT=1          # moe_router_topk_align
  SGLANG_TLX_ROUTER_GEMM=1        # router_gemm
  SGLANG_TLX_PREFILL_ATTN=1       # paged attention prefill, FP8 K/V
  SGLANG_TLX_PAGED_DECODE=1       # paged decode plans + output norm x gate
  SGLANG_TLX_QKV=1                # mm decode plans for QKV + qk_norm_rope_kv_cache
  SGLANG_TLX_QK_NORM_ROPE=1       # qk_norm_rope_kv_cache
  SGLANG_TLX_RMSNORM_GATE=1       # rmsnorm_gate
  SGLANG_TLX_NORM_RESIDUAL_NORM=1 # norm_residual_norm, rmsnorm
  SGLANG_TLX_MM=1                 # mm decode plans (o_proj, pooler, unpooler)
  SGLANG_TLX_ALL_REDUCE=1         # all_reduce + cooperative boundary
  SGLANG_MUSE_TLX_TPMOE=1         # tpmoe_mxfp4: TP experts + FFN boundary, decode 1-64 rows
  SGLANG_MUSE_TLX_UNIT_ORDER=count
  SGLANG_MUSE_TLX_K2=1            # mm_all_reduce_norm_residual_norm with route=: o_proj to routing in one launch
  SGLANG_TLX_MOE_SORT_QUANT=1     # moe_mxfp4_sort_quant
  SGLANG_TLX_QKV_ROWS=1-64
  SGLANG_TLX_PAGED_DECODE_FULL_MAX_ROWS=1073741824
  SGLANG_TLX_RMSNORM_GATE_MIN_ROWS=1
  SGLANG_TLX_ALL_REDUCE_MAX_ROWS=64
  SGLANG_TLX_MONOKERNEL=1         # muse_decode_monokernel: layers 1-60 in one launch per GPU
  SGLANG_TLX_MONOKERNEL_WIDTHS=1,2,4,8
)
case $CFG in
  stock) IMAGE=$STOCK_IMAGE; SW=(); MEM=0.85 ;;
  control) IMAGE=$TLX_IMAGE; SW=(); MEM=0.85 ;;
  tlx) IMAGE=$TLX_IMAGE; SW=("${TLX_SWITCHES[@]}"); MEM=0.86 ;;
  *) echo "unknown configuration $CFG"; exit 2 ;;
esac
# Cap BLAS / OpenMP threads: on hosts with many cores each server process would otherwise start one thread per core.
ENVS=(-e SGLANG_USE_AITER=1 -e SGLANG_USE_AITER_UNIFIED_ATTN=1 -e MUSE_MOE_BACKEND=flydsl
      -e OMP_NUM_THREADS=8 -e OPENBLAS_NUM_THREADS=8)
for kv in "${SW[@]}"; do ENVS+=(-e "$kv"); done
$DOCKER rm -f muse-$CFG >/dev/null 2>&1 || true
$DOCKER run -d --name muse-$CFG --network host --ipc host --pids-limit -1 --device /dev/kfd --device /dev/dri \
  --group-add video --security-opt seccomp=unconfined -v "$MODEL_DIR":/models/mxfp4:ro -v "$DATA_DIR":/data \
  "${ENVS[@]}" "$IMAGE" \
  python3 -m sglang.launch_server --model-path /models/mxfp4 --tp-size 8 --ep-size 8 \
    --attention-backend aiter --page-size 16 --kv-cache-dtype fp8_e4m3 --context-length 32768 \
    --mem-fraction-static $MEM --max-running-requests 128 --swa-full-tokens-ratio 0.2 \
    --prefill-decode-interval 20 --scheduler-recv-interval 20 --tokenizer-worker-num 4 \
    --reasoning-parser muse --tool-call-parser muse --admin-api-key repro --port "$PORT"
echo "waiting for muse-$CFG on port $PORT ..."
until curl -sf -m 60 "127.0.0.1:$PORT/health_generate" >/dev/null; do
  $DOCKER inspect -f '{{.State.Running}}' muse-$CFG | grep -q true || { $DOCKER logs muse-$CFG | tail -40; exit 1; }
  sleep 10
done
echo "ready: muse-$CFG ($IMAGE) ${SW[*]}"
$DOCKER logs muse-$CFG 2>&1 | grep 'TLX hook engaged' | sed 's/.*TLX hook/TLX hook/' | sort -u || true
