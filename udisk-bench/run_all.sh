#!/usr/bin/env bash
# run_all.sh  一键串起来：前提固化 -> 显存/P2P -> 互连矩阵 -> nccl -> 服务级压测。
# 默认跑全部离线项，服务级压测需要 vLLM 已经起来（指定 --serve）。
#
# 用法:
#   ./run_all.sh                       # 前提 + GPU + 互连 + nccl
#   ./run_all.sh --serve               # 再加服务级并发阶梯
#   ./run_all.sh --serve --soak-hours 24
#   KEEP=1 ./run_all.sh                # 结果目录固定为 ./out/all（续跑同一份报告）
set -uo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
DO_SERVE=0
SOAK_HOURS=0
OUT=${OUT:-}
while [ $# -gt 0 ]; do
  case "$1" in
    --serve) DO_SERVE=1 ;;
    --soak-hours) SOAK_HOURS=$2; shift ;;
    --out) OUT=$2; shift ;;
    *) echo "未知参数 $1"; exit 2 ;;
  esac
  shift
done
STAMP=$(date +%Y%m%d-%H%M%S)
OUT=${OUT:-$HERE/out/$STAMP}
export OUT
mkdir -p "$OUT"
INDEX=$OUT/INDEX.txt
LOG=$OUT/run_all.log
if [ "$( ( exec > >(cat >/dev/null) ) 2>/dev/null && echo ok || echo no )" = ok ]; then
  exec > >(tee -a "$LOG") 2>&1
else
  exec >> "$LOG" 2>&1
  echo "注意: 当前 shell 不支持进程替换，输出只写 $LOG"
fi

step() { printf '\n########## %s ##########\n' "$1"; }

PY=${PY:-python3}
BASE_URL=${BASE_URL:-http://127.0.0.1:8000}
MODEL=${MODEL:-model}

step "00 前提固化"
"$HERE/00_env_snapshot.sh" && echo "00 OK" >> "$INDEX" || echo "00 FAIL" >> "$INDEX"

step "10 GPU 服务器静态检查"
$PY "$HERE/10_gpu_inventory.py" --out "$OUT" > "$OUT/10_gpu_inventory.log" 2>&1 \
  && echo "10 OK" >> "$INDEX" || echo "10 FAIL" >> "$INDEX"

step "13 主机/存储/工具检查"
$PY "$HERE/13_system_storage.py" --out "$OUT" > "$OUT/13_system_storage.log" 2>&1 \
  && echo "13 OK" >> "$INDEX" || echo "13 FAIL" >> "$INDEX"

step "20 显存全量 + legacy P2P"
$PY "$HERE/20_vram_p2p_check.py" --mode both --out "$OUT" \
  && echo "20 OK" >> "$INDEX" || echo "20 FAIL" >> "$INDEX"

step "25 单卡矩阵算力与精度"
$PY "$HERE/25_compute_precision.py" --out "$OUT" > "$OUT/25_compute_precision.log" 2>&1 \
  && echo "25 OK" >> "$INDEX" || echo "25 FAIL/untested" >> "$INDEX"

step "30 互连带宽矩阵"
"$HERE/30_fabric_matrix.sh" && echo "30 OK" >> "$INDEX" || echo "30 FAIL" >> "$INDEX"

step "40 nccl-tests 分组"
"$HERE/40_nccl_group.sh" && echo "40 OK" >> "$INDEX" || echo "40 FAIL(tools)" >> "$INDEX"

if [ "$DO_SERVE" = "1" ]; then
  step "50 服务级并发阶梯"
  $PY "$HERE/50_serve_bench.py" --base-url "$BASE_URL" --model "$MODEL" \
     --concurrency "${CONCURRENCY:-1,8,32,64,128,192,256}" \
     --num-prompts "${NUM_PROMPTS:-128}" --input-len 1024 --output-len 256 \
     --out "$OUT" > "$OUT/50_serve.log" 2>&1 \
     && echo "50 OK" >> "$INDEX" || echo "50 FAIL" >> "$INDEX"
  tail -25 "$OUT/50_serve.log"

  step "50b 长上下文专项（按需改 ctx，32768 只是能起来的边界）"
  $PY "$HERE/50_serve_bench.py" --base-url "$BASE_URL" --model "$MODEL" \
     --concurrency "${CTX_CONC:-8,32}" --num-prompts 32 \
     --input-len "${CTX_LEN:-65536}" --output-len 128 \
     --tag "ctx${CTX_LEN:-65536}" --out "$OUT" > "$OUT/50_serve_ctx.log" 2>&1 \
     && echo "50b OK" >> "$INDEX" || echo "50b FAIL" >> "$INDEX"
  tail -15 "$OUT/50_serve_ctx.log"

  if [ "$SOAK_HOURS" != "0" ]; then
    step "60 稳定性长跑 ${SOAK_HOURS}h"
    HOURS=$SOAK_HOURS OUT="$OUT/soak" BASE_URL="$BASE_URL" MODEL="$MODEL" \
      "$HERE/60_soak.sh" && echo "60 OK" >> "$INDEX" || echo "60 FAIL" >> "$INDEX"
  fi
fi

step "汇总"
$PY "$HERE/summarize.py" "$OUT" || true
echo "完成，报告: $OUT/REPORT.md"
