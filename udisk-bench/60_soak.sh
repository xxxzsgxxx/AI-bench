#!/usr/bin/env bash
# 60_soak.sh  稳定性专项：混合负载长跑，盯掉卡、Xid、显存泄漏、EP 负载不均。
# 默认 24 小时。建议后台跑：
#   nohup OUT=./out/soak-$(date +%F) HOURS=24 ./60_soak.sh > soak.out 2>&1 &
#
# 用法:
#   HOURS=24 CONC=64 ./60_soak.sh
#   HOURS=2 ROUND_ITERS=20 ./60_soak.sh     # 冒烟
set -uo pipefail
OUT=${OUT:-./out/soak-$(date +%Y%m%d-%H%M%S)}
mkdir -p "$OUT" "$OUT/rounds"
HOURS=${HOURS:-24}
CONC=${CONC:-64}
ROUND_ITERS=${ROUND_ITERS:-10}          # 每轮每个场景的请求数
BASE_URL=${BASE_URL:-http://127.0.0.1:8000}
MODEL=${MODEL:-model}
APIKEY=${APIKEY:-}
ROUNDS=${ROUNDS:-}                      # 不给就按 HOURS 跑
PY=${PY:-python3}
BENCH="$(cd "$(dirname "$0")" && pwd)/50_serve_bench.py"

LOG=$OUT/soak.txt
if [ "$( ( exec > >(cat >/dev/null) ) 2>/dev/null && echo ok || echo no )" = ok ]; then
  exec > >(tee -a "$LOG") 2>&1
else
  exec >> "$LOG" 2>&1
  echo "注意: 当前 shell 不支持进程替换，输出只写 $LOG"
fi
say() { printf '\n[%s] ===== %s =====\n' "$(date '+%Y-%m-%dT%H:%M:%S%z')" "$1"; }

say "开始"
echo "out=$OUT hours=$HOURS conc=$CONC iters=$ROUND_ITERS url=$BASE_URL"
NGPU0=$(nvidia-smi -L 2>/dev/null | wc -l)
echo "起始卡数=$NGPU0"
[ "$NGPU0" -ge 8 ] || echo "警告: 可见卡不足 8 张"

# --- 后台采样：dmon + metrics + 卡数守护 ---
nvidia-smi dmon -s pucvmet -d 5 -o T > "$OUT/dmon.log" 2>&1 &
DMON_PID=$!
( while [ ! -f "$OUT/.stop" ]; do
    $PY - "$BASE_URL" <<'PY'
import sys, urllib.request
url = sys.argv[1].rstrip('/') + '/metrics'
try:
    txt = urllib.request.urlopen(url, timeout=5).read().decode('utf-8', 'ignore')
    keep = [l for l in txt.splitlines()
            if not l.startswith('#') and any(k in l for k in
            ('num_requests_running', 'num_requests_waiting', 'gpu_cache_usage_perc',
             'prefix_cache_hit_rate', 'kv_cache_usage'))]
    print('\n'.join(keep), flush=True)
except Exception as e:
    print(f"metrics_error {e}", flush=True)
PY
    sleep 60
  done ) > "$OUT/metrics.log" 2>&1 &
MET_PID=$!
( while [ ! -f "$OUT/.stop" ]; do
    n=$(nvidia-smi -L 2>/dev/null | wc -l)
    if [ "$n" -ne "$NGPU0" ]; then echo "$(date '+%Y-%m-%dT%H:%M:%S%z') GPU_COUNT_CHANGED $NGPU0->$n"; fi
    nvidia-smi --query-gpu=index,temperature.gpu,power.draw,clocks.sm,memory.used,utilization.gpu \
      --format=csv,noheader >> "$OUT/gpu5s.csv" 2>/dev/null
    sleep 5
  done ) &
GUARD_PID=$!

cleanup() {
  touch "$OUT/.stop"
  sleep 1
  kill "$DMON_PID" "$MET_PID" "$GUARD_PID" 2>/dev/null
  rm -f "$OUT/.stop"
}
trap cleanup EXIT INT TERM

# --- 负载循环：长 prefill 与高并发 decode 交替，避免单一模式掩盖问题 ---
DEADLINE=$(( $(date +%s) + HOURS*3600 ))
round=0
fail_rounds=0
while :; do
  now=$(date +%s)
  [ "$now" -lt "$DEADLINE" ] || break
  [ -n "$ROUNDS" ] && [ "$round" -ge "$ROUNDS" ] && break
  round=$((round+1))
  for scene in "8192 64" "1024 256" "32768 32"; do
    set -- $scene
    in_len=$1; out_len=$2
    say "round $round scene in=$in_len out=$out_len conc=$CONC"
    $PY "$BENCH" --base-url "$BASE_URL" --model "$MODEL" \
        ${APIKEY:+--api-key "$APIKEY"} \
        --concurrency "$CONC" --num-prompts "$ROUND_ITERS" \
        --input-len "$in_len" --output-len "$out_len" --max-tokens "$out_len" \
        --tag "r${round}-in${in_len}" --out "$OUT/rounds" > "$OUT/rounds/r${round}-in${in_len}.log" 2>&1 || true
    fails=$(grep -o '"failed": [0-9]*' "$OUT/rounds/r${round}-in${in_len}.log" | head -1 | grep -o '[0-9]*')
    thpt=$(grep -o '"output_tok_per_s": [0-9.]*' "$OUT/rounds/r${round}-in${in_len}.log" | head -1 | grep -o '[0-9.]*')
    echo "$(date '+%Y-%m-%dT%H:%M:%S%z') round=$round in=$in_len conc=$CONC failed=${fails:-NA} out_tok_s=${thpt:-NA}" >> "$OUT/rounds.csv"
    [ "${fails:-0}" = "0" ] || fail_rounds=$((fail_rounds+1))
  done
done

say "汇总"
$PY - "$OUT" "$NGPU0" "$fail_rounds" "$round" <<'PY'
import csv, os, sys
out, ngpu, fail_rounds, rounds = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
print(f"轮次={rounds} 失败轮次={fail_rounds} 起始卡数={ngpu}")
print(f"现在卡数={sum(1 for _ in os.popen('nvidia-smi -L 2>/dev/null'))}")

# dmon 汇总：每卡 util / 显存 / 温度 / 功耗
dmon = os.path.join(out, "dmon.log")
util, mem, tmp, pwr = {}, {}, {}, {}
if os.path.exists(dmon):
    for line in open(dmon, errors="ignore"):
        if line.startswith("#") or not line.strip() or line.startswith("GPU"):
            continue
        p = line.split()
        if len(p) < 8:
            continue
        try:
            g = p[0]
            mem[g] = max(mem.get(g, 0), int(p[1]))
            tmp[g] = max(tmp.get(g, 0), int(p[2]))
            pwr[g] = max(pwr.get(g, 0), float(p[3]))
            util[g] = max(util.get(g, 0), int(p[4]))
        except ValueError:
            continue
print("\n每卡峰值 (dmon):")
print(f"{'卡':>4}{'util%':>7}{'memMiB':>9}{'tempC':>7}{'powerW':>8}")
for g in sorted(util, key=lambda x: int(x)):
    print(f"{g:>4}{util[g]:>7}{mem.get(g,0):>9}{tmp.get(g,0):>7}{pwr.get(g,0):>8.0f}")
if util:
    vals = list(util.values())
    if min(vals) < 0.5 * max(vals):
        print("判定: WARN 各卡利用率明显不均，EP/TP 存在负载倾斜或某卡被通信拖住")
    else:
        print("判定: PASS 各卡利用率接近")

# 显存增长趋势（泄漏）
csvp = os.path.join(out, "gpu5s.csv")
if os.path.exists(csvp):
    rows = [l.split(",") for l in open(csvp, errors="ignore") if l.strip()]
    if len(rows) > 100:
        def avg(rs):
            try:
                return sum(float(r[4].strip().split()[0]) for r in rs) / len(rs)
            except Exception:
                return 0
        head = avg(rows[:50]); tail = avg(rows[-50:])
        print(f"\n显存使用 首段均值={head/1024:.0f}MiB 末段均值={tail/1024:.0f}MiB 增量={((tail-head)/1024):.0f}MiB")
        if head and (tail - head) / head > 0.05:
            print("判定: WARN 显存有持续增长，查 KV 碎片或 worker 泄漏")
        else:
            print("判定: PASS 显存平稳")
PY

say "Xid / NVRM 扫描"
(dmesg 2>/dev/null || sudo dmesg 2>/dev/null) | grep -i -E 'xid|nvrm' | tail -30 || echo "(不可读，需 sudo)"
say "完成: $OUT"
