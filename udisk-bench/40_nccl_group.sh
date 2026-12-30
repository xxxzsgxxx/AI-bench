#!/usr/bin/env bash
# 40_nccl_group.sh  通信专项：按 vLLM 实际用的分组跑 nccl-tests，并确认 Transport 真的走 P2P。
# 启动日志显示 SymmMem / FlashInfer AllReduce / Custom allreduce 全部退化为 PYNCCL，
# 所以多卡 all-reduce 通常是端到端性能的硬约束，必须单独压。
#
# 用法:
#   OUT=./out/<ts> NCCL_TESTS=/opt/nccl-tests ./40_nccl_group.sh
#   可选 GROUPS="0-3 0-1 2-3" 指定分组（默认全可见卡；可按拓扑拆子集）
set -uo pipefail
OUT=${OUT:-./out/$(date +%Y%m%d-%H%M%S)}
D=$OUT/nccl
mkdir -p "$D"
LOG=$D/nccl.txt
if [ "$( ( exec > >(cat >/dev/null) ) 2>/dev/null && echo ok || echo no )" = ok ]; then
  exec > >(tee  "$LOG") 2>&1
else
  exec >> "$LOG" 2>&1
  echo "注意: 当前 shell 不支持进程替换，输出只写 $LOG"
fi
say() { printf '\n===== %s =====\n' "$1"; }

NCCL_TESTS=${NCCL_TESTS:-}
if [ -z "${NCCL_TESTS:-}" ]; then
  for c in /opt/nccl-tests/build "$HOME/nccl-tests/build" ./nccl-tests/build; do
    [ -x "$c/all_reduce_perf" ] && { NCCL_TESTS=$c; break; }
  done
fi
if [ -z "${NCCL_TESTS:-}" ] || [ ! -x "$NCCL_TESTS/all_reduce_perf" ]; then
  cat <<'EOS'
未找到 nccl-tests。编译方式（需 CUDA + nvcc）：
  git clone https://github.com/NVIDIA/nccl-tests && cd nccl-tests
  make MPI=0 CUDA_HOME=/usr/local/cuda NCCL_HOME=/usr -j
然后: OUT=./out/<ts> NCCL_TESTS=$PWD/build ./40_nccl_group.sh
EOS
  exit 2
fi
echo "nccl_tests=$NCCL_TESTS"
echo "nccl_version=$(strings /usr/lib/x86_64-linux-gnu/libnccl.so.2 2>/dev/null | grep -m1 'NCCL version' || echo unknown)"

NGPU=$(nvidia-smi -L | wc -l)
GROUPS=${GROUPS:-"0-$((NGPU-1))"}
if [ -z "${GROUPS_SET:-}" ] && [ "$NGPU" -ge 8 ]; then
  GROUPS="0-7 0-3 4-7"
fi
echo "groups=$GROUPS"

# 统一环境：默认只走 PCIe，显式打开 cuMem 路径（NCCL 2.23+ 在部分 NVIDIA GPU 上通过 cuMem 路径工作）
export NCCL_CUMEM_ENABLE=${NCCL_CUMEM_ENABLE:-1}
export NCCL_IB_DISABLE=${NCCL_IB_DISABLE:-1}
export NCCL_P2P_DISABLE=${NCCL_P2P_DISABLE:-0}
export NCCL_DEBUG=${NCCL_DEBUG:-INFO}
export NCCL_DEBUG_FILE="$D/nccl-%h-%p.log"
export NCCL_DEBUG_SUBSYS=${NCCL_DEBUG_SUBSYS:-INIT,ENV}
export NCCL_TOPO_DUMP_FILE="$D/nccl-topo.xml"
echo "env: NCCL_CUMEM_ENABLE=$NCCL_CUMEM_ENABLE NCCL_P2P_DISABLE=$NCCL_P2P_DISABLE NCCL_DEBUG=$NCCL_DEBUG"

SIZES="${SIZES:--b 8 -e 8G -f 2}"
CSV=$D/40_nccl.csv
echo "op,busid,size_bytes,algbw_GBps,busbw_GBps,err" > "$CSV"

run_one() {
  local op=$1 busid=$2
  local bin="$NCCL_TESTS/${op}_perf"
  [ -x "$bin" ] || { echo "skip $op (缺 $bin)"; return; }
  local raw="$D/${op}-bus${busid}.raw"
  say "$op busid=$busid"
  # shellcheck disable=SC2086
  CUDA_VISIBLE_DEVICES="$busid" "$bin" $SIZES -g "$(awk -F, '{print NF}' <<<"$busid")" \
      > "$raw" 2>&1
  local rc=$?
  tail -12 "$raw"
  python3 - "$CSV" "$op" "$busid" "$raw" <<'PY'
import re, sys
csv_path, op, busid, raw = sys.argv[1:5]
rows = []
for line in open(raw, errors="ignore"):
    m = re.match(r"^\s*(\d+)\s+\d+\s+\w+\s+\w+\s+\S+\s+(-?[\d.]+)\s+(-?[\d.]+)\s+(-?[\d.]+)", line)
    if m:
        rows.append((int(m.group(1)), float(m.group(3)), float(m.group(4))))
err = "OK"
txt = open(raw, errors="ignore").read()
if "Avg bus bandwidth" not in txt:
    err = "NO_AVG(可能失败)"
with open(csv_path, "a") as f:
    for size, algbw, busbw in rows:
        f.write(f"{op},{busid},{size},{algbw},{busbw},{err}\n")
peak = max((r[2] for r in rows), default=0)
avg = re.search(r"Avg bus bandwidth\s*:\s*([\d.]+)", txt)
print(f"{op} busid={busid} peak_busbw={peak:.1f}GB/s avg={avg.group(1) if avg else 'NA'} err={err}")
PY
  [ $rc -eq 0 ] || echo "警告: ${op} 退出码 $rc"
}

for g in $GROUPS; do
  busid=$(python3 -c "
import sys
a,b='${g}'.split('-'); print(','.join(str(i) for i in range(int(a),int(b)+1)))")
  for op in all_reduce all_gather reduce_scatter alltoall; do
    run_one "$op" "$busid"
  done
done

say "Transport 判定（这条决定 P2P 是否真的在跑）"
p2p=$(grep -h -c "via P2P" "$D"/nccl-*.log 2>/dev/null | awk '{s+=$1} END {print s+0}')
shm=$(grep -h -c "via SHM" "$D"/nccl-*.log 2>/dev/null | awk '{s+=$1} END {print s+0}')
echo "via P2P 行数=$p2p  via SHM 行数=$shm"
if [ "$shm" -gt 0 ] && [ "$p2p" -eq 0 ]; then
  echo "判定: FAIL 全部走 SHM 中转，P2P 没生效（检查 p2pbandwidthlatencytest 与驱动 patch）"
elif [ "$shm" -gt 0 ]; then
  echo "判定: WARN 存在 SHM 回退，检查 topo 与 NCCL_P2P_LEVEL"
else
  echo "判定: PASS Transport 全为 P2P"
fi
grep -h -m3 -E "via (P2P|SHM)" "$D"/nccl-*.log 2>/dev/null | head -6 || true

say "汇总"
python3 - "$CSV" <<'PY'
import csv, collections, sys
rows = list(csv.DictReader(open(sys.argv[1])))
if not rows:
    print("无数据"); raise SystemExit
best = collections.defaultdict(float)
for r in rows:
    if r["err"] != "OK":
        continue
    try:
        best[(r["op"], r["busid"])] = max(best[(r["op"], r["busid"])], float(r["busbw_GBps"]))
    except ValueError:
        pass
print(f"{'op':<16}{'busid':<16}{'peak busbw GB/s'}")
for (op, busid), v in sorted(best.items()):
    print(f"{op:<16}{busid:<16}{v:>8.1f}")
PY

say "完成"
