#!/usr/bin/env bash
# 30_fabric_matrix.sh  卡间互连专项：跑 NVIDIA 官方两个带宽工具，并把可见 GPU 矩阵
# 按 nvidia-smi topo -m 的连接类型（PIX/PXB/PHB/SYS）分层汇总。
# 不同 NVIDIA GPU 服务器可能没有 NVLink，需结合现场 PCIe/NUMA 拓扑重点观察跨根端口对。
#
# 用法: OUT=./out/<ts> ./30_fabric_matrix.sh
#   P2P_BIN=/path/to/p2pBandwidthLatencyTest
#   NVBW_BIN=/path/to/nvbandwidth
set -uo pipefail
OUT=${OUT:-./out/$(date +%Y%m%d-%H%M%S)}
D=$OUT/fabric
mkdir -p "$D"
LOG=$D/fabric.txt
if [ "$( ( exec > >(cat >/dev/null) ) 2>/dev/null && echo ok || echo no )" = ok ]; then
  exec > >(tee  "$LOG") 2>&1
else
  exec >> "$LOG" 2>&1
  echo "注意: 当前 shell 不支持进程替换，输出只写 $LOG"
fi
say() { printf '\n===== %s =====\n' "$1"; }

say "拓扑矩阵（连接类型来源）"
nvidia-smi topo -m || true

say "p2pbandwidthlatencytest"
P2P_BIN=${P2P_BIN:-$(command -v p2pBandwidthLatencyTest || command -v p2pbandwidthlatencytest || true)}
if [ -n "${P2P_BIN:-}" ] && [ -x "$P2P_BIN" ]; then
  "$P2P_BIN" 2>&1 | tee "$D/p2pbandwidthlatency.raw" | tail -80
else
  echo "未找到 p2pBandwidthLatencyTest。获取方式："
  echo "  git clone https://github.com/NVIDIA/cuda-samples && cd cuda-samples/Samples/5_Domain_Specific/p2pBandwidthLatencyTest && make"
  echo "  （或从 CUDA Samples 发行包取，需 nvcc）"
fi

say "nvbandwidth"
NVBW_BIN=${NVBW_BIN:-$(command -v nvbandwidth || true)}
if [ -n "${NVBW_BIN:-}" ] && [ -x "$NVBW_BIN" ]; then
  # device_to_device 覆盖 P2P SM/CE 两条路径，host_to_device 看 root complex
  "$NVBW_BIN" -t device_to_device_memcpy_read_ce \
              -t device_to_device_memcpy_write_ce \
              -t device_to_device_bidirectional_memcpy_read_ce \
              -t device_to_device_bidirectional_memcpy_write_ce \
              -t host_to_device_memcpy_ce \
              -t device_to_host_memcpy_ce \
              2>&1 | tee "$D/nvbandwidth.raw" | tail -60
else
  echo "未找到 nvbandwidth。获取方式："
  echo "  git clone https://github.com/NVIDIA/nvbandwidth && cd nvbandwidth && cmake -B build && cmake --build build -j"
fi

say "汇总（解析 + 分层）"
python3 - "$D" <<'PY'
import csv, json, os, re, subprocess, sys

D = sys.argv[1]
res = {"p2p_pairs": {}, "topo_types": {}, "layers": {}}

# --- 拓扑类型矩阵 ---
try:
    topo = subprocess.run(["nvidia-smi", "topo", "-m"], capture_output=True, text=True).stdout
except Exception:
    topo = ""
gpu_cols = []
for line in topo.splitlines():
    if line.strip().startswith("GPU0"):
        gpu_cols = [t for t in line.split() if t.startswith("GPU")]
        break
if gpu_cols:
    for line in topo.splitlines():
        toks = line.split()
        if not toks or not re.match(r"^GPU\d+$", toks[0]):
            continue
        cells = toks[1:1 + len(gpu_cols)]
        for cname, val in zip(gpu_cols, cells):
            if toks[0] != cname:
                res["topo_types"][f"{toks[0]}-{cname}"] = val

# --- p2pBandwidthLatencyTest 解析 ---
raw = os.path.join(D, "p2pbandwidthlatency.raw")
if os.path.exists(raw):
    text = open(raw, errors="ignore").read()
    for title, key in (("Unidirectional P2P=Enabled Bandwidth", "uni"),
                       ("Bidirectional P2P=Enabled Bandwidth", "bi")):
        idx = text.find(title)
        if idx < 0:
            continue
        rows = []
        for line in text[idx:].splitlines()[1:]:
            parts = line.split()
            if not parts:
                continue
            m = re.match(r"^(?:GPU)?(\d+)$", parts[0])
            if not m:
                if rows:            # 矩阵结束
                    break
                continue
            rows.append((int(m.group(1)), parts[1:]))
        for src_idx, cells in rows:
            for j, v in enumerate(cells):
                try:
                    fv = float(v)
                except ValueError:
                    continue
                if fv > 0 and j != src_idx:
                    res["p2p_pairs"].setdefault(f"GPU{src_idx}->GPU{j}", {})[key] = fv

# --- 按连接类型分层统计 ---
buckets = {}
for pair, vals in res["p2p_pairs"].items():
    src, dst = pair.split("->")
    t = res["topo_types"].get(f"{src}-{dst}") or res["topo_types"].get(f"{dst}-{src}") or "?"
    b = buckets.setdefault(t, {"n": 0, "uni_GBps": [], "bi_GBps": []})
    b["n"] += 1
    if "uni" in vals:
        b["uni_GBps"].append(vals["uni"])
    if "bi" in vals:
        b["bi_GBps"].append(vals["bi"])
for t, b in buckets.items():
    res["layers"][t] = {
        "pairs": b["n"],
        "uni_avg_GBps": round(sum(b["uni_GBps"]) / len(b["uni_GBps"]), 1) if b["uni_GBps"] else None,
        "uni_min_GBps": round(min(b["uni_GBps"]), 1) if b["uni_GBps"] else None,
        "bi_avg_GBps": round(sum(b["bi_GBps"]) / len(b["bi_GBps"]), 1) if b["bi_GBps"] else None,
    }

with open(os.path.join(D, "30_fabric.json"), "w") as f:
    json.dump(res, f, indent=2, ensure_ascii=False)

with open(os.path.join(D, "30_fabric.csv"), "w", newline="") as f:
    w = csv.writer(f, lineterminator="\n")
    w.writerow(["pair", "topo_type", "uni_GBps", "bi_GBps"])
    for pair in sorted(res["p2p_pairs"]):
        src, dst = pair.split("->")
        t = res["topo_types"].get(f"{src}-{dst}", "")
        v = res["p2p_pairs"][pair]
        w.writerow([pair, t, v.get("uni", ""), v.get("bi", "")])

print("连接类型分层（带宽单位 GB/s）:")
for t, b in sorted(res["layers"].items()):
    print(f"  {t:>5}: pairs={b['pairs']:<3} uni_avg={b['uni_avg_GBps']} min={b['uni_min_GBps']} bi_avg={b['bi_avg_GBps']}")
if not res["p2p_pairs"]:
    print("  未解析到 p2pBandwidthLatencyTest 数据（工具未安装或未成功运行）")
print(f"输出: {D}/30_fabric.json  {D}/30_fabric.csv")
PY

say "完成"
