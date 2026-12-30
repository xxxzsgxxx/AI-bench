#!/usr/bin/env bash
# 00_env_snapshot.sh  验收前提固化：把"这台机到底是什么状态"落成文件，后面所有数据都以此为口径。
# 用法: OUT=/data/bench/$(date +%F) ./00_env_snapshot.sh
set -uo pipefail

STAMP=$(date +%Y%m%d-%H%M%S)
OUT=${OUT:-./out/$STAMP}
ENVD=$OUT/env
mkdir -p "$ENVD"
LOG=$ENVD/env-snapshot.txt
if [ "$( ( exec > >(cat >/dev/null) ) 2>/dev/null && echo ok || echo no )" = ok ]; then
  exec > >(tee  "$LOG") 2>&1
else
  exec >> "$LOG" 2>&1
  echo "注意: 当前 shell 不支持进程替换，输出只写 $LOG"
fi

say() { printf '\n===== %s =====\n' "$1"; }

say "时间/主机"
date '+%Y-%m-%dT%H:%M:%S%z'; hostname; uname -a; cat /etc/os-release 2>/dev/null | head -3

say "GPU 数量与身份"
GPUS=$(nvidia-smi --query-gpu=index,uuid,name,serial --format=csv,noheader 2>/dev/null)
NGPU=$(printf '%s\n' "$GPUS" | grep -c . || true)
echo "detected_gpu_count=$NGPU"
printf '%s\n' "$GPUS"
# PCIe 端点数量对照：比较 lspci 中的 NVIDIA GPU 端点和 nvidia-smi 可见卡数
echo "pci_gpu_endpoints=$(lspci -d 10de: 2>/dev/null | grep -ci vga || true)"

say "显存总量与功耗上限（与验收规格核对）"
nvidia-smi --query-gpu=index,name,memory.total,memory.used,pstate,persistence_mode,power.draw,power.limit,power.max_limit,clocks.max.sm,temperature.gpu --format=csv

say "驱动/内核/CUDA"
nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1
modinfo nvidia 2>/dev/null | grep -E '^(version|filename|vermagic)' || true
lsmod | grep -E '^nvidia' || true
nvcc --version 2>/dev/null | tail -2 || echo "nvcc not found"

say "拓扑总览"
nvidia-smi topo -m || true

say "P2P 读/写能力（与实际 P2P 状态核对）"
echo "--- topo -p2p r ---"; nvidia-smi topo -p2p r || true
echo "--- topo -p2p w ---"; nvidia-smi topo -p2p w || true

say "CPU / NUMA / 内存（Engram 表 offload 到 pinned host，宿主侧也在关键路径上）"
lscpu | grep -E 'Model name|Socket|NUMA node|Thread|Core' || true
numactl -H 2>/dev/null || cat /sys/devices/system/node/online 2>/dev/null
free -g || true
echo "hugepages: $(grep -i huge /proc/meminfo | tr '\n' ' ')"
echo "当前卡所在 NUMA:"
for d in /sys/bus/pci/devices/*/; do
  if [ -f "$d/vendor" ] && [ "$(cat "$d/vendor")" = "0x10de" ]; then
    printf '  %s numa=%s\n' "$(basename "$d")" "$(cat "$d/numa_node" 2>/dev/null)"
  fi
done

say "Python 栈版本（压测得和启动日志对得上）"
PY=${PY:-python3}
$PY - <<'PYEOF' 2>/dev/null || echo "python 探测失败"
import importlib, os
for m in ("torch","vllm","flashinfer","transformers","numpy"):
    try:
        mod=importlib.import_module(m)
        print(f"{m}={getattr(mod,'__version__','?')}")
    except Exception as e:
        print(f"{m}=MISSING({type(e).__name__})")
try:
    import vllm, torch
    print("vllm_path=" + os.path.dirname(vllm.__file__))
    print("torch_cuda=" + torch.version.cuda.__str__())
    print("device_capability=" + str(torch.cuda.get_device_capability(0)))
except Exception as e:
    print("runtime_probe_fail=" + repr(e))
PYEOF

say "源码补丁状态（启动成功是否依赖 sed 放宽 block-size）"
VP=$($PY -c 'import vllm,os;print(os.path.dirname(vllm.__file__))' 2>/dev/null || true)
if [ -n "${VP:-}" ]; then
  echo "site_packages=$VP"
  grep -rn "return \[64 if current_platform\.is_device_capability_family(90) else 128\]" "$VP/v1/attention/backends/mla/" 2>/dev/null || echo "  未发现原样 else 128 声明（可能已被放宽）"
  grep -rn "MultipleOf(32)" "$VP/v1/attention/backends/mla/" 2>/dev/null | head -5 || true
  echo "--- 判定 ---"
  if grep -rq "MultipleOf(32)" "$VP/v1/attention/backends/mla/indexer.py" 2>/dev/null; then
    echo "PATCHED: indexer.py 已被放宽为 MultipleOf(32)，复刻时必须打补丁"
  else
    echo "STOCK: indexer.py 为原版声明"
  fi
else
  echo "未找到 vllm，跳过"
fi

say "NCCL 版本与相关环境变量"
python3 -c "import torch;print('torch_nccl='+str(torch.cuda.nccl.version()))" 2>/dev/null || true
docker images 2>/dev/null | grep -i -E 'nccl|vllm' | head -5 || true
env | grep -E '^(NCCL_|VLLM_|CUDA_)' | sort || echo "(无相关环境变量)"

say "dmesg 中的 GPU 异常（Xid / NVRM / 掉卡）"
(dmesg 2>/dev/null || sudo dmesg 2>/dev/null) | grep -i -E 'xid|nvrm|nvidia.*(error|fail)|BAR1' | tail -40 || echo "(dmesg 不可读或无记录，需 sudo)"

say "已有压测工具"
for t in p2pbandwidthlatencytest nvbandwidth gpu_burn dcgmi evalscope; do
  printf '%-28s %s\n' "$t" "$(command -v "$t" 2>/dev/null || echo MISSING)"
done

say "完成"
echo "snapshot=$LOG"
