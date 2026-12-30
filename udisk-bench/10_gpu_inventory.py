#!/usr/bin/env python3
"""GPU/服务器静态检查项的标准化采集器（无第三方依赖，优先 nvidia-smi）。

输出：10_gpu_inventory.json、10_gpu_inventory.txt
采集 GPU 身份、驱动/CUDA 线索、拓扑/P2P、NUMA/PCIe、运行中进程、XID/异常线索和基础主机信息。
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import time


def run(cmd):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        return {"cmd": " ".join(cmd), "rc": p.returncode,
                "stdout": p.stdout.strip(), "stderr": p.stderr.strip()}
    except Exception as e:
        return {"cmd": " ".join(cmd), "rc": -1, "stdout": "", "stderr": repr(e)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"./out/{time.strftime('%Y%m%d-%H%M%S')}")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    checks = {}
    commands = {
        "gpu_list": ["nvidia-smi", "-L"],
        "gpu_query": ["nvidia-smi", "--query-gpu=index,uuid,name,serial,pci.bus_id,driver_version,"
                       "vbios_version,memory.total,power.limit,temperature.gpu,utilization.gpu,"
                       "clocks.sm,clocks.mem,pcie.link.gen.current,pcie.link.width.current", "--format=csv"],
        "gpu_query_ext": ["nvidia-smi", "--query-gpu=index,compute_cap,mig.mode.current,"
                          "persistence_mode,power.draw,power.max_limit,memory.used", "--format=csv"],
        "gpu_processes": ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory", "--format=csv"],
        "topo": ["nvidia-smi", "topo", "-m"],
        "p2p_read": ["nvidia-smi", "topo", "-p2p", "r"],
        "p2p_write": ["nvidia-smi", "topo", "-p2p", "w"],
        "lscpu": ["lscpu"],
        "numa": ["numactl", "--hardware"],
        "free": ["free", "-h"],
        "lspci": ["lspci", "-tv"],
        "pci_gpu": ["lspci", "-d", "10de:"],
        "dmesg_gpu": ["sh", "-c", "dmesg 2>/dev/null | grep -iE 'xid|nvrm|nvidia.*(error|fail)|aer' | tail -100 || true"],
        "nvidia_version": ["sh", "-c", "cat /proc/driver/nvidia/version 2>/dev/null | head -2 || true"],
        "nvcc": ["nvcc", "--version"],
        "lsmod": ["sh", "-c", "lsmod 2>/dev/null | grep -E '^nvidia|peer_mem|nv_peer' || true"],
    }
    if shutil.which("nvidia-smi"):
        for key, cmd in commands.items():
            checks[key] = run(cmd)
    else:
        checks["nvidia_smi"] = {"rc": 127, "stdout": "", "stderr": "nvidia-smi not found"}

    # 从 CSV 输出提取结构化摘要；原始 stdout 始终保留，解析失败只记 NA。
    summary = {"hostname": os.uname().nodename, "time": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
               "gpu_count": 0, "driver_versions": [], "gpu_names": [], "memory_total": []}
    rows = []
    query = checks.get("gpu_query", {})
    if query.get("rc") == 0:
        lines = [x for x in query.get("stdout", "").splitlines() if x.strip()]
        if lines:
            header = [x.strip() for x in lines[0].split(",")]
            for line in lines[1:]:
                vals = [x.strip() for x in line.split(",")]
                if len(vals) >= len(header):
                    rows.append(dict(zip(header, vals)))
    summary["gpu_count"] = len(rows)
    summary["gpu_names"] = sorted(set(r.get("name", "") for r in rows if r.get("name")))
    summary["driver_versions"] = sorted(set(r.get("driver_version", "") for r in rows if r.get("driver_version")))
    summary["memory_total"] = [r.get("memory.total", "") for r in rows]
    summary["gpu_rows"] = rows

    # 运行中进程和 XID 只做线索，不把无输出解释为“硬件正常”。
    summary["process_lines"] = len([x for x in checks.get("gpu_processes", {}).get("stdout", "").splitlines() if x.strip()]) - 1
    summary["xid_matches"] = len([x for x in checks.get("dmesg_gpu", {}).get("stdout", "").splitlines() if x.strip()])

    result = {"summary": summary, "checks": checks}
    with open(os.path.join(args.out, "10_gpu_inventory.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    lines = [
        f"# GPU 服务器静态检查",
        f"hostname={summary['hostname']}", f"time={summary['time']}",
        f"gpu_count={summary['gpu_count']}",
        f"gpu_names={', '.join(summary['gpu_names'])}",
        f"driver_versions={', '.join(summary['driver_versions'])}",
        f"process_lines={summary['process_lines']}  (查询输出行数，原始数据见 JSON)",
        f"xid_matches={summary['xid_matches']}",
    ]
    for key in ("gpu_list", "gpu_query", "topo", "p2p_read", "p2p_write", "numa", "lspci"):
        c = checks.get(key, {})
        lines += ["", f"## {key}", f"rc={c.get('rc')}", c.get("stdout", "")]
    with open(os.path.join(args.out, "10_gpu_inventory.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"gpu_count={summary['gpu_count']} names={summary['gpu_names']} driver={summary['driver_versions']}")
    print(f"结果: {args.out}/10_gpu_inventory.json")
    return 0 if summary["gpu_count"] > 0 else 2


if __name__ == "__main__":
    raise SystemExit(main())
