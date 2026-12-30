#!/usr/bin/env python3
"""主机、存储和内存检查。无 root 或工具缺失时保留未测原因，不补零值。"""
import argparse, json, os, shutil, subprocess, time


def run(cmd):
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        return {"cmd": " ".join(cmd), "rc": p.returncode, "stdout": p.stdout.strip(), "stderr": p.stderr.strip()}
    except Exception as e:
        return {"cmd": " ".join(cmd), "rc": -1, "stdout": "", "stderr": repr(e)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"./out/{time.strftime('%Y%m%d-%H%M%S')}")
    ap.add_argument("--fio-file", default="")
    ap.add_argument("--fio-size", default="1G")
    ap.add_argument("--fio-runtime", type=int, default=30)
    ap.add_argument("--iperf-server", default="")
    ap.add_argument("--iperf-seconds", type=int, default=30)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    cmds = {
        "os": ["uname", "-a"], "os_release": ["sh", "-c", "cat /etc/os-release 2>/dev/null || true"],
        "cpu": ["lscpu"], "memory": ["free", "-h"], "memory_info": ["head", "-40", "/proc/meminfo"],
        "block": ["lsblk", "-o", "NAME,MODEL,SIZE,TYPE,MOUNTPOINT,TRAN,ROTA"],
        "disk_usage": ["df", "-hT"], "net": ["ip", "-br", "addr"], "route": ["ip", "route"],
        "pci": ["lspci", "-tv"], "gpu_pci": ["lspci", "-d", "10de:"],
        "dmesg": ["sh", "-c", "dmesg 2>/dev/null | grep -iE 'xid|nvrm|aer|pcie.*error' | tail -100 || true"]}
    checks = {k: run(v) for k, v in cmds.items()}
    checks["tools"] = {name: bool(shutil.which(name)) for name in
                       ("nvidia-smi", "nvcc", "fio", "iperf3", "iostat", "smartctl", "dcgmi",
                        "nvbandwidth", "p2pBandwidthLatencyTest", "nccl-tests", "gpu_burn", "numactl")}

    checks["fio"] = {"status": "not_run"}
    if args.fio_file:
        if shutil.which("fio"):
            fio = run(["fio", "--name=udisk-io", "--filename=" + args.fio_file, "--rw=randrw",
                       "--bs=1M", "--size=" + args.fio_size, "--runtime=" + str(args.fio_runtime),
                       "--time_based", "--group_reporting", "--ioengine=" + ("libaio" if shutil.which("libaio") else "psync")])
            checks["fio"] = {"status": "run", "result": fio}
        else:
            checks["fio"] = {"status": "missing_cmd", "reason": "fio not found"}

    checks["network_bench"] = {"status": "not_run"}
    if args.iperf_server:
        if shutil.which("iperf3"):
            checks["network_bench"] = {"status": "run", "result": run(
                ["iperf3", "-c", args.iperf_server, "-t", str(args.iperf_seconds)])}
        else:
            checks["network_bench"] = {"status": "missing_cmd", "reason": "iperf3 not found"}

    with open(os.path.join(args.out, "13_system_storage.json"), "w", encoding="utf-8") as f:
        json.dump({"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "checks": checks}, f,
                  indent=2, ensure_ascii=False)
    print("结果:", os.path.join(args.out, "13_system_storage.json"))
    print("工具可用性:", checks["tools"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
