#!/usr/bin/env python3
"""summarize.py  把 out 目录里的各专项结果汇总成 REPORT.md（带判定列）。
用法: python3 summarize.py ./out/<ts>"""
import csv, glob, json, os, sys, time


def load_json(p, default=None):
    try:
        with open(p) as f:
            return json.load(f)
    except Exception:
        return default


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "."
    L = []
    L.append(f"# NVIDIA GPU 服务器验收与压测汇总\n")
    L.append(f"生成时间 {time.strftime('%Y-%m-%d %H:%M:%S')}，结果目录 `{os.path.abspath(out)}`\n")
    L.append("判定符号：PASS / WARN / FAIL / NA(缺数据)\n")

    # 0 自动采集
    L.append("## 0. 自动检查摘要\n")
    inv = load_json(os.path.join(out, "10_gpu_inventory.json"))
    if inv:
        sm = inv.get("summary", {})
        L.append(f"- GPU 数量: {sm.get('gpu_count', 'NA')}")
        L.append(f"- GPU 名称: {', '.join(sm.get('gpu_names', [])) or 'NA'}")
        L.append(f"- 驱动版本: {', '.join(sm.get('driver_versions', [])) or 'NA'}")
        L.append(f"- 运行中进程查询行数: {sm.get('process_lines', 'NA')}")
        L.append(f"- XID/异常线索匹配数: {sm.get('xid_matches', 'NA')}")
    else:
        L.append("- NA 未跑 10_gpu_inventory.py")
    sysr = load_json(os.path.join(out, "13_system_storage.json"))
    if sysr:
        tools = sysr.get("checks", {}).get("tools", {})
        missing = [k for k, v in tools.items() if not v]
        L.append(f"- 缺失/不可用工具: {', '.join(missing) if missing else '无'}")
        L.append(f"- 存储/网络基准: fio={sysr.get('checks', {}).get('fio', {}).get('status')}, "
                 f"iperf={sysr.get('checks', {}).get('network_bench', {}).get('status')}")
    else:
        L.append("- NA 未跑 13_system_storage.py")
    L.append("")

    # 1 环境
    L.append("## 1. 前提与环境\n")
    env = os.path.join(out, "env", "env-snapshot.txt")
    if os.path.exists(env):
        txt = open(env, errors="ignore").read()
        for key in ("detected_gpu_count", "pci_gpu_endpoints"):
            for line in txt.splitlines():
                if line.startswith(key):
                    L.append(f"- {line}")
        for line in txt.splitlines():
            if line.startswith(("PATCHED:", "STOCK:", "STOCK ", "VERDICT")):
                L.append(f"- 源码补丁状态: {line}")
        L.append(f"- 完整快照: `{os.path.relpath(env, out)}`")
    else:
        L.append("- NA 未跑 00_env_snapshot.sh")
    L.append("")

    # 2 显存
    L.append("## 2. 显存全量校验与 legacy P2P\n")
    r = load_json(os.path.join(out, "20_vram_p2p.json"))
    if r:
        L.append("| 卡 | 容量 GiB | 校验量 GiB | 读写带宽 GB/s | 判定 |")
        L.append("|---|---|---|---|---|")
        for v in r.get("vram", []):
            rds = v.get("rounds") or [{}]
            bw = f"{rds[0].get('write_GBps','-')}/{rds[0].get('read_GBps','-')}"
            bad = sum(x.get("bad_chunks_total", 0) for x in rds)
            note = v.get("status", "NA") + (f" (坏块 {bad})" if bad else "")
            L.append(f"| GPU{v.get('device')} | {v.get('total_gib','-')} | {v.get('checked_gib','-')} "
                     f"| {bw} | {note} |")
        p = r.get("p2p", {})
        if "legacy_enable_ok" in p:
            L.append(f"\n- legacy cudaDeviceEnablePeerAccess: {p['legacy_enable_ok']}/{p['legacy_total_pairs']} "
                     f"（不满不等于不可用，需看 nccl Transport 判定）")
            mat = p.get("bandwidth_GBps") or {}
            if mat:
                vals = [v for v in mat.values() if isinstance(v, (int, float))]
                if vals:
                    L.append(f"- legacy P2P 峰值 {max(vals):.1f} GB/s，均值 {sum(vals)/len(vals):.1f} GB/s")
    else:
        L.append("- NA 未跑 20_vram_p2p_check.py")
    L.append("")

    # 3 互连分层
    L.append("## 3. 卡间互连分层（topo 类型 vs 实测带宽）\n")
    fab = load_json(os.path.join(out, "fabric", "30_fabric.json"))
    if fab and fab.get("layers"):
        L.append("| 连接类型 | 对数 | 单向均值 GB/s | 单向最低 GB/s | 双向均值 GB/s |")
        L.append("|---|---|---|---|---|")
        for t, b in sorted(fab["layers"].items()):
            L.append(f"| {t} | {b['pairs']} | {b['uni_avg_GBps']} | {b['uni_min_GBps']} | {b['bi_avg_GBps']} |")
        if any(t in ("SYS", "PHB") for t in fab["layers"]):
            L.append("\n- 存在 SYS/PHB 等跨根端口层级，跨卡 all-reduce 会被最慢的一跳拖住，"
                     "压测里要单独记录该层对的带宽")
    else:
        L.append("- NA 未跑 30_fabric_matrix.sh（或工具未安装）")
    L.append("")

    # 4 nccl
    L.append("## 4. nccl-tests 分组结果\n")
    c = os.path.join(out, "nccl", "40_nccl.csv")
    if os.path.exists(c):
        rows = list(csv.DictReader(open(c)))
        best = {}
        for x in rows:
            try:
                v = float(x["busbw_GBps"])
            except (KeyError, ValueError):
                continue
            k = (x["op"], x["busid"])
            best[k] = max(best.get(k, 0.0), v)
        L.append("| 集合通信 | 卡集合 | 峰值 busbw GB/s |")
        L.append("|---|---|---|")
        for (op, busid), v in sorted(best.items()):
            L.append(f"| {op} | {busid} | {v:.1f} |")
        L.append("\n- Transport 判定见 `nccl/nccl.txt` 的 via P2P / via SHM 计数，"
                 "全 SHM 即 P2P 未生效")
    else:
        L.append("- NA 未跑 40_nccl_group.sh")
    L.append("")

    # 5 服务级
    L.append("## 5. 服务级并发阶梯\n")
    files = sorted(glob.glob(os.path.join(out, "50_serve_*.json")))
    if files:
        for fp in files:
            d = load_json(fp, {})
            L.append(f"### {os.path.basename(fp)}"
                     f"{'（输入长度精确）' if d.get('exact_lengths') else '（输入长度近似）'}\n")
            L.append("| 并发 | 成功/失败 | req/s | 输出 tok/s | 总 tok/s | TTFT p90 ms | TPOT ms | 单流 tok/s |")
            L.append("|---|---|---|---|---|---|---|---|")
            for lv in d.get("levels", []):
                L.append(f"| {lv['concurrency']} | {lv['success']}/{lv['failed']} | {lv['req_per_s']} "
                         f"| {lv['output_tok_per_s']} | {lv['total_tok_per_s']} | {lv['ttft_ms_p90']} "
                         f"| {lv['tpot_ms_mean']} | {lv['single_stream_tok_per_s']} |")
            lvs = [x for x in d.get("levels", []) if x.get("output_tok_per_s")]
            if lvs:
                peak = max(lvs, key=lambda x: x["output_tok_per_s"])
                L.append(f"\n- 输出吞吐峰值 {peak['output_tok_per_s']} tok/s @ 并发 {peak['concurrency']}；"
                         f"总输出吞吐需结合卡数 {os.environ.get('GPU_COUNT', 'NA')} 计算每卡值")
            failed = [x for x in d.get("levels", []) if x.get("failed")]
            if failed:
                L.append(f"- WARN 有并发档出现失败: "
                         f"{[(x['concurrency'], x['failed'], x.get('errors')) for x in failed]}")
            L.append("")
    else:
        L.append("- NA 未跑 50_serve_bench.py（需要服务已启动）")
    L.append("")

    # 6 稳定性
    L.append("## 6. 稳定性\n")
    soak = os.path.join(out, "soak", "soak.txt")
    if os.path.exists(soak):
        txt = open(soak, errors="ignore").read()
        tail = txt[-3000:]
        L.append("```\n" + tail.strip() + "\n```")
    else:
        L.append("- NA 未跑 60_soak.sh")
    L.append("")

    # 7 判据清单
    L.append("## 7. 验收判据（结论需客户确认口径后签字）\n")
    L.append("| 项 | 判据 | 本次结果 |")
    L.append("|---|---|---|")
    vram_ok = all(v.get("status") == "PASS" for v in (r or {}).get("vram", [])) if r else None
    L.append(f"| 显存全量校验 | 所有可见卡 PASS，高地址段无坏块 | {'PASS' if vram_ok else ('FAIL' if r else 'NA')} |")
    L.append("| P2P/Transport | nccl Transport 全为 P2P，无 SHM 回退 | NA |")
    L.append("| 跨组带宽 | 跨根端口对不低于同交换芯片组的 70% | NA |")
    L.append("| 服务吞吐 | 输出吞吐峰值与约定同口径基线对比达标 | NA |")
    L.append("| 单流交互 | TPOT 与约定基线同量级或更优 | NA |")
    L.append("| 长上下文 | 64K/128K/256K 无 OOM、无超时、TTFT 可接受 | NA |")
    L.append("| 稳定性 | 24h 混合负载零失败、无掉卡、显存无增长 | NA |")
    L.append("")

    path = os.path.join(out, "REPORT.md")
    with open(path, "w") as f:
        f.write("\n".join(L))
    print(f"报告已生成: {path}")


if __name__ == "__main__":
    main()
