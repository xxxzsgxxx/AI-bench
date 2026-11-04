#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
pdt-plot.py — PDT-bench 结果汇总: 6+1 图 + 3 CSV + REPORT.md (+ 基线对比 / SLA 节)
由 qb-plot.py (2026-09-17) ← gradient_plot.py (2026-09-04) 演进而来:
  - 原 6 张图完整保留 (prefill×2 / decode×2 / throughput 四宫格 / decode 容量四宫格)
  - 悬崖检测 detect_cliffs: 相邻并发档跌幅>15% 且后续回升 ≥90% 前值
    (区分"悬崖"与"饱和": 饱和=跌后不回, 悬崖=跌后又爬回)
  - 3 个 summary CSV 合并重扫生成: 增量补测(自适应细化档)后重跑本脚本即可
    得到含全部档位的完整 CSV/图/报告 —— 兼容旧 quickbench/gradient_bench 结果目录
  - REPORT.md: 服务配置快照 + 关键表 + 拐点/悬崖结论 + SLA 内峰值节 + 基线对比表
    + §七 全矩阵明细 (prefill/decode/throughput 逐场景全档位)
  - --compare <旧结果目录>: 与旧轮逐点对齐对比
  - v3.0: throughput 多场景感知 —— 目录命名 throughput/in<in>_out<out>_c<conc>
    (旧格式 c<conc> 语义等同 in512/out128), 报告/CSV/图/对比全部按场景 (in_len,out_len)
    分桶, 绝不混桶; 旧单场景结果目录行为保持不变

用法:
  python3 pdt-plot.py <results_dir> [--title "..."]
  python3 pdt-plot.py <results_dir> --title "..." --compare <旧目录> --compare-label v2
  python3 pdt-plot.py <旧结果目录>              # 旧 quickbench 结果可直接重出报告
"""
import argparse
import csv
import datetime
import glob
import json
import os
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# ============================= 参数 =============================
ap = argparse.ArgumentParser()
ap.add_argument("base", help="结果目录(含 prefill/decode/throughput 子目录)")
ap.add_argument("--title", default="", help="图表标题前缀(服务标识)")
ap.add_argument("--compare", default="", help="基线结果目录(可选)")
ap.add_argument("--compare-label", default="baseline", help="基线标签")
ap.add_argument("--monitor-tsv", default="", help="运行期 KV/显存监控采样 TSV(制表符分隔, 表头: ts/done/current_item/kv_perc/running/waiting/fb_free_min_mb); 提供后附加「八、运行期监控」节")
args = ap.parse_args()

BASE = os.path.abspath(args.base)
TITLE = args.title or os.path.basename(BASE)
CHART_DIR = os.path.join(BASE, "charts")
os.makedirs(CHART_DIR, exist_ok=True)

# ============================= 结果加载 =============================
def load_results(base):
    """walk <base>/<group>/.../benchmark_summary.json → {'group/name': dict}"""
    results = {}
    for group in ("prefill", "decode", "throughput"):
        gdir = os.path.join(base, group)
        if not os.path.isdir(gdir):
            continue
        for p in glob.glob(os.path.join(gdir, "**", "benchmark_summary.json"), recursive=True):
            rel = os.path.relpath(p, base)
            name = rel.split(os.sep)[1]  # e.g. p8192_c24 / d2048_c16 / c64
            try:
                with open(p) as f:
                    results[f"{group}/{name}"] = json.load(f)
            except Exception as e:
                print(f"警告: 解析失败 {p}: {e}")
    return results

def g(d, *keys):
    """首个存在且为数值的字段; 无则 None; d 为 None(某轮缺该档)时安全返回 None"""
    if not isinstance(d, dict):
        return None
    for k in keys:
        v = d.get(k)
        if isinstance(v, (int, float)) and v is not None:
            return float(v)
    return None

def natkey(s):
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]

def _len_note(keys):
    """prefill/pxxx_cN 的 key 列表 → 「长度 X (N 档)」摘要"""
    _lens = sorted({int(re.split(r"(\d+)", k)[1]) for k in keys if re.split(r"(\d+)", k)[1]})
    return "长度 " + "/".join(str(x) for x in _lens) + f"（共 {len(keys)} 项）"

def cache_hit_spread(path):
    """从监控采样(9 列, 含 prompt_tokens 累加计数器)算逐档 prefix cache 命中率跨度。

    返回 (跨度, 有数据的档位数); 无缓存列/数据不足/文件不可读 → None。
    用途: §四 判读拐点悬崖前提示"并发维度的坠落可能由缓存波动造成"。
    """
    if not path or not os.path.isfile(path):
        return None
    agg, prev = {}, None
    try:
        with open(path) as f:
            next(f, None)  # 表头
            for ln in f:
                p = ln.rstrip("\n").split("\t")
                if len(p) < 9:
                    continue
                item = p[2]
                if not item or item == "NA":
                    continue
                try:
                    t, c = float(p[7]), float(p[8])
                except ValueError:
                    continue
                if prev and prev[0] == item:
                    dt, dc = t - prev[1], c - prev[2]
                    if dt > 0 and dc >= 0:  # 计数器单调才计入(引擎重启会归零)
                        a = agg.setdefault(item, [0.0, 0.0])
                        a[0] += dt
                        a[1] += dc
                prev = (item, t, c)
    except OSError:
        return None
    hrs = [v[1] / v[0] for v in agg.values() if v[0] > 0]
    if len(hrs) < 2:
        return None
    return (max(hrs) - min(hrs), len(hrs))
# ============================= throughput 场景解析 =============================
# 场景 key = (in_len, out_len); 新目录命名 throughput/in<in>_out<out>_c<conc>,
# 旧命名 c<conc> 语义等同默认场景 (512,128)。不同场景绝不混桶(否则拐点/悬崖误判)。
TP_DEFAULT_SCN = (512, 128)

def parse_tp_name(name):
    """throughput 子目录名 → ((in_len, out_len), conc); 未知形态返回 None"""
    m = re.match(r"^in(\d+)_out(\d+)_c(\d+)$", name)
    if m:
        return (int(m.group(1)), int(m.group(2))), int(m.group(3))
    m = re.match(r"^c(\d+)$", name)
    if m:
        return TP_DEFAULT_SCN, int(m.group(1))
    return None

def scn_label(scn):
    """显示格式: in10240/out256"""
    return f"in{scn[0]}/out{scn[1]}"

def scn_tag(scn):
    """文件/CSV 标签: in10240_out256"""
    return f"in{scn[0]}_out{scn[1]}"

def tp_results(src=None):
    """{(in,out): {conc: dict}} — throughput 组按场景分桶 (默认主结果集)"""
    d = {}
    for k, v in (src if src is not None else results).items():
        if not k.startswith("throughput/"):
            continue
        p = parse_tp_name(k.split("/", 1)[1])
        if p is None:
            continue
        scn, par = p
        d.setdefault(scn, {})[par] = v
    return d

results = load_results(BASE)
if not results:
    print(f"错误: {BASE} 下未找到任何 benchmark_summary.json")
    sys.exit(1)
old_results = load_results(args.compare) if args.compare else {}

# ============================= meta / server_info =============================
meta = {}
meta_file = os.path.join(BASE, "meta", "run_meta.txt")
if os.path.isfile(meta_file):
    for line in open(meta_file):
        if ":" in line:
            k, _, v = line.partition(":")
            meta[k.strip()] = v.strip()

server_info = {}
si_file = os.path.join(BASE, "meta", "server_info.json")
if os.path.isfile(si_file):
    try:
        server_info = json.load(open(si_file))
    except Exception:
        pass

# vLLM 的 /v1/models 形态 {object:list, data:[{id,root,max_model_len,...}]} 不含服务参数,
# 归一化出可用字段; TP/seqs 等真实口径由 meta/serve_cfg.txt (profile 的 SERVE_CFG) 补齐
si_models = {}
if isinstance(server_info, dict) and isinstance(server_info.get("data"), list) and server_info["data"]:
    _m0 = server_info["data"][0] or {}
    si_models = {k: _m0.get(k) for k in ("id", "root", "max_model_len", "owned_by") if _m0.get(k)}

serve_cfg = []
sf_file = os.path.join(BASE, "meta", "serve_cfg.txt")
if os.path.isfile(sf_file):
    for _line in open(sf_file, encoding="utf-8", errors="replace"):
        _line = _line.strip()
        if not _line or _line.startswith("#"):
            continue
        _k, _, _v = _line.replace("=", ":", 1).partition(":")
        if _k.strip():
            serve_cfg.append((_k.strip(), _v.strip()))

# ---- throughput 场景分桶(依赖 results + meta) ----
TP = tp_results()
TP_SCNS = sorted(TP)
# 主场景: 优先取 meta throughput_scn 列表中的首个命中, 否则默认 (512,128), 否则首个场景
_main_scn = None
_mscn = meta.get("throughput_scn", "")
for _s in TP_SCNS:
    if f"{_s[0]}:{_s[1]}" in _mscn.split():
        _main_scn = _s
        break
if _main_scn is None:
    _main_scn = TP_DEFAULT_SCN if TP_DEFAULT_SCN in TP else (TP_SCNS[0] if TP_SCNS else TP_DEFAULT_SCN)
MAIN_SCN = _main_scn

SI_KEYS = [
    ("model_path", "模型路径"),
    ("tp_size", "TP 并行"),
    ("context_length", "上下文长度"),
    ("max_running_requests", "最大并发请求"),
    ("chunked_prefill_size", "chunked prefill"),
    ("max_prefill_tokens", "max prefill tokens"),
    ("cuda_graph_max_bs_decode", "CUDA Graph 解码上限"),
    ("speculative_algorithm", "投机算法"),
    ("speculative_num_steps", "spec steps"),
    ("speculative_eagle_topk", "spec topk"),
    ("speculative_num_draft_tokens", "spec draft tokens"),
    ("attention_backend", "注意力后端"),
    ("kv_cache_dtype", "KV cache 精度"),
    ("mem_fraction_static", "显存占比"),
]

def cfg_line():
    """图表副标题: 服务关键配置一行 (优先 serve_cfg 人工核验快照)"""
    cfgd = dict(serve_cfg)
    parts = []
    if cfgd.get("tensor_parallel_size"):
        parts.append("TP%s" % cfgd["tensor_parallel_size"].split()[0])
    if cfgd.get("max_num_seqs"):
        parts.append("seqs%s" % cfgd["max_num_seqs"].split()[0])
    if cfgd.get("max_num_batched_tokens"):
        parts.append("batched%s" % cfgd["max_num_batched_tokens"].split()[0])
    if not server_info and not parts:
        return ""
    if server_info.get("context_length"):
        parts.append(f"ctx={server_info['context_length']}")
    if server_info.get("cuda_graph_max_bs_decode"):
        parts.append(f"graph≤{server_info['cuda_graph_max_bs_decode']}")
    if server_info.get("max_running_requests"):
        parts.append(f"maxrun={server_info['max_running_requests']}")
    if server_info.get("speculative_algorithm"):
        parts.append("EAGLE(%s,%s,%s)" % (
            server_info.get("speculative_num_steps", "?"),
            server_info.get("speculative_eagle_topk", "?"),
            server_info.get("speculative_num_draft_tokens", "?")))
    return "  ".join(parts)

SUB = cfg_line()

# ============================= 检测函数 =============================
def detect_knee(xs, ys):
    """拐点: 相对峰值增量衰减到 <30% (沿用 gradient_plot 逻辑)"""
    pts = sorted((x, y) for x, y in zip(xs, ys) if y is not None and y > 0)
    if len(pts) < 3:
        return None, None
    peak = max(p[1] for p in pts)
    for i in range(1, len(pts)):
        if pts[i][1] >= peak * 0.999:
            return pts[i][0], peak
        gain = pts[i][1] - pts[i - 1][1]
        if pts[i][1] > 0.55 * peak and gain < 0.3 * peak:
            return pts[i][0], pts[i][1]
    return pts[-1][0], pts[-1][1]

def detect_cliffs(xs, ys, drop=0.15, recover=0.90):
    """悬崖: 相邻并发档吞吐跌幅>drop 且之后某档回升到 ≥ 前值*recover。
    返回 [(c_from, c_to, drop_pct, recovered_to)]。
    跌后不回 = 饱和(不算悬崖); 跌后爬回 = 悬崖(典型如超 CUDA Graph 上限退坡再批量化回稳)。"""
    pts = sorted((x, y) for x, y in zip(xs, ys) if y is not None and y > 0)
    cliffs = []
    for i in range(1, len(pts) - 1):
        c0, y0 = pts[i - 1]
        c1, y1 = pts[i]
        if y0 <= 0 or y1 >= y0 * (1 - drop):
            continue
        rec = next(((c2, y2) for c2, y2 in pts[i + 1:] if y2 >= y0 * recover), None)
        if rec:
            cliffs.append((c0, c1, (y0 - y1) / y0 * 100.0, rec[0]))
    return cliffs

# ============================= 数据视图 =============================
def collect(group, len_prefix, lens=None, conc=None):
    """返回 [(len_or_0, conc, v)]; throughput 组返回 [(场景元组, conc, v)]"""
    rows = []
    for k in sorted(results, key=natkey):
        if not k.startswith(group + "/"):
            continue
        name = k.split("/", 1)[1]
        par = results[k].get("Concurrency")
        if par is None:
            m = re.search(r"_c(\d+)$", name)
            par = int(m.group(1)) if m else 1
        if group == "throughput":
            p = parse_tp_name(name)
            if p is None:
                continue
            ln, par = p
        else:
            m = re.match(len_prefix + r"(\d+)_", name)
            if not m:
                continue
            ln = int(m.group(1))
        if conc is not None and int(par) != conc:
            continue
        if lens is not None and ln not in lens:
            continue
        rows.append((ln, int(par), results[k]))
    return rows

def per_len_series(group, len_prefix, ykey):
    """{len: ([conc...], [y...])}"""
    d = {}
    for ln, par, v in collect(group, len_prefix):
        d.setdefault(ln, []).append((par, g(v, *ykey)))
    out = {}
    for ln in d:
        pts = sorted((p, y) for p, y in d[ln] if y is not None)
        if pts:
            out[ln] = ([p for p, _ in pts], [y for _, y in pts])
    return out

def per_tp_series(scn, ykey):
    """场景 scn 的吞吐曲线 ([conc...], [y...])"""
    pts = sorted((p, g(v, *ykey)) for p, v in TP.get(scn, {}).items() if g(v, *ykey) is not None)
    return ([p for p, _ in pts], [y for _, y in pts])

def tp_series(ykey):
    """主场景曲线 (兼容旧名; 单场景目录与旧行为完全一致)"""
    return per_tp_series(MAIN_SCN, ykey)

def tp_table_rows(scn):
    """场景 scn 的表格行 [(conc, tottp, outtp, ttft, tpot, lat, reqtp)], OutTP 主键"""
    return [(c, g(v, *TOTTP), g(v, *OUTTP), g(v, *TTFT), g(v, *TPOT), g(v, *LAT), g(v, *REQTP))
            for c, v in sorted(TP.get(scn, {}).items())]

TTFT = ("TTFT (ms)",)
TPOT = ("TPOT (ms)",)
ITL = ("ITL (ms)", "Mean ITL (ms)")
OUTTP = ("Output Throughput (tok/s)",)
TOTTP = ("Total Throughput (tok/s)",)
REQTP = ("Req Throughput (req/s)",)
LAT = ("Avg Latency (s)", "Mean Latency (s)")
DUR = ("Test Duration (s)",)
AVGOUT = ("Avg Output Tokens",)
DTI = ("Decoded Tok/Iter",)
ACC = ("Spec. Accept Rate",)

pf_conc = per_len_series("prefill", "p", TTFT)          # len → TTFT 曲线
pf_conc_tp = per_len_series("prefill", "p", TOTTP)      # len → 总吞吐曲线
dc_conc = per_len_series("decode", "d", OUTTP)          # len → OutTP 曲线
dc_conc_tpot = per_len_series("decode", "d", TPOT)
dc_conc_ttft = per_len_series("decode", "d", TTFT)
tp_x, tp_out = tp_series(OUTTP)
# 各指标独立取 x 序列(部分指标缺失时长度可能不同, 四宫格/表格各自对齐, 防维度错位)
tp_tot_x, tp_tot = tp_series(TOTTP)
tp_ttft_x, tp_ttft = tp_series(TTFT)
tp_tpot_x, tp_tpot = tp_series(TPOT)
tp_lat_x, tp_lat = tp_series(LAT)
tp_req_x, tp_req = tp_series(REQTP)
# 按并发查表(表格行对齐用)
_tp_tot_d = dict(zip(tp_tot_x, tp_tot))
_tp_ttft_d = dict(zip(tp_ttft_x, tp_ttft))
_tp_tpot_d = dict(zip(tp_tpot_x, tp_tpot))
_tp_lat_d = dict(zip(tp_lat_x, tp_lat))
_tp_req_d = dict(zip(tp_req_x, tp_req))

pf_base = [(ln, v) for ln, p, v in collect("prefill", "p", conc=1)]
dc_base = [(ln, v) for ln, p, v in collect("decode", "d", conc=1)]

COLORS = ["b", "g", "r", "m", "c", "orange"]

def style_axis(ax, xticks):
    ax.set_xscale("log", base=2)
    if xticks:
        ax.set_xticks(xticks)
        ax.set_xticklabels([str(t) for t in xticks])
    ax.grid(True, alpha=0.3)

def suptitle(fig, main):
    fig.suptitle(f"{TITLE} {main}", fontsize=13, fontweight="bold")
    if SUB:
        fig.text(0.5, 0.915, SUB, ha="center", fontsize=9, color="dimgray")

ALL_CONC = sorted({p for _, p, _ in collect("throughput", "")} |
                  {p for _, p, _ in collect("decode", "d")} |
                  {p for _, p, _ in collect("prefill", "p")})

# ============================= 图1: prefill 长度基线(c=1) =============================
if pf_base:
    lengths = [d[0] for d in pf_base]
    ttfts = [g(d[1], *TTFT) for d in pf_base]
    total_tp = [g(d[1], *TOTTP) for d in pf_base]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    suptitle(fig, "Prefill Performance (parallel=1, max_tokens=2)")
    ax1.plot(lengths, ttfts, "bo-", markersize=8, linewidth=2)
    ax1.set_xlabel("Input Prompt Length (tokens)"); ax1.set_ylabel("TTFT (ms)")
    ax1.set_title("TTFT vs Input Length")
    style_axis(ax1, lengths)
    for x, y in zip(lengths, ttfts):
        if y is not None:
            ax1.annotate(f"{y:.0f}", (x, y), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=8)
    ax2.plot(lengths, total_tp, "rs-", markersize=8, linewidth=2)
    ax2.set_xlabel("Input Prompt Length (tokens)"); ax2.set_ylabel("Total Throughput (tok/s)")
    ax2.set_title("Total Throughput vs Input Length")
    style_axis(ax2, lengths)
    for x, y in zip(lengths, total_tp):
        if y is not None:
            ax2.annotate(f"{y:.0f}", (x, y), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "prefill_benchmark.png"), dpi=150, bbox_inches="tight")
    plt.close(); print("Saved charts/prefill_benchmark.png")

# ============================= 图1b: prefill TTFT vs 并发 =============================
if pf_conc:
    fig, ax = plt.subplots(figsize=(11, 6))
    suptitle(fig, "Prefill TTFT vs Concurrency (fixed output=2)")
    for i, tok in enumerate(sorted(pf_conc)):
        xs, ys = pf_conc[tok]
        c = COLORS[i % len(COLORS)]
        ax.plot(xs, ys, "o-", color=c, markersize=6, linewidth=2, label=f"input={tok}")
        knee, _ = detect_knee(xs, ys)
        if knee is not None and knee in xs:
            ax.axvline(knee, color=c, linestyle="--", alpha=0.4)
            ax.annotate(f"knee@{knee}", (knee, ys[xs.index(knee)]), textcoords="offset points",
                        xytext=(5, -18), fontsize=9, color=c)
    ax.set_xlabel("Concurrency"); ax.set_ylabel("TTFT (ms)")
    ax.set_title("TTFT vs Concurrency (by input length)")
    style_axis(ax, ALL_CONC)
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "prefill_conc_benchmark.png"), dpi=150, bbox_inches="tight")
    plt.close(); print("Saved charts/prefill_conc_benchmark.png")

# ============================= 图2: decode 长度基线(c=1) =============================
if dc_base:
    lengths = [d[0] for d in dc_base]
    tpots = [g(d[1], *TPOT) for d in dc_base]
    otps = [g(d[1], *OUTTP) for d in dc_base]
    ttfts = [g(d[1], *TTFT) for d in dc_base]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    suptitle(fig, "Decode Benchmark (parallel=1, prompt=32)")
    ax1.plot(lengths, tpots, "go-", markersize=8, linewidth=2, label="TPOT")
    ax1.set_xlabel("Output Length (tokens)"); ax1.set_ylabel("TPOT (ms)")
    ax1.set_title("TPOT vs Output Length")
    style_axis(ax1, lengths)
    for x, y in zip(lengths, tpots):
        if y is not None:
            ax1.annotate(f"{y:.0f}", (x, y), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=8)
    ax2.plot(lengths, otps, "ms-", markersize=8, linewidth=2, label="Output Throughput")
    ax2.set_xlabel("Output Length (tokens)"); ax2.set_ylabel("Output Throughput (tok/s)")
    ax2.set_title("Output Throughput vs Output Length")
    style_axis(ax2, lengths)
    for x, y in zip(lengths, otps):
        if y is not None:
            ax2.annotate(f"{y:.0f}", (x, y), textcoords="offset points", xytext=(0, 10), ha="center", fontsize=8)
    ax2b = ax2.twinx()
    ax2b.plot(lengths, ttfts, "c^--", markersize=6, linewidth=1.5, alpha=0.7, label="TTFT")
    ax2b.set_ylabel("TTFT (ms)", color="c")
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "decode_benchmark.png"), dpi=150, bbox_inches="tight")
    plt.close(); print("Saved charts/decode_benchmark.png")

# ============================= 图2b: decode OutTP vs 并发 =============================
if dc_conc:
    fig, ax = plt.subplots(figsize=(11, 6))
    suptitle(fig, "Decode Output Throughput vs Concurrency (prompt=32)")
    for i, dlen in enumerate(sorted(dc_conc)):
        xs, ys = dc_conc[dlen]
        c = COLORS[i % len(COLORS)]
        ax.plot(xs, ys, "o-", color=c, markersize=6, linewidth=2, label=f"output={dlen}")
        knee, kv = detect_knee(xs, ys)
        if knee is not None and knee in xs:
            ax.axvline(knee, color=c, linestyle="--", alpha=0.4)
            ax.annotate(f"peak≈{kv:.0f}@c{knee}", (knee, kv), textcoords="offset points",
                        xytext=(5, 8), fontsize=9, color=c)
    ax.set_xlabel("Concurrency"); ax.set_ylabel("Output Throughput (tok/s)")
    ax.set_title("Output Throughput vs Concurrency (by output length)")
    style_axis(ax, ALL_CONC)
    ax.legend(); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "decode_conc_benchmark.png"), dpi=150, bbox_inches="tight")
    plt.close(); print("Saved charts/decode_conc_benchmark.png")

# ============================= 图3: throughput 四宫格 (主场景) =============================
if tp_x:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    suptitle(fig, "Throughput Benchmark (%s)" % scn_label(MAIN_SCN))
    panels = [
        (tp_x, tp_out, "Output Throughput (tok/s)", "Output Throughput vs Concurrency", "o-"),
        (tp_tot_x, tp_tot, "Total Throughput (tok/s)", "Total Throughput vs Concurrency", "s-"),
        (tp_ttft_x, tp_ttft, "TTFT (ms)", "TTFT vs Concurrency", "^-"),
        (tp_tpot_x, tp_tpot, "TPOT (ms)", "TPOT vs Concurrency", "v-"),
    ]
    for ax, (xs, ys, ylab, ttl, mk) in zip(axes.flat, panels):
        ax.plot(xs, ys, mk, color="b", markersize=7, linewidth=2)
        ax.set_xlabel("Concurrency"); ax.set_ylabel(ylab); ax.set_title(ttl)
        style_axis(ax, ALL_CONC)
        for x, y in zip(xs, ys):
            if y is not None:
                ax.annotate(f"{y:.0f}", (x, y), textcoords="offset points", xytext=(0, 8), ha="center", fontsize=7)
        if ylab.startswith("Output"):
            for cf, ct, dp, _ in detect_cliffs(xs, ys):
                ax.axvline(ct, color="red", linestyle=":", alpha=0.7, linewidth=2)
                ax.annotate(f"cliff c{cf}→c{ct}\n-{dp:.0f}%", (ct, max(ys) * 0.92),
                            fontsize=9, color="red", ha="right")
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "throughput_benchmark.png"), dpi=150, bbox_inches="tight")
    plt.close(); print("Saved charts/throughput_benchmark.png")

# ============================= 图3b(新): 多场景 OutTP vs 并发 对比 =============================
if len(TP_SCNS) > 1:
    fig, ax = plt.subplots(figsize=(11, 6))
    suptitle(fig, "Throughput Scenarios (OutTP vs Concurrency)")
    _scn_colors = ["b", "g", "r", "m", "c", "orange", "purple", "brown", "olive", "teal"]
    for i, scn in enumerate(TP_SCNS):
        xs, ys = per_tp_series(scn, OUTTP)
        if not xs:
            continue
        c = _scn_colors[i % len(_scn_colors)]
        ax.plot(xs, ys, "o-", color=c, markersize=6, linewidth=2, label=scn_label(scn))
        knee, kv = detect_knee(xs, ys)
        if knee is not None and knee in xs:
            ax.axvline(knee, color=c, linestyle="--", alpha=0.35)
            ax.annotate(f"{scn_label(scn)} peak≈{kv:.0f}@c{knee}", (knee, kv), textcoords="offset points",
                        xytext=(5, 8), fontsize=8, color=c)
    ax.set_xlabel("Concurrency"); ax.set_ylabel("Output Throughput (tok/s)")
    ax.set_title("OutTP vs Concurrency (by scenario)")
    style_axis(ax, ALL_CONC)
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "throughput_scenarios.png"), dpi=150, bbox_inches="tight")
    plt.close(); print("Saved charts/throughput_scenarios.png")

# ============================= 图4(新): decode 容量四宫格 =============================
if dc_conc:
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    suptitle(fig, "Decode Capacity vs Concurrency (prompt=32)")
    dlens = sorted(dc_conc)
    # (0,0) 总解码吞吐 + 悬崖标注
    ax = axes[0][0]
    for i, dlen in enumerate(dlens):
        xs, ys = dc_conc[dlen]
        c = COLORS[i % len(COLORS)]
        ax.plot(xs, ys, "o-", color=c, markersize=6, linewidth=2, label=f"out={dlen}")
        for cf, ct, dp, _ in detect_cliffs(xs, ys):
            ax.axvline(ct, color=c, linestyle=":", alpha=0.7, linewidth=2)
            ax.annotate(f"cliff c{cf}→c{ct} -{dp:.0f}%", (ct, max(ys) * 0.55),
                        fontsize=8, color=c, ha="right", rotation=90)
    ax.set_xlabel("Concurrency"); ax.set_ylabel("Output Throughput (tok/s)")
    ax.set_title("Aggregate Decode Throughput (dotted = cliff)")
    style_axis(ax, ALL_CONC); ax.legend(fontsize=8)
    # (0,1) 每流吞吐
    ax = axes[0][1]
    for i, dlen in enumerate(dlens):
        xs, ys = dc_conc[dlen]
        ax.plot(xs, [y / x for x, y in zip(xs, ys)], "o-",
                color=COLORS[i % len(COLORS)], markersize=6, linewidth=2, label=f"out={dlen}")
    ax.set_xlabel("Concurrency"); ax.set_ylabel("Per-Stream Throughput (tok/s)")
    ax.set_title("Per-Stream Throughput (=total/conc)")
    style_axis(ax, ALL_CONC); ax.legend(fontsize=8)
    # (1,0) TPOT
    ax = axes[1][0]
    for i, dlen in enumerate(dlens):
        xs, ys = dc_conc_tpot.get(dlen, ([], []))
        if xs:
            ax.plot(xs, ys, "o-", color=COLORS[i % len(COLORS)], markersize=6, linewidth=2, label=f"out={dlen}")
    ax.set_xlabel("Concurrency"); ax.set_ylabel("TPOT (ms)")
    ax.set_title("TPOT vs Concurrency")
    style_axis(ax, ALL_CONC); ax.legend(fontsize=8)
    # (1,1) TTFT
    ax = axes[1][1]
    for i, dlen in enumerate(dlens):
        xs, ys = dc_conc_ttft.get(dlen, ([], []))
        if xs:
            ax.plot(xs, ys, "o-", color=COLORS[i % len(COLORS)], markersize=6, linewidth=2, label=f"out={dlen}")
    ax.set_xlabel("Concurrency"); ax.set_ylabel("TTFT (ms)")
    ax.set_title("TTFT vs Concurrency")
    style_axis(ax, ALL_CONC); ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(os.path.join(CHART_DIR, "decode_conc_capacity.png"), dpi=150, bbox_inches="tight")
    plt.close(); print("Saved charts/decode_conc_capacity.png")

# ============================= CSV 汇总 =============================
CSV_FIELDS = ["len", "conc", "dur", "nreq", "nsucc", "avgout",
              "outtp", "tottp", "reqtp", "tpot", "ttft", "itl", "dti", "acc"]
# throughput CSV 在原 14 列语义完全不变(len 恒为 0)基础上追加场景三列
TP_CSV_FIELDS = CSV_FIELDS + ["scenario", "in_len", "out_len"]

def write_csv(path, group, len_prefix):
    rows = []
    for ln, par, v in collect(group, len_prefix):
        rows.append({
            "len": ln, "conc": par,
            "dur": g(v, *DUR), "nreq": g(v, "Total Requests"),
            "nsucc": g(v, "Success Requests", "Successful Requests"), "avgout": g(v, *AVGOUT),
            "outtp": g(v, *OUTTP), "tottp": g(v, *TOTTP), "reqtp": g(v, *REQTP),
            "tpot": g(v, *TPOT), "ttft": g(v, *TTFT), "itl": g(v, *ITL),
            "dti": g(v, *DTI), "acc": g(v, *ACC),
        })
    rows.sort(key=lambda r: (r["len"], r["conc"]))
    if rows:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=CSV_FIELDS)
            w.writeheader(); w.writerows(rows)
        print(f"Saved {os.path.relpath(path, BASE)} ({len(rows)} rows)")

def write_tp_csv(path):
    """throughput CSV: len 恒为 0 (既有下游口径不变), 追加 scenario/in_len/out_len"""
    rows = []
    for scn in TP_SCNS:
        for par, v in sorted(TP[scn].items()):
            rows.append({
                "len": 0, "conc": par,
                "dur": g(v, *DUR), "nreq": g(v, "Total Requests"),
                "nsucc": g(v, "Success Requests", "Successful Requests"), "avgout": g(v, *AVGOUT),
                "outtp": g(v, *OUTTP), "tottp": g(v, *TOTTP), "reqtp": g(v, *REQTP),
                "tpot": g(v, *TPOT), "ttft": g(v, *TTFT), "itl": g(v, *ITL),
                "dti": g(v, *DTI), "acc": g(v, *ACC),
                "scenario": scn_tag(scn), "in_len": scn[0], "out_len": scn[1],
            })
    rows.sort(key=lambda r: (r["in_len"], r["out_len"], r["conc"]))
    if rows:
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=TP_CSV_FIELDS)
            w.writeheader(); w.writerows(rows)
        print(f"Saved {os.path.relpath(path, BASE)} ({len(rows)} rows, {len(TP_SCNS)} scenarios)")

write_csv(os.path.join(BASE, "prefill_summary.csv"), "prefill", "p")
write_csv(os.path.join(BASE, "decode_summary.csv"), "decode", "d")
write_tp_csv(os.path.join(BASE, "throughput_summary.csv"))

# ============================= 控制台摘要 =============================
print("\n=== PREFILL (并发=1 基线, max_tokens=2) ===")
print(f"{'Length':>8} {'TTFT(ms)':>10} {'TotalTP':>10}")
for ln, v in pf_base:
    print(f"{ln:>8} {(g(v,*TTFT) or 0):>10.1f} {(g(v,*TOTTP) or 0):>10.1f}")

print("\n=== DECODE (并发=1 基线, prompt=32) ===")
print(f"{'Length':>8} {'TPOT(ms)':>10} {'OutTP':>10} {'Acc':>8} {'DTI':>6}")
for ln, v in dc_base:
    print(f"{ln:>8} {(g(v,*TPOT) or 0):>10.2f} {(g(v,*OUTTP) or 0):>10.1f} "
          f"{(g(v,*ACC) or 0):>8.3f} {(g(v,*DTI) or 0):>6.2f}")

print("\n=== THROUGHPUT ===" + ("" if len(TP_SCNS) <= 1 else f" ({len(TP_SCNS)} 场景)"))
for scn in TP_SCNS:
    rows = tp_table_rows(scn)
    print(f"--- {scn_label(scn)} ---")
    print(f"{'Conc':>6} {'TotalTP':>10} {'OutTP':>10} {'TTFT(ms)':>10} {'TPOT(ms)':>10} {'Lat(s)':>8} {'ReqTP':>8}")
    for c, tottp, outtp, ttft, tpot, lat, reqtp in rows:
        print(f"{c:>6} {(tottp or 0):>10.1f} {(outtp or 0):>10.1f} {(ttft or 0):>10.0f} "
              f"{(tpot or 0):>10.1f} {(lat or 0):>8.2f} {(reqtp or 0):>8.2f}")

# ============================= 悬崖/拐点结论 =============================
cliff_lines = []
for scn in TP_SCNS:
    xs, ys = per_tp_series(scn, OUTTP)
    for cf, ct, dp, rt in detect_cliffs(xs, ys):
        cliff_lines.append(f"- throughput {scn_label(scn)}: **c{cf}→c{ct} 悬崖**, 跌幅 -{dp:.0f}%, 后续回升至 c{rt}")
for dlen in sorted(dc_conc):
    xs, ys = dc_conc[dlen]
    for cf, ct, dp, rt in detect_cliffs(xs, ys):
        cliff_lines.append(f"- decode out={dlen}: **c{cf}→c{ct} 悬崖**, 跌幅 -{dp:.0f}%, 后续回升至 c{rt}")

# 逐场景拐点行 (旧单场景保持原有单行格式)
tp_knee_lines = []
for scn in TP_SCNS:
    xs, ys = per_tp_series(scn, OUTTP)
    k, kv = detect_knee(xs, ys)
    if k is not None:
        tp_knee_lines.append((scn, k, kv))

# ============================= REPORT.md =============================
R = []
R.append(f"# 快速压测报告 — {TITLE}")
R.append("")
R.append(f"- 生成时间: {datetime.datetime.now().strftime('%Y-%m-%d %H:%M')}")
R.append(f"- 结果目录: `{BASE}`")
if meta:
    R.append(f"- 压测发起: {meta.get('launcher_host','?')} (profile: {meta.get('profile','?')})")
    R.append(f"- 目标服务: {meta.get('model','?')} @ {meta.get('url','?')}")
    # num_requests 在 run_meta 中与 warmup 同行(值形如 "1000   warmup: 5"), 取首段避免拼读错乱
    _nreq = str(meta.get('num_requests', '?')).split()[0] or '?'
    R.append(f"- 矩阵: 并发 [{meta.get('matrix_conc','?')}] | {_nreq} req/项 | seed={meta.get('seed','?')}")
    # 场景清单: 优先取实测数据; 无 throughput 数据时回退 meta 声明(部分渲染/试渲染也能看出计划场景)
    _scns_hdr = list(TP_SCNS) if TP_SCNS else [
        (int(a), int(b)) for a, b in re.findall(r"(\d+):(\d+)", meta.get("throughput_scn", ""))
    ]
    if _scns_hdr:
        R.append(f"- throughput 场景: [{', '.join(scn_label(s) for s in _scns_hdr)}]"
                 + (" (含旧命名 cN, 视为 in512/out128)" if any(k.startswith("throughput/c") for k in results) else "")
                 + (f" | 主场景 {scn_label(MAIN_SCN)}" if len(_scns_hdr) > 1 else ""))
    if meta.get("kv_autoconc"):
        R.append(f"- KV 自适应并发: {meta.get('kv_autoconc')}")
    if meta.get("len_stop_sla"):
        R.append(f"- 长度止损 SLA: {meta.get('len_stop_sla')}")
    # 截断点与兜底补跑: 结果目录存在截断记录, 但 §七 又出现了更长档 → 说明跑测后用
    # --no-len-stop 幂等补跑过, 报告需明示, 否则读者会困惑"截断了为何还有数据"
    _cut_file = os.path.join(BASE, "meta", "prefill_len_cut.txt")
    if os.path.isfile(_cut_file):
        try:
            _cut_len = min(int(x) for x in open(_cut_file).read().split() if x.strip().isdigit())
        except (ValueError, OSError):
            _cut_len = None
        if _cut_len is not None:
            _longer = [k for k in results
                       if k.startswith("prefill/p") and int(re.split(r"(\d+)", k)[1] or 0) > _cut_len]
            if _longer:
                R.append(f"- ⚠ 长度截断后补跑: 原截断点 {_cut_len}（其最小并发档 TTFT 越 SLA 后跳过更长档），"
                         f"但 §七 存在 {_len_note(_longer)} —— 这些档位是跑测结束后用 `--no-len-stop` "
                         f"幂等补跑的**能力记录**（TTFT 超 SLA 属预期，读数时勿与 SLA 内档位混判）")
            else:
                R.append(f"- 长度截断生效: 截断点 {_cut_len}（更长档未测）")

# SLA 参数: 优先 run_meta(pdt-bench 快照), 无快照时用默认口径并在 SLA 节头注明
def _sla_of(group):
    m = meta.get("sla_ttft_ms", "")
    mm = re.search(group + r"=(\d+)", m)
    return float(mm.group(1)) if mm else {"prefill": 15000.0, "decode": 4000.0, "throughput": 8000.0}[group]
SLA = {"prefill": _sla_of("prefill"), "decode": _sla_of("decode"), "throughput": _sla_of("throughput")}
R.append("")
R.append("## 服务配置快照")
R.append("")
R.append("| 配置项 | 值 |")
R.append("|---|---|")
_cfg_rows = []
# 人工核验的 SERVE_CFG 优先; /v1/models 与 SI_KEYS 仅补其未覆盖的项(按同义键归一)
_CFG_ALIAS = {"tensor_parallel_size": "tp_size",
              "max_model_len": "context_length",
              "max_num_seqs": "max_running_requests"}
_covered = {_CFG_ALIAS.get(k, k) for k, v in serve_cfg if v}
for k, v in serve_cfg:
    if v:
        _cfg_rows.append((k, v))
for k, zh in SI_KEYS:
    v = server_info.get(k) if isinstance(server_info, dict) else None
    if v is not None and k not in _covered:
        _cfg_rows.append((f"{zh} (`{k}`)", v))
for k, zh in (("id", "模型"), ("root", "模型路径"), ("max_model_len", "max_model_len"), ("owned_by", "引擎标识")):
    if si_models.get(k) is not None and _CFG_ALIAS.get(k, k) not in _covered:
        _cfg_rows.append((f"{zh} (`{k}`)", si_models[k]))
for k, v in _cfg_rows:
    R.append(f"| {k} | {v} |")
if not _cfg_rows:
    R.append("| (无配置快照 — profile 未设 SERVER_INFO_URL / SERVE_CFG) | |")
elif serve_cfg:
    R.append("")
    R.append("> 服务参数取自 profile 的 `SERVE_CFG`(部署时人工核验, 快照于 `meta/serve_cfg.txt`); "
             "`/v1/models` 仅能提供模型名与 `max_model_len`, 不含 TP/并发上限等口径。")
R.append("")
R.append("## 一、Prefill 表现 (并发=1, max_tokens=2)")
R.append("")
R.append("| 输入长度 | TTFT (ms) | 总吞吐 (tok/s) |")
R.append("|---:|---:|---:|")
for ln, v in pf_base:
    R.append(f"| {ln} | {(g(v,*TTFT) or 0):.1f} | {(g(v,*TOTTP) or 0):.0f} |")
R.append("")
R.append("## 二、Decode 表现 (并发=1, prompt=32)")
R.append("")
R.append("| 输出长度 | TPOT (ms) | OutTP (tok/s) | 接受率 | Decoded Tok/Iter |")
R.append("|---:|---:|---:|---:|---:|")
for ln, v in dc_base:
    R.append(f"| {ln} | {(g(v,*TPOT) or 0):.1f} | {(g(v,*OUTTP) or 0):.0f} | "
             f"{(g(v,*ACC) or 0):.3f} | {(g(v,*DTI) or 0):.2f} |")
R.append("")
R.append("### 各输出长度容量 (并发扫描峰值)")
R.append("")
R.append("| 输出长度 | 峰值 OutTP (tok/s) | 峰值并发 |")
R.append("|---:|---:|---:|")
for dlen in sorted(dc_conc):
    xs, ys = dc_conc[dlen]
    if ys:
        mi = max(range(len(ys)), key=lambda i: ys[i])
        R.append(f"| {dlen} | {ys[mi]:.0f} | {xs[mi]} |")
R.append("")
R.append("## 三、Throughput 全表" + (f" ({scn_label(MAIN_SCN)})" if len(TP_SCNS) == 1 else " (逐场景)"))
R.append("")
for scn in TP_SCNS:
    if len(TP_SCNS) > 1:
        R.append(f"### 场景 {scn_label(scn)} (输入 {scn[0]} tok / 输出 {scn[1]} tok)")
        R.append("")
    R.append("| 并发 | TotalTP | OutTP | TTFT (ms) | TPOT (ms) | Latency (s) | ReqTP |")
    R.append("|---:|---:|---:|---:|---:|---:|---:|")
    for c, tottp, outtp, ttft, tpot, lat, reqtp in tp_table_rows(scn):
        R.append(f"| {c} | {(tottp or 0):.0f} | {(outtp or 0):.0f} | {(ttft or 0):.0f} | "
                 f"{(tpot or 0):.1f} | {(lat or 0):.2f} | {(reqtp or 0):.2f} |")
    R.append("")
R.append("## 四、拐点与悬崖")
R.append("")
# 缓存口径前置提示: 逐档命中率跨度大时, 并发维度的坠落/回升可能由缓存波动造成
_chs = cache_hit_spread(args.monitor_tsv)
if _chs and _chs[0] >= 0.25:
    R.append(f"- ⚠ **缓存口径提示**: 本轮逐档 prefix cache 命中率跨度 **{_chs[0]:.0%}**"
             f"（{_chs[1]} 档有数据）。并发维度上的吞吐坠落/回升（含下方被判定的悬崖）"
             f"**可能部分由缓存命中率波动造成，而非服务能力变化**——"
             f"判读拐点前请先看 §八 的「折算真实 prefill」列。")
    R.append("")
# throughput 拐点: 逐场景一行 (旧单场景保持原有单行格式)
if len(tp_knee_lines) == 1:
    scn, k, kv = tp_knee_lines[0]
    R.append(f"- throughput 组吞吐拐点(增量衰减法): **c{k}**, 峰值约 {kv:.0f} tok/s")
elif tp_knee_lines:
    for scn, k, kv in tp_knee_lines:
        R.append(f"- throughput {scn_label(scn)} 吞吐拐点(增量衰减法): **c{k}**, 峰值约 {kv:.0f} tok/s")
R.append("")
if cliff_lines:
    R.extend(cliff_lines)
    R.append("")
    R.append("> 悬崖判定: 相邻并发档吞吐跌幅 >15% 且后续回升 ≥90% 前值。"
             "典型成因是并发超过 CUDA Graph 覆盖上限后回退 eager 再随大批量回升(机制为推断, 非定论)。")
else:
    R.append("- 未检测到吞吐悬崖(相邻档跌幅均 <15% 或跌后未回升)")
R.append("")
maxrun = server_info.get("max_running_requests")
_maxrun_src = "max_running_requests"
if not maxrun:
    _seqs = dict(serve_cfg).get("max_num_seqs", "")
    _m = re.search(r"\d+", _seqs)
    if _m:
        maxrun, _maxrun_src = int(_m.group(0)), "max_num_seqs(serve_cfg)"
if maxrun and ALL_CONC and max(ALL_CONC) > maxrun:
    R.append(f"> 统计口径: 并发 > {_maxrun_src}={maxrun} 的档位为**排队稳态**"
             f"(请求排队进入引擎, TTFT 含排队时间), 反映 SLA 视角而非引擎容量上限。")
R.append("")

# ============================= SLA 内峰值 =============================
def _sla_series(group):
    """{len: [(conc, 吞吐, ttft)]}; prefill 按 in 长度, decode 按输出长度;
    throughput 的 key 为场景元组 (in,out)"""
    import collections
    ykey = {"prefill": TOTTP, "decode": OUTTP, "throughput": OUTTP}[group]
    out = collections.defaultdict(list)
    if group == "throughput":
        for scn in TP_SCNS:
            for par, v in TP[scn].items():
                y = g(v, *ykey)
                t = g(v, *TTFT)
                if y is not None:
                    out[scn].append((int(par), y, t))
        return out
    for k, v in results.items():
        if not k.startswith(group + "/"):
            continue
        nm = k.split("/", 1)[1]
        par = v.get("Concurrency")
        if par is None:
            m = re.search(r"_c(\d+)$", nm)
            par = int(m.group(1)) if m else 1
        m = re.match(("p" if group == "prefill" else "d") + r"(\d+)_", nm)
        if not m:
            continue
        ln = int(m.group(1))
        y = g(v, *ykey)
        t = g(v, *TTFT)
        if y is not None:
            out[ln].append((int(par), y, t))
    return out

R.append("## 五、SLA 内峰值 (TTFT 可容忍范围内的服务性能上限)")
R.append("")
R.append(f"- SLA 判据: TTFT ≤ {SLA['prefill']:.0f}ms (prefill) / "
         f"{SLA['decode']:.0f}ms (decode) / {SLA['throughput']:.0f}ms (throughput)"
         + (" (来自 run_meta)" if meta.get("sla_ttft_ms") else " (默认口径, 可经 SLA_TTFT_MS_* 环境变量定制)"))
R.append("")
R.append("| 组 | 负载 | 指标 | 绝对峰值 @并发 | SLA 内峰值 @并发 | SLA 压榨率 |")
R.append("|---|---|---|---:|---:|---:|")
def _fmt_peak(pts):
    if not pts:
        return "—", "—", "—"
    pk = max(pts, key=lambda t: t[1])
    ok = [t for t in pts if t[2] is not None and t[2] <= sla_thr]
    okm = max(ok, key=lambda t: t[1]) if ok else None
    ratio = f"{okm[1]/pk[1]*100:.0f}%" if okm else "0%"
    p1 = f"{pk[1]:.0f} @c{pk[0]}" + (f" (TTFT {pk[2]:.0f})" if pk[2] is not None else "")
    p2 = f"{okm[1]:.0f} @c{okm[0]} (TTFT {okm[2]:.0f})" if okm else "全部超限"
    return p1, p2, ratio
sla_thr = SLA["prefill"]
for ln, pts in sorted(_sla_series("prefill").items()):
    a, b, c = _fmt_peak(pts)
    R.append(f"| prefill | in={ln} | TotalTP | {a} | {b} | {c} |")
sla_thr = SLA["decode"]
for ln, pts in sorted(_sla_series("decode").items()):
    a, b, c = _fmt_peak(pts)
    R.append(f"| decode | out={ln} | OutTP | {a} | {b} | {c} |")
sla_thr = SLA["throughput"]
for scn in TP_SCNS:  # throughput 逐场景一行
    a, b, c = _fmt_peak(_sla_series("throughput").get(scn, []))
    R.append(f"| throughput | {scn_label(scn)} | OutTP | {a} | {b} | {c} |")
R.append("")
R.append("> SLA 内峰值 = 所有并发档中 TTFT 满足判据的档位里的最大吞吐; "
         "压榨率 = SLA 内峰值 / 绝对峰值。绝对峰值档 TTFT 超限时, 该档吞吐只是引擎能力, "
         "不构成可交付的服务性能上限。")
R.append("")

# ============================= 基线对比 =============================
if old_results:
    lab = args.compare_label
    R.append(f"## 六、与 {lab} 对比")
    R.append("")
    R.append(f"- 基线目录: `{args.compare}`")
    old_si = os.path.join(args.compare, "meta", "server_info.json")
    R.append(f"- 基线配置: {'见其 profile 注释' if not os.path.isfile(old_si) else 'server_info 快照存在'}"
             f" (本轮: {SUB or '?'})")
    # 口径脚注: 吞吐按全部输入 token 计, prefix cache 命中不消耗真实 prefill 计算。
    # 实测教训(2026-09-22): 同档位 p8192_c16, 200 请求小工作集(命中 95%)报 327k,
    # 1000 请求大工作集(命中 63%)只报 20.6k, 直接对比会把口径差异误读为服务能力差异。
    R.append("- ⚠ 对比口径: 吞吐按**全部输入 token** 计算，命中 prefix cache 的 token 不消耗真实"
             " prefill 计算。若两轮工作集大小/缓存命中率不同（见 §八），吞吐差异**不能直接解读为"
             "服务能力变化**——实测同档位因工作集从 200 涨到 1000 请求（命中率 95%→63%）吞吐相差 16 倍。"
             "对比前请先对齐请求数、测量窗口与命中率。")
    R.append("")

    def cmp_row(name, ov, nv):
        # 两轮并发档集合可能不同(KV 裁剪/Stage2 内插), 缺档明确标注而不是静默消失
        if ov is None and nv is None:
            return None
        if ov is None:
            return f"| {name} | — | {nv:.0f} | 本轮新增档 |"
        if nv is None:
            return f"| {name} | {ov:.0f} | — | {lab} 独有(本轮未测) |"
        d = (nv - ov) / ov * 100.0 if ov else 0.0
        arrow = "↑" if d > 2 else ("↓" if d < -2 else "≈")
        return f"| {name} | {ov:.0f} | {nv:.0f} | {d:+.1f}% {arrow} |"

    # throughput 对比: 按场景对齐 (场景 key=(in,out); 旧 cN 与新 in512_out128_cN 视为同一场景)
    old_tp = tp_results(old_results)
    new_tp = tp_results(results)
    common_scns = sorted(set(old_tp) & set(new_tp))
    old_only_scns = sorted(set(old_tp) - set(new_tp))
    new_only_scns = sorted(set(new_tp) - set(old_tp))
    R.append("### 6.1 throughput 组 (OutTP tok/s, 按场景对齐)")
    R.append("")
    for scn in common_scns:
        R.append(f"#### 场景 {scn_label(scn)}" + (f" (=默认场景 in512/out128)" if scn == TP_DEFAULT_SCN else ""))
        R.append("")
        R.append("| 并发 | " + lab + " | 本轮 | 变化 |")
        R.append("|---:|---:|---:|---|")
        for c in sorted(set(old_tp[scn]) | set(new_tp[scn])):
            ov = g(old_tp[scn].get(c), *OUTTP)
            nv = g(new_tp[scn].get(c), *OUTTP)
            row = cmp_row(f"c{c}", ov, nv)
            if row:
                R.append(row)
        R.append("")
    if old_only_scns:
        R.append(f"> {lab} 独有场景(本轮未测): " + ", ".join(scn_label(s) for s in old_only_scns))
        R.append("")
    if new_only_scns:
        R.append(f"> 本轮新增场景({lab} 未测): " + ", ".join(scn_label(s) for s in new_only_scns))
        R.append("")
    # decode 对比(峰值)
    R.append("### 6.2 decode 组各长度峰值 OutTP")
    R.append("")
    R.append("| 输出长度 | " + lab + " 峰值@并发 | 本轮峰值@并发 | 变化 |")
    R.append("|---:|---:|---:|---|")
    for dlen in sorted(dc_conc):
        xs, ys = dc_conc[dlen]
        if not ys:
            continue
        mi = max(range(len(ys)), key=lambda i: ys[i])
        ov = on = None
        oldpts = []
        for k, v in old_results.items():
            if k.startswith(f"decode/d{dlen}_c"):
                yy = g(v, *OUTTP)
                if yy is not None:
                    oldpts.append((v.get("Concurrency"), yy))
        if oldpts:
            om = max(oldpts, key=lambda t: t[1])
            ov, on = om[1], om[0]
        if ov is not None:
            d = (ys[mi] - ov) / ov * 100.0 if ov else 0.0
            arrow = "↑" if d > 2 else ("↓" if d < -2 else "≈")
            R.append(f"| out={dlen} | {ov:.0f}@c{on} | {ys[mi]:.0f}@c{xs[mi]} | {d:+.1f}% {arrow} |")
    R.append("")
    # 悬崖位移
    R.append("### 6.3 悬崖位移")
    R.append("")
    def cliffs_of_tp(src):
        """throughput 悬崖 {场景: [(cf,ct,dp,rt)]} — 按场景分桶"""
        tp = tp_results(src)
        out = {}
        for scn, concs in tp.items():
            pts = sorted((p, g(v, *OUTTP)) for p, v in concs.items() if g(v, *OUTTP) is not None)
            cs = detect_cliffs([p for p, _ in pts], [y for _, y in pts])
            if cs:
                out[scn] = cs
        return out

    def cliffs_of(results_dict, group, len_prefix, ykey):
        series = {}
        for k, v in results_dict.items():
            if not k.startswith(group + "/"):
                continue
            nm = k.split("/", 1)[1]
            par = v.get("Concurrency")
            m = re.match(len_prefix + r"(\d+)_", nm) if len_prefix else None
            ln = int(m.group(1)) if m else 0
            yy = g(v, *ykey)
            if yy is not None and par:
                series.setdefault(ln, []).append((int(par), yy))
        out = {}
        for ln, pts in series.items():
            pts.sort()
            cs = detect_cliffs([p for p, _ in pts], [y for _, y in pts])
            if cs:
                out[ln] = cs
        return out

    old_cliffs_tp = cliffs_of_tp(old_results)
    new_cliffs_tp = cliffs_of_tp(results)
    old_cliffs_dc = cliffs_of(old_results, "decode", "d", OUTTP)
    new_cliffs_dc = cliffs_of(results, "decode", "d", OUTTP)
    old_str = "; ".join(f"out={ln}: " + ", ".join(f"c{cf}→c{ct}(-{dp:.0f}%)" for cf, ct, dp, _ in cs)
                        for ln, cs in sorted(old_cliffs_dc.items())) or "无"
    new_str = "; ".join(f"out={ln}: " + ", ".join(f"c{cf}→c{ct}(-{dp:.0f}%)" for cf, ct, dp, _ in cs)
                        for ln, cs in sorted(new_cliffs_dc.items())) or "无"
    def _tp_cliff_str(cl, scns):
        if not scns:
            return "无"
        parts = []
        for s in scns:
            cs = cl.get(s, [])
            parts.append(scn_label(s) + ": " +
                         (", ".join(f"c{cf}→c{ct}(-{dp:.0f}%)" for cf, ct, dp, _ in cs) or "无"))
        return "; ".join(parts)
    old_tp_str = _tp_cliff_str(old_cliffs_tp, common_scns + old_only_scns)
    new_tp_str = _tp_cliff_str(new_cliffs_tp, common_scns + new_only_scns)
    R.append(f"- throughput 组: {lab} 悬崖 [{old_tp_str}] → 本轮 [{new_tp_str}]")
    R.append(f"- decode 组: {lab} 悬崖 [{old_str}] → 本轮 [{new_str}]")
    R.append("")
    if not new_cliffs_dc and not any(new_cliffs_tp.get(s) for s in common_scns + new_only_scns):
        R.append(f"> **悬崖消失**: {lab} 观测到的吞吐悬崖在本轮未复现——与 CUDA Graph 上限扩容(c16→32)假设一致(机制推断)。")
    R.append("")

# ============================= §七 全矩阵明细 =============================
# 用户痛点: prefill/decode 报告只能看到 c=1 基线与少数梯度, 此节输出全部 长度×并发 档位明细。
def _md_1f(x, nd=1):
    return "—" if x is None else f"{x:.{nd}f}"

if results:
    R.append("## 七、全矩阵明细 (所有 长度×并发 档位, 无截断)")
    R.append("")
    R.append("> 本节为原始结果全量展开: prefill 为 输入长度×并发, decode 为 输出长度×并发, "
             "throughput 为 场景×并发。TPOT/TTFT 单位 ms, 吞吐单位 tok/s, Latency 单位 s; "
             "「—」表示该结果缺失对应字段。")
    R.append("")

    pf_rows = []
    for k in sorted(results, key=natkey):
        if not k.startswith("prefill/"):
            continue
        p = results[k]
        nm = k.split("/", 1)[1]
        m = re.match(r"p(\d+)_c(\d+)$", nm)
        if not m:
            continue
        pf_rows.append((int(m.group(1)), int(m.group(2)), p))
    if pf_rows:
        R.append("### 7.1 prefill 全矩阵 (max_tokens=2)")
        R.append("")
        R.append("| 输入长度 | 并发 | 窗口时长 (s) | 请求数 | 成功 | TotalTP | OutTP | TTFT (ms) | TPOT (ms) |")
        R.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for ln, par, p in sorted(pf_rows):
            R.append(f"| {ln} | {par} | {_md_1f(g(p, *DUR))} | {_md_1f(g(p, 'Total Requests'), 0)} | "
                     f"{_md_1f(g(p, 'Success Requests', 'Successful Requests'), 0)} | "
                     f"{_md_1f(g(p, *TOTTP))} | {_md_1f(g(p, *OUTTP))} | "
                     f"{_md_1f(g(p, *TTFT))} | {_md_1f(g(p, *TPOT))} |")
        R.append("")

    dc_rows = []
    for k in sorted(results, key=natkey):
        if not k.startswith("decode/"):
            continue
        p = results[k]
        nm = k.split("/", 1)[1]
        m = re.match(r"d(\d+)_c(\d+)$", nm)
        if not m:
            continue
        dc_rows.append((int(m.group(1)), int(m.group(2)), p))
    if dc_rows:
        R.append("### 7.2 decode 全矩阵 (prompt=32)")
        R.append("")
        R.append("| 输出长度 | 并发 | 窗口时长 (s) | 请求数 | 成功 | OutTP | TotalTP | TTFT (ms) | TPOT (ms) |")
        R.append("|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for ln, par, p in sorted(dc_rows):
            R.append(f"| {ln} | {par} | {_md_1f(g(p, *DUR))} | {_md_1f(g(p, 'Total Requests'), 0)} | "
                     f"{_md_1f(g(p, 'Success Requests', 'Successful Requests'), 0)} | "
                     f"{_md_1f(g(p, *OUTTP))} | {_md_1f(g(p, *TOTTP))} | "
                     f"{_md_1f(g(p, *TTFT))} | {_md_1f(g(p, *TPOT))} |")
        R.append("")

    if TP_SCNS:
        R.append("### 7.3 throughput 逐场景明细")
        R.append("")
        for scn in TP_SCNS:
            R.append(f"#### 场景 {scn_label(scn)} (输入 {scn[0]} tok / 输出 {scn[1]} tok)")
            R.append("")
            R.append("| 并发 | 窗口时长 (s) | 请求数 | 成功 | TotalTP | OutTP | TTFT (ms) | TPOT (ms) |")
            R.append("|---:|---:|---:|---:|---:|---:|---:|---:|")
            for par in sorted(TP[scn]):
                p = TP[scn][par]
                R.append(f"| {par} | {_md_1f(g(p, *DUR))} | {_md_1f(g(p, 'Total Requests'), 0)} | "
                         f"{_md_1f(g(p, 'Success Requests', 'Successful Requests'), 0)} | "
                         f"{_md_1f(g(p, *TOTTP))} | {_md_1f(g(p, *OUTTP))} | "
                         f"{_md_1f(g(p, *TTFT))} | {_md_1f(g(p, *TPOT))} |")
            R.append("")

# ============================= 八、运行期 KV/显存监控 (可选) =============================
# 长上下文/多场景压测必须证明"并发档未超出 KV 池": 用压测期间对 /metrics 与 DCGM 的
# 周期采样, 按档位聚合 KV 使用率峰值、在跑/等待请求峰值与显存最小空闲。
if getattr(args, "monitor_tsv", "") and os.path.isfile(args.monitor_tsv):
    _samples = []
    with open(args.monitor_tsv, encoding="utf-8", errors="replace") as _f:
        _hdr = _f.readline()
        for _line in _f:
            _p = _line.rstrip("\n").split("\t")
            if len(_p) >= 7:
                _samples.append(_p)
    if _samples:
        R.append("## 八、运行期 KV/显存监控")
        R.append("")
        R.append(f"采样源: `{os.path.basename(args.monitor_tsv)}`，共 {len(_samples)} 个采样点"
                 f"（{_samples[0][0]} ~ {_samples[-1][0]}），周期约 60 s。"
                 "采样字段取自 vLLM `/metrics`（kv_cache_usage_perc / num_requests_running / "
                 "num_requests_waiting）与 DCGM `/metrics`（FB_FREE 最小值）。"
                 "口径: 采样周期约 60 s，表内 KV/请求峰值为**采样最大值即真实峰值的下界**；"
                 "档位归属按采样时刻日志中的当前项判定，档位切换瞬间可能归到相邻档位。")
        R.append("")

        def _num(x):
            try:
                return float(x)
            except (TypeError, ValueError):
                return None

        _agg = {}
        _prev = None  # (档位, prompt_tokens_total, prompt_tokens_cached)
        for _p in _samples:
            # 按索引取列: 采样文件列数可能不同(监控 v2=7 列, v3=9 列带缓存计数器)
            if len(_p) < 7:
                continue
            _cur = _p[2]
            if not _cur or _cur == "NA":
                continue
            _a = _agg.setdefault(_cur, {"n": 0, "kv": None, "rn": None, "wt": None, "fb": None,
                                        "dtot": 0.0, "dcac": 0.0})
            _a["n"] += 1
            for _k, _v in (("kv", _p[3]), ("rn", _p[4]), ("wt", _p[5])):
                _val = _num(_v)
                if _val is not None and (_a[_k] is None or _val > _a[_k]):
                    _a[_k] = _val
            _val = _num(_p[6])
            if _val is not None and (_a["fb"] is None or _val < _a["fb"]):
                _a["fb"] = _val
            # prefix cache 命中率: 用同档位相邻样本的计数器增量(跨档位的增量丢弃)
            if len(_p) >= 9:
                _t, _c = _num(_p[7]), _num(_p[8])
                if _t is not None and _c is not None:
                    if _prev is not None and _prev[0] == _cur:
                        _d, _dc = _t - _prev[1], _c - _prev[2]
                        if _d > 0 and _dc >= 0:   # 计数器单调才计入(引擎重启会归零)
                            _a["dtot"] += _d
                            _a["dcac"] += _dc
                    _prev = (_cur, _t, _c)
        if _agg:
            _has_cache = any(_a["dtot"] > 0 for _a in _agg.values())
            # 客户端口径吞吐/TTFT: 监控的档位名与 results 的 key 同构(prefill/p8192_c64 等)
            def _cli(_n):
                _d = results.get(_n) or {}
                return (_d.get("Total Throughput (tok/s)"), _d.get("TTFT (ms)"),
                        _d.get("Total Requests"), _d.get("Test Duration (s)"))
            _has_cli = any(_cli(_n)[0] is not None for _n in _agg)
            _hdr = "| 档位 |"
            _sep = "|---|"
            if _has_cli:
                _hdr += " 客户端 TotalTP |"
                _sep += "---:|"
            if _has_cache:
                _hdr += " prefix cache 命中率 | 折算真实 prefill |"
                _sep += "---:|---:|"
            if _has_cli:
                _hdr += " TTFT |"
                _sep += "---:|"
            _hdr += " KV 峰值 | 在跑峰值 | 等待峰值 | 显存最小空闲 (MB) | 采样点 |"
            _sep += "---:|---:|---:|---:|---:|"
            R.append(_hdr)
            R.append(_sep)
            for _name in sorted(_agg, key=natkey):
                _a = _agg[_name]
                _tp, _ttft, _nr, _dur = _cli(_name)
                _hr = (_a["dcac"] / _a["dtot"]) if _a["dtot"] > 0 else None
                _cells = "| `{}` |".format(_name)
                if _has_cli:
                    _cells += (" {:.0f} |".format(_tp) if _tp is not None else " — |")
                if _has_cache:
                    _cells += (" {:.1%} |".format(_hr) if _hr is not None else " — |")
                    # 折算: evalscope 吞吐含命中缓存的 token, 扣除后≈引擎真实 prefill 速率
                    if _hr is not None and _tp is not None:
                        _cells += " {:.0f} |".format(_tp * (1 - _hr))
                    else:
                        _cells += " — |"
                if _has_cli:
                    _cells += (" {:.0f} |".format(_ttft) if _ttft is not None else " — |")
                _kv_s = "—" if _a["kv"] is None else "{:.1%}".format(_a["kv"])
                _rn_s = "—" if _a["rn"] is None else "{:.0f}".format(_a["rn"])
                _wt_s = "—" if _a["wt"] is None else "{:.0f}".format(_a["wt"])
                _fb_s = "—" if _a["fb"] is None else "{:.0f}".format(_a["fb"])
                _cells += " {} | {} | {} | {} | {} |".format(_kv_s, _rn_s, _wt_s, _fb_s, _a["n"])
                R.append(_cells)
            R.append("")
            _kvpk = max((_a["kv"] for _a in _agg.values() if _a["kv"] is not None), default=None)
            _wts = [( _a["wt"], _n) for _n, _a in _agg.items() if _a["wt"] is not None and _a["wt"] > 0]
            _fbmn = min((_a["fb"] for _a in _agg.values() if _a["fb"] is not None), default=None)
            # 排队根因归因: 逐样本取 waiting>0 时刻的 KV 使用率, 区分「批预算/调度排队」与「KV 容量排队」
            _wait_s = [(_num(_p[3]), _num(_p[5]), _p[2]) for _p in _samples
                       if len(_p) >= 7 and (_num(_p[5]) or 0) > 0]
            if _kvpk is not None:
                R.append(f"- 全局 KV 使用率峰值: **{_kvpk:.1%}**" +
                         ("（未触顶，说明并发档裁剪有效、未发生 KV 池溢出）" if _kvpk < 0.95 else
                          "（接近触顶，容量边界档已压到 KV 池上限）"))
            # prefix cache 口径警示: evalscope 的 TotalTP 把命中缓存的输入 token 也计入,
            # 命中率高时该数字远高于引擎真实 prefill 计算量, 跨轮对比必须先对齐命中率
            if _has_cache:
                _gtot = sum(_a["dtot"] for _a in _agg.values())
                _gcac = sum(_a["dcac"] for _a in _agg.values())
                if _gtot > 0:
                    def _tok(n):
                        return "{:.1f}M".format(n / 1e6) if n >= 1e6 else "{:.1f}K".format(n / 1e3)
                    _hr = _gcac / _gtot
                    R.append(f"- **prefix cache 命中率（全档合计）: {_hr:.1%}**"
                             f"（{_tok(_gcac)} / {_tok(_gtot)} prompt token）")
                    R.append(f"  - 口径: evalscope 的 `Total Throughput` 按**全部输入 token** 计算，"
                             f"命中 prefix cache 的 token 不消耗真实 prefill 计算。"
                             f"故本档位客户端口径吞吐中约有 {_hr:.1%} 是缓存命中贡献，"
                             f"真实 prefill 速率约 `TotalTP × (1 − 命中率)`。")
                    if _hr >= 0.5:
                        R.append(f"  - ⚠ 命中率 ≥50%，**本轮吞吐数字不可直接与低命中率的轮次对比**"
                                 f"（如与 200 请求小工作集的历史基线对比会显著高估本服务的 prefill 能力）。")
                    # 逐档命中率离散度: 命中率逐档波动会让"同长度不同并发"的吞吐曲线失真,
                    # 表现为非单调振荡甚至假悬崖。实测同长度 c64(命中 0.3%)报 38k、c96(命中 70.5%)报 82k。
                    _hrs = [(_a["dcac"] / _a["dtot"], _n) for _n, _a in _agg.items() if _a["dtot"] > 0]
                    if len(_hrs) >= 2:
                        _lo = min(_hrs); _hi2 = max(_hrs)
                        _spread = _hi2[0] - _lo[0]
                        R.append(f"  - 逐档命中率区间: {_lo[0]:.1%}（`{_lo[1]}`）~ {_hi2[0]:.1%}"
                                 f"（`{_hi2[1]}`），跨度 {_spread:.1%}")
                        if _spread >= 0.25:
                            R.append("    - ⚠ 命中率逐档跨度 ≥25%：**并发维度上的吞吐振荡/悬崖可能主要是"
                                     "缓存命中率波动而非服务能力变化**，判断拐点前请先看本表的"
                                     "「折算真实 prefill」列。")
                    # 用折算列复核: 客户端口径的极值档 vs 折算后是否同一档
                    _real = []
                    for _n, _a in _agg.items():
                        _t = _cli(_n)[0]
                        if _t is not None and _a["dtot"] > 0:
                            _r2 = _a["dcac"] / _a["dtot"]
                            _real.append((_t * (1 - _r2), _t, _r2, _n))
                    if len(_real) >= 2:
                        # 按「客户端口径」取最高/最低档, 看折算后差距如何收敛/反转
                        _rt = max(_real, key=lambda x: x[1])
                        _rmin = min(_real, key=lambda x: x[1])
                        if _rt[3] != _rmin[3]:
                            R.append(f"  - 折算复核（按客户端口径取两端）: 最高档 `{_rt[3]}` "
                                     f"{_rt[1]:.0f} tok/s（命中 {_rt[2]:.1%}）→ 折算 **{_rt[0]:.0f} tok/s**；"
                                     f"最低档 `{_rmin[3]}` {_rmin[1]:.0f} tok/s"
                                     f"（命中 {_rmin[2]:.1%}）→ 折算 **{_rmin[0]:.0f} tok/s**")
                            if _rmin[0] > _rt[0]:
                                R.append("    - 注: 折算后两端**次序反转**，说明客户端口径的档位高低"
                                         "由缓存命中率主导，不代表服务能力高低")
                    _hi = sorted((( _a["dcac"] / _a["dtot"], _n) for _n, _a in _agg.items() if _a["dtot"] > 0),
                                 reverse=True)[:3]
                    if _hi:
                        R.append("  - 命中率最高的档位: " +
                                 ", ".join(f"`{_n}` {_r:.1%}" for _r, _n in _hi))
            if _wts:
                _wts.sort(reverse=True)
                R.append(f"- 出现排队等待的档位: " +
                         ", ".join(f"`{_n}` (峰值 {_w:.0f})" for _w, _n in _wts[:5]) +
                         "；排队说明该档的到达速率已超服务瞬时吞吐能力")
                _kvw = [k for k, _w, _c in _wait_s if k is not None]
                if _kvw:
                    _mkv = max(_kvw)
                    if _mkv < 0.60:
                        R.append(f"- **排队根因归因**: 排队时刻 KV 使用率最高仅 {_mkv:.1%}，远未触顶 ⇒ "
                                 "排队主因是**批预算/调度准入**（`max_num_batched_tokens` 限制每步可准入的 "
                                 "prefill token 数，长 prompt 时每步只能准入少数请求），而非 KV 容量不足。"
                                 "该档位属「到达速率 > 准入速率」的排队稳态，扩容 KV 不能缓解，"
                                 "需调大 `max_num_batched_tokens` 或降低并发。")
                    else:
                        R.append(f"- **排队根因归因**: 排队时刻 KV 使用率最高达 {_mkv:.1%}，"
                                 "接近 KV 池上限 ⇒ 排队主因为 **KV 容量约束**，该档即 KV 容量边界。")
            else:
                R.append("- 全档位未出现排队等待（`num_requests_waiting` 峰值恒为 0）")
            if _fbmn is not None:
                R.append(f"- 压测期间单卡显存最小空闲: {_fbmn:.0f} MB（KV 池按 `gpu_memory_utilization` 预分配，"
                         "空闲值低属正常，不代表溢出）")
            R.append("")

            # 时序图: 上=KV 使用率, 下=在跑/等待请求数 (英文标注, 压测机无 CJK 字体)
            try:
                import datetime as _dt
                _xs, _kvs, _rns, _wtsv = [], [], [], []
                for _p in _samples:
                    if len(_p) < 7:
                        continue
                    _ts, _kv, _rn, _wt = _p[0], _p[3], _p[4], _p[5]
                    try:
                        _t = _dt.datetime.strptime(_ts, "%Y-%m-%d %H:%M:%S")
                    except ValueError:
                        continue
                    _xs.append(_t)
                    _kvs.append((_num(_kv) or 0) * 100)
                    _rns.append(_num(_rn) or 0)
                    _wtsv.append(_num(_wt) or 0)
                if len(_xs) >= 2:
                    _fig, (_ax1, _ax2) = plt.subplots(2, 1, figsize=(13, 7), sharex=True)
                    _ax1.plot(_xs, _kvs, color="tab:red", lw=1.4)
                    _ax1.set_ylabel("KV cache usage (%)")
                    _ax1.grid(alpha=.3)
                    _ax1.set_title("Runtime KV cache / request monitoring "
                                   f"(60s sampling, {len(_xs)} points)")
                    _ax2.plot(_xs, _rns, color="tab:blue", lw=1.4, label="running")
                    _ax2.plot(_xs, _wtsv, color="tab:orange", lw=1.4, label="waiting")
                    _ax2.set_ylabel("requests")
                    _ax2.grid(alpha=.3)
                    _ax2.legend(loc="upper left", fontsize=8)
                    _fig.autofmt_xdate()
                    _fig.tight_layout()
                    _mpath = os.path.join(CHART_DIR, "monitor_runtime.png")
                    _fig.savefig(_mpath, dpi=150, bbox_inches="tight")
                    plt.close(_fig)
                    print(f"Saved {os.path.relpath(_mpath, BASE)}")
                    R.append(f"![运行期 KV/显存监控](charts/monitor_runtime.png)")
                    R.append("")
            except Exception as _e:
                print(f"[warn] 监控时序图生成失败: {_e}")

R.append("---")
R.append("*由 PDT-bench pdt-plot.py 自动生成; 数据来源 evalscope perf (dataset=random, seed=42)。"
         "跨引擎(vLLM/sglang)结果不可直接等同。*")

report_path = os.path.join(BASE, "REPORT.md")
with open(report_path, "w") as f:
    f.write("\n".join(R) + "\n")
print(f"\nSaved REPORT.md → {report_path}")
