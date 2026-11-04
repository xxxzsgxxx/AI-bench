#!/bin/bash
# =============================================================================
# pdt-bench.sh — PDT-bench: Prefill/Decode/Throughput 推理服务压测系统 (2026-09-21)
# 前身: quickbench.sh (2026-09-17) ← gradient_bench.sh (2026-09-04)
# 压测矩阵/evalscope 参数向下兼容, 旧结果目录可用 pdt-plot.py 直接重出报告。
#
# PDT-bench 相对 quickbench 的核心增强 (v2.0):
#   1. 更细的并发梯度    : STAGE1_CONC 对数 15 档 (1→512), 覆盖线性区→拐点→悬崖→排队稳态
#   2. 自适应二段细化    : 一轮跑完后自动机巡结果, 对每个吞吐断崖 (相邻档跌幅>
#                          MIDPOINT_DROP_PCT% 且未收复) 在 [a,b] 区间内插值
#                          sqrt(a*b) 补测, 直到悬崖边界分辨率足够 (幂等, --resume 跳过)
#   3. SLA 判据          : SLA_TTFT_MS 三组独立阈值; 每阶段结束输出
#                          "峰值吞吐 / SLA 内峰值(峰值并发 / SLA 内峰值并发)",
#                          直接回答"TTFT 可容忍范围内服务性能上限在哪里"
#   4. 测量窗口压实      : NUM_REQUESTS 默认 200, 消除并发 ≥ 请求数时的请求数封顶效应
#                          (容量曲线封顶在 请求数/TPOT, 测不出真容量上限)
#
# 三类压测(矩阵口径与 gradient_bench/quickbench 一致, 结果可比):
#   prefill   : 输入长梯度(短→512K) × 并发扫描, 固定 max_tokens=2, 支持长度自适应截断
#   decode    : 代表性输出长(64/512/2048)  × 并发扫描, 固定 prompt=32
#   throughput: 并发扫描 × 多场景负载 (THROUGHPUT_SCENARIOS; 默认单场景 in512/out128;
#               AI agent 长输入场景如 in10240/out256 ... in102400/out256)
#
# v3.0 长上下文 / 多场景增强:
#   5. 长度梯度扩展      : prefill 可配 16K/32K/64K/128K/256K/512K 长档;
#                          PREFILL_LEN_STOP_ON_SLA=1 时, 某长度单流 TTFT 越 SLA 即停止更长档
#                          (即"跑到接近拐点或接近 max_model_len 为止", 并在 meta 记录截断点)
#   6. KV 容量自适应并发 : KV_AUTOCONC=1 时运行时抓服务 /metrics 的 kv_cache_size_tokens,
#                          按「每请求 token 占用」裁剪各长度/场景的并发档, 避免超出 KV 池
#                          产生排队/抢占假数据; throughput 结果目录带场景前缀 in<X>_out<Y>_c<N>
#   7. num_requests 可调 : --num-requests N / NUM_REQUESTS 环境变量
#                          (默认 200; 容量曲线压实、消除请求数封顶效应时建议 1000)
#
# 两阶段运行模型(默认 --adaptive 开启):
#   Stage1   : 全并发档粗扫 → 自动 pdt-plot → 显示 SLA 摘要
#   Stage2   : 机巡 Stage1 结果 → 断崖区间插值补测 → 重出图出报告
#   两阶段结果落同一个结果目录(时间戳有 15 分钟错位防撞), --resume 天然幂等:
#   中断后重跑同一命令, 已完成项自动跳过, Stage2 会把剩余断崖继续补齐。
#
# 用法:
#   ./pdt-bench.sh -p gpu02-glm53flash-v1                    # 全矩阵两阶段(约 2.5-4h)
#   ./pdt-bench.sh -p gpu02-glm53flash-v1 -g decode          # 只跑 decode 组
#   ./pdt-bench.sh -p gpu02-glm53flash-v1 --no-adaptive      # 只跑 Stage1 粗扫(旧 quickbench 行为)
#   ./pdt-bench.sh -p gpu02-glm53flash-v1 -q                 # 快速验证(稀疏点+短时长, ~20 分钟)
#   ./pdt-bench.sh -p gpu02-glm53flash-v1 --resume           # 断点续跑(已完成项自动跳过)
#   ./pdt-bench.sh -p gpu02-glm53flash-v1 --no-plot          # 只压测不出图
#   ./pdt-bench.sh -p gpu02-glm53flash-v1 --max-conc 256     # 限制并发上限(小 max_num_seqs 服务)
#   ./pdt-bench.sh -p <profile> --num-requests 1000     # 压实测量窗口(默认 200)
#   ./pdt-bench.sh -p <profile> --scenarios "512:128 10240:256 102400:256"   # 多场景吞吐
#   ./pdt-bench.sh -p <profile> --no-autoconc           # 关闭 KV 容量自适应并发裁剪
#   ./pdt-bench.sh -p <profile> --no-len-stop           # 关闭 prefill 长度自适应截断
#   ./pdt-bench.sh -p <profile> --dry-run               # 只打印计划矩阵与裁剪后并发档(不发请求)
#   ./pdt-bench.sh -p <profile> --prefill-lens "8k..."  # 覆盖 prefill 长度梯度(空格分隔)
#   ./pdt-bench.sh -p <profile> --decode-lens "64 512"  # 覆盖 decode 输出长度梯度
#   ./pdt-bench.sh -p <profile> --compare <dir> --compare-label <tag>   # 临时指定基线
#   ./pdt-bench.sh -p ./profiles/aaa.conf               # -p 也支持文件名/路径写法
#   矩阵覆盖示例: CONCURRENCIES="24 64 128" PREFILL_LENGTHS="2048" ./pdt-bench.sh -p ...
#   长上下文/多场景示例:
#     PREFILL_LENGTHS="8192 65536 262144 524288" NUM_REQUESTS=1000 \
#     THROUGHPUT_SCENARIOS="10240:256 40960:256 102400:256" ./pdt-bench.sh -p <profile>
# =============================================================================
set -uo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
QB_PROJECT="PDT-bench"
MARKER=".pdt_done"   # 项目更名后新标记; 旧 quickbench 目录补测见 README「旧结果兼容」节

# ---------------- Stage1 默认压测矩阵(全局, 未经环境变量/profile 覆盖时生效) ----------------
# 并发梯度: 对数 15 档, 覆盖 1→线性区→拐点区(c16-c64, H800 级经验)→悬崖→超订排队稳态
# (max_running_requests=64 时 c>64 为排队稳态; 上限可再被 --max-conc 裁剪)
STAGE1_CONC_STR="${CONCURRENCIES:-1 2 4 8 16 24 32 48 64 96 128 192 256 384 512}"
# prefill 组: 输入长度扫描(max_tokens=2 只看 TTFT/prefill 吞吐)
PREFILL_LENGTHS_STR="${PREFILL_LENGTHS:-128 2048 8192}"
# decode 组: 输出长度扫描(prompt=32, 专注解码吞吐/TPOT/接受率)
DECODE_LENGTHS_STR="${DECODE_LENGTHS:-64 512 2048}"
# throughput 组: 多场景 "输入:输出" 列表(空格分隔); 默认单场景 in512/out128 保持向后兼容
THROUGHPUT_SCENARIOS_STR="${THROUGHPUT_SCENARIOS:-512:128}"
NUM_REQUESTS="${NUM_REQUESTS:-200}"
# v3.0: KV 容量自适应并发定制(长上下文场景必需; 置 0 则退回全局并发档)
KV_AUTOCONC="${KV_AUTOCONC:-1}"
KV_CAPACITY_TOKENS="${KV_CAPACITY_TOKENS:-0}"            # 0=运行时从服务 /metrics 自动抓取
MAX_NUM_SEQS="${MAX_NUM_SEQS:-0}"                        # 服务侧 max_num_seqs 硬上限(0=不限)
PREFILL_LEN_STOP_ON_SLA="${PREFILL_LEN_STOP_ON_SLA:-1}"  # prefill 长度自适应截断开关
CONC_EDGE_TOL="${CONC_EDGE_TOL:-1.25}"                   # 容量边界档追加阈值(边界档 > 已选最大档×该值 才追加)
WARMUP_NUM="${WARMUP_NUM:-5}"
PREFILL_DURATION="${PREFILL_DURATION:-40}"
DECODE_DURATION="${DECODE_DURATION:-40}"
THROUGHPUT_DURATION="${THROUGHPUT_DURATION:-45}"
SEED="${SEED:-42}"

# ---------------- Stage2 自适应细化 ----------------
ADAPTIVE="${ADAPTIVE:-1}"                # 0=只跑 Stage1(等价旧 quickbench)
MIDPOINT_DROP_PCT="${MIDPOINT_DROP_PCT:-15}"   # 断崖判定: 相邻档吞吐跌幅 >15%
MIDPOINT_RECOVER="${MIDPOINT_RECOVER:-0.90}"   # 且后档未收复前值×0.9 (收复=饱和, 无需细化)
SLA_TTFT_MS="${SLA_TTFT_MS:-}"           # 全局覆盖; 下为三组默认(可用对应变量单组覆盖)
SLA_TTFT_MS_PREFILL="${SLA_TTFT_MS_PREFILL:-${SLA_TTFT_MS:-15000}}"    # prefill TTFT 可容忍上限
SLA_TTFT_MS_DECODE="${SLA_TTFT_MS_DECODE:-${SLA_TTFT_MS:-4000}}"       # decode TTFT 可容忍上限
SLA_TTFT_MS_THROUGHPUT="${SLA_TTFT_MS_THROUGHPUT:-${SLA_TTFT_MS:-8000}}"  # 整机 TTFT 可容忍上限

# QUICK 快速验证模式: 稀疏点 + 短时长(约 20 分钟出全曲线骨架, 供改配置后快速 sanity check)
QUICK_CONC="1 8 32 96 256"
QUICK_PREFILL="128 4096"
QUICK_DECODE="64 1024"
QUICK_SCENARIOS="512:128 10240:256"    # 快速验证多场景吞吐链路(含一个 agent 长输入场景)
QUICK_NUM_REQUESTS=60
QUICK_WARMUP=2
QUICK_DURATION=15

# ---------------- 运行状态变量 ----------------
PROFILE_NAME=""
RUN_GROUPS="prefill,decode,throughput"
BASE_DIR=""
CLI_BASE_DIR=""
QUICK=0
RESUME=0
RUN_PLOT=1
MAX_CONC=""
CLI_MODEL="" CLI_URL="" CLI_TOKENIZER=""
CLI_COMPARE="" CLI_COMPARE_LABEL=""
CLI_NUM_REQUESTS="" CLI_SCENARIOS="" CLI_AUTOCONC="" CLI_LEN_STOP=""
CLI_PREFILL_LENS="" CLI_DECODE_LENS=""
DRY_RUN=0

usage() { awk 'NR>1 { if ($0 !~ /^#/) exit; print }' "$0" | sed 's/^# \{0,1\}//'; exit 0; }

# ---------------- CLI 解析 ----------------
while [[ $# -gt 0 ]]; do
    case "$1" in
        -p|--profile)   PROFILE_NAME="$2"; shift 2 ;;
        -g|--group)     RUN_GROUPS="$2"; shift 2 ;;
        -o|--output-dir) CLI_BASE_DIR="$2"; shift 2 ;;
        -m|--model)     CLI_MODEL="$2"; shift 2 ;;
        -u|--url)       CLI_URL="$2"; shift 2 ;;
        -t|--tokenizer) CLI_TOKENIZER="$2"; shift 2 ;;
        -q|--quick)     QUICK=1; shift ;;
        --resume)       RESUME=1; shift ;;
        --no-plot)      RUN_PLOT=0; shift ;;
        --no-adaptive)  ADAPTIVE=0; shift ;;
        --max-conc)     MAX_CONC="$2"; shift 2 ;;
        --compare)      CLI_COMPARE="$2"; shift 2 ;;
        --compare-label) CLI_COMPARE_LABEL="$2"; shift 2 ;;
        --num-requests) CLI_NUM_REQUESTS="$2"; shift 2 ;;
        --prefill-lens) CLI_PREFILL_LENS="$2"; shift 2 ;;
        --decode-lens)  CLI_DECODE_LENS="$2"; shift 2 ;;
        --scenarios)    CLI_SCENARIOS="$2"; shift 2 ;;
        --no-autoconc)  CLI_AUTOCONC=0; shift ;;
        --no-len-stop)  CLI_LEN_STOP=0; shift ;;
        --dry-run)      DRY_RUN=1; shift ;;
        -h|--help)      usage ;;
        *) echo "未知参数: $1 (见 -h)" >&2; exit 1 ;;
    esac
done

# ---------------- 加载 profile ----------------
# -p 接受 profile 名或文件名/路径, 三种写法等价:
#   -p gpu02-glm53flash-v1           profile 名(自动补 profiles/ 与 .conf 后缀)
#   -p gpu02-glm53flash-v1.conf      profiles/ 下的文件名
#   -p ./profiles/aaa.conf           (相对/绝对)文件路径
if [[ -z "$PROFILE_NAME" ]]; then
    echo "错误: 请用 -p 指定 profile。可用 profile:" >&2
    for f in "$SCRIPT_DIR"/profiles/*.conf; do
        [[ -f "$f" ]] && echo "  - $(basename "$f" .conf)" >&2
    done
    exit 1
fi

# 解析 profile 文件路径: 含 / 或以 .conf 结尾按路径处理, 否则按 profile 名处理
resolve_profile_file() {
    local arg="$1" cand
    if [[ "$arg" == */* || "$arg" == *.conf ]]; then
        for cand in "$arg" "$SCRIPT_DIR/$arg" "$SCRIPT_DIR/profiles/$(basename "$arg")"; do
            [[ -f "$cand" ]] && { printf '%s\n' "$cand"; return 0; }
        done
    else
        [[ -f "$SCRIPT_DIR/profiles/${arg}.conf" ]] && { printf '%s\n' "$SCRIPT_DIR/profiles/${arg}.conf"; return 0; }
    fi
    return 1
}

if ! PROFILE_FILE="$(resolve_profile_file "$PROFILE_NAME")"; then
    echo "错误: profile 不存在: $PROFILE_NAME" >&2
    echo "  提示: 可用 -p <profile 名>, 或 -p ./profiles/<文件名>.conf" >&2
    exit 1
fi
# shellcheck source=/dev/null
source "$PROFILE_FILE"

# profile 文件未定义 PROFILE_NAME(或 -p 传的是路径)时, 以文件名兜底, 保证结果目录命名稳定
if [[ -z "${PROFILE_NAME:-}" || "$PROFILE_NAME" == */* ]]; then
    PROFILE_NAME="$(basename "$PROFILE_FILE" .conf)"
fi

# CLI 显式参数覆盖 profile(仅目标服务三项与对比基线)
[[ -n "$CLI_MODEL" ]]     && MODEL="$CLI_MODEL"
[[ -n "$CLI_URL" ]]       && URL="$CLI_URL"
[[ -n "$CLI_TOKENIZER" ]] && TOKENIZER="$CLI_TOKENIZER"
[[ -n "$CLI_COMPARE" ]]   && { COMPARE_DIR="$CLI_COMPARE"; }
[[ -n "$CLI_COMPARE_LABEL" ]] && COMPARE_LABEL="$CLI_COMPARE_LABEL"
# profile 显式定义的矩阵项需二次求值: 脚本顶部的 *_STR 默认值在 source profile 之前已展开。
# 必须排在下面的 CLI 覆盖之前, 否则 profile 会把 CLI 显式指定的矩阵覆盖掉。
# 优先级: QUICK > CLI > profile > 环境变量 > 内置默认
[[ -n "${CONCURRENCIES:-}" ]]        && STAGE1_CONC_STR="$CONCURRENCIES"
[[ -n "${PREFILL_LENGTHS:-}" ]]      && PREFILL_LENGTHS_STR="$PREFILL_LENGTHS"
[[ -n "${DECODE_LENGTHS:-}" ]]       && DECODE_LENGTHS_STR="$DECODE_LENGTHS"
[[ -n "${THROUGHPUT_SCENARIOS:-}" ]] && THROUGHPUT_SCENARIOS_STR="$THROUGHPUT_SCENARIOS"
# v3.0 CLI 覆盖(优先级: CLI > profile > 内置默认; QUICK 模式仍在其后覆盖)
[[ -n "$CLI_NUM_REQUESTS" ]] && NUM_REQUESTS="$CLI_NUM_REQUESTS"
[[ -n "$CLI_SCENARIOS" ]]    && THROUGHPUT_SCENARIOS_STR="$CLI_SCENARIOS"
[[ -n "$CLI_PREFILL_LENS" ]] && PREFILL_LENGTHS_STR="$CLI_PREFILL_LENS"
[[ -n "$CLI_DECODE_LENS" ]]  && DECODE_LENGTHS_STR="$CLI_DECODE_LENS"
[[ -n "$CLI_AUTOCONC" ]]     && KV_AUTOCONC="$CLI_AUTOCONC"
[[ -n "$CLI_LEN_STOP" ]]     && PREFILL_LEN_STOP_ON_SLA="$CLI_LEN_STOP"

# QUICK 模式覆盖矩阵
if (( QUICK )); then
    STAGE1_CONC_STR="$QUICK_CONC"
    PREFILL_LENGTHS_STR="$QUICK_PREFILL"
    DECODE_LENGTHS_STR="$QUICK_DECODE"
    THROUGHPUT_SCENARIOS_STR="$QUICK_SCENARIOS"
    NUM_REQUESTS="$QUICK_NUM_REQUESTS"
    WARMUP_NUM="$QUICK_WARMUP"
    PREFILL_DURATION="$QUICK_DURATION"
    DECODE_DURATION="$QUICK_DURATION"
    THROUGHPUT_DURATION="$QUICK_DURATION"
fi

# Stage1 并发档: 裁掉超过 --max-conc 的档位(小 max_num_seqs 服务防整轮排队虚耗)
if [[ -n "$MAX_CONC" ]]; then
    filtered=""
    for c in $STAGE1_CONC_STR; do
        (( c <= MAX_CONC )) && filtered="$filtered $c"
    done
    STAGE1_CONC_STR="${filtered# }"
fi

env_to_array() { read -r -a "$1" <<< "${2}"; }
env_to_array CONCURRENCIES  "$STAGE1_CONC_STR"
env_to_array PREFILL_LENGTHS "$PREFILL_LENGTHS_STR"
env_to_array DECODE_LENGTHS  "$DECODE_LENGTHS_STR"
env_to_array THROUGHPUT_SCENARIOS "$THROUGHPUT_SCENARIOS_STR"

# ---------------- v3.0: KV 容量探测 与 按长度的并发档定制 ----------------
# 目的: 长上下文场景的并发数被服务 KV 池硬约束(N×每请求token ≤ KV池),
#       照搬全局档位会超出容量 → 请求排队/抢占 → 吞吐数据失真(排队稳态当成容量平台)
METRICS_URL="${METRICS_URL:-${URL%/v1/completions}/metrics}"

detect_kv_capacity() {
    local v
    v=$(curl -s -m 10 "$METRICS_URL" 2>/dev/null \
        | grep -o 'kv_cache_size_tokens="[0-9]*"' | head -1 | grep -o '[0-9]*' || true)
    [[ -n "${v:-}" ]] && echo "$v" || echo 0
}

kv_init() {
    if (( KV_AUTOCONC )); then
        (( KV_CAPACITY_TOKENS <= 0 )) && KV_CAPACITY_TOKENS=$(detect_kv_capacity)
        if (( KV_CAPACITY_TOKENS > 0 )); then
            log "KV 自适应并发: 开启 | KV 池 ${KV_CAPACITY_TOKENS} token | max_num_seqs=${MAX_NUM_SEQS:-不限} | 边界档阈值 ${CONC_EDGE_TOL}x"
        else
            log "警告: KV 容量探测失败($METRICS_URL) → 退回全局并发档 (可显式 KV_CAPACITY_TOKENS=...)"
            KV_AUTOCONC=0
        fi
    else
        log "KV 自适应并发: 关闭 (全部使用全局并发档)"
    fi
}

# 按「每请求 token 占用」输出可用并发档: 全局档位中 ≤容量上限者 + 容量边界档
# 用法: conc_subset_for <每请求token> [候选档位串]
conc_subset_for() {
    local need="$1" pool="${2:-${CONCURRENCIES[*]}}"
    (( KV_AUTOCONC )) || { echo "$pool"; return 0; }
    (( need > 0 )) || { echo "$pool"; return 0; }
    local cap=$(( KV_CAPACITY_TOKENS / need ))
    (( MAX_NUM_SEQS > 0 && cap > MAX_NUM_SEQS )) && cap=$MAX_NUM_SEQS
    (( cap < 1 )) && { echo ""; return 0; }
    local out="" c maxc=0
    for c in $pool; do
        [[ "$c" =~ ^[0-9]+$ ]] || continue
        if (( c <= cap )); then out="$out $c"; (( c > maxc )) && maxc=$c; fi
    done
    # 容量边界档: 边界显著高于已选最大档时追加, 用于测到 KV 池真实并发上限
    # 注意: 仅当边界档也在「用户指定的并发池」内才追加(用户用 CONCURRENCIES 限定档位时必须尊重,
    # 否则 A/B 对照会混入计划外档位, 破坏同参可比性)。dry-run/全量模式不受影响。
    if (( cap >= 2 )) && awk "BEGIN{exit !($cap > $maxc * $CONC_EDGE_TOL)}"; then
        local in_pool=0
        for c in $pool; do
            [[ "$c" == "$cap" ]] && in_pool=1 && break
        done
        (( in_pool )) && out="$out $cap"
    fi
    echo "${out# }"
}

# 该输入长度是否已越 TTFT SLA: 取该长度「最小并发档」的实测 TTFT 与 SLA 比较
# v3.0.1 修复: 结果文件在 pXXX_cN/<model>/parallel_N_number_M/benchmark_summary.json
# (三层深), 旧 glob pXXX_cN/benchmark_summary.json 永不匹配 → 判定恒为"未越线",
# 截断从未实时生效。改为 find 兼容任意层级, 同档多结果时取最新
prefill_len_over_sla() {
    local plen="$1" d f c best_c="" best_f=""
    for d in "$BASE_DIR/prefill/p${plen}_c"*; do
        [[ -d "$d" ]] || continue
        c=$(basename "$d" | sed -n 's/.*_c\([0-9]*\)$/\1/p')
        [[ -n "$c" ]] || continue
        f=$(find "$d" -name benchmark_summary.json 2>/dev/null | xargs -r ls -t 2>/dev/null | head -1)
        [[ -n "$f" ]] || continue
        if [[ -z "$best_c" ]] || (( c < best_c )); then best_c="$c"; best_f="$f"; fi
    done
    [[ -n "$best_f" ]] || return 1
    python3 - "$best_f" "$SLA_TTFT_MS_PREFILL" <<'PYEOF'
import json, sys
try:
    d = json.load(open(sys.argv[1])); sla = float(sys.argv[2])
except Exception:
    sys.exit(1)
v = d.get("TTFT (ms)")
if not isinstance(v, (int, float)):
    sys.exit(1)
sys.exit(0 if float(v) > sla else 1)
PYEOF
}

# ---------------- 结果目录(两阶段共用同一个目录, 幂等续跑依赖这一点) ----------------
# --resume 不带 -o 时, 自动定位该 profile 最新一轮结果目录(防呆: 免记时间戳, 也不会误开新目录)
BASE_DIR="$CLI_BASE_DIR"
if [[ -z "$BASE_DIR" && "$RESUME" == 1 ]]; then
    BASE_DIR=$(ls -1dt "$SCRIPT_DIR"/results/"${PROFILE_NAME}"-* 2>/dev/null | head -1 || true)
    if [[ -n "$BASE_DIR" ]]; then
        echo "[resume] 未指定 -o, 自动续跑最新结果目录: $BASE_DIR"
    fi
fi
if [[ -z "$BASE_DIR" ]]; then
    BASE_DIR="$SCRIPT_DIR/results/${PROFILE_NAME}-$(date +%Y%m%d-%H%M)"
fi

log() { echo "[$(date '+%F %T')] $*"; }

snapshot_meta() {
    local metadir="$BASE_DIR/meta"
    mkdir -p "$metadir"
    if [[ -n "${SERVER_INFO_URL:-}" ]]; then
        curl -s -m 10 -H "Authorization: Bearer ${API_KEY}" \
             "$SERVER_INFO_URL" -o "$metadir/server_info.json" 2>/dev/null \
        || curl -s -m 10 "$SERVER_INFO_URL" -o "$metadir/server_info.json" 2>/dev/null \
        || true
        [[ -s "$metadir/server_info.json" ]] || { rm -f "$metadir/server_info.json"; log "警告: server_info 快照失败(不影响压测)"; }
        if [[ -s "$metadir/server_info.json" ]] && ! python3 -c "import json;json.load(open('$metadir/server_info.json'))" 2>/dev/null; then
            rm -f "$metadir/server_info.json"; log "警告: server_info.json 非法 JSON, 已丢弃"
        fi
    fi
    # SERVE_CFG: profile 人工核验的服务端配置快照 (补 /v1/models 缺失的 TP/seqs 等真实口径)
    if [[ -n "${SERVE_CFG:-}" ]]; then
        printf '%s\n' "${SERVE_CFG}" > "$metadir/serve_cfg.txt"
    fi
    local gitver
    gitver="$(cd "$SCRIPT_DIR" && git describe --tags --always --dirty 2>/dev/null || echo no-git)"
    cat > "$metadir/run_meta.txt" <<EOF
run_time      : $(date '+%F %T')
launcher_host : $(hostname)
project       : ${QB_PROJECT}
profile       : ${PROFILE_NAME}
title         : ${TITLE:-}
url           : ${URL}
model         : ${MODEL}
tokenizer     : ${TOKENIZER}
script_ver    : ${gitver}
quick_mode    : ${QUICK}
resume        : ${RESUME}
adaptive      : ${ADAPTIVE} (midpoint_drop=${MIDPOINT_DROP_PCT}% recover=${MIDPOINT_RECOVER})
sla_ttft_ms   : prefill=${SLA_TTFT_MS_PREFILL} decode=${SLA_TTFT_MS_DECODE} throughput=${SLA_TTFT_MS_THROUGHPUT}
matrix_conc   : ${CONCURRENCIES[*]}
prefill_lens  : ${PREFILL_LENGTHS_STR}
decode_lens   : ${DECODE_LENGTHS_STR}
throughput_scn: ${THROUGHPUT_SCENARIOS[*]}
num_requests  : ${NUM_REQUESTS}   warmup: ${WARMUP_NUM}
kv_autoconc   : ${KV_AUTOCONC}  kv_pool_tokens=${KV_CAPACITY_TOKENS}  max_num_seqs=${MAX_NUM_SEQS:-0}  edge_tol=${CONC_EDGE_TOL}
len_stop_sla  : ${PREFILL_LEN_STOP_ON_SLA}  (prefill 长度自适应截断)
duration_s    : prefill=${PREFILL_DURATION} decode=${DECODE_DURATION} throughput=${THROUGHPUT_DURATION}
seed          : ${SEED}
compare_dir   : ${COMPARE_DIR:-}
EOF
    log "meta 快照完成 → ${BASE_DIR#$SCRIPT_DIR/}/meta/"
}

# ---------------- evalscope 公共参数(与 gradient_bench/quickbench 完全一致) ----------------
COMMON="--model $MODEL --url $URL --api-key $API_KEY --tokenizer-path $TOKENIZER \
--dataset random --no-test-connection --no-timestamp --seed $SEED --warmup-num $WARMUP_NUM"

# ---------------- 单项压测 ----------------
RESULTS=()
run_bench() {
    local name="$1"; shift
    local outdir="$BASE_DIR/$name"
    local marker="$outdir/$MARKER"

    if (( DRY_RUN )); then
        log "[dry-run] 计划项: $name  (params: $*)"
        RESULTS+=("$name:dry")
        return 0
    fi
    if (( RESUME )) && [[ -f "$marker" ]]; then
        log "跳过(已完成): $name"
        RESULTS+=("$name:skip")
        return 0
    fi
    rm -rf "$outdir"; mkdir -p "$outdir"
    log ">>> 压测: $name"
    local rc=0
    # 注意: 管道后不得接 `|| xxx`, 否则 PIPESTATUS 会被兜底命令重置导致误判成功;
    # grep 无匹配返回 1 无妨(脚本未开 set -e), rc 只取 evalscope 的退出码
    evalscope perf $COMMON --outputs-dir "$outdir" "$@" 2>&1 | tee "$outdir/run.log" | grep -E "Benchmarking|Starting benchmark"
    rc=${PIPESTATUS[0]}
    if (( rc == 0 )); then
        touch "$marker"
        RESULTS+=("$name:ok")
    else
        RESULTS+=("$name:FAIL(rc=$rc)")
        log "!!! 失败: $name (rc=$rc), 详情见 $outdir/run.log"
    fi
    return $rc
}

# ---------------- 三组矩阵执行(group 子集) ----------------
# prefill 组: 输入长度 × 并发, max_tokens=2
# v3.0: 长度自适应截断(单流 TTFT 越 SLA 即停更长档) + KV 容量裁剪该长度的并发档
run_group_prefill() {
    local conc_str="$1"
    local cut_file="$BASE_DIR/meta/prefill_len_cut.txt"
    local cut_len=""
    # 长度止损开关关闭时不读截断文件(--no-len-stop 兜底补跑/全量重测必须能越过既有截断点)
    (( PREFILL_LEN_STOP_ON_SLA )) && [[ -f "$cut_file" ]] && cut_len=$(sort -n "$cut_file" 2>/dev/null | head -1)
    local plen sub par
    for plen in "${PREFILL_LENGTHS[@]}"; do
        if [[ -n "$cut_len" ]] && (( plen > cut_len )); then
            log "长度截断生效: 跳过 p${plen} (p${cut_len} 最小并发档 TTFT 已越 SLA)"
            continue
        fi
        sub=$(conc_subset_for $(( plen + 2 )) "$conc_str")
        if [[ -z "$sub" ]]; then
            log "跳过 p${plen}: KV 池(${KV_CAPACITY_TOKENS} token) 不足以支撑 1 并发"
            continue
        fi
        local -a sarr; read -r -a sarr <<< "$sub"
        log "p${plen}: 并发档 [${sarr[*]}]"
        for par in "${sarr[@]}"; do
            run_bench "prefill/p${plen}_c${par}" \
                --min-prompt-length "$plen" --max-prompt-length "$plen" \
                --max-tokens 2 --min-tokens 2 \
                --parallel "$par" -n "$NUM_REQUESTS" \
                --duration "$PREFILL_DURATION" || true
        done
        # 长度自适应截断判据: 本长度最小并发档实测 TTFT 越 SLA → 更长档无意义
        if (( PREFILL_LEN_STOP_ON_SLA )) && [[ -z "$cut_len" ]]; then
            if prefill_len_over_sla "$plen"; then
                log "长度自适应截断: p${plen} 最小并发档 TTFT > SLA ${SLA_TTFT_MS_PREFILL}ms → 停止更长长度档"
                mkdir -p "$BASE_DIR/meta"; echo "$plen" >> "$cut_file"
                cut_len="$plen"
            fi
        fi
    done
}
# decode 组: 输出长度 × 并发, prompt=32 (KV 裁剪按 prompt+输出长)
run_group_decode() {
    local conc_str="$1"
    local dlen sub par
    for dlen in "${DECODE_LENGTHS[@]}"; do
        sub=$(conc_subset_for $(( dlen + 32 )) "$conc_str")
        if [[ -z "$sub" ]]; then
            log "跳过 d${dlen}: KV 池(${KV_CAPACITY_TOKENS} token) 不足以支撑 1 并发"
            continue
        fi
        local -a sarr; read -r -a sarr <<< "$sub"
        for par in "${sarr[@]}"; do
            run_bench "decode/d${dlen}_c${par}" \
                --min-prompt-length 32 --max-prompt-length 32 \
                --max-tokens "$dlen" --min-tokens "$dlen" \
                --parallel "$par" -n "$NUM_REQUESTS" \
                --duration "$DECODE_DURATION" || true
        done
    done
}
# throughput 组: 多场景 (输入:输出) × 并发; 目录名 in<输入>_out<输出>_c<并发>
# 默认场景 512:128 与旧版 single-scenario 结果语义一致(绘图侧归并为同一场景)
run_group_throughput() {
    local conc_str="$1"
    local sc in out sub par
    for sc in "${THROUGHPUT_SCENARIOS[@]}"; do
        in="${sc%%:*}"; out="${sc##*:}"
        if [[ ! "$in" =~ ^[0-9]+$ || ! "$out" =~ ^[0-9]+$ ]]; then
            log "警告: 场景格式非法 '$sc' (应形如 10240:256), 已跳过"
            continue
        fi
        sub=$(conc_subset_for $(( in + out )) "$conc_str")
        if [[ -z "$sub" ]]; then
            log "跳过场景 in${in}/out${out}: KV 池(${KV_CAPACITY_TOKENS} token) 不足以支撑 1 并发"
            continue
        fi
        local -a sarr; read -r -a sarr <<< "$sub"
        log "场景 in${in}/out${out}: 并发档 [${sarr[*]}]"
        for par in "${sarr[@]}"; do
            run_bench "throughput/in${in}_out${out}_c${par}" \
                --min-prompt-length "$in" --max-prompt-length "$in" \
                --max-tokens "$out" --min-tokens "$out" \
                --parallel "$par" -n "$NUM_REQUESTS" \
                --duration "$THROUGHPUT_DURATION" || true
        done
    done
}

run_groups() {
    local conc_str="$1"
    if [[ ",$RUN_GROUPS," == *,prefill,* ]];     then run_group_prefill "$conc_str"; fi
    if [[ ",$RUN_GROUPS," == *,decode,* ]];      then run_group_decode "$conc_str"; fi
    if [[ ",$RUN_GROUPS," == *,throughput,* ]];  then run_group_throughput "$conc_str"; fi
}

# ---------------- SLA 摘要: 峰值吞吐 + SLA 内峰值(TTFT 可容忍范围内) ----------------
# 读 summary JSON 的字段, 输出四行/组: 总峰值@并发 / SLA 内峰值@并发 / TTFT 是否越限
sla_summary() {
    command -v python3 >/dev/null 2>&1 || return 0
    [[ -d "$BASE_DIR" ]] || return 0
    python3 - "$BASE_DIR" "$RUN_GROUPS" \
             "$SLA_TTFT_MS_PREFILL" "$SLA_TTFT_MS_DECODE" "$SLA_TTFT_MS_THROUGHPUT" <<'PYEOF'
import glob, json, os, re, sys
base, groups = sys.argv[1], sys.argv[2]
sla = {"prefill": float(sys.argv[3]), "decode": float(sys.argv[4]), "throughput": float(sys.argv[5])}
YKEYS = {"prefill": ("Total Throughput (tok/s)",), "decode": ("Output Throughput (tok/s)",),
         "throughput": ("Output Throughput (tok/s)",)}
LENRE = {"prefill": re.compile(r"^p(\d+)_"), "decode": re.compile(r"^d(\d+)_"), "throughput": None}
def scen_key(name):
    """throughput 场景 key: in<X>_out<Y>_c<N> → (X,Y); 旧格式 c<N> → 默认场景 (512,128)"""
    m = re.match(r"^in(\d+)_out(\d+)_c\d+$", name)
    if m:
        return (int(m.group(1)), int(m.group(2)))
    if re.match(r"^c\d+$", name):
        return (512, 128)
    return (0, 0)
def g(d, *keys):
    for k in keys:
        v = d.get(k)
        if isinstance(v, (int, float)) and v is not None:
            return float(v)
    return None
def len_of(group, name):
    if group == "throughput":
        return scen_key(name)
    rx = LENRE[group]
    m = rx.match(name)
    return int(m.group(1)) if m else 0
def conc_of(d, name):
    c = g(d, "Concurrency")
    if c:
        return int(c)
    m = re.search(r"_c(\d+)$", name)
    return int(m.group(1)) if m else 1
print("------------- SLA 摘要 (TTFT 可容忍范围内 = 服务性能上限) -------------")
for group in ("prefill", "decode", "throughput"):
    if f",{groups},".find(f",{group},") < 0:
        continue
    series = {}
    for p in glob.glob(os.path.join(base, group, "**", "benchmark_summary.json"), recursive=True):
        name = os.path.relpath(p, base).split(os.sep)[1]
        try:
            d = json.load(open(p))
        except Exception:
            continue
        y = g(d, *YKEYS[group])
        if y is None:
            continue
        series.setdefault(len_of(group, name), []).append((conc_of(d, name), y, g(d, "TTFT (ms)")))
    if not series:
        continue
    unit = "TotalTP" if group == "prefill" else "OutTP"
    for ln in sorted(series):
        dd = {}
        for c, y, t in sorted(series[ln]):
            if c not in dd or y < dd[c][0]:
                dd[c] = (y, t)
        pts = sorted((c, y, t) for c, (y, t) in dd.items())
        pk = max(pts, key=lambda t: t[1])
        ok = [t for t in pts if t[2] is not None and t[2] <= sla[group]]
        okm = max(ok, key=lambda t: t[1]) if ok else None
        if group == "throughput":
            lnstr = f"in{ln[0]}/out{ln[1]}"
        elif group == "prefill":
            lnstr = f"in={ln}"
        else:
            lnstr = f"out={ln}"
        print(f"[{group:10s}|{lnstr:>15}] SLA(TTFT≤{sla[group]:.0f}ms): {unit} 峰值 {pk[1]:.0f} @c{pk[0]}"
              + (f" (TTFT {pk[2]:.0f}ms)" if pk[2] is not None else "")
              + (f" | SLA 内峰值 {okm[1]:.0f} @c{okm[0]} (TTFT {okm[2]:.0f}ms)" if okm
                 else " | 全部档位 TTFT 超限 — 上限在更低并发, 建议补测小并发档"))
print("---------------------------------------------------------------------")
PYEOF
}

# ---------------- Stage2: 断崖插值补测 ----------------
# 机巡 Stage1 各组吞吐曲线, 每个断崖(相邻档跌幅>阈值且未收复)在 [a,b] 内插 sqrt(a*b);
# 已测过/距现有档 <10% 的插值跳过; 返回去空格后的新档位串
pick_midpoints() {
    python3 - "$BASE_DIR" "$RUN_GROUPS" "$MIDPOINT_DROP_PCT" "$MIDPOINT_RECOVER" <<'PYEOF'
import glob, json, os, sys
base, groups = sys.argv[1], sys.argv[2]
drop_thr, recover = float(sys.argv[3]) / 100.0, float(sys.argv[4])
YKEYS = {"prefill": ("Total Throughput (tok/s)",), "decode": ("Output Throughput (tok/s)",),
         "throughput": ("Output Throughput (tok/s)",)}
def g(d, *keys):
    for k in keys:
        v = d.get(k)
        if isinstance(v, (int, float)) and v is not None:
            return float(v)
    return None
existing = set()
proposals = []
for group in ("prefill", "decode", "throughput"):
    if f",{groups},".find(f",{group},") < 0:
        continue
    # 按"负载长度"分组: prefill=输入长度, decode=输出长度, throughput 恒为一组
    # (断崖判定必须同长度曲线内比较, 否则不同长度混桶会误判假断崖)
    import re as _re
    series = {}
    for p in glob.glob(os.path.join(base, group, "**", "benchmark_summary.json"), recursive=True):
        name = os.path.relpath(p, base).split(os.sep)[1]
        try:
            d = json.load(open(p))
        except Exception:
            continue
        c = g(d, "Concurrency")
        y = g(d, *YKEYS[group])
        if not c or y is None:
            continue
        if group == "throughput":
            mm2 = _re.match(r"^in(\d+)_out(\d+)_c\d+$", name)
            ln = (int(mm2.group(1)), int(mm2.group(2))) if mm2 else (512, 128)   # 旧格式 c<N> = 默认场景
        else:
            mm = _re.match(("p" if group == "prefill" else "d") + r"(\d+)_", name)
            if not mm:
                continue
            ln = int(mm.group(1))
        series.setdefault(ln, {}).setdefault(int(c), []).append(y)
    for ln, cs_map in series.items():
        cs = sorted(cs_map)
        existing.update(cs)
        for i in range(1, len(cs)):
            a, b = cs[i-1], cs[i]
            y0 = min(cs_map[a]); y1 = min(cs_map[b])   # 同档多轮取最差, 防误判
            if y0 <= 0 or y1 >= y0 * (1 - drop_thr):
                continue
            m = int(round((a * b) ** 0.5))
            if m in existing or m <= a or m >= b:
                continue
            proposals.append((group, ln, a, b, m))
out, seen = [], set()
for group, ln, a, b, m in sorted(set(proposals), key=lambda t: t[4]):
    if any(abs(m - e) < 0.1 * e for e in existing) or m in seen:
        continue
    seen.add(m)
    out.append(str(m))
print(" ".join(out))
PYEOF
}

# ---------------- 依赖与连通预检 ----------------
PREFLIGHT=$(curl -s -m 10 -H "Authorization: Bearer ${API_KEY}" -o /dev/null -w '%{http_code}' "${URL%/v1/completions}/health" 2>/dev/null || echo 000)
if [[ "$PREFLIGHT" != "200" ]]; then
    log "警告: /health 返回 $PREFLIGHT (非 200), 服务可能未就绪——10 秒后仍继续(部分网关不实现 /health)"
    sleep 10
fi
if (( ! DRY_RUN )) && ! command -v evalscope >/dev/null 2>&1; then
    log "错误: evalscope 不在 PATH —— 请先激活压测环境(conda activate ...), 避免整轮空跑"
    exit 3
fi

kv_init
snapshot_meta
log "目标: $MODEL @ $URL"
log "结果目录: $BASE_DIR"
log "Stage1 矩阵: ${RUN_GROUPS} | 并发[${CONCURRENCIES[*]}] | prefill[${PREFILL_LENGTHS[*]}] | decode[${DECODE_LENGTHS[*]}]"
log "throughput 场景(输入:输出): ${THROUGHPUT_SCENARIOS[*]}"
log "参数: ${NUM_REQUESTS}req/项 warmup=${WARMUP_NUM} | SLA_TTFT(ms): prefill=${SLA_TTFT_MS_PREFILL} decode=${SLA_TTFT_MS_DECODE} throughput=${SLA_TTFT_MS_THROUGHPUT}"
(( ADAPTIVE )) && log "自适应细化: 开启 (断崖判定 跌幅>${MIDPOINT_DROP_PCT}% 且未收复 ${MIDPOINT_RECOVER})" || log "自适应细化: 关闭 (--no-adaptive)"

START_TS=$(date +%s)

# ================= Stage1: 粗扫 =================
log "========== Stage1: 全档粗扫 =========="
BASE_DIR="$BASE_DIR" run_groups "${CONCURRENCIES[*]}"

if (( DRY_RUN )); then
    log "========== dry-run 结束: 计划 ${#RESULTS[@]} 项 (未实际压测, 未发送任何请求) =========="
    exit 0
fi

ELAPSED_S1=$(( $(date +%s) - START_TS ))
log "Stage1 完成: ${#RESULTS[@]} 项, 耗时 $((ELAPSED_S1/60))m$((ELAPSED_S1%60))s"
(( ${#RESULTS[@]} == 0 )) && { log "错误: 0 项压测被执行 — 检查 -g 分组名(可用: prefill,decode,throughput)"; exit 2; }

FAILS=0
for r in "${RESULTS[@]}"; do [[ "$r" == *FAIL* ]] && { echo "  $r"; FAILS=$((FAILS+1)); }; done
if (( FAILS > 0 )); then
    log "Stage1 失败项: ${FAILS} (可用 --resume 续跑; 不进入 Stage2)"
    exit 1
fi

# Stage1 收尾: 出图 + SLA 摘要
if (( RUN_PLOT )); then
    log ">>> Stage1 汇总: pdt-plot.py"
    PLOT_ARGS=("$BASE_DIR" --title "${TITLE:-}")
    [[ -n "${COMPARE_DIR:-}" ]] && PLOT_ARGS+=(--compare "$COMPARE_DIR" --compare-label "${COMPARE_LABEL:-baseline}")
    python3 "$SCRIPT_DIR/pdt-plot.py" "${PLOT_ARGS[@]}" || log "警告: pdt-plot.py 出错(压测数据不受影响), 可稍后单独重跑"
fi
sla_summary

# ================= Stage2: 断崖插值细化 =================
FINAL_FAILS=0
if (( ADAPTIVE )); then
    log "========== Stage2: 断崖区间插值细化 =========="
    DONE_MARK="$BASE_DIR/meta/stage2_done"
    if (( RESUME )) && [[ -f "$DONE_MARK" ]]; then
        log "Stage2 已完成过(--resume), 跳过。如需强制重做: rm $DONE_MARK"
    else
        log "Stage2 细化档位继续写入同一目录: $BASE_DIR"
        LAST_PROPOSALS=""
        for round in 1 2 3; do
            PROPOSALS=$(BASE_DIR="$BASE_DIR" pick_midpoints)
            [[ -z "$PROPOSALS" ]] && { log "无新断崖插值点, 细化收敛"; break; }
            [[ "$PROPOSALS" == "$LAST_PROPOSALS" ]] && { log "插值点与上轮相同, 防循环终止"; break; }
            LAST_PROPOSALS="$PROPOSALS"
            log "第 $round 轮细化: 新增并发档 [$PROPOSALS]"
            S2_START=$(date +%s)
            BASE_DIR="$BASE_DIR" run_groups "$PROPOSALS"
            log "细化轮 $round 耗时 $(( ($(date +%s) - S2_START)/60 ))m$(( ($(date +%s) - S2_START)%60 ))s"
        done
        # 细化轮失败项统计(只查本轮 RESULTS 中 FAIL)
        for r in "${RESULTS[@]}"; do [[ "$r" == *FAIL* ]] && { echo "  $r"; FINAL_FAILS=$((FINAL_FAILS+1)); }; done
        (( FINAL_FAILS == 0 )) && touch "$DONE_MARK"
        if (( RUN_PLOT )); then
            log ">>> Stage2 重出图(合并全部档位)"
            PLOT_ARGS=("$BASE_DIR" --title "${TITLE:-}")
            [[ -n "${COMPARE_DIR:-}" ]] && PLOT_ARGS+=(--compare "$COMPARE_DIR" --compare-label "${COMPARE_LABEL:-baseline}")
            python3 "$SCRIPT_DIR/pdt-plot.py" "${PLOT_ARGS[@]}" || log "警告: pdt-plot.py 出错(压测数据不受影响)"
        fi
        sla_summary
    fi
fi

# ---------------- 最终收尾 ----------------
ELAPSED=$(( $(date +%s) - START_TS ))
log "=============================================="
log "PDT-bench 完成: 总耗时 $((ELAPSED/60))m$((ELAPSED%60))s"
log "结果目录(以最终一次输出为准): $BASE_DIR"
(( FINAL_FAILS > 0 )) && log "Stage2 失败项: ${FINAL_FAILS} (可用 --resume 续跑)"
log "=============================================="
exit $(( FINAL_FAILS > 0 ? 1 : 0 ))
