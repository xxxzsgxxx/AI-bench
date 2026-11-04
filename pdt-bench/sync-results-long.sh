#!/bin/bash
# 拉回 gpu03-dsv41f-long 补测产物到本机并提交 gitea(只拉白名单产物, 与 .gitignore 一致)
# 用法: ./sync-results-long.sh [远端结果目录名]  (默认 gpu03-dsv41f-long-20260922-1200)
set -euo pipefail
cd "$(dirname "$0")"

RDIR="${1:-gpu03-dsv41f-long-20260922-1200}"
# 拉取源与推送目标按实际环境注入, 不在仓库内保留内网地址与凭据
SRV="${SYNC_SRV:-user@127.0.0.1}"
SRC="${SYNC_SRC:-/opt/pdt-bench/results/$RDIR}"
DST="results/$RDIR"

echo "== 拉回 $SRC → $DST =="
mkdir -p "$DST"
# 白名单: REPORT.md / *.csv / charts/ / meta/ (results/** 默认忽略, 见 .gitignore)
rsync -a --include='REPORT.md' --include='*.csv' \
      --include='charts/' --include='charts/**' \
      --include='meta/' --include='meta/**' --exclude='*' \
      "$SRV:$SRC/" "$DST/"
echo "拉回完成:"
find "$DST" -type f | sed 's/^/  /' | head -20
echo "  ... 共 $(find "$DST" -type f | wc -l | tr -d ' ') 个文件"

echo
echo "== 数据完整性自检 =="
fail=0
[ -f "$DST/REPORT.md" ] || { echo "  ✗ 缺 REPORT.md"; fail=1; }
[ -f "$DST/prefill_summary.csv" ] || { echo "  ✗ 缺 prefill_summary.csv"; fail=1; }
[ -f "$DST/throughput_summary.csv" ] || { echo "  ✗ 缺 throughput_summary.csv"; fail=1; }
for c in throughput_benchmark throughput_scenarios prefill_conc_benchmark monitor_runtime; do
    [ -f "$DST/charts/$c.png" ] || { echo "  △ 缺 charts/$c.png (可能未启用对应开关)"; }
done
n_items=$(find "$DST" -name benchmark_summary.json 2>/dev/null | wc -l | tr -d ' ')
echo "  benchmark_summary.json 项数: $n_items (rsync 白名单不含, 仅远端留档; 本地 CSV 行数应与之对应)"
[ "$fail" = 0 ] || { echo "自检失败, 不提交"; exit 1; }
wc -l "$DST"/*.csv | sed 's/^/  /'

echo
echo "== gitea 提交 =="
git add -A results/"$RDIR"
git status --short results/"$RDIR" | head -8
if git diff --cached --quiet; then
    echo "无新增产物, 跳过提交"
else
    git -c user.name="pdt-bench" -c user.email="pdt-bench@localhost" \
        commit -q -m "results: gpu03-dsv41f-long 全量补测(REPORT/CSV/charts/meta) ${RDIR##*-}"
    # 推送地址含凭据, 由 GITEA_PUSH_URL 注入(如 http://user:token@host/org/repo.git)
    git push "${GITEA_PUSH_URL:?请先设置 GITEA_PUSH_URL(含凭据的结果仓库推送地址)}" main 2>&1 \
        | sed -E "s#//[^:]+:[^@]+@#//***@#g" | tail -1
fi
echo "== 完成 =="
