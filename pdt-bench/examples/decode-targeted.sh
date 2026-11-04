#!/bin/bash
# 示例: decode 组定向补测 (换 profile 与目录后使用)
# 用法: 在 pdt-bench/ 下执行, 或按目标改 PROFILE/RESULT_DIR
# 说明: CONCURRENCIES 覆盖 Stage1 档位 → 只测指定档; --resume 幂等, 已完成项自动跳过
#       不指定 -o 时 --resume 自动定位该 profile 最新结果目录
PROFILE="${PROFILE:-gpu02-glm53flash-v1}"   # 默认取仓库唯一 profile, 按目标用 PROFILE= 覆盖
CONCURRENCIES="24 64 128 512" ./pdt-bench.sh -p "$PROFILE" -g decode --resume --no-plot ${RESULT_DIR:+-o "$RESULT_DIR"}
