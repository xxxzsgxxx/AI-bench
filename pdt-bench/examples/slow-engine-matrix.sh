#!/bin/bash
# 示例: 慢引擎适配矩阵 (TPOT>50ms 且输出 2048 的引擎, 如 DSV4FV eager)
# 要点: 裁剪档位 + WARMUP_NUM=1(warmup 不计入统计口径), 详见 skills/llm-serving-bench 第 3 节
PROFILE="${PROFILE:-gpu02-glm53flash-v1}"   # 默认取仓库唯一 profile, 按目标用 PROFILE= 覆盖
WARMUP_NUM=1 NUM_REQUESTS=100 CONCURRENCIES="1 4 16 64 128 256 384 512" \
    ./pdt-bench.sh -p "$PROFILE" --no-adaptive ${RESULT_DIR:+-o "$RESULT_DIR"}
