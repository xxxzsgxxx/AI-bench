#!/bin/bash
# 示例: 高并发探容量 (throughput 组, 16 档到 c512)
# 用途: 小模型/高容量服务需要压到更高并发找悬崖与排队稳态边界
PROFILE="${PROFILE:-gpu02-glm53flash-v1}"   # 默认取仓库唯一 profile, 按目标用 PROFILE= 覆盖
CONCURRENCIES="1 2 4 8 16 32 64 128 192 256 320 384 448 512 640 768" ./pdt-bench.sh -p "$PROFILE" -g throughput --resume ${RESULT_DIR:+-o "$RESULT_DIR"}
