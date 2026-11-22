#!/usr/bin/env bash
# 编译 INT8 峰值路径所需的 cuBLASLt 直调扩展（libint8lt.so）。
#
# 为什么需要它：torch._int_mm 给 cublasLtMatmul 传 algo=nullptr、workspace=0，
# 放弃了算法搜索与 split-K，实测只有 cuBLASLt 直调的 1/3 吞吐。
# gpu_compute_probe.py 用本扩展测 INT8 的真实算力。
#
# 用法:
#   bash tools/build_int8lt.sh              # 自动探测 CUDA
#   CUDA_HOME=/usr/local/cuda-13.2 bash tools/build_int8lt.sh
#
# 产物: tools/csrc/libint8lt.so
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SRC="$HERE/csrc/int8_gemm_lt.cu"
OUT="$HERE/csrc/libint8lt.so"

if [[ ! -f "$SRC" ]]; then
  echo "找不到源码: $SRC" >&2
  exit 1
fi

# 选 nvcc：优先 CUDA_HOME / CUDA_PATH，其次 PATH
NVCC=""
for cuda in "${CUDA_HOME:-}" "${CUDA_PATH:-}" /usr/local/cuda; do
  if [[ -n "$cuda" && -x "$cuda/bin/nvcc" ]]; then
    NVCC="$cuda/bin/nvcc"
    break
  fi
done
if [[ -z "$NVCC" ]]; then
  NVCC="$(command -v nvcc || true)"
fi
if [[ -z "$NVCC" ]]; then
  echo "找不到 nvcc。请设置 CUDA_HOME 或把 nvcc 放进 PATH。" >&2
  echo "  export CUDA_HOME=/usr/local/cuda-13.2" >&2
  echo "  export PATH=\$CUDA_HOME/bin:\$PATH" >&2
  exit 1
fi

echo "使用 nvcc: $NVCC"
"$NVCC" --version | tail -2

# -lcublasLt 是唯一的外部依赖；不需要链接 cublas 或 cudart 的其它部分
"$NVCC" -O3 -shared -Xcompiler -fPIC "$SRC" -o "$OUT" -lcublasLt

echo
echo "编译完成: $OUT"
echo "使用方法:"
echo "  export INT8LT_SO=$OUT"
echo "  python3 tools/gpu_compute_probe.py --only int8_int8lt"
