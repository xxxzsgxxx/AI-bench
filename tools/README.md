# tools

各类独立可执行工具。多数只依赖 Python 3 + torch，可直接拷到目标机器跑。

## gpu_compute_probe.py — GPU 精度能力探测与算力压测

`gpu_computility.py` 的升级版。旧版有三个会导致结论错误的问题：INT8 走
`matmul(a.float(), b.float())` 量到的是 FP32 算力，INT4 量到的是反量化开销，
且全程没有数值校验，测到「算错但更快」也会当成绩。

新版分四阶段：

| 阶段 | 内容 |
|---|---|
| 零 | 环境画像：卡/驱动/CUDA/SM 数/显存/L2、dtype、默认 TF32、第三方算子符号表 |
| 零之二 | Python 依赖诊断：逐项给出已装/缺失、影响哪些路径、安装命令、安装后验证命令 |
| 一 | 能力探测：逐条路径在独立子进程跑 512³ 并做数值校验，输出可用/不可用/原因 |
| 二 | 算力压测：多轮取中位、剔除首轮、报极差，同时记录物理卡号、SM 时钟、功耗、温度 |
| 三 | 结论摘要：每个精度取最优路径，标注未校验/存疑 |

### 快速开始

```bash
# 只查依赖与能力，不压测（换机器时先跑这个）
python3 tools/gpu_compute_probe.py --deps-only

# 正式压测（8192³ 与 16384³ 方阵）
python3 tools/gpu_compute_probe.py

# 非方阵 m,n,k 与真实 LLM 形状
python3 tools/gpu_compute_probe.py --shapes 4096,12288,4096 --llm-shapes

# 指定卡、输出 JSON
CUDA_VISIBLE_DEVICES=3 python3 tools/gpu_compute_probe.py --json out.json

# 只看某几条路径 / 列出所有路径
python3 tools/gpu_compute_probe.py --only fp8_tensorwise nvfp4_vllm
python3 tools/gpu_compute_probe.py --list-paths
```

### INT8 峰值路径需要编译一个小扩展

`torch._int_mm` 给 cublasLtMatmul 传 `algo=nullptr`、`workspace=0`，放弃算法搜索，
实测只有 cuBLASLt 直调的 1/3 吞吐。峰值路径需要一个自编译扩展：

```bash
bash tools/build_int8lt.sh
export INT8LT_SO=$PWD/tools/csrc/libint8lt.so
```

不编译也能跑，INT8 只会报 `torch._int_mm` 那一行（标为非峰值路径）。

### 可选依赖

都不影响 FP8/MXFP8/INT8 的主结论：

| 依赖 | 用途 | 缺失影响 |
|---|---|---|
| vLLM | NVFP4 路径、cutlass FP8 交叉核对 | 少两条路径 |
| FlashInfer | 第三方交叉验证 | 少三条 fi_* 路径 |
| ninja + nvcc | FlashInfer 的 JIT 后端 | fi_* 只剩 cudnn 后端 |
| cutlass_profiler | 官方内核枚举器对照 | `--cutlass` 不可用 |

`--deps-only` 会逐项打印本机缺什么、怎么装、装完怎么验。

### 口径（踩过的坑，不是偏好）

1. 每条路径必须做数值校验。FP8 传未转置的 B 会更快但算错。
2. 参考值必须与被测输入同源。用 bf16 原值当 fp8 量化输入的参考会得到 rel_max≈0.99 的假失败。
3. B 的方向分两类，方阵会完全掩盖差异，必须用非方阵校验：
   - 浮点与 fp8：`C = a @ b.T`，b 形状 `(n,k)`，fp8 必须传 `b.t()` 非连续视图
   - int8：`C = a @ b`，b 形状 `(k,n)`
4. 报结论用 K≥8192 并带极差。K=4096 在部分精度上极差可达 24%~26%，属时钟漂移。
5. 同精度不同路径的数字不可混用。INT8 的 cuBLASLt 直调与 `torch._int_mm` 差 3 倍，分两行报。
6. 打包 4bit 无法还原成浮点做参考时标注「未校验」，不能当成通过。

### 实测参考（RTX 5090 / sm_120，8192³，5~7 轮中位）

| 路径 | TFLOPS | 达成率 |
|---|---:|---:|
| INT8 cuBLASLt 直调 | 708.8 | 84.6% |
| INT8 torch._int_mm | 242.6 | 29.0% |
| FP8 tensorwise | 686.0 | 81.9% |
| FP8 vLLM cutlass | 476.4 | 56.8% |
| MXFP8 torch | 666.7 | 79.6% |
| NVFP4 vLLM | 1485.5 | 88.6% |

官方基准：RTX 5090 白皮书 Appendix A，FP8 用 838（FP16 累加档，不是 419），
INT8 838 TOPS，NVFP4 1676。实际卡间差异约 11%，报数必须带物理卡号。

## build_int8lt.sh

编译 `csrc/int8_gemm_lt.cu` 为 `csrc/libint8lt.so`，供上面的 INT8 峰值路径使用。
自动探测 `CUDA_HOME` / `CUDA_PATH` / `/usr/local/cuda` / PATH 里的 nvcc。

## 其它

- `auto_cutlass.sh`：CUTLASS 相关自动化
- `chatllm.py`：终端聊天客户端
- `collect-all.sh`：整机软硬件清单采集
- `gpu_computility.py`：上一代 GPU 算力测试（保留备查，新测量请用 gpu_compute_probe.py）
