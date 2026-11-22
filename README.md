# AI-bench

硬件性能测试与自动化基准测试工具集

## 功能特性
- 硬件信息采集（CPU/GPU/内存）
- 自动化性能基准测试
- 测试报告生成
- 系统资源监控

## 快速开始
```bash
git clone https://github.com/your-account/AI-bench.git
cd AI-bench
chmod +x *.sh
./install.sh
./main.sh
```

## GPU 精度算力测试

```bash
# 只查依赖与能力（换机器先跑这个，会打印缺什么、怎么装）
python3 tools/gpu_compute_probe.py --deps-only

# 正式压测：多轮中位、剔除首轮、报极差、每档数值校验
python3 tools/gpu_compute_probe.py --shapes 8192 --json out.json

# 列出所有测量路径
python3 tools/gpu_compute_probe.py --list-paths
```

覆盖 BF16/FP16/FP32/TF32、INT8（cuBLASLt 直调与 torch._int_mm 两条路径）、
FP8、MXFP8、NVFP4，可选 vLLM 与 FlashInfer 交叉核对。
详见 `tools/README.md`。

## 目录结构
```
├── modules/          # 功能模块
├── examples/         # 使用示例
├── sysinfo/          # 系统信息采集
├── tools/            # 独立工具（gpu_compute_probe.py 等）
├── docs/             # 文档
└── .github/workflows # CI/CD配置
```