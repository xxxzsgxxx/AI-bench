# NVIDIA GPU 服务器验收压测脚本集

面向多卡 NVIDIA GPU 服务器的离线验收与压测脚本，覆盖环境快照、显存和 P2P、卡间互连、NCCL、服务级并发压测与长跑稳定性。
测试拓扑、显存容量、并行度和模型名称均以现场配置为准；如果机器没有 NVLink，卡间通信需要重点观察 PCIe、NUMA 和 NCCL Transport。

## 覆盖范围检查

| 检查域 | 工具 | 覆盖内容 | 限制/口径 |
|---|---|---|---|
| GPU 身份与状态 | `10_gpu_inventory.py`、`00_env_snapshot.sh` | 卡数、名称、UUID、PCI BDF、vBIOS、驱动、显存、频率、功率、MIG、持久化模式、进程、Xid | 需要 `nvidia-smi`；查询不到写未测 |
| 主机基础 | `13_system_storage.py`、`00_env_snapshot.sh` | OS、CPU、NUMA、内存、块设备、PCIe、网络、工具可用性 | SMART 需 root；无工具记录 `missing_cmd` |
| GPU 显存与 P2P | `20_vram_p2p_check.py` | 显存全量写读、高地址段、legacy P2P 可达性与带宽 | 依赖 PyTorch/CUDA；接口成功不等于数据面正确 |
| 卡间互连 | `30_fabric_matrix.sh` | topo 分层、P2P 延迟/带宽、nvbandwidth 主机间/设备间 | 缺 `p2pBandwidthLatencyTest`/`nvbandwidth` 时标未测 |
| NCCL 通信 | `40_nccl_group.sh` | all_reduce、all_gather、reduce_scatter、alltoall；整组及子集 | 需要 `nccl-tests`；debug 与正式数据分开 |
| 显存/算力/热稳定 | `20`、`25_compute_precision.py`、`tools/gpu_compute_probe.py`（可选）、`gpu_burn`/自写负载 | 显存坏块、带宽、GEMM 精度与 TFLOPS、温度/功耗/降频/XID | 工具和 CUDA 版本按现场记录；无校验不判稳定 |
| 服务级推理 | `50_serve_bench.py` | OpenAI-compatible 并发阶梯、TTFT/TPOT、失败率、吞吐 | 需要服务已启动；tokenizer 影响长度口径 |
| 长跑 | `60_soak.sh` | 混合 prefill/decode、dmon、metrics、卡数守护、Xid | 需要服务和长时间窗口 |
| 汇总 | `summarize.py`、`run_all.sh` | 结果索引、报告和缺失项汇总 | 所有通过线以现场基线/验收单为准 |

仍未自动化的项目（须由现场手工或外部工具补测）：带外 BMC/SEL/PSU、磁盘 SMART/RAID 修复、RDMA 延迟/丢包、GDRCopy、模型能力评测和真实训练收敛。缺少结果时应在报告中写“未测”，不能写通过。

## 目录

| 文件 | 验什么 | 关键判据 |
|---|---|---|
| `00_env_snapshot.sh` | 前提固化：卡数、显存总量、驱动、拓扑、P2P 能力、NUMA、栈版本、源码补丁状态、dmesg 里的 Xid | 显存容量与验收单一致；源码补丁状态已记录；P2P 状态已记录 |
| `25_compute_precision.py` | 单卡 FP32/BF16/FP16 矩阵算力、中位/极差、有限值检查；无对应 CUDA 路径时标未测 | 需要 PyTorch/CUDA；不把未测写成通过 |
| `20_vram_p2p_check.py` | A 显存全量写读校验（覆盖高地址段）；B legacy P2P 可达性与带宽矩阵 | 逐卡 PASS 且高地址段无坏块；legacy P2P 不足 100% 要结合 nccl 结果判定 |
| `30_fabric_matrix.sh` | p2pBandwidthLatencyTest / nvbandwidth，按 topo 类型（PIX/PXB/PHB/SYS）分层统计 | 跨根端口那一层单独记录并解释 |
| `40_nccl_group.sh` | all_reduce / all_gather / reduce_scatter / alltoall，整组与授权子集对照 | Transport 必须全 P2P，出现 via SHM 时结合拓扑判定 |
| `50_serve_bench.py` | 服务级并发阶梯，逐请求 TTFT / TPOT / 吞吐 | 找吞吐拐点；单流与约定基线比较 |
| `60_soak.sh` | 混合负载长跑（长 prefill 与高并发 decode 交替） | 零失败、无掉卡、显存无增长、各卡利用率均衡 |
| `run_all.sh` | 串起上述流程并汇总 | 生成 `REPORT.md` |
| `summarize.py` | 汇总各专项 JSON/CSV 出报告 | 第 7 节是验收判据表 |
| `tools/mock_vllm.py` | 假 vLLM，用来在没有 GPU 的机器上验证压测脚本本身 | 只做自检 |

## 依赖

- 机器上：`nvidia-smi`、`python3`（vllm 环境里的 torch 供 20 号脚本用）、`dmesg` 需 sudo 才完整。
- 可选工具，缺了脚本会打印编译方式并跳过：
  - nccl-tests（`NCCL_TESTS=/path/to/build`）
  - cuda-samples 的 p2pBandwidthLatencyTest（`P2P_BIN=`）
  - nvbandwidth（`NVBW_BIN=`）
- 服务级压测需要 vLLM 已启动，默认打 `http://127.0.0.1:8000`。

## 快速开始

```bash
# 拷到机器上任意目录，先只跑离线项（约 10 到 20 分钟）
cd /data/bench && OUT=/data/bench/out/$(date +%F) ./run_all.sh

# 服务起来后加服务级阶梯与 24 小时长跑
BASE_URL=http://127.0.0.1:8000 MODEL=<served-name> \
  ./run_all.sh --serve --soak-hours 24

# 单跑某一项
OUT=/data/bench/out/$(date +%F) ./40_nccl_group.sh
python3 50_serve_bench.py --concurrency 1,32,128 --input-len 8192 --output-len 256
```

长跑建议按习惯放后台：

```bash
nohup OUT=/data/bench/out/soak-$(date +%F) HOURS=24 CONC=64 ./60_soak.sh > soak.out 2>&1 &
```

## NVIDIA GPU 通用注意点

1. 显存校验必须覆盖高地址段；只看总容量会漏掉高地址映射或坏块问题。
2. legacy `cudaDeviceEnablePeerAccess` 与 NCCL 实际走的 cuMem 路径不是一回事。前者失败但后者可用可能是软件栈行为，所以 20 号脚本的 P2P 结果不能单独下结论，要看 40 号的 Transport 计数。
3. 不同 PCIe 根端口、PCIe Switch、NUMA 和 NVLink 拓扑会导致明显不同的卡间带宽。40 号脚本的分组应按照现场拓扑和授权卡集合配置，至少覆盖整组与子集对照。
4. 如有 pinned host memory 或 CPU offload，宿主内存和 NUMA 绑核可能在关键路径上。00 号脚本会记录 NUMA 归属，压测时要确认进程绑在卡所在的那颗 CPU 上。
5. `lspci` 中 GPU 端点数量和实际可见卡数要同时记录；出现差值先核对设备枚举和上电状态，不自行认定为故障。
6. 最大上下文长度只是服务启动边界，不代表长上下文可用；`run_all.sh --serve` 里的 `CTX_LEN` 用来单独跑约定长度。
7. 不要用 `pkill -f vllm` 之类的通配符清理进程，命令行里带同样字符串会把当前 shell 一起杀掉，用 PID 文件或精确 PID。

## 输出结构

```
out/<ts>/
├── env/env-snapshot.txt          前提快照
├── 20_vram_p2p.json              显存与 P2P 结果
├── fabric/30_fabric.{json,csv}   互连分层结果
├── nccl/40_nccl.csv              集合通信结果
├── nccl/nccl-*.log               NCCL_DEBUG=INFO 原始日志，含 Transport 判定
├── 50_serve_*.{json,csv}         并发阶梯结果
├── 50_serve_*_detail.csv         逐请求明细，可用于画尾延迟
├── soak/                         长跑日志、dmon 采样、metrics 采样
└── REPORT.md                     汇总报告
```
