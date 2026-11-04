# PDT-bench — Prefill / Decode / Throughput 推理服务压测系统

由 `quickbench`（2026-09-17）← `gradient_bench`（2026-09-04）演进而来的通用化推理压测系统：
**一份 profile → 一条命令 → 全档粗扫 + 自适应细化 + 6 图 + 3 CSV + REPORT.md（含 SLA 内峰值）+ 基线 A/B 对比**。

压测矩阵与 evalscope 参数向下兼容：旧 quickbench / gradient_bench 结果目录可直接用
`pdt-plot.py` 重出报告、直接作为 `--compare` 基线。

## 设计目标（相对 quickbench 的三处增强）

| 目标 | 实现 |
|---|---|
| **压出服务性能上限，且 TTFT 在可容忍范围内** | 每阶段结束输出 **SLA 摘要**：绝对峰值吞吐 + SLA 内峰值吞吐（`SLA_TTFT_MS_*` 三组独立阈值），REPORT.md 新增「SLA 内峰值」节与压榨率 |
| **梯度颗粒度：拐点前可以粗，拐点之后要细** | Stage1 对数 15 档粗扫（`1→512`）；Stage2 **自适应细化**：对每个吞吐断崖（相邻档跌幅 >15% 且未收复 90%）自动在区间内插值 `sqrt(a*b)` 补测，最多 3 轮直到收敛——**在性能拐点/悬崖附近自动加密颗粒度** |
| **throughput 压出可接受范围内最大吞吐** | 固定负载 in512/out128 全档扫描 + 悬崖检测 + SLA 判据；并发上限拉到 512（超出 `max_running_requests` 的档位为排队稳态，报告自动注明口径） |
| 测量窗口压实 | `NUM_REQUESTS` 默认 120→200，消除「并发 ≥ 请求数时容量封顶在 请求数/TPOT」的假天花板；容量专项可 `--num-requests 1000` |
| **长上下文长度梯度（v3.0）** | prefill 长度梯度可扩到 `524286`（≈ `max_model_len`），带**自适应截断**：某长度最小并发档 TTFT 越 SLA 即停止更长档——即「跑到接近拐点或接近 max_model_len 为止」 |
| **多场景吞吐（v3.0）** | throughput 从固定 in512/out128 扩为**场景列表**（如 AI agent 长输入 10K/20K/40K/60K/80K/100K × out256），逐场景出表、出图、判拐点与 SLA |
| **KV 容量自适应并发（v3.0）** | 运行时抓服务 `/metrics` 的 `kv_cache_size_tokens`，按「每请求 token 占用」裁剪各长度/场景的并发档，避免超出 KV 池产生排队/抢占假数据 |

## 两阶段运行模型（默认 `--adaptive` 开启）

```
Stage1  全档粗扫 (15 档 × 三组) ──→ pdt-plot 出图 + SLA 摘要
Stage2  机巡 Stage1 结果 ──→ 断崖区间插值补测 (幂等, --resume 跳过已完成项)
        ↑↓ 最多 3 轮, 直到无新断崖点收敛 ──→ 重出图 + 重出报告
```

两阶段写同一个结果目录；中断后重跑同一命令即可断点续跑（已完成项有 `.pdt_done`
标记自动跳过）。旧 quickbench 目录的标记是 `.qb_done`，补测时两种标记都会被识别。

## 目录结构

```
pdt-bench/
├── pdt-bench.sh             # 压测入口: profile 加载 → meta 快照 → Stage1 粗扫 → Stage2 细化
├── pdt-plot.py              # 结果汇总: 6 图 + 3 CSV + REPORT.md (+ SLA 节 + --compare 基线对比)
├── profiles/                # 目标服务配置(端点/模型/tokenizer/标题/基线)
│                            # 现行: gpu02-glm53flash-v1.conf (vLLM GLM-5.3-Flash FP8 / TP8 / ctx262144)
├── examples/                # 定向补测/矩阵覆盖示例(旧 qb-run-* 收敛而来)
├── skills/llm-serving-bench # 压测方法论 skill(矩阵设计/归因框架/口径纪律/坑清单)
└── results/                 # 每轮结果: <profile>-<YYYYMMDD-HHMM>/
    ├── prefill/  p<len>_c<par>/   benchmark_summary.json + run.log + .pdt_done
    ├── decode/   d<len>_c<par>/
    ├── throughput/ in<输入>_out<输出>_c<par>/   ← v3.0 多场景(旧结果 c<par>/ 视为 in512_out128)
    ├── meta/     server_info.json + run_meta.txt   ← 服务配置快照(A/B 证据链)
    ├── charts/   *.png
    ├── prefill_summary.csv / decode_summary.csv / throughput_summary.csv
    └── REPORT.md
```

## 快速开始

```bash
# 0. 压测环境(conda activate TEST 必须先做, 否则全矩阵失败)
source "$HOME/miniconda3/etc/profile.d/conda.sh" && conda activate TEST

# 1. 写/选 profile
vim profiles/gpu02-glm53flash-v1.conf

# 2. 冒烟(先验证连通/鉴权/tokenizer/指标全链)
CONCURRENCIES="4" NUM_REQUESTS=8 ./pdt-bench.sh -p gpu02-glm53flash-v1 -g throughput --no-plot

# 3. 全量两阶段(粗扫 + 自动细化, 视服务速度约 2.5-4 小时; 跑完自动出图出报告)
nohup ./pdt-bench.sh -p gpu02-glm53flash-v1 > launch.log 2>&1 &

# 常用变体
./pdt-bench.sh -p gpu02-glm53flash-v1 -g decode              # 只跑 decode 组
./pdt-bench.sh -p gpu02-glm53flash-v1 --no-adaptive          # 只 Stage1 粗扫(旧 quickbench 行为)
./pdt-bench.sh -p gpu02-glm53flash-v1 -q                     # 快速模式: 稀疏点+短时长, ~20 分钟
./pdt-bench.sh -p gpu02-glm53flash-v1 --max-conc 128         # 小 max_num_seqs 服务限制并发上限
./pdt-bench.sh -p gpu02-glm53flash-v1 --resume               # 断点续跑(自动找该 profile 最新目录)
./pdt-bench.sh -p gpu02-glm53flash-v1 --compare <旧目录> --compare-label v2

# -p 也接受文件名或路径, 与 profile 名等价
./pdt-bench.sh -p ./profiles/gpu02-glm53flash-v1.conf --dry-run

# 4. 手动重出图/报告(补测后、或改了绘图逻辑)
python3 pdt-plot.py results/gpu02-glm53flash-v1-<YYYYMMDD-HHMM> --title "..." \
    --compare <旧目录> --compare-label v2

# 长上下文 / AI agent 多场景专项
./pdt-bench.sh -p <profile> --dry-run                    # 只打印计划矩阵(含 KV 裁剪后并发档), 不发请求
./pdt-bench.sh -p <profile> --num-requests 1000          # 压实测量窗口
./pdt-bench.sh -p <profile> --scenarios "512:128 10240:256 102400:256"
./pdt-bench.sh -p <profile> --prefill-lens "8192 65536 524286"
./pdt-bench.sh -p <profile> --no-autoconc                # 关闭 KV 自适应并发裁剪
./pdt-bench.sh -p <profile> --no-len-stop                # 关闭 prefill 长度自适应截断

# 出报告时附加运行期 KV/显存监控节(采样文件由外部采集器产出)
python3 pdt-plot.py results/<结果目录> --monitor-tsv /tmp/pdt-monitor.tsv
```

## 长上下文梯度与多场景吞吐（v3.0）

### 1. 长度梯度与自适应截断

```
PREFILL_LENGTHS="8192 16384 32768 65536 131072 262144 524286"
PREFILL_LEN_STOP_ON_SLA=1
```

- 每个长度档跑完后，取该长度**最小并发档**的实测 TTFT 与 `SLA_TTFT_MS_PREFILL` 比较；
  越限则把该长度写入 `meta/prefill_len_cut.txt` 并跳过所有更长档（Stage2 细化同样跳过，幂等）
- **512K 档只能写 `524286`**：prefill 组固定 `max_tokens=2`，`prompt=524288` + 2 超出
  `max_model_len=524288` 会被 vLLM 拒绝（实测 `nsucc=0`），必须预留输出空间

### 2. KV 容量自适应并发

长上下文场景的并发数被服务 KV 池硬约束（`N × 每请求 token ≤ KV 池`），照搬全局 15 档会超容量、
把「排队/抢占稳态」误读成容量平台。开启 `KV_AUTOCONC=1`（默认）后：

```
每请求 token 占用 = 输入长度 + 输出长度        (prefill 组 = 输入长度 + 2)
cap = min(KV 池 / 每请求占用, MAX_NUM_SEQS)     (MAX_NUM_SEQS 取服务侧 max_num_seqs)
并发档 = 全局档位中 ≤ cap 者 + 容量边界档 cap(当 cap > 已选最大档 × CONC_EDGE_TOL)
```

实测推导（gpu-03 dsv4.1-flash，KV 池 4,310,120 token，`max_num_seqs=256`）：

| 场景 | 每请求 token | KV 上限 | 实际并发档 |
|---|---|---|---|
| in512/out128 | 640 | 256(封顶) | 1…256（13 档） |
| in10240/out256 | 10,496 | 256(封顶) | 1…256（13 档） |
| in40960/out256 | 41,216 | 104 | 1…96 + 104 |
| in102400/out256 | 102,656 | 41 | 1…32 + 41 |
| prefill in262144 | 262,146 | 16 | 1…16 |
| prefill in524286 | 524,288 | 8 | 1…8 |

`KV_CAPACITY_TOKENS` 默认运行时从 `${URL%/v1/completions}/metrics` 抓取；抓不到则退回全局档并告警。

### 3. 多场景吞吐

```
THROUGHPUT_SCENARIOS="512:128 10240:256 20480:256 40960:256 61440:256 81920:256 102400:256"
```

- 目录名 `in<输入>_out<输出>_c<并发>`；旧结果 `c<并发>` 与新命名的 `in512_out128_c<并发>`
  在绘图侧归并为**同一场景**，因此 `--compare` 可跨新旧命名对齐
- 逐场景输出：§三 全表、§四 拐点/悬崖、§五 SLA 内峰值、控制台 THROUGHPUT 段
- 多场景时额外生成 `charts/throughput_scenarios.png`

### 4. 请求数与时长口径（重要）

`evalscope` 的 `-n` 与 `--duration` 是**谁先到谁停**：

- 高并发档：请求先跑完 → `nreq = NUM_REQUESTS`（v3.0 提到 1000 后不再被封顶）
- 低并发档 / 长上下文档：`duration` 先到 → `nreq < NUM_REQUESTS`，这是**测量窗口截断，不是服务失败**
- 长上下文每档的请求数还受 GPU 算力硬约束（实测 prefill 平台约 310–326k tok/s），
  例如 1000 请求 × 102400 输入 ≈ 326 s 计算下限，120 s 窗口下实际完成约 370 请求
  （仍 ≥ 并发数 9 倍）。**逐档实际请求数记录在 CSV 的 `nreq` 列**，报告以真实值呈现

## SLA 判据（「可容忍的 TTFT 范围」怎么定义）

| 环境变量 | 默认 | 含义 |
|---|---|---|
| `SLA_TTFT_MS_PREFILL` | 15000 | prefill 组 TTFT 可容忍上限（长输入首 token 延迟天然高，放宽） |
| `SLA_TTFT_MS_DECODE` | 4000 | decode 组 TTFT 可容忍上限（短 prompt, 首 token 应快） |
| `SLA_TTFT_MS_THROUGHPUT` | 8000 | throughput 组 TTFT 可容忍上限 |
| `SLA_TTFT_MS` | — | 一行覆盖三组（上面三个可单独覆盖） |

输出两行关键结论（控制台 + REPORT.md「五、SLA 内峰值」节）：

```
[prefill   |      in=8192] SLA(TTFT≤15000ms): TotalTP 峰值 21000 @c192 (TTFT 18200ms) | SLA 内峰值 19800 @c128 (TTFT 12300ms)
[decode    |    out=2048] SLA(TTFT≤4000ms): OutTP 峰值 1450 @c64 (TTFT 5100ms) | SLA 内峰值 1390 @c48 (TTFT 3800ms)
```

读法：绝对峰值是**引擎能力**；SLA 内峰值才是**可交付的服务性能上限**；
压榨率 = SLA 内峰值/绝对峰值，越低说明「要多快」和「要多快出首 token」冲突越大。

## 压测矩阵（Stage1 默认）

| 组 | 扫描维度 | 固定参数 | 项目数 |
|---|---|---|---|
| prefill | len {128,2048,8192} × conc | max_tokens=2 | 3×15=45 |
| decode | len {64,512,2048} × conc | prompt=32 | 3×15=45 |
| throughput | conc | in512/out128 | 15 |

- 并发梯度：`1 2 4 8 16 24 32 48 64 96 128 192 256 384 512` — 对数间隔，
  拐点经验区 c16–c64 已有 24/32/48 密集档；**拐点/悬崖附近的更细档位由 Stage2 自动补**
- 每项 `NUM_REQUESTS=200` / `WARMUP_NUM=5` / 时长 40/40/45s / `SEED=42`
- 矩阵可用环境变量覆盖（同时会作用于 Stage1，细化逻辑不受影响）：
  `CONCURRENCIES="1 8 32" PREFILL_LENGTHS="2048" ./pdt-bench.sh -p ...`

v3.0 长上下文/多场景专项矩阵（矩阵在 profile 里用 `PREFILL_LENGTHS` / `THROUGHPUT_SCENARIOS`
配置，实例见 `examples/` 下的定向补测脚本；历史实例 `gpu03-dsv41f-long.conf` 已随仓库瘦身移除，
可从 git 历史取回）：

| 组 | 扫描维度 | 项目数（示例） |
|---|---|---|
| prefill | len {8192,16384,32768,65536,131072,262144,524286} × KV 裁剪后并发 | 62 |
| throughput | 7 场景（in512/out128 + 6 个 agent 长输入场景）× KV 裁剪后并发 | 73 |

`--dry-run` 可先打印完整计划项与裁剪后的并发档，用于**跑前核对矩阵与估时**，不发送任何请求。

### 参数优先级

`QUICK(-q) > CLI 显式参数 > profile > 环境变量 > 内置默认`

profile 中定义矩阵用 `PREFILL_LENGTHS` / `DECODE_LENGTHS` / `THROUGHPUT_SCENARIOS` / `CONCURRENCIES`
（脚本会在加载 profile 后二次求值），命令行对应 `--prefill-lens` / `--decode-lens` / `--scenarios`。

## Stage2 自适应细化细节

- 断崖判定：相邻并发档吞吐（prefill=TotalTP，decode/throughput=OutTP）跌幅
  `> MIDPOINT_DROP_PCT`(默认 15%)。凡跌幅超限的区间都插值加密——
  跌后不回是**容量边界**(饱和)，跌后回升是**悬崖震荡**(如图覆盖上限退坡)，
  两者的边界位置都要细颗粒度才定位得准
- 插值点 = `⌊sqrt(a×b)⌋`（对数中点）；距任一已有档 <10% 的丢弃（防死循环）
- 最多 3 轮；每轮只测新档位，全部落同一结果目录；`--resume` 幂等
- 慢引擎适配（TPOT>50ms 且输出 2048 时）沿用 skill 第 3 节口径：先裁矩阵再跑，
  细化只对已有档位生效，不会放大矩阵

## 输出解读

- **charts/prefill_benchmark.png** — c=1 基线: TTFT 与总吞吐 vs 输入长度
- **charts/prefill_conc_benchmark.png** — TTFT vs 并发(按长度, 标 knee)
- **charts/decode_benchmark.png** — c=1 基线: TPOT / OutTP vs 输出长度
- **charts/decode_conc_benchmark.png** — OutTP vs 并发(按长度, 标峰值)
- **charts/decode_conc_capacity.png** — **容量四宫格**: 总吞吐(标悬崖)/每流吞吐/TPOT/TTFT
- **charts/throughput_benchmark.png** — 主场景四宫格(标悬崖; 主场景取 meta `throughput_scn` 首项)
- **charts/throughput_scenarios.png** — 多场景 OutTP vs 并发对比(v3.0, 场景数 >1 时生成)
- **§八 运行期 KV/显存监控**（需 `--monitor-tsv`）— 压测期间对 `/metrics`(KV 使用率/在跑/等待请求) 与
  DCGM(FB_FREE) 周期采样，按档位聚合峰值，用于证明并发档未超出 KV 池并定位排队档位。含三项归因：
  - **排队根因**: 排队时刻 KV 低(远未触顶) ⇒ 批预算/调度准入瓶颈(`max_num_batched_tokens` 限制每步
    可准入的 prefill token 数，**扩容 KV 治不了**)；KV 高 ⇒ 容量不足，需裁并发
  - **prefix cache 命中率**(采样文件带 `prompt_tokens_total`/`prompt_tokens_cached_total` 两列累加计数器时
    自动按档位增量计算)。⚠ 吞吐按**全部输入 token** 计，命中缓存的 token 不消耗真实 prefill 计算——
    实测同档位因工作集从 200 涨到 1000 请求(命中率 95%→63%)吞吐相差 **16 倍**；命中率 ≥50% 时会打印
    警告并给出 `真实 prefill 速率 ≈ TotalTP × (1 − 命中率)`，**跨轮对比前必须对齐请求数/窗口/命中率**
  - **客户端口径 vs 折算真实 prefill**：表内直接并列「客户端 TotalTP / 命中率 / 折算真实 prefill / TTFT」，
    并给出两端档位折算复核。实测同长度 `c64`（命中 0.3%）报 38,426 tok/s、`c96`（命中 70.5%）报 82,128 tok/s，
    折算后为 38,311 / 24,239 tok/s —— **次序反转**，证明客户端口径的档位高低由命中率主导。
    逐档命中率跨度 ≥25% 时会警告「并发维度的吞吐振荡/悬崖可能主要是缓存波动而非服务能力变化」
  - **charts/monitor_runtime.png** — KV 使用率与在跑/等待请求的双面板时序图
  采样文件列数可混用(旧 7 列 / 新 9 列)，缺列则不出命中率、不伪造数据
- **REPORT.md** — 服务配置快照 + 三组表(throughput 逐场景) + 拐点/悬崖结论 + **SLA 内峰值节** + (可选)基线对比与悬崖位移 + **七、全矩阵明细**(prefill/decode 全量逐档 + throughput 逐场景, v3.0)

### 悬崖判定（`detect_cliffs`）

相邻并发档吞吐跌幅 >15% 且**之后某档回升到 ≥90% 前值** → 悬崖(跌后不回=饱和, 不算)。
典型成因: 并发超过 CUDA Graph 解码覆盖上限后回退 eager, 再随大批量回升(机制为推断, 非定论)。
Stage2 的补测会让悬崖两侧的档位密度提高，悬崖边界分辨率 ≈ ±sqrt(a×b) 级。

### 统计口径注意

- 并发 > `max_running_requests` 的档位是**排队稳态**(TTFT 含排队), 反映 SLA 视角而非引擎容量;
- 跨引擎(vLLM/sglang)结果不可直接等同;
- evalscope 的 `-n` 与 `--duration` **谁先到谁停**: 低并发档/长上下文档 `nreq < NUM_REQUESTS` 是
  **测量窗口截断**非服务失败, 逐档真实请求数见 CSV `nreq` 列;
- OutTP 含 prompt 吞吐混合口径, 纯生成吞吐看 decode 组 TPOT 与每流吞吐;
- 长上下文的并发档已按 KV 池裁剪, 跨长度比较吞吐时注意并发区间不同(见「KV 容量自适应并发」表);
- `--compare` 基线目录需与本轮同矩阵才有完整对齐表（不同矩阵时对齐表只列交集档）。

## 运行期禁忌

- **压测运行中不要覆盖 `pdt-bench.sh` / `pdt-plot.py`**：bash 按字节偏移增量读取脚本，
  文件在运行中被改写会导致「未预期的记号」类语法错误并中断后续逻辑。
  需要改脚本时先 `--resume` 停下来，或等本轮结束。
- 长矩阵务必用 `nohup` 起，`conda activate TEST` 必须先做（否则全矩阵失败）。
- 想先核对矩阵规模与估时，用 `--dry-run`，不要用真跑来试错。

## 旧 quickbench 结果兼容

- 旧结果目录直接 `python3 pdt-plot.py <旧目录>` 重出报告（自动补 SLA 节，SLA 用默认口径）;
- 旧目录补测：`CONCURRENCIES="96 128" ./pdt-bench.sh -p <profile> --resume -o results/<旧目录>`
  （不指定 `-o` 时 `--resume` 自动定位该 profile 最新结果目录）; `.qb_done`/`.pdt_done` 均识别;
- 旧 profile 无需改动即可使用; `SERVER_INFO_URL` 建议保留 `/get_server_info`。

## 依赖

压测机(sglang/vLLM 服务可达): `evalscope`(pip), `curl`, `bash 4+`, `python3 + matplotlib`(出图)。

## 演进沿革

| 版本 | 时间 | 说明 |
|---|---|---|
| gradient_bench.sh | 2026-09-04 | GLM-5.3-Flash 首轮压测工具（三组矩阵雏形） |
| quickbench | 2026-09-17 | profile 化 + meta 快照 + --resume + 自动出图出报告 |
| **PDT-bench** | 2026-09-21 | **自适应两阶段细化 + SLA 判据 + 并发梯度 1→512 + 请求数 200** |
| **PDT-bench v3.0** | 2026-09-22 | **长上下文长度梯度(≤524286)与 TTFT 自适应截断 + 多场景吞吐(AI agent 长输入) + KV 容量自适应并发裁剪 + 矩阵参数化(profile/CLI) + `--dry-run`；修复 run_meta 写空与 profile 覆盖顺序两处缺陷** |
