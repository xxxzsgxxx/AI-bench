#!/usr/bin/env python3
"""GPU 精度支持能力探测 + 低精度 GEMM 算力压测（单文件，替代 gpu_computility.py）。

用法（在目标 GPU 机器上）:
    python3 gpu_compute_probe.py                     # 探测 + 压测默认尺寸
    python3 gpu_compute_probe.py --probe-only        # 只做能力探测
    python3 gpu_compute_probe.py --list-paths        # 列出所有路径
    python3 gpu_compute_probe.py --shapes 8192 16384
    python3 gpu_compute_probe.py --shapes 4096,12288,4096   # m,n,k 非方阵
    python3 gpu_compute_probe.py --llm-shapes        # 追加真实 LLM 形状
    python3 gpu_compute_probe.py --only fp8_tensorwise nvfp4_vllm
    python3 gpu_compute_probe.py --cutlass           # 追加 CUTLASS profiler
    CUDA_VISIBLE_DEVICES=3 python3 gpu_compute_probe.py --json out.json

四个阶段:
    阶段零  环境画像: 卡/驱动/CUDA/SM 数/显存/L2、dtype 支持、默认 TF32、
            第三方算子符号表、FlashInfer 各后端声明。
    阶段一  能力探测: 逐条路径在独立子进程里跑小尺寸并做数值校验，
            判定「可用 / 不可用 / 预期失败」，并记录失败原因。
            子进程隔离是必需的: 裸 FP4 输入会触发 device assert，
            在主进程里跑一次就会污染 CUDA 上下文，后续测量全部失效。
    阶段二  算力压测: 每条路径多轮取样、剔除首轮、报中位与极差，
            同时记录物理卡号、SM 时钟、功耗、温度，结果落 JSON。
    阶段三  结论摘要: 每个精度取最优路径，明确「该信哪个数」。

必须遵守的口径（踩过的坑，不是偏好）:
  1. 每个精度、每条路径都要数值校验。只测速度不校验，会把「算错但更快」
     当成成绩: FP8 传未转置的 B 会更快但结果全错。
  2. 参考值必须与被测输入同源。用 bf16 原值当 fp8 量化输入的参考，
     会得到 rel_max≈0.99 的假失败。
  3. B 的方向约定分两类，方阵会完全掩盖差异，必须用非方阵校验:
       浮点与 fp8 路径  C = a @ b.T，b 形状 (n,k)，fp8 必须传 b.t() 非连续视图
       int8 路径        C = a @ b，  b 形状 (k,n)，_int_mm 与 cuBLASLt 都如此
  4. 打包 4bit 无法还原成浮点做参考时，标注「未校验」，不能当成通过或失败。
  5. K=4096 的极差可达 24%~26%（时钟漂移），报结论用 K≥8192 并带极差。
  6. 同精度不同路径的数字不可混用: cuBLASLt 直调 INT8 与 torch._int_mm
     差 3 倍以上，必须分两行报。

依赖: 只要 torch。vLLM 可选（NVFP4 与 cutlass FP8 交叉路径），
      FlashInfer 可选（第三方核对），libint8lt.so 可选（INT8 峰值路径，用 INT8LT_SO 指定）。
"""
import argparse
import json
import os
import shutil
import statistics
import subprocess
import sys
import time
import traceback

# 脚本所在目录，用于定位同仓库的 csrc/libint8lt.so
_HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# 官方规格（TFLOPS）。只登记有明确来源的型号，匹配不到就不算达成率。
# FP8 分两档: 419 = FP32 累加, 838 = FP16 累加（白皮书 Appendix A）。
# 实测 sm120 上 cuBLAS 的 FP8 内核多按 FP16 累加执行，故达成率统一按 838。
# ---------------------------------------------------------------------------
OFFICIAL = {
    "rtx 5090": {
        "fp32_matmul": 104.8, "tf32_matmul": 104.8,
        "fp16_matmul": 419.0, "bf16_matmul": 209.5,
        "int8_int_mm": 838.0, "int8_int8lt": 838.0,
        "fp8_tensorwise": 838.0, "fp8_fast_accum": 838.0,
        "fp8_rowwise": 838.0, "fp8_vllm_cutlass": 838.0,
        "mxfp8_torch": 838.0, "nvfp4_vllm": 1676.0,
    },
    "h100": {"fp32_matmul": 67.0, "tf32_matmul": 494.5, "fp16_matmul": 989.4,
             "bf16_matmul": 989.4, "int8_int_mm": 1979.0,
             "int8_int8lt": 1979.0, "fp8_tensorwise": 1979.0},
    "h800": {"fp32_matmul": 67.0, "tf32_matmul": 494.5, "fp16_matmul": 989.4,
             "bf16_matmul": 989.4, "int8_int_mm": 1979.0,
             "int8_int8lt": 1979.0, "fp8_tensorwise": 1979.0},
}

# 达成率超过这个比例就标「存疑」。官方值是按参考时钟给的，桌面卡实际 boost
# 时钟更高，BF16 这类档真要跑出 107% 是可能的；但超过 130% 基本就是
# 拿错官方值或测到算错的东西了，必须人工复核。
PCT_SUSPICIOUS = 130.0

# 数值校验容差（max 归一化相对误差）。4bit 只有 16 个可表示值，容差天然大。
TOL = {"nvfp4_vllm": 0.35, "mxfp4_torch": 0.35, "default": 0.05}

# 纯 PyTorch / 已封装路径（探针与压测共用）
PATH_NAMES = [
    "bf16_matmul", "fp16_matmul", "fp32_matmul", "tf32_matmul",
    "int8_int_mm", "int8_int8lt",
    "fp8_tensorwise", "fp8_fast_accum", "fp8_rowwise", "fp8_vllm_cutlass",
    "mxfp8_torch", "e5m2_torch",
    "nvfp4_vllm", "nvfp4_torch_raw", "mxfp4_torch",
    # 第三方 kernel 库交叉验证；未安装则探测阶段直接判不可用
    "fi_fp8", "fi_mxfp8", "fi_fp4",
]

PRECISION_OF = {
    "bf16_matmul": "bfloat16/float32", "fp16_matmul": "float16/float32",
    "fp32_matmul": "float32/float32", "tf32_matmul": "tf32/float32",
    "int8_int_mm": "int8/int32", "int8_int8lt": "int8/int32(cuBLASLt)",
    "fp8_tensorwise": "float8_e4m3fn/float32",
    "fp8_fast_accum": "float8_e4m3fn/float16",
    "fp8_rowwise": "float8_e4m3fn/float32(rowwise)",
    "fp8_vllm_cutlass": "float8_e4m3fn/float32(cutlass)",
    "mxfp8_torch": "float8_e4m3fn/float32/blockwise:32",
    "e5m2_torch": "float8_e5m2/float32",
    "nvfp4_vllm": "float4_e2m1fn_x2/float32/blockwise:16",
    "nvfp4_torch_raw": "float4_e2m1fn_x2/float32(raw)",
    "mxfp4_torch": "float4_e2m1fn_x2/float32/blockwise:32",
    "fi_fp8": "float8_e4m3fn/float32(flashinfer)",
    "fi_mxfp8": "float8_e4m3fn/float32/blockwise:32(flashinfer)",
    "fi_fp4": "float4_e2m1fn_x2/float32/blockwise:16(flashinfer)",
}

# 预期必失败的路径：探测里只记录现象；探测失败就不进压测
EXPECT_FAIL = {"e5m2_torch", "nvfp4_torch_raw", "mxfp4_torch"}

# ---------------------------------------------------------------------------
# 依赖声明：每条路径需要什么、缺了怎么装、装完怎么验。
# 这部分是给「换了台机器跑，某档测不出来」时看的，
# 不能只说「失败」，要说清是缺模块、版本不匹配，还是硬件不支持。
# ---------------------------------------------------------------------------
REQUIREMENT_INFO = {
    "torch": {
        "why": "全部路径的基础。本脚本所有测量都经由 torch。",
        "install": "按显卡算力选官方 wheel，不要用系统 python 混装：\n"
                   "        python3 -m venv ~/gpuprobe-venv && source ~/gpuprobe-venv/bin/activate\n"
                   "        pip install torch --index-url https://download.pytorch.org/whl/cu130",
        "verify": "python -c 'import torch;print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'",
        "affects": "全部路径",
    },
    "vllm": {
        "why": "只有两条路径需要: nvfp4_vllm（scaled_fp4_quant + cutlass_scaled_fp4_mm）"
               "与 fp8_vllm_cutlass（cross-check）。FP8/MXFP8/INT8 的 torch 路径不需要它。",
        "install": "版本必须与现有 torch/CUDA 对齐，直接 pip install 会连 torch 一起换掉。\n"
                   "        推荐用独立 venv 继承系统包后只补 vLLM 本体：\n"
                   "        python3 -m venv --system-site-packages ~/vllm-env\n"
                   "        ~/vllm-env/bin/pip install --no-deps vllm==0.34.0\n"
                   "        或者直接用官方镜像跑本脚本：docker run --gpus all --ipc=host \\\n"
                   "          -v $PWD:/w -w /w vllm/vllm-openai:v0.34.0 python gpu_compute_probe.py",
        "verify": "python -c 'from vllm import _custom_ops as o;print(hasattr(o,\"cutlass_scaled_fp4_mm\"), hasattr(o,\"scaled_fp4_quant\"))'",
        "affects": "nvfp4_vllm、fp8_vllm_cutlass；fi_fp4 的量化准备也借它",
    },
    "flashinfer": {
        "why": "第三方交叉验证路径 fi_fp8 / fi_mxfp8 / fi_fp4。不是峰值路径，缺了不影响主结论。",
        "install": "pip install flashinfer-python==0.7.3 flashinfer-cubin==0.7.3\n"
                   "        只装 flashinfer-python 会提示 kernels are disabled（缺 cubin），"
                   "必须连 flashinfer-cubin 一起装。\n"
                   "        cutlass/cublas 等 JIT 后端还需要 ninja。",
        "verify": "python -c 'import flashinfer;print(flashinfer.__version__);print(hasattr(flashinfer,\"mm_fp8\"))'",
        "affects": "fi_fp8、fi_mxfp8、fi_fp4",
    },
    "sgl_kernel": {
        "why": "可选。SGLang 的同源低精度 kernel，可作为第三条交叉验证路径。",
        "install": "pip install sgl-kernel（版本需与 SGLang 对齐）；本脚本目前只探测符号，未接成测量路径。",
        "verify": "python -c 'import sgl_kernel;print([n for n in dir(sgl_kernel) if \"fp4\" in n])'",
        "affects": "仅符号探测",
    },
    "nvcc": {
        "why": "FlashInfer 的 JIT 后端需要 nvcc 与 CUDA_HOME/CUDA_PATH；"
               "只装 ninja 不够，两个都缺时报 'nvcc (CUDA_HOME, CUDA_PATH, PATH or "
               "/usr/local/cuda) or ninja (PATH) is missing'。",
        "install": "export CUDA_HOME=/usr/local/cuda-13.2; export PATH=$CUDA_HOME/bin:$PATH\n"
                   "        hash -r && nvcc --version",
        "verify": "nvcc --version | tail -2",
        "affects": "fi_* 的 JIT 后端",
    },
    "ninja": {
        "why": "FlashInfer 的 cutlass/cublas/auto 后端要现场 JIT 编译 kernel，没有 ninja 会直接报错。",
        "install": "pip install ninja   # 或 sudo apt install ninja-build",
        "verify": "which ninja && ninja --version",
        "affects": "fi_* 的 cutlass/cublas 后端；fi_fp8 的 cudnn 后端不需要",
    },
    "libint8lt": {
        "why": "INT8 峰值路径。torch._int_mm 放弃了算法搜索，实测只有它的 1/3。"
               "这个 .so 不在 PyPI，必须自己编译。",
        "install": "仓库已带源码 tools/csrc/int8_gemm_lt.cu，用自带脚本编译：\n"
                   "        bash tools/build_int8lt.sh\n"
                   "        或手工：nvcc -O3 -shared -Xcompiler -fPIC \\\n"
                   "          tools/csrc/int8_gemm_lt.cu -o tools/csrc/libint8lt.so -lcublasLt\n"
                   "        export INT8LT_SO=$PWD/tools/csrc/libint8lt.so\n"
                   "        不装也能跑，但 INT8 只有 torch._int_mm 那一行（会标为非峰值路径）。",
        "verify": "python -c 'import ctypes;l=ctypes.CDLL(\"$INT8LT_SO\");print(hasattr(l,\"int8lt_gemm\"))'",
        "affects": "int8_int8lt",
    },
    "pynvml": {
        "why": "可选。补充 NVML 层的驱动版本与显存信息，没有就用 nvidia-smi 兜底。",
        "install": "pip install nvidia-ml-py",
        "verify": "python -c 'import pynvml;pynvml.nvmlInit();print(pynvml.nvmlSystemGetDriverVersion())'",
        "affects": "阶段零的信息完整度",
    },
    "cutlass_profiler": {
        "why": "可选。NVIDIA 官方 GEMM 内核枚举器，用来对照 torch 路径。"
               "需要源码编译，且不同版本 kernel 命名不同。",
        "install": "git clone --depth 1 https://github.com/NVIDIA/cutlass.git ~/cutlass\n"
                   "        cmake -S ~/cutlass -B ~/cutlass/build -DCUTLASS_NVCC_ARCHS=120 \\\n"
                   "          -DCUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda-13.2\n"
                   "        cmake --build ~/cutlass/build --target cutlass_profiler -j\n"
                   "        export CUTLASS_PROFILER=~/cutlass/build/tools/profiler/cutlass_profiler",
        "verify": "cutlass_profiler --help | head -3",
        "affects": "--cutlass 阶段",
    },
    "dtype:float8_e8m0fnu": {
        "why": "MXFP8 的 block scale 类型。torch 2.6 以前的版本没有这个 dtype。",
        "install": "升级 torch 到 >= 2.6（sm120 建议 2.9 以上），无法单独安装。",
        "verify": "python -c 'import torch;print(hasattr(torch,\"float8_e8m0fnu\"))'",
        "affects": "mxfp8_torch、fi_mxfp8",
    },
    "dtype:float4_e2m1fn_x2": {
        "why": "FP4 打包 dtype。部分 torch 构建没有导出。",
        "install": "升级 torch；本机实测 2.14.0+cu130 可用。",
        "verify": "python -c 'import torch;print(hasattr(torch,\"float4_e2m1fn_x2\"))'",
        "affects": "nvfp4_vllm（量化输出类型）、nvfp4_torch_raw、mxfp4_torch",
    },
}

# 每条路径的依赖清单。用于失败时告诉用户到底缺什么。
PATH_REQUIRES = {
    "bf16_matmul": ["torch"], "fp16_matmul": ["torch"],
    "fp32_matmul": ["torch"], "tf32_matmul": ["torch"],
    "int8_int_mm": ["torch"],
    "int8_int8lt": ["torch", "libint8lt"],
    "fp8_tensorwise": ["torch"], "fp8_fast_accum": ["torch"],
    "fp8_rowwise": ["torch"], "fp8_vllm_cutlass": ["torch", "vllm"],
    "mxfp8_torch": ["torch", "dtype:float8_e8m0fnu"],
    "e5m2_torch": ["torch"],
    "nvfp4_vllm": ["torch", "vllm", "dtype:float4_e2m1fn_x2"],
    "nvfp4_torch_raw": ["torch", "dtype:float4_e2m1fn_x2"],
    "mxfp4_torch": ["torch", "dtype:float4_e2m1fn_x2"],
    "fi_fp8": ["torch", "flashinfer"],
    "fi_mxfp8": ["torch", "flashinfer", "dtype:float8_e8m0fnu"],
    "fi_fp4": ["torch", "flashinfer", "vllm", "dtype:float4_e2m1fn_x2"],
}

# 错误分类：把底层异常翻译成「是环境缺东西，还是硬件/库真的不支持」。
# 不做这一步，用户看到 NotImplemented / NOT_SUPPORTED 会误以为卡不行。
ERROR_HINTS = [
    ("No module named 'vllm'", "缺 Python 包 vllm", "vllm"),
    ("No module named 'flashinfer'", "缺 Python 包 flashinfer", "flashinfer"),
    ("No module named 'sgl_kernel'", "缺 Python 包 sgl-kernel", "sgl_kernel"),
    ("No such file or directory: 'ninja'", "缺 ninja（FlashInfer JIT 编译需要）", "ninja"),
    ("未找到可用的 libint8lt", "缺自编译的 libint8lt.so", "libint8lt"),
    ("float8_e8m0fnu", "当前 torch 没有 e8m0 dtype，需 torch>=2.6", "dtype:float8_e8m0fnu"),
    ("float4_e2m1fn_x2", "当前 torch 没有 FP4 打包 dtype，需升级 torch",
     "dtype:float4_e2m1fn_x2"),
    ("device-side assert", "裸 FP4 触发了设备断言，属预期失败，不污染主进程", None),
    ("Invalid scaling configuration", "FP4/scale 参数组合不被接受，属调用形式限制", None),
    ("not supported", "该算子在本机算力/后端上没有实现，属能力边界", None),
    ("NOT_SUPPORTED", "该算子在本机算力/后端上没有实现，属能力边界", None),
    ("Problem size is not supported", "该后端不支持这个矩阵尺寸", None),
    ("no engine", "该后端没有可用的执行引擎", None),
    ("out of memory", "显存不足，降低 --shapes 尺寸", None),
    ("CUDA out of memory", "显存不足，降低 --shapes 尺寸", None),
    ("超时", "单条探测超时，通常是编译或 JIT 卡住", None),
    ("数值校验失败", "路径跑通了但结果算错，绝不能当成绩；先查 B 方向与参考值是否同源",
     None),
    ("Unable to find a valid cuDNN algorithm", "该形状在 cuDNN 下没有可用算法", None),
    ("NCCL", "NCCL 通信失败，与本脚本的单卡 GEMM 无关", None),
    ("no kernel image is available", "编译的架构与本机算力不匹配，需按本机算力重编",
     None),
    ("undefined symbol", "扩展 ABI 不匹配（常见于 libint8lt 版本不对）", "libint8lt"),
]


def classify_error(msg):
    """返回 (类别说明, 依赖键或 None, 可操作建议)。"""
    msg = str(msg)
    low = msg.lower()
    for needle, label, dep in ERROR_HINTS:
        if needle.lower() in low:
            if dep and dep in REQUIREMENT_INFO:
                return label, dep, REQUIREMENT_INFO[dep]["install"]
            return label, dep, ""
    return ("未分类错误", None,
            "属未收录的报错；保存这一整行原始报错，多数属于调用形式或版本不匹配")


# 依赖诊断
# ---------------------------------------------------------------------------
def _pkg_version(name):
    try:
        import importlib
        m = importlib.import_module(name)
        return getattr(m, "__version__", "已安装")
    except Exception:  # noqa: BLE001
        return None


def diagnose_dependencies():
    """逐项检查依赖，给出 已装/缺失/版本提示 与安装命令。

    只读探测，不安装任何东西。返回结构化结果供打印与 JSON 落盘。
    """
    t = _torch()
    rows = []

    def add(key, ok, detail=""):
        info = REQUIREMENT_INFO.get(key, {})
        rows.append({
            "key": key, "ok": bool(ok), "detail": detail,
            "why": info.get("why", ""),
            "install": info.get("install", ""),
            "verify": info.get("verify", ""),
            "affects": info.get("affects", ""),
        })

    add("torch", True, f"{t.__version__} / CUDA {t.version.cuda}")

    v = _pkg_version("vllm")
    add("vllm", v is not None, v or "未安装")
    v = _pkg_version("flashinfer")
    # 只装 flashinfer-python 时 kernels 会被禁用，这里额外检查 cubin 是否存在
    fi_detail = v or "未安装"
    if v:
        try:
            import importlib.util as _ilu
            if _ilu.find_spec("flashinfer_cubin") is None:
                fi_detail += "（缺 flashinfer-cubin，kernels 可能被禁用）"
        except Exception:  # noqa: BLE001
            fi_detail += "（cubin 检查失败）"
    add("flashinfer", v is not None, fi_detail)
    v = _pkg_version("sgl_kernel")
    add("sgl_kernel", v is not None, v or "未安装")

    ninja = shutil.which("ninja")
    add("ninja", ninja is not None, ninja or "未安装")
    # nvcc 不只看 PATH：CUDA_HOME / CUDA_PATH / /usr/local/cuda 下有也算有。
    # 只在 PATH 里找会误判（例如 sudo 环境清空 PATH，但 toolkit 装得好好的）。
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    nvcc = shutil.which("nvcc")
    if not nvcc:
        for cand in (cuda_home, "/usr/local/cuda"):
            if cand and os.path.exists(os.path.join(cand, "bin", "nvcc")):
                nvcc = os.path.join(cand, "bin", "nvcc")
                break
    if nvcc and not cuda_home:
        # 由 nvcc 位置反推 CUDA_HOME，安装建议里可以直接用
        cuda_home = os.path.dirname(os.path.dirname(os.path.abspath(nvcc)))
    add("nvcc", nvcc is not None,
        (nvcc or "未找到")
        + (f"，CUDA_HOME={cuda_home}" if cuda_home else
           "（FlashInfer JIT 需要 CUDA_HOME/PATH 里有 nvcc）"))

    lt = os.environ.get("INT8LT_SO", "")
    lt_ok = bool(lt and os.path.exists(lt))
    if not lt_ok:
        for cand in ("csrc/libint8lt.so", "libint8lt.so",
                     os.path.join(_HERE, "csrc", "libint8lt.so")):
            if os.path.exists(cand):
                lt, lt_ok = os.path.abspath(cand), True
                break
    add("libint8lt", lt_ok, lt or "未找到（可用 INT8LT_SO 指定）")

    add("pynvml", _pkg_version("pynvml") is not None,
        _pkg_version("pynvml") or "未安装（可选）")
    cut = os.environ.get("CUTLASS_PROFILER") or shutil.which("cutlass_profiler")
    add("cutlass_profiler", bool(cut), cut or "未找到（可选）")

    for dtype_key, attr in (("dtype:float8_e8m0fnu", "float8_e8m0fnu"),
                            ("dtype:float4_e2m1fn_x2", "float4_e2m1fn_x2")):
        ok = hasattr(t, attr)
        add(dtype_key, ok, "有" if ok else "当前 torch 无此 dtype")
    return rows


def print_dependency_report(rows):
    print("\n" + "=" * 96)
    print("阶段零之二：Python 依赖诊断（只读探测，不安装任何东西）")
    print("=" * 96)
    missing = [r for r in rows if not r["ok"]]
    print(f"{'依赖':24s} {'状态':6s} 详情 / 影响范围")
    for r in rows:
        status = "OK" if r["ok"] else "缺失"
        print(f"{r['key']:24s} {status:6s} {r['detail']}")
        if not r["ok"] and r.get("affects"):
            print(f"{'':24s} {'':6s} 影响: {r['affects']}")
    if not missing:
        print("\n依赖齐全，所有已登记路径都可尝试。")
        return
    print("\n" + "-" * 96)
    print("缺失项与安装建议（请在独立 venv 或容器里操作，不要污染主环境）")
    print("-" * 96)
    for r in missing:
        print(f"\n[{r['key']}]  影响: {r.get('affects', '-')}")
        if r.get("why"):
            print(f"  用途: {r['why']}")
        if r.get("install"):
            print(f"  安装: {r['install']}")
        if r.get("verify"):
            print(f"  验证: {r['verify']}")


# B 的形状约定。
# 默认 C = a @ b.T，b 形状 (n,k)：
#   bf16/fp16/fp32/tf32 走 matmul(a, b.t())；
#   fp8 系列走 torch._scaled_mm，实测必须传 b.t() 这个非连续转置视图。
# int8 例外：C = a @ b，b 形状 (k,n)，这是 cuBLAS int8 的原生形式，
#   _int_mm(a, b) 与 libint8lt 都按这个语义。
# 方阵会掩盖这个差异，所以非方阵校验必须显式传这个标记。
PATH_B_IS_K_BY_N = {"int8_int_mm", "int8_int8lt"}


def _torch():
    import torch
    return torch


def _vllm_ops():
    from vllm import _custom_ops as ops
    return ops


def _sync(t):
    if t.cuda.is_available():
        t.cuda.synchronize()


# ---------------------------------------------------------------------------
# 数值校验
# ---------------------------------------------------------------------------
def validate(c, a, b, exact=False, chunk=256, rows=512, transpose_b=True):
    """分块算参考，避免 16384 的临时张量爆显存。

    transpose_b=True 时参考是 a @ b.T，b 形状 (n,k)（浮点与 fp8 路径）。
    transpose_b=False 时参考是 a @ b，b 形状 (k,n)（int8 路径）。
    """
    t = _torch()
    try:
        a.float()
        b.float()
    except Exception:  # noqa: BLE001
        return {"rel_max": None, "exact_ok": None, "unverifiable": True,
                "reason": "输入是打包 4bit 类型，无法还原成浮点做参考"}

    m = min(a.shape[0], rows)
    n = min(b.shape[0] if transpose_b else b.shape[1], rows)
    ac = a[:m]
    bc = b[:n] if transpose_b else b[:, :n]

    dmax = rmax = 0.0
    block = chunk
    b64 = bc.double().t() if transpose_b else bc.double()
    for i in range(0, m, block):
        ref = ac[i:i + block].double() @ b64
        got = c[i:i + block, :n].double()
        if exact:
            if not bool(t.equal(got.to(t.int64), ref.round().to(t.int64))):
                dmax = max(dmax, (got - ref).abs().max().item())
            rmax = max(rmax, ref.abs().max().item())
        else:
            g32 = got.float()
            r32 = ref.float()
            dmax = max(dmax, (g32 - r32).abs().max().item())
            rmax = max(rmax, r32.abs().max().item())
    out = {"rel_max": round(dmax / (rmax or 1.0), 6), "exact_ok": None}
    if exact:
        out["exact_ok"] = dmax == 0.0
    return out


# ---------------------------------------------------------------------------
# 输入构造
# ---------------------------------------------------------------------------
def make_inputs(name, k, seed=0):
    """方阵简写，内部转成显式 (m, n, k)。"""
    return make_inputs_for_shape(name, k, k, k, seed)


def make_inputs_for_shape(name, m, n, k, seed=0):
    """按路径构造 A、B。

    除 int8 外，B 统一是 (n, k)，配合 a @ b.T 或 torch._scaled_mm(a, b.t())。
    int8 的 B 是 (k, n)，配合 _int_mm(a, b) 与 cuBLASLt 的 TN 语义。
    int8 故意用轻微非方阵，方阵会把「该不该转置」这类方向错误完全掩盖。
    """
    t = _torch()
    g = t.Generator(device="cuda").manual_seed(seed)
    if name in ("int8_int_mm", "int8_int8lt"):
        a = t.randint(-8, 8, (m, k), dtype=t.int8, device="cuda", generator=g)
        b = t.randint(-8, 8, (k, n), dtype=t.int8, device="cuda", generator=g)
        return a, b
    if name == "e5m2_torch":
        a = (t.randn(m, k, device="cuda", generator=g) * 0.1).to(t.float8_e5m2)
        b = (t.randn(n, k, device="cuda", generator=g) * 0.1).to(t.float8_e5m2)
        return a, b
    if name in ("fp8_tensorwise", "fp8_fast_accum", "fp8_rowwise",
                "fp8_vllm_cutlass", "mxfp8_torch", "fi_fp8", "fi_mxfp8"):
        a = (t.randn(m, k, device="cuda", generator=g) * 0.1).to(t.float8_e4m3fn)
        b = (t.randn(n, k, device="cuda", generator=g) * 0.1).to(t.float8_e4m3fn)
        return a, b
    if name in ("nvfp4_torch_raw", "mxfp4_torch"):
        f4 = getattr(t, "float4_e2m1fn_x2", None)
        if f4 is None:
            raise RuntimeError("当前 torch 无 float4_e2m1fn_x2 dtype")
        au = t.randint(0, 255, (m, k // 2), dtype=t.uint8, device="cuda", generator=g)
        bu = t.randint(0, 255, (n, k // 2), dtype=t.uint8, device="cuda", generator=g)
        return au.view(f4), bu.view(f4)
    dt = {"bf16_matmul": t.bfloat16, "nvfp4_vllm": t.bfloat16,
          "fi_fp4": t.bfloat16,
          "fp16_matmul": t.float16,
          "fp32_matmul": t.float32, "tf32_matmul": t.float32}[name]
    a = t.randn(m, k, device="cuda", generator=g, dtype=dt)
    b = t.randn(n, k, device="cuda", generator=g, dtype=dt)
    return a, b


def _scaled_mm(a, bv, sa, sb, out_dtype, fast=False):
    """兼容不同 torch 版本的 torch._scaled_mm 调用。"""
    t = _torch()
    try:
        return t._scaled_mm(a, bv, scale_a=sa, scale_b=sb,
                            out_dtype=out_dtype, use_fast_accum=fast)
    except TypeError:
        return t._scaled_mm(a, bv, sa, sb, out_dtype=out_dtype,
                            use_fast_accum=fast)


def _load_int8lt():
    """加载可选的自建 cuBLASLt int8 扩展。找不到就抛异常，由调用方记为不可用。"""
    import ctypes
    cands = [os.environ.get("INT8LT_SO", ""),
             "csrc/libint8lt.so", "libint8lt.so"]
    cands += [os.path.join(_HERE, x) for x in ("csrc/libint8lt.so", "libint8lt.so")]
    errs = []
    for c in cands:
        if not c or not os.path.exists(c):
            continue
        try:
            lib = ctypes.CDLL(c)
            lib.int8lt_init.argtypes = [ctypes.c_size_t]
            lib.int8lt_init.restype = ctypes.c_int
            lib.int8lt_gemm.argtypes = [ctypes.c_void_p, ctypes.c_void_p,
                                        ctypes.c_void_p,
                                        ctypes.c_int, ctypes.c_int, ctypes.c_int,
                                        ctypes.c_void_p]
            lib.int8lt_gemm.restype = ctypes.c_int
            lib.int8lt_last_error.restype = ctypes.c_char_p
            return lib, c
        except Exception as ex:  # noqa: BLE001
            errs.append(f"{c}: {ex}")
    raise RuntimeError("未找到可用的 libint8lt.so（可用 INT8LT_SO 指定）; "
                       + "; ".join(errs))


# ---------------------------------------------------------------------------
# 各路径准备：返回 (fn, cleanup, ref_a, ref_b, exact, note)
# fn 无参，内部完成一次 GEMM。所有准备（量化、转置）都在计时之外。
# ---------------------------------------------------------------------------
def prep(name, a, b):
    t = _torch()
    if name == "bf16_matmul":
        return (lambda: a @ b.t()), None, a, b, False, ""
    if name == "fp16_matmul":
        return (lambda: a @ b.t()), None, a, b, False, ""
    if name == "fp32_matmul":
        old = t.backends.cuda.matmul.allow_tf32
        t.backends.cuda.matmul.allow_tf32 = False
        return (lambda: a @ b.t()), (lambda: setattr(
            t.backends.cuda.matmul, "allow_tf32", old)), a, b, False, "TF32 已关闭"
    if name == "tf32_matmul":
        old = t.backends.cuda.matmul.allow_tf32
        t.backends.cuda.matmul.allow_tf32 = True
        return (lambda: a @ b.t()), (lambda: setattr(
            t.backends.cuda.matmul, "allow_tf32", old)), a, b, False, "TF32 已开启"
    if name == "int8_int_mm":
        # int8 的语义是 C = a @ b，b 形状 (k,n)，不能再转置。
        # 方阵会掩盖这个方向错误，必须用非方阵校验。
        bc = b.contiguous()
        return (lambda: t._int_mm(a, bc)), None, a, b, True, "非峰值路径: _int_mm"
    if name == "int8_int8lt":
        import ctypes
        lib, path = _load_int8lt()
        m, k = a.shape
        n = b.shape[1]
        if m % 4 or k % 4:
            raise RuntimeError(f"int8 TN 路径要求 m 与 k 是 4 的倍数，得到 m={m} k={k}")
        if lib.int8lt_init(64 << 20) != 0:
            raise RuntimeError("int8lt_init 失败: "
                               + lib.int8lt_last_error().decode())
        # 扩展的 Bt 槽要 B_row 的转置连续副本；B_row 是 (k,n)，故 bt 形状 (n,k)。
        # 转置开销不计入计时，与 cuBLAS TN 约定一致。
        bt = b.t().contiguous()
        c = t.empty((m, n), dtype=t.int32, device="cuda")
        stream = t.cuda.current_stream().cuda_stream

        def fn():
            rc = lib.int8lt_gemm(ctypes.c_void_p(a.data_ptr()),
                                 ctypes.c_void_p(bt.data_ptr()),
                                 ctypes.c_void_p(c.data_ptr()),
                                 m, n, k, ctypes.c_void_p(stream))
            if rc != 0:
                raise RuntimeError("int8lt_gemm 失败 rc=%d: %s"
                                   % (rc, lib.int8lt_last_error().decode()))
            return c
        return fn, None, a, b, True, f"cuBLASLt 直调 TN（峰值路径）: {os.path.basename(path)}"
    if name == "e5m2_torch":
        one = t.tensor(1.0, device="cuda")
        bv = b.t()
        return (lambda: _scaled_mm(a, bv, one, one, t.bfloat16)), None, a, b, False, ""
    if name == "fp8_tensorwise":
        one = t.tensor(1.0, device="cuda")
        bv = b.t()                       # 必须非连续转置视图
        return (lambda: _scaled_mm(a, bv, one, one, t.bfloat16)), None, a, b, False, "b.t() 非连续视图"
    if name == "fp8_fast_accum":
        one = t.tensor(1.0, device="cuda")
        bv = b.t()
        return (lambda: _scaled_mm(a, bv, one, one, t.float16, True)), None, a, b, False, "FP16 累加"
    if name == "fp8_rowwise":
        sa = t.ones((a.shape[0], 1), device="cuda")
        sb = t.ones((1, b.shape[0]), device="cuda")
        bv = b.t()
        return (lambda: _scaled_mm(a, bv, sa, sb, t.bfloat16)), None, a, b, False, "rowwise scale"
    if name == "fp8_vllm_cutlass":
        ops = _vllm_ops()
        one = t.tensor([1.0], dtype=t.float32, device="cuda")
        # vLLM cutlass 与 torch._scaled_mm 要同一种 B 视图：形状 (k,n)、
        # 底层按列主序存放。本脚本 b 是 (n,k)，因此 b.t() 就是正确视图
        # （项目 backends.py 里 b 是 (k,n)，对应写法是 b.t().contiguous().t()）。
        bv = b.t()
        try:
            fn = lambda: ops.cutlass_scaled_mm(a, bv, one, one, out_dtype=t.bfloat16)
            fn()
        except TypeError:
            fn = lambda: ops.cutlass_scaled_mm(a, bv, one, one)
        return fn, None, a, b, False, "vLLM cutlass FP8 交叉路径"
    if name == "mxfp8_torch":
        e8m0 = getattr(t, "float8_e8m0fnu", None)
        if e8m0 is None:
            raise RuntimeError("当前 torch 无 float8_e8m0fnu")
        m, k, n = a.shape[0], a.shape[1], b.shape[0]
        bv = b.t()
        forms = [
            ("2D (M,K/32)", (m, k // 32), (n, k // 32)),
            ("2D (N,K/32)", (m, k // 32), (n, k // 32)),
            ("1D M*K/32", (m * (k // 32),), (n * (k // 32),)),
            ("1D K*K/32", (k * k // 32,), (k * k // 32,)),
        ]
        errs = []
        tol = TOL.get("mxfp8_torch", TOL["default"])
        for label, sa_shape, sb_shape in forms:
            sa = t.ones(sa_shape, dtype=e8m0, device="cuda")
            sb = t.ones(sb_shape, dtype=e8m0, device="cuda")
            try:
                fn = lambda sa=sa, sb=sb: _scaled_mm(a, bv, sa, sb, t.bfloat16)
                c = fn()
                _sync(t)
                rel = validate(c, a, b)["rel_max"]
                if rel > tol:
                    errs.append(f"{label}: 跑通但 rel_max={rel}")
                    continue
                return fn, None, a, b, False, f"scale {label} rel={rel}"
            except Exception as ex:  # noqa: BLE001
                errs.append(f"{label}: {str(ex)[:80]}")
        raise RuntimeError("MXFP8 所有 scale 形式均失败: " + " | ".join(errs))
    if name in ("nvfp4_torch_raw", "mxfp4_torch"):
        # 预期失败：记录现象，不返回可用 fn。
        # 注意 a/b 是打包后的 uint8 视图，shape[1] 是逻辑 K 的一半，
        # 因此逻辑 K 必须乘 2，scale 的列数按逻辑 K 算。
        e4m3 = t.float8_e4m3fn
        m, n = a.shape[0], b.shape[0]
        k_logic = a.shape[1] * 2
        block = 16 if name == "nvfp4_torch_raw" else 32
        sa = t.ones((m, k_logic // block), dtype=e4m3, device="cuda")
        sb = t.ones((n, k_logic // block), dtype=e4m3, device="cuda")
        fn = lambda: _scaled_mm(a, b.t(), sa, sb, t.bfloat16)
        fn()
        return fn, None, a, b, False, "裸 FP4 入口"
    if name in ("fi_fp8", "fi_mxfp8", "fi_fp4"):
        import flashinfer
        m, k = a.shape
        n = b.shape[0]
        tol = TOL.get(name, TOL["default"])
        errs = []

        def _try(label, fn, ra=None, rb=None):
            """试一种调用形式：跑通 + 数值校验都过才算可用。

            FlashInfer 的每个后端在 sm120 上的支持面不同，
            参数形状（scale 是 (M,K/32) 还是 (K/32,N)、(K/2,N) 等）
            只能靠实测确定，不能凭文档推断。
            """
            try:
                c = fn()
                _sync(t)
                v = validate(c, ra if ra is not None else a,
                             rb if rb is not None else b)
                if v.get("unverifiable"):
                    return (fn, f"flashinfer {label}（未校验）")
                if v["rel_max"] > tol:
                    errs.append(f"{label}: 跑通但 rel_max={v['rel_max']}")
                    return None
                return (fn, f"flashinfer {label} rel={v['rel_max']}")
            except Exception as ex:  # noqa: BLE001
                errs.append(f"{label}: {str(ex)[:90]}")
                return None

        if name == "fi_fp8":
            # 实测：只有 backend=cudnn 支持 sm120；cutlass 系需要 ninja 做 JIT。
            forms = [("a,b backend=cudnn",
                      lambda: flashinfer.mm_fp8(a, b, None, t.bfloat16,
                                                backend="cudnn"))]
        elif name == "fi_mxfp8":
            # 实测 sm120 上 mm_mxfp8 三个后端都报 Problem size is not supported
            # 或 a_descale 形状/类型要求无法满足，这里如实记录失败。
            sa2 = t.full((m, k // 32), 127, dtype=t.uint8, device="cuda")
            sb2 = t.full((n, k // 32), 127, dtype=t.uint8, device="cuda")
            sb2t = t.full((k // 32, n), 127, dtype=t.uint8, device="cuda")
            forms = [("scale (M,K/32) cudnn",
                      lambda: flashinfer.mm_mxfp8(a, b, sa2, sb2, None,
                                                  t.bfloat16, backend="cudnn")),
                     ("scale (K/32,N) cudnn",
                      lambda: flashinfer.mm_mxfp8(a, b, sa2, sb2t, None,
                                                  t.bfloat16, backend="cudnn"))]
        else:
            # mm_fp4 要打包 FP4 输入，且 B 需 (K/2, N)。
            ops = _vllm_ops()
            gs = t.tensor([1.0], device="cuda")
            qa, sa4 = ops.scaled_fp4_quant(a, gs)
            qb, sb4 = ops.scaled_fp4_quant(b, gs)
            forms = [("qa,qb.t() cudnn",
                      lambda: flashinfer.mm_fp4(qa, qb.t(), sa4, sb4, gs,
                                                t.bfloat16, block_size=16,
                                                use_nvfp4=True, backend="cudnn"))]
        for label, fn in forms:
            got = _try(label, fn)
            if got:
                return (got[0], None, a, b, False, got[1])
        hint = ""
        if any("ninja" in e for e in errs):
            hint = "；部分后端需要 ninja 做 JIT 编译"
        raise RuntimeError("flashinfer 调用均失败: " + " | ".join(errs) + hint)

    if name == "nvfp4_vllm":
        ops = _vllm_ops()
        gs = t.tensor([1.0], device="cuda")
        qa, sa = ops.scaled_fp4_quant(a, gs)     # 量化在计时外
        qb, sb = ops.scaled_fp4_quant(b, gs)
        # 两种 B 布局 x (带/不带 alpha) x (原始 scale / 摊平 scale)
        sas = [("sa", sa, sb), ("sa_flat", sa.reshape(-1), sb.reshape(-1))]
        variants = []
        for slabel, s_a, s_b in sas:
            for blabel, bb in (("qb", qb), ("qb.t()", qb.t())):
                for alabel, extra in (("alpha", (gs,)), ("noalpha", ())):
                    variants.append((
                        f"B={blabel} {slabel} {alabel}",
                        lambda bb=bb, s_a=s_a, s_b=s_b, extra=extra:
                        ops.cutlass_scaled_fp4_mm(qa, bb, s_a, s_b, *extra,
                                                  t.bfloat16)))
        tol = TOL.get("nvfp4_vllm", TOL["default"])
        errs = []
        for label, fn in variants:
            try:
                c = fn()
                _sync(t)
                rel = validate(c, a, b)["rel_max"]
                if rel > tol:
                    errs.append(f"{label}: 跑通但 rel_max={rel}")
                    continue
                return fn, None, a, b, False, f"vLLM cutlass NVFP4 ({label}) rel={rel}"
            except Exception as ex:  # noqa: BLE001
                errs.append(f"{label}: {str(ex)[:70]}")
        raise RuntimeError("NVFP4 调用形式均失败: " + " | ".join(errs))
    raise ValueError(name)


# ---------------------------------------------------------------------------
# 探测（子进程隔离）
# ---------------------------------------------------------------------------
def run_one_probe(name, k=512):
    """在子进程里执行：可用性 + 小尺寸数值校验。成功返回 info，失败抛异常。"""
    t = _torch()
    if not t.cuda.is_available():
        raise RuntimeError("CUDA 不可用")
    a = b = None
    cleanup = None
    try:
        a, b = make_inputs(name, k)
        fn, cleanup, ra, rb, exact, note = prep(name, a, b)
        c = fn()
        _sync(t)
        v = validate(c, ra, rb, exact=exact,
                     transpose_b=name not in PATH_B_IS_K_BY_N)
    finally:
        if cleanup:
            cleanup()
        del a, b
        t.cuda.empty_cache()
    tol = TOL.get(name, TOL["default"])
    unchecked = bool(v.get("unverifiable"))
    if unchecked:
        ok = True
    elif exact:
        ok = bool(v["exact_ok"])
    else:
        ok = v["rel_max"] <= tol
    if not ok:
        raise RuntimeError(f"数值校验失败 rel_max={v['rel_max']} 容差={tol}")
    return {"rel_max": v["rel_max"], "exact_ok": v["exact_ok"],
            "unverifiable": unchecked, "note": note}


PROBE_CHILD = "--probe-child"


def annotate_failure(rec):
    """给失败结果补上「类别 / 缺哪个依赖 / 怎么装」三项。

    这一步的价值：原始异常是 NotImplementedError、NOT_SUPPORTED、
    No module named ... 这类底层报错，看的人分不清是环境缺东西、
    调用姿势不对，还是硬件真的不支持。分类后结论才可操作。
    """
    if rec.get("ok"):
        return rec
    msg = rec.get("error", "")
    label, dep, advice = classify_error(msg)
    rec["category"] = label
    rec["missing_dep"] = dep
    if advice:
        rec["install_advice"] = advice
    rec["requires"] = PATH_REQUIRES.get(rec.get("path", ""), [])
    return rec


def probe_case_subprocess(name, timeout=900):
    cmd = [sys.executable, os.path.abspath(__file__), PROBE_CHILD, name]
    try:
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return annotate_failure({"path": name, "ok": False,
                                 "error": f"超时 {timeout}s"})
    out = ((p.stdout or "") + "\n" + (p.stderr or "")).strip()
    tag = "PROBE_JSON "
    for line in out.splitlines():
        if line.startswith(tag):
            try:
                rec = json.loads(line[len(tag):])
                rec.setdefault("path", name)
                return rec if rec.get("ok") else annotate_failure(rec)
            except json.JSONDecodeError:
                pass
    return annotate_failure({"path": name, "ok": False,
                             "error": out[-300:] or "无输出"})


# ---------------------------------------------------------------------------
# 压测
# ---------------------------------------------------------------------------
def system_info():
    """采集环境画像：卡、驱动、CUDA、SM 数、显存、时钟、是否受限。"""
    t = _torch()
    def _safe(fn, default=None):
        try:
            return fn()
        except Exception:  # noqa: BLE001
            return default
    info = {"torch": t.__version__,
            "cuda": _safe(lambda: t.version.cuda),
            "cudnn": _safe(lambda: t.backends.cudnn.version())}
    try:
        p = t.cuda.get_device_properties(0)
        info.update({
            "device": p.name, "capability": list(t.cuda.get_device_capability(0)),
            "sm_count": p.multi_processor_count,
            "total_mem_gib": round(p.total_memory / 2 ** 30, 2),
            "l2_mib": round(getattr(p, "L2_cache_size", 0) / 2 ** 20, 1),
            "uuid": str(getattr(p, "uuid", "")),
        })
    except Exception as ex:  # noqa: BLE001
        info["device_error"] = str(ex)
    try:
        rows = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,driver_version,clocks.max.sm,"
             "clocks.sm,power.limit,temperature.gpu,pstate",
             "--format=csv,noheader"], text=True, timeout=10).strip().splitlines()
        info["nvidia_smi"] = [r.strip() for r in rows]
    except Exception as ex:  # noqa: BLE001
        info["nvidia_smi_error"] = str(ex)
    try:
        import pynvml  # type: ignore
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(0)
        info["nvml_driver"] = pynvml.nvmlSystemGetDriverVersion()
        info["nvml_mem_gib"] = round(
            pynvml.nvmlDeviceGetMemoryInfo(h).total / 2 ** 30, 2)
        pynvml.nvmlShutdown()
    except Exception:  # noqa: BLE001
        pass
    info["dtypes"] = {
        "float8_e4m3fn": hasattr(t, "float8_e4m3fn"),
        "float8_e5m2": hasattr(t, "float8_e5m2"),
        "float8_e8m0fnu": hasattr(t, "float8_e8m0fnu"),
        "float4_e2m1fn_x2": hasattr(t, "float4_e2m1fn_x2"),
        "bfloat16_supported": bool(t.cuda.is_bf16_supported())
        if hasattr(t.cuda, "is_bf16_supported") else None,
    }
    info["tf32_default"] = {
        "matmul_allow_tf32": bool(t.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(t.backends.cudnn.allow_tf32),
    }
    # 可选组件：决定 NVFP4/FP8 cutlass 路径是否可用
    info["third_party_ops"] = probe_third_party_ops()
    info["flashinfer_backends"] = probe_flashinfer_backends()
    info["components"] = {}
    for mod in ("vllm", "flashinfer", "sgl_kernel", "cutlass"):
        try:
            m = __import__(mod)
            info["components"][mod] = getattr(m, "__version__", "installed")
        except Exception:  # noqa: BLE001
            info["components"][mod] = None
    return info


def probe_third_party_ops():
    """探测第三方 kernel 库里有哪些低精度入口。

    这些是不依赖 CUDA 上下文的符号检查，放在主进程里做；
    真要用它们压测再单独接路径，避免把「有没有这个函数」当成「能不能算对」。
    """
    out = {}
    for mod, names in (("flashinfer", ["mm_fp8", "mm_fp4", "mm_mxfp8",
                                       "gemm_fp8", "gemm_fp4"]),
                       ("sgl_kernel", ["cutlass_scaled_fp4_mm",
                                       "scaled_fp4_quant", "fp8_scaled_mm",
                                       "cutlass_scaled_mm"]),
                       ("vllm._custom_ops", ["cutlass_scaled_mm",
                                             "cutlass_scaled_fp4_mm",
                                             "scaled_fp4_quant"])):
        try:
            import importlib
            m = importlib.import_module(mod)
        except Exception as ex:  # noqa: BLE001
            out[mod] = {"import": False, "error": str(ex)[:80]}
            continue
        out[mod] = {"import": True,
                    "symbols": {n: bool(hasattr(m, n)) for n in names}}
    return out


def _norm_uuid(u):
    """统一 UUID 形式。torch 给的是 7e6a... 这种，nvidia-smi 给的是 GPU-7e6a...。"""
    u = str(u or "").strip()
    return u[4:] if u.startswith("GPU-") else u


def _physical_index():
    """算出当前 torch 设备对应哪张物理卡。

    CUDA_VISIBLE_DEVICES 是多卡隔离时最常用的手段，
    这里优先按它把逻辑序号映射回物理序号，否则退化为当前逻辑序号。
    """
    try:
        t = _torch()
        cur = t.cuda.current_device()
    except Exception:  # noqa: BLE001
        return 0
    cvd = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if cvd:
        parts = [x.strip() for x in cvd.split(",") if x.strip()]
        if len(parts) > cur and parts[cur].isdigit():
            return int(parts[cur])
    return cur


def _num(x, cast=float):
    try:
        return cast(float(x))
    except Exception:  # noqa: BLE001
        return None


def probe_flashinfer_backends():
    """列出 FlashInfer 各低精度算子在本机算力上真正可用的 backend。

    mm_fp8 等在 sm120 上很多 backend 直接不支持（例如 trtllm 系），
    只看 hasattr 会得出错误结论。这里做的是「算力 + 后端」层面的能力探测。
    """
    out = {}
    try:
        import flashinfer
    except Exception as ex:  # noqa: BLE001
        return {"import": False, "error": str(ex)[:100]}
    try:
        t = _torch()
        cap = t.cuda.get_device_capability(0)
    except Exception:  # noqa: BLE001
        cap = (0, 0)
    # 该表来自 FlashInfer 的 backend 支持声明，仅用于展示，不代替实测
    fams = {
        "mm_fp8": ["trtllm_low_latency", "cutedsl_low_latency", "cublas",
                   "cudnn", "cutlass", "auto"],
        "mm_fp4": ["cudnn", "trtllm", "cutlass", "cute-dsl",
                   "cutedsl_low_latency", "b12x", "cake", "auto"],
        "mm_mxfp8": ["cutlass", "cute-dsl", "cutedsl_low_latency", "trtllm",
                     "cudnn", "b12x", "auto"],
        "mm_bf16": ["cudnn", "cutlass", "tgv", "cublaslt", "tinygemm",
                    "cutile", "cute-dsl", "auto"],
    }
    for fn, backends in fams.items():
        if not hasattr(flashinfer, fn):
            out[fn] = {"exists": False}
            continue
        out[fn] = {"exists": True, "declared_backends": backends,
                   "note": "实际可用性由阶段一逐路径实测确认"}
    out["capability"] = list(cap)
    return out


def gpu_state():
    """读目标卡实时的 SM 时钟、功耗、温度、显存。

    先用 CUDA_VISIBLE_DEVICES 映射物理序号，再用 UUID 归一化兜底，
    两条都不通才返回空。跨卡差异可复现，所以报告必须带物理卡号。
    """
    t = _torch()
    idx = _physical_index()
    try:
        rows = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid,clocks.sm,power.draw,"
             "temperature.gpu,memory.used", "--format=csv,noheader,nounits"],
            text=True, timeout=10).strip().splitlines()
    except Exception:  # noqa: BLE001
        return {}
    parsed = [[x.strip() for x in r.split(",")] for r in rows if r.strip()]

    def _as_state(f):
        return {"phys_index": _num(f[0], int), "uuid": f[1],
                "clk_sm": _num(f[2], int), "power_w": _num(f[3]),
                "temp_c": _num(f[4], int), "mem_used_mib": _num(f[5], int)}

    for f in parsed:
        if _num(f[0], int) == idx:
            return _as_state(f)
    uuid = _norm_uuid(getattr(t.cuda.get_device_properties(0), "uuid", ""))
    if uuid:
        for f in parsed:
            if _norm_uuid(f[1]) == uuid:
                return _as_state(f)
    return {}


def time_loop(fn, iters, warm):
    t = _torch()
    for _ in range(warm):
        fn()
    _sync(t)
    start = t.cuda.Event(enable_timing=True)
    end = t.cuda.Event(enable_timing=True)
    start.record()
    for _ in range(iters):
        fn()
    end.record()
    _sync(t)
    return start.elapsed_time(end) / iters


def bench_one(name, m_n_k, rounds=7, iters=10, warm=3):
    """m_n_k 可以是方阵边长 int，也可以是 (m, n, k) 三元组。"""
    t = _torch()
    if isinstance(m_n_k, int):
        m_n_k = (m_n_k, m_n_k, m_n_k)
    want_m, want_n, want_k = m_n_k
    label = f"{want_m}x{want_n}x{want_k}"
    rec = {"path": name, "precision": PRECISION_OF[name], "shape": label}
    a = b = None
    cleanup = None
    try:
        a, b = make_inputs_for_shape(name, want_m, want_n, want_k)
        m = a.shape[0]
        kk = a.shape[1]
        n = b.shape[1] if name in PATH_B_IS_K_BY_N else b.shape[0]
        flops = 2 * m * n * kk
        rec.update({"m": m, "n": n, "k_dim": kk, "flops": flops})
        fn, cleanup, ra, rb, exact, note = prep(name, a, b)
        c = fn()
        _sync(t)
        v = validate(c, ra, rb, exact=exact,
                     transpose_b=name not in PATH_B_IS_K_BY_N)
        rec.update(v)
        if v.get("unverifiable"):
            rec["note"] = (note + "；数值未校验（打包 4bit 无法还原参考）").strip("；")
        elif exact:
            if not v["exact_ok"]:
                raise RuntimeError("INT8 未逐位相等")
        elif v["rel_max"] > TOL.get(name, TOL["default"]):
            raise RuntimeError(f"数值校验失败 rel_max={v['rel_max']}")
        del c
        t.cuda.empty_cache()

        before = gpu_state()
        t.cuda.reset_peak_memory_stats()
        ts = [flops / (time_loop(fn, iters, warm) / 1000.0) / 1e12
              for _ in range(rounds)]
        after = gpu_state()
        body = ts[1:] if len(ts) > 1 else ts
        med = statistics.median(body)
        rec.update({
            "tflops_median": round(med, 1),
            "tflops_first": round(ts[0], 1),
            "tflops_min": round(min(body), 1),
            "tflops_max": round(max(body), 1),
            "spread_pct": round((max(body) - min(body)) / med * 100, 2),
            "peak_alloc_gib": round(t.cuda.max_memory_allocated() / 2 ** 30, 2),
            "phys_index": after.get("phys_index") or before.get("phys_index"),
            "clock_before": before.get("clk_sm"), "clock_after": after.get("clk_sm"),
            "power_w": after.get("power_w"), "temp_c": after.get("temp_c"),
            "mem_used_mib": after.get("mem_used_mib"),
            "note": note,
        })
        model = match_official_model(t.cuda.get_device_name(0))
        off = OFFICIAL.get(model, {}).get(name) if model else None
        rec["official"] = off
        rec["official_pct"] = round(med / off * 100, 1) if off else None
        rec["ok"] = True
        if rec["official_pct"] is not None:
            if rec["official_pct"] > PCT_SUSPICIOUS:
                rec["suspicious"] = (f"达成率 {rec['official_pct']}% 超过 "
                                     f"{PCT_SUSPICIOUS}%，请复核官方值口径与数值校验")
            elif rec["official_pct"] > 100:
                rec["note"] = ((note + "；").lstrip("；")
                               + "达成率超 100%（官方值按参考时钟，实际 boost 更高）")
    except Exception as ex:  # noqa: BLE001
        rec.update({"ok": False,
                    "error": f"{type(ex).__name__}: {str(ex)[:250]}"})
        annotate_failure(rec)
    finally:
        if cleanup:
            cleanup()
        del a, b
        t.cuda.empty_cache()
    return rec


def match_official_model(device_name):
    name = (device_name or "").lower()
    for key in ("rtx 5090", "h800", "h100"):
        if key in name:
            return key
    return None


# ---------------------------------------------------------------------------
# CUTLASS profiler（可选，独立于 torch 的官方交叉验证）
# ---------------------------------------------------------------------------
def _cutlass_kernel_glob():
    """按本机算力挑 CUTLASS profiler 的 kernel 前缀。"""
    try:
        t = _torch()
        cap = "".join(str(x) for x in t.cuda.get_device_capability(0))
    except Exception:  # noqa: BLE001
        cap = "120"
    return os.environ.get("CUTLASS_KERNELS") or f"cutlass3x_sm{cap}*"


def run_cutlass_profiler(shapes):
    exe = os.environ.get("CUTLASS_PROFILER") or shutil.which("cutlass_profiler")
    if not exe:
        return {"available": False,
                "note": "未找到 cutlass_profiler。可参考：cmake -S cutlass -B cutlass/build "
                        "-DCUTLASS_NVCC_ARCHS=120 -DCUDA_TOOLKIT_ROOT_DIR=/usr/local/cuda-13.2 "
                        "&& cmake --build cutlass/build --target cutlass_profiler -j"}
    out = {}
    for k in shapes:
        cmd = [exe, "--operation=Gemm", f"--m={k}", f"--n={k}", f"--k={k}",
               "--profiling-iterations=20", f"--kernels={_cutlass_kernel_glob()}"]
        try:
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
            out[k] = {"rc": p.returncode,
                      "out": (p.stdout or "")[-4000:],
                      "err": (p.stderr or "")[-1000:]}
        except Exception as ex:  # noqa: BLE001
            out[k] = {"rc": -1, "err": f"{type(ex).__name__}: {ex}"}
    return {"available": True, "exe": exe, "runs": out}


# ---------------------------------------------------------------------------
# 输出
# ---------------------------------------------------------------------------
def print_capability(rows):
    print("\n" + "=" * 96)
    print("阶段一：精度支持能力探测（子进程隔离，含小尺寸数值校验）")
    print("=" * 96)
    print(f"{'路径':22s} {'精度':38s} {'状态':10s} {'rel_max':9s} 说明")
    for r in rows:
        status = "OK" if r.get("ok") else (
            "预期失败" if r["path"] in EXPECT_FAIL else "失败")
        rel = r.get("rel_max")
        detail = r.get("note") or r.get("error", "")
        cat = f"[{r['category']}] " if r.get("category") else ""
        print(f"{r['path']:22s} {PRECISION_OF[r['path']]:38s} {status:10s} "
              f"{(str(rel) if rel is not None else '-'):9s} {cat}{str(detail)[:58]}")

    # 失败项单独展开：缺什么、怎么装、装完怎么验
    problems = [r for r in rows
                if not r.get("ok") and r["path"] not in EXPECT_FAIL]
    if not problems:
        print("\n所有探测路径都通过可用性 + 数值校验。")
        return
    print("\n" + "-" * 96)
    print("不可用路径的原因与修复建议")
    print("-" * 96)
    for r in problems:
        deps = ", ".join(r.get("requires", [])) or "-"
        print(f"\n{r['path']}  （{PRECISION_OF[r['path']]}）")
        print(f"  依赖      : {deps}")
        print(f"  原因类别  : {r.get('category', '未分类')}")
        print(f"  原始报错  : {r.get('error', '')[:160]}")
        dep = r.get("missing_dep")
        if dep and dep in REQUIREMENT_INFO:
            info = REQUIREMENT_INFO[dep]
            print(f"  缺失项    : {dep} — {info['why'][:100]}")
            print(f"  安装建议  : {info['install']}")
            print(f"  安装后验证: {info['verify']}")
        elif r.get("install_advice"):
            print(f"  处理建议  : {r['install_advice']}")
        else:
            print("  处理建议  : 属该算子/后端的自身限制，不是环境缺包；"
                  "可换其它路径或改用 CUTLASS profiler 对照")


def print_bench(rows):
    print("\n" + "=" * 118)
    print("阶段二：低精度 GEMM 算力（多轮中位、剔除首轮、同源数值校验）")
    print("校验口径：整数路径要求逐位相等；浮点路径用 max|c-ref|/max|ref|，"
          "容差 5%（4bit 35%）；打包 4bit 无法还原参考时标注未校验")
    print("=" * 118)
    print(f"{'路径':22s} {'形状':>17s} {'TFLOPS':>9s} {'极差%':>7s} "
          f"{'首轮':>8s} {'官方':>8s} {'达成%':>7s} {'rel_max':>9s} "
          f"{'物理卡':>5s} {'SM时钟':>13s} {'功耗W':>7s} {'温度':>5s}")
    for r in rows:
        if not r.get("ok"):
            print(f"{r['path']:22s} {str(r.get('shape', '?')):>17s}  "
                  f"ERROR {str(r.get('error'))[:70]}")
            continue
        clk = f"{r.get('clock_before')}->{r.get('clock_after')}"
        print(f"{r['path']:22s} {str(r.get('shape', '?')):>17s} "
              f"{r['tflops_median']:>9.1f} "
              f"{r['spread_pct']:>7.2f} {r['tflops_first']:>8.1f} "
              f"{(str(r['official']) if r['official'] else 'N/A'):>8s} "
              f"{(str(r['official_pct']) if r['official_pct'] else 'N/A'):>7s} "
              f"{str(r.get('rel_max')):>9s} "
              f"{(str(r.get('phys_index')) if r.get('phys_index') is not None else '-'):>5s} "
              f"{clk:>13s} "
              f"{(str(r.get('power_w')) if r.get('power_w') else '-'):>7s} "
              f"{(str(r.get('temp_c')) if r.get('temp_c') else '-'):>5s}")


def print_summary(bench):
    """按精度分组，给出每条路径的最好成绩，明确「该信哪个数」。

    同一精度多条路径的结果不可混用：路径不同，能达到的硬件比例不同。
    报告里必须一条路径一行，并标出峰值路径。
    """
    if not bench:
        return
    print("\n" + "=" * 96)
    print("结论摘要：每个精度取最优路径（同精度不同路径不可混用）")
    print("=" * 96)
    groups = {}
    for r in bench:
        if not r.get("ok") or r.get("unverifiable") and r.get("rel_max") is None:
            continue
        groups.setdefault(r["precision"], []).append(r)
    for prec, rows in groups.items():
        best = max(rows, key=lambda x: x["tflops_median"])
        pct = f"{best['official_pct']}%" if best.get("official_pct") else "无官方值"
        flags = []
        if best.get("unverifiable"):
            flags.append("数值未校验")
        if best.get("suspicious"):
            flags.append("存疑")
        elif best.get("official_pct") and best["official_pct"] > 100:
            flags.append("超官方参考时钟")
        flag = f"（{'；'.join(flags)}）" if flags else ""
        print(f"{prec:45s} {best['tflops_median']:8.1f} TFLOPS "
              f"@ {best['shape']:>17s}  路径={best['path']}  达成={pct}{flag}")


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------
def main():
    argv = sys.argv[1:]
    if argv and argv[0] == PROBE_CHILD:
        try:
            info = run_one_probe(argv[1])
            print("PROBE_JSON " + json.dumps({"ok": True, **info}, ensure_ascii=False))
            return 0
        except Exception as ex:  # noqa: BLE001
            print("PROBE_JSON " + json.dumps(
                {"ok": False, "error": f"{type(ex).__name__}: {str(ex)}"[:400]},
                ensure_ascii=False))
            traceback.print_exc()
            return 1

    ap = argparse.ArgumentParser()
    ap.add_argument("--shapes", nargs="+", default=["8192", "16384"],
                    help="支持 8192（方阵）或 4096,12288,4096（m,n,k 三元组）；"
                         "默认 8192 16384，4096 方阵漂移大不建议报结论")
    ap.add_argument("--rounds", type=int, default=7)
    ap.add_argument("--iters", type=int, default=10)
    ap.add_argument("--warm", type=int, default=3)
    ap.add_argument("--only", nargs="+", default=None, help="只跑指定路径")
    ap.add_argument("--probe-only", action="store_true")
    ap.add_argument("--skip-probe", action="store_true")
    ap.add_argument("--cutlass", action="store_true", help="额外跑 CUTLASS profiler")
    ap.add_argument("--json", default=None)
    ap.add_argument("--list-paths", action="store_true", help="列出所有路径与精度键后退出")
    ap.add_argument("--deps-only", action="store_true",
                    help="只做依赖诊断与能力探测，不压测")
    ap.add_argument("--no-deps", action="store_true",
                    help="跳过依赖诊断报告")
    ap.add_argument("--llm-shapes", action="store_true",
                    help="额外跑真实 LLM 形状 (4096,12288,4096) 与 (8192,12288,4096)")
    args = ap.parse_args()
    if args.list_paths:
        for n in PATH_NAMES:
            tag = "  (预期失败，仅记录现象)" if n in EXPECT_FAIL else ""
            print(f"{n:22s} {PRECISION_OF[n]}{tag}")
        return 0
    names = args.only or PATH_NAMES
    bad = [n for n in names if n not in PRECISION_OF]
    if bad:
        print(f"未知路径: {bad}\n可选: {', '.join(PATH_NAMES)}")
        return 2

    try:
        t = _torch()
    except Exception as ex:  # noqa: BLE001
        print(f"无法导入 torch: {ex}\n请在装有 PyTorch 的 GPU 环境里运行。")
        return 2
    if not t.cuda.is_available():
        print("CUDA 不可用，退出")
        return 2
    sysinfo = system_info()
    result = {"system": sysinfo, "probe": [], "bench": []}
    print("=" * 96)
    print("阶段零：环境画像")
    print("=" * 96)
    for kk in ("device", "capability", "sm_count", "total_mem_gib", "l2_mib",
               "torch", "cuda", "nvml_driver"):
        if kk in sysinfo:
            print(f"  {kk:14s} {sysinfo[kk]}")
    print(f"  {'组件':14s} " + ", ".join(
        f"{m}={v or '未安装'}" for m, v in sysinfo.get("components", {}).items()))
    dt = sysinfo.get("dtypes", {})
    print(f"  {'dtype':14s} " + ", ".join(
        f"{k}={'有' if v else '无' if v is not None else '?'}" for k, v in dt.items()))
    tf = sysinfo.get("tf32_default", {})
    print(f"  {'默认 TF32':14s} " + ", ".join(f"{k}={v}" for k, v in tf.items()))
    fi = sysinfo.get("flashinfer_backends") or {}
    if fi.get("import") is False:
        print(f"  {'flashinfer':14s} 未安装（{fi.get('error', '')}）")
    elif fi:
        for fn, v in fi.items():
            if fn in ("import", "capability"):
                continue
            if v.get("exists"):
                print(f"  {'fl.' + fn:14s} 声明后端: {', '.join(v['declared_backends'])}")
    for mod, v in (sysinfo.get("third_party_ops") or {}).items():
        if v.get("import"):
            syms = ", ".join(f"{k}={'有' if x else '无'}"
                             for k, x in v.get("symbols", {}).items())
            print(f"  {mod:14s} {syms}")
        else:
            print(f"  {mod:14s} 未安装（{v.get('error', '')}）")
    model = match_official_model(sysinfo.get("device", ""))
    result["model"] = model
    print(f"  官方档案        {model or '无（本工具只报实测值，不计算达成率）'}")

    # ---- 阶段零之二：依赖诊断 ----
    if not args.no_deps:
        deps = diagnose_dependencies()
        result["dependencies"] = deps
        print_dependency_report(deps)

    # ---- 阶段一 ----
    probe_ok = {}
    if not args.skip_probe:
        # 依赖诊断已确认缺包的路径先标注出来，但仍然会跑一次，
        # 让「缺包」与「装了但算子不支持」两种情况在报告里可区分。
        if not args.no_deps:
            known_missing = {d["key"] for d in result.get("dependencies", [])
                             if not d["ok"]}
            hinted = [n for n in names
                      if set(PATH_REQUIRES.get(n, [])) & known_missing]
            if hinted:
                print(f"\n以下路径的依赖已确认缺失，仍会跑一次以确认报错类型: "
                      f"{', '.join(hinted)}")
        for name in names:
            r = probe_case_subprocess(name)
            r["path"] = name
            result["probe"].append(r)
            probe_ok[name] = bool(r.get("ok"))
        print_capability(result["probe"])
    else:
        probe_ok = {n: (n not in EXPECT_FAIL) for n in names}
        print("\n[跳过能力探测；预期失败路径仍不压测]")

    if args.probe_only or args.deps_only:
        if args.probe_only:
            print("\n[--probe-only：跳过压测]")
        else:
            print("\n[--deps-only：跳过压测]")
    else:
        # ---- 阶段二 ----
        jobs = []
        for spec in args.shapes:
            if "," in spec:
                parts = [int(x) for x in spec.split(",")]
                if len(parts) != 3:
                    print(f"形状写法错误: {spec}（应为 m,n,k）")
                    return 2
                jobs.append(tuple(parts))
            else:
                kk = int(spec)
                jobs.append((kk, kk, kk))
        if args.llm_shapes:
            jobs += [(4096, 12288, 4096), (8192, 12288, 4096)]
        for (m, n, k) in jobs:
            for name in names:
                if not probe_ok.get(name, True):
                    continue
                print(f"\n>>> {name} @ {m}x{n}x{k} ...", flush=True)
                rec = bench_one(name, (m, n, k), args.rounds, args.iters, args.warm)
                result["bench"].append(rec)
                if rec.get("ok"):
                    print(f"    {rec['tflops_median']:.1f} TFLOPS  "
                          f"极差{rec['spread_pct']:.2f}%  rel_max={rec.get('rel_max')}",
                          flush=True)
                else:
                    print(f"    ERROR {rec.get('error')}", flush=True)
        print_bench(result["bench"])
        print_summary(result["bench"])

    if args.cutlass:
        print("\n[CUTLASS profiler] 运行中 ...", flush=True)
        result["cutlass"] = run_cutlass_profiler(
            [j[0] for j in jobs if j[0] == j[1] == j[2]] or [8192])
        if not result["cutlass"].get("available"):
            print("  " + result["cutlass"]["note"])
        else:
            print(f"  已执行: {result['cutlass']['exe']}，原始输出见 JSON")

    out = args.json or os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        f"gpu_compute_probe_{int(time.time())}.json")
    with open(out, "w") as f:
        json.dump(result, f, ensure_ascii=False, indent=1, default=str)
    print(f"\nJSON -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
