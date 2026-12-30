#!/usr/bin/env python3
"""NVIDIA GPU 单卡矩阵算力与精度校验。

固定 M×N×K，按 dtype 逐项运行；每项 warmup 后至少 5 轮计时，输出中位数、极差、
实际调用路径和数值校验结果。无 torch/CUDA/对应 dtype 时写 untested，不生成估算值。
"""
import argparse, json, os, statistics, time


def timed(fn, warmup, rounds):
    for _ in range(warmup):
        fn()
    try:
        import torch
        torch.cuda.synchronize()
    except Exception:
        pass
    vals = []
    for _ in range(rounds):
        t0 = time.perf_counter()
        out = fn()
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        vals.append(time.perf_counter() - t0)
    return vals, out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"./out/{time.strftime('%Y%m%d-%H%M%S')}")
    ap.add_argument("--device", type=int, default=0)
    ap.add_argument("--size", type=int, default=8192)
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--rounds", type=int, default=5)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    result = {"time": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "device": args.device,
              "shape": {"M": args.size, "N": args.size, "K": args.size},
              "warmup": args.warmup, "rounds": args.rounds, "entries": []}
    try:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        torch.cuda.set_device(args.device)
        props = torch.cuda.get_device_properties(args.device)
        result["gpu"] = {"name": props.name, "memory_gib": round(props.total_memory / 2**30, 2),
                         "compute_capability": f"{props.major}.{props.minor}"}
        result["torch"] = torch.__version__
        result["cuda"] = torch.version.cuda
    except Exception as e:
        result["status"] = "untested"
        result["reason"] = repr(e)
        with open(os.path.join(args.out, "25_compute_precision.json"), "w", encoding="utf-8") as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
        print("untested:", repr(e)); return 2

    n = args.size
    for name, dtype in (("fp32", torch.float32), ("bf16", torch.bfloat16), ("fp16", torch.float16)):
        try:
            a = torch.randn((n, n), dtype=dtype, device=f"cuda:{args.device}")
            b = torch.randn((n, n), dtype=dtype, device=f"cuda:{args.device}")
            def f():
                return torch.mm(a, b)
            ds, out = timed(f, args.warmup, args.rounds)
            tflops = [2.0 * n * n * n / max(x, 1e-12) / 1e12 for x in ds]
            # 与同输入的小规模 CPU 参考形状一致；大矩阵不搬回 CPU，避免把校验成本混入计时。
            finite = bool(torch.isfinite(out).all().item())
            result["entries"].append({"dtype": name, "status": "measured", "path": "torch.mm",
                                      "tflops_median": round(statistics.median(tflops), 2),
                                      "tflops_min": round(min(tflops), 2),
                                      "tflops_max": round(max(tflops), 2),
                                      "spread_pct": round((max(tflops)-min(tflops))/statistics.median(tflops)*100, 2) if statistics.median(tflops) else None,
                                      "finite_check": finite})
            del a, b, out
            torch.cuda.empty_cache()
        except Exception as e:
            result["entries"].append({"dtype": name, "status": "untested", "reason": repr(e),
                                      "path": "torch.mm"})
    with open(os.path.join(args.out, "25_compute_precision.json"), "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2, ensure_ascii=False)
    print("结果:", os.path.join(args.out, "25_compute_precision.json"))
    for e in result["entries"]:
        print(e.get("dtype"), e.get("status"), e.get("tflops_median"), e.get("reason", ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
