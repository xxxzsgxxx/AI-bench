#!/usr/bin/env python3
"""
50_serve_bench.py  服务级压测客户端（只用标准库，不依赖 evalscope）。

按并发梯度打 vLLM 的 OpenAI 接口，逐请求记录 TTFT / TPOT / 端到端，输出
阶梯 CSV 与 JSON，用来找吞吐拐点和单流交互体验下限。具体基线值请在验收单中填写；不同模型、上下文和精度不可直接横比。

用法:
  python3 50_serve_bench.py --base-url http://127.0.0.1:8000 --model <served-name> \
      --concurrency 1,8,32,64,128,192,256 --num-prompts 128 \
      --input-len 1024 --output-len 256 --out ./out/<ts>

  # 精确控制输入 token 数（需 transformers）:
  --tokenizer /path/to/tokenizer
"""
import argparse, csv, http.client, json, os, random, statistics, threading, time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlparse

STOP = threading.Event()


def now_iso():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def pct(vals, p):
    if not vals:
        return None
    vals = sorted(vals)
    k = max(0, min(len(vals) - 1, int(round((p / 100.0) * (len(vals) - 1)))))
    return vals[k]


def build_prompt(args, tok, rnd):
    if tok is not None:
        ids = [rnd.randint(100, 30000) for _ in range(args.input_len)]
        return tok.decode(ids, skip_special_tokens=True)
    # 退化路径：英文单词近似 1 token/词，报告里会标注为近似长度
    words = ["token"] * args.input_len
    return " ".join(words)


def one_request(args, prompt, idx):
    parsed = urlparse(args.base_url)
    conn = http.client.HTTPConnection(parsed.hostname, parsed.port or 80, timeout=args.timeout)
    body = {
        "model": args.model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": args.max_tokens,
        "temperature": args.temperature,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if args.ignore_eos:
        body["ignore_eos"] = True
    headers = {"Content-Type": "application/json"}
    if args.api_key:
        headers["Authorization"] = f"Bearer {args.api_key}"

    rec = {"idx": idx, "ok": False, "error": "", "ttft": None, "tpot": None,
           "e2e": None, "out_tokens": 0, "in_tokens": 0, "chunks": 0}
    t0 = time.time()
    try:
        conn.request("POST", args.endpoint, body=json.dumps(body), headers=headers)
        resp = conn.getresponse()
        if resp.status != 200:
            rec["error"] = f"HTTP{resp.status} {resp.read(300).decode('utf-8', 'ignore')}"
            rec["e2e"] = time.time() - t0
            return rec
        first = None
        usage = None
        for raw in resp:
            if STOP.is_set():
                break
            line = raw.decode("utf-8", "ignore").strip()
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                obj = json.loads(payload)
            except json.JSONDecodeError:
                continue
            if obj.get("usage"):
                usage = obj["usage"]
            for ch in obj.get("choices") or []:
                d = ch.get("delta") or {}
                if d.get("content") or d.get("reasoning_content"):
                    rec["chunks"] += 1
                    if first is None:
                        first = time.time()
                        rec["ttft"] = first - t0
        end = time.time()
        rec["e2e"] = end - t0
        if usage:
            rec["out_tokens"] = int(usage.get("completion_tokens") or 0)
            rec["in_tokens"] = int(usage.get("prompt_tokens") or 0)
        if not rec["out_tokens"]:
            rec["out_tokens"] = rec["chunks"]      # 退化：按 chunk 计
        if first and rec["out_tokens"] > 1:
            rec["tpot"] = (end - first) / (rec["out_tokens"] - 1)
        rec["ok"] = rec["ttft"] is not None
        if not rec["ok"]:
            rec["error"] = "无内容返回"
    except Exception as e:                          # noqa: BLE001
        rec["error"] = f"{type(e).__name__}: {e}"
        rec["e2e"] = time.time() - t0
    finally:
        try:
            conn.close()
        except Exception:                           # noqa: BLE001
            pass
    return rec


def scrape_metrics(args):
    parsed = urlparse(args.base_url)
    keys = ["num_requests_running", "num_requests_waiting", "gpu_cache_usage_perc",
            "gpu_prefix_cache_hit_rate", "time_to_first_token_seconds_sum",
            "time_per_output_token_seconds_sum"]
    out = {}
    try:
        conn = http.client.HTTPConnection(parsed.hostname, parsed.port or 80, timeout=5)
        conn.request("GET", "/metrics")
        text = conn.getresponse().read().decode("utf-8", "ignore")
        for k in keys:
            for line in text.splitlines():
                if k in line and not line.startswith("#"):
                    try:
                        out[k] = float(line.rsplit(" ", 1)[1])
                    except (ValueError, IndexError):
                        pass
                    break
        conn.close()
    except Exception as e:                          # noqa: BLE001
        out["error"] = repr(e)
    return out


def run_level(args, conc, n_prompts, tok, rnd):
    prompts = [build_prompt(args, tok, rnd) for _ in range(min(n_prompts, 16))]
    results = []
    lock = threading.Lock()
    barrier = threading.Barrier(conc)
    counter = {"i": 0}

    def worker(wid):
        barrier.wait()
        while True:
            with lock:
                if counter["i"] >= n_prompts or STOP.is_set():
                    return
                i = counter["i"]
                counter["i"] += 1
            rec = one_request(args, prompts[i % len(prompts)], i)
            with lock:
                results.append(rec)

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=conc) as ex:
        list(ex.map(worker, range(conc)))
    wall = time.time() - t0

    ok = [r for r in results if r["ok"]]
    ttfts = [r["ttft"] for r in ok if r["ttft"]]
    tpots = [r["tpot"] for r in ok if r["tpot"]]
    e2es = [r["e2e"] for r in ok if r["e2e"]]
    out_tok = sum(r["out_tokens"] for r in ok)
    in_tok = sum(r["in_tokens"] for r in ok)
    level = {
        "concurrency": conc, "num_prompts": n_prompts,
        "success": len(ok), "failed": len(results) - len(ok),
        "wall_s": round(wall, 2),
        "req_per_s": round(len(ok) / wall, 3) if wall else None,
        "output_tok_per_s": round(out_tok / wall, 1) if wall else None,
        "total_tok_per_s": round((out_tok + in_tok) / wall, 1) if wall else None,
        "ttft_ms_mean": round(1000 * statistics.fmean(ttfts), 1) if ttfts else None,
        "ttft_ms_p50": round(1000 * pct(ttfts, 50), 1) if ttfts else None,
        "ttft_ms_p90": round(1000 * pct(ttfts, 90), 1) if ttfts else None,
        "ttft_ms_p99": round(1000 * pct(ttfts, 99), 1) if ttfts else None,
        "tpot_ms_mean": round(1000 * statistics.fmean(tpots), 1) if tpots else None,
        "tpot_ms_p90": round(1000 * pct(tpots, 90), 1) if tpots else None,
        "e2e_s_mean": round(statistics.fmean(e2es), 2) if e2es else None,
        "single_stream_tok_per_s": round(1.0 / statistics.fmean(tpots), 2) if tpots else None,
        "avg_out_tokens": round(out_tok / len(ok), 1) if ok else None,
        "metrics": scrape_metrics(args),
        "errors": [r["error"] for r in results if not r["ok"]][:5],
    }
    print(json.dumps({k: v for k, v in level.items() if k != "metrics"}, ensure_ascii=False))
    return level, results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--endpoint", default="/v1/chat/completions")
    ap.add_argument("--model", default="model")
    ap.add_argument("--api-key", default=os.environ.get("VLLM_API_KEY", ""))
    ap.add_argument("--concurrency", default="1,8,32,64,128")
    ap.add_argument("--num-prompts", type=int, default=64)
    ap.add_argument("--input-len", type=int, default=1024)
    ap.add_argument("--output-len", type=int, default=256)
    ap.add_argument("--max-tokens", type=int, default=0, help="默认取 output-len")
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--timeout", type=float, default=1800)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--ignore-eos", action="store_true", default=True)
    ap.add_argument("--tokenizer", default="")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--tag", default="")
    ap.add_argument("--out", default=f"./out/{time.strftime('%Y%m%d-%H%M%S')}")
    args = ap.parse_args()
    if not args.max_tokens:
        args.max_tokens = args.output_len

    os.makedirs(args.out, exist_ok=True)
    rnd = random.Random(args.seed)

    tok = None
    exact = False
    if args.tokenizer:
        try:
            from transformers import AutoTokenizer
            tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
            exact = True
        except Exception as e:                      # noqa: BLE001
            print(f"tokenizer 加载失败，退化为近似长度: {e}")

    print(f"[{now_iso()}] 服务 {args.base_url} 模型 {args.model} "
          f"输入≈{args.input_len} 输出={args.max_tokens} token {'' if exact else '(长度近似)'}")
    if args.warmup:
        one_request(args, build_prompt(args, tok, rnd), -1)
        time.sleep(2)

    levels, details = [], []
    for c in [int(x) for x in args.concurrency.split(",") if x.strip()]:
        if STOP.is_set():
            break
        lv, res = run_level(args, c, max(args.num_prompts, c), tok, rnd)
        levels.append(lv)
        for r in res:
            r["concurrency"] = c
            details.append(r)

    tag = args.tag or f"in{args.input_len}-out{args.max_tokens}"
    with open(os.path.join(args.out, f"50_serve_{tag}.json"), "w") as f:
        json.dump({"time": now_iso(), "args": vars(args), "exact_lengths": exact,
                   "levels": levels}, f, indent=2, ensure_ascii=False)
    with open(os.path.join(args.out, f"50_serve_{tag}_detail.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(details[0].keys()) if details else [], lineterminator="\n")
        w.writeheader()
        for r in details:
            w.writerow(r)
    cols = ["concurrency", "success", "failed", "req_per_s", "output_tok_per_s",
            "total_tok_per_s", "ttft_ms_mean", "ttft_ms_p90", "tpot_ms_mean",
            "single_stream_tok_per_s"]
    with open(os.path.join(args.out, f"50_serve_{tag}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        for lv in levels:
            w.writerow({k: lv.get(k) for k in cols})

    print("\n并发阶梯:")
    print(f"{'conc':>5}{'ok':>6}{'fail':>6}{'req/s':>9}{'out tok/s':>11}"
          f"{'tot tok/s':>11}{'TTFT p90':>10}{'TPOT':>9}{'单流':>8}")
    for lv in levels:
        print(f"{lv['concurrency']:>5}{lv['success']:>6}{lv['failed']:>6}"
              f"{lv['req_per_s'] or 0:>9}{lv['output_tok_per_s'] or 0:>11}"
              f"{lv['total_tok_per_s'] or 0:>11}{lv['ttft_ms_p90'] or 0:>10}"
              f"{lv['tpot_ms_mean'] or 0:>9}{lv['single_stream_tok_per_s'] or 0:>8}")
    if levels:
        peak = max(levels, key=lambda x: x["output_tok_per_s"] or 0)
        print(f"\n输出吞吐峰值: {peak['output_tok_per_s']} tok/s @ 并发 {peak['concurrency']}")
        print(f"结果: {args.out}/50_serve_{tag}.json / .csv")


if __name__ == "__main__":
    main()
