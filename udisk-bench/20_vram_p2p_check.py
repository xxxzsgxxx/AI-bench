#!/usr/bin/env python3
"""
20_vram_p2p_check.py  两个专项合在一个脚本里：

  A. 显存全量校验 (vram)：在每张卡上按 90% 容量分配，逐块写入可复算的 pattern 再读回比对。
     重点看高地址段，避免只看总容量而漏掉映射或坏块问题。
  B. P2P 能力校验 (p2p)：走 legacy cudaDeviceEnablePeerAccess + cudaMemcpyPeerAsync，
     给出可见 GPU 集合的可达性与带宽矩阵。legacy 路径失败但 cuMem 路径可用是已知现象
     （NCCL/PyTorch>=2.8 走 cuMem），所以这里的结果要和 nccl-tests 一起看，不能单独下结论。

用法:
  python3 20_vram_p2p_check.py --mode both --out ./out/<ts> --frac 0.90 --rounds 2
  python3 20_vram_p2p_check.py --mode vram --devices 0,1
"""
import argparse, ctypes, json, os, sys, time

CHUNK_MB = 256
HIGH_WATER = 32 * 1024 ** 3   # 32GiB，legacy BAR1 上限的历史分界


def now():
    return time.strftime("%Y-%m-%dT%H:%M:%S")


def log(*a):
    print(f"[{now()}]", *a, flush=True)


# ---------------- A. 显存全量校验 ----------------

def vram_check(torch, dev, frac, rounds, chunk_mb, out_dir):
    torch.cuda.set_device(dev)
    free_b, total_b = torch.cuda.mem_get_info(dev)
    nbytes = int(total_b * frac)
    chunk = chunk_mb * 1024 * 1024
    nchunks = nbytes // chunk
    real = nchunks * chunk
    log(f"GPU{dev}: total={total_b/2**30:.1f}GiB 计划校验={real/2**30:.1f}GiB "
        f"({nchunks} x {chunk_mb}MiB) rounds={rounds}")

    oom = None
    try:
        buf = torch.empty(real, dtype=torch.uint8, device=f"cuda:{dev}")
    except Exception as e:                      # noqa: BLE001
        oom = repr(e)
        log(f"GPU{dev}: 分配失败 {oom}")
        return {"device": dev, "status": "ALLOC_FAIL", "error": oom,
                "total_gib": round(total_b / 2**30, 2)}

    results = []
    for r in range(rounds):
        # 用可复算的 pattern：每块填 (chunk_index + round) % 251，避免"全 0 通过"的假象
        bad_chunks = []
        hi_bad_chunks = []
        t0 = time.time()
        for c in range(nchunks):
            val = (c + r) % 251 + 1
            buf[c * chunk:(c + 1) * chunk].fill_(val)
        torch.cuda.synchronize(dev)
        t_write = time.time() - t0

        t0 = time.time()
        reader = buf
        for c in range(nchunks):
            seg = reader[c * chunk:(c + 1) * chunk]
            val = (c + r) % 251 + 1
            ok = bool(torch.all(seg == val).item())
            if not ok:
                bad_chunks.append(c)
                if c * chunk >= HIGH_WATER:
                    hi_bad_chunks.append(c)
        torch.cuda.synchronize(dev)
        t_read = time.time() - t0

        bw_w = real / max(t_write, 1e-9) / 1e9
        bw_r = real / max(t_read, 1e-9) / 1e9
        status = "PASS" if not bad_chunks else "FAIL"
        log(f"GPU{dev} round{r}: {status} bad={len(bad_chunks)} "
            f"write={bw_w:.0f}GB/s read={bw_r:.0f}GB/s")
        if bad_chunks:
            log(f"GPU{dev} round{r}: 坏块索引(前20)={bad_chunks[:20]} 其中>32GiB={hi_bad_chunks[:20]}")
        results.append({"round": r, "status": status,
                        "bad_chunks": bad_chunks[:64], "bad_chunks_total": len(bad_chunks),
                        "bad_chunks_above_32g": hi_bad_chunks[:64],
                        "write_GBps": round(bw_w, 1), "read_GBps": round(bw_r, 1),
                        "checked_gib": round(real / 2**30, 2)})
    del buf
    torch.cuda.empty_cache()
    overall = "PASS" if all(x["status"] == "PASS" for x in results) else "FAIL"
    return {"device": dev, "status": overall,
            "total_gib": round(total_b / 2**30, 2),
            "checked_gib": round(real / 2**30, 2), "rounds": results}


# ---------------- B. legacy P2P 校验 ----------------

class Cudart:
    def __init__(self):
        last = None
        for name in ("libcudart.so", "libcudart.so.12", "libcudart.so.13"):
            try:
                self.lib = ctypes.CDLL(name)
                return
            except OSError as e:
                last = e
        raise RuntimeError(f"libcudart 加载失败: {last}")

    def _chk(self, rc, what):
        if rc != 0:
            raise RuntimeError(f"{what} rc={rc}")

    def can_access_peer(self, d, p):
        v = ctypes.c_int(0)
        self._chk(self.lib.cudaDeviceCanAccessPeer(ctypes.byref(v), ctypes.c_int(d), ctypes.c_int(p)),
                  "cudaDeviceCanAccessPeer")
        return bool(v.value)

    def enable_peer(self, d, p):
        self._chk(self.lib.cudaSetDevice(ctypes.c_int(d)), "cudaSetDevice")
        rc = self.lib.cudaDeviceEnablePeerAccess(ctypes.c_int(p), ctypes.c_uint(0))
        return rc   # 704 = cudaErrorPeerAccessAlreadyEnabled

    def malloc(self, d, nbytes):
        self._chk(self.lib.cudaSetDevice(ctypes.c_int(d)), "cudaSetDevice")
        p = ctypes.c_void_p()
        self._chk(self.lib.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(nbytes)), "cudaMalloc")
        return p

    def free(self, p):
        self.lib.cudaFree(p)

    def stream(self):
        s = ctypes.c_void_p()
        self._chk(self.lib.cudaStreamCreate(ctypes.byref(s)), "cudaStreamCreate")
        return s

    def memcpy_peer(self, dst, dd, src, sd, nbytes, stream):
        rc = self.lib.cudaMemcpyPeerAsync(dst, ctypes.c_int(dd), src, ctypes.c_int(sd),
                                          ctypes.c_size_t(nbytes), stream)
        return rc

    def sync(self):
        self._chk(self.lib.cudaDeviceSynchronize(), "cudaDeviceSynchronize")


def p2p_check(torch, devices, size_mb, out_dir):
    rt = Cudart()
    n = len(devices)
    size = size_mb * 1024 * 1024
    reach = {}
    log(f"P2P 可达性矩阵 ({n}x{n})")
    for d in devices:
        row = []
        for p in devices:
            if d == p:
                row.append("-")
                continue
            try:
                row.append("OK" if rt.can_access_peer(d, p) else "NO")
            except Exception:                    # noqa: BLE001
                row.append("ERR")
        reach[d] = row
        log(f"  canAccessPeer from GPU{d}: " + " ".join(f"{v:>3}" for v in row))

    enabled = {}
    for d in devices:
        for p in devices:
            if d == p:
                continue
            try:
                rc = rt.enable_peer(d, p)
                enabled[(d, p)] = "OK" if rc in (0, 704) else f"rc{rc}"
            except Exception as e:               # noqa: BLE001
                enabled[(d, p)] = f"ERR:{type(e).__name__}"
    n_ok = sum(1 for v in enabled.values() if v == "OK")
    log(f"legacy cudaDeviceEnablePeerAccess 成功 {n_ok}/{n*(n-1)}")
    if n_ok < n * (n - 1):
        log("注意：legacy 路径不完整是已知现象。判定 P2P 是否真的可用要看 nccl-tests 的 Transport，"
            "legacy 失败但 cuMem 可用时连一次 all_reduce 都跑不起来，反之亦然。")

    # 只对 legacy enable 成功的对儿测带宽
    bufs = {}
    try:
        for d in devices:
            bufs[d] = rt.malloc(d, size)
        st = rt.stream()
        mat = {}
        for d in devices:
            for p in devices:
                if d == p or enabled.get((d, p)) != "OK":
                    continue
                rt.sync()
                t0 = time.time()
                for _ in range(3):
                    rc = rt.memcpy_peer(bufs[d], d, bufs[p], p, size, st)
                    if rc != 0:
                        break
                rt.sync()
                dt = time.time() - t0
                if rc != 0:
                    mat[f"{p}->{d}"] = f"ERR rc{rc}"
                    continue
                gbps = 3 * size / max(dt, 1e-9) / 1e9
                mat[f"{p}->{d}"] = round(gbps, 1)
        log("P2P 带宽 (GB/s, 3 次往返取平均, 单向)")
        for d in devices:
            cells = []
            for p in devices:
                if d == p:
                    cells.append("    -")
                else:
                    v = mat.get(f"{p}->{d}", "   NA")
                    cells.append(f"{v:>5}" if isinstance(v, str) else f"{v:>5.1f}")
            log(f"  to GPU{d}: " + " ".join(cells))
    finally:
        for p in bufs.values():
            try:
                rt.free(p)
            except Exception:                    # noqa: BLE001
                pass
    return {"can_access_peer": {str(k): v for k, v in reach.items()},
            "legacy_enable": {f"{k[0]}->{k[1]}": v for k, v in enabled.items()},
            "legacy_enable_ok": n_ok, "legacy_total_pairs": n * (n - 1),
            "bandwidth_GBps": locals().get("mat", {})}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["vram", "p2p", "both"], default="both")
    ap.add_argument("--devices", default="", help="逗号分隔，默认全部可见卡")
    ap.add_argument("--frac", type=float, default=0.90)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--chunk-mb", type=int, default=CHUNK_MB)
    ap.add_argument("--size-mb", type=int, default=1024, help="P2P 单次拷贝大小")
    ap.add_argument("--out", default=f"./out/{time.strftime('%Y%m%d-%H%M%S')}")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    try:
        import torch
    except Exception as e:                       # noqa: BLE001
        sys.exit(f"需要 torch（在 vllm 环境里跑）: {e}")
    if not torch.cuda.is_available():
        sys.exit("CUDA 不可用")

    nvis = torch.cuda.device_count()
    devices = ([int(x) for x in args.devices.split(",") if x.strip() != ""]
               if args.devices else list(range(nvis)))
    log(f"visible={nvis} 本次测试={devices}")
    report = {"time": now(), "visible_gpu": nvis, "devices": devices,
              "torch": torch.__version__, "cuda": torch.version.cuda}

    if args.mode in ("vram", "both"):
        vram = []
        for d in devices:
            try:
                vram.append(vram_check(torch, d, args.frac, args.rounds, args.chunk_mb, args.out))
            except Exception as e:               # noqa: BLE001
                log(f"GPU{d} 显存校验异常: {e!r}")
                vram.append({"device": d, "status": "ERROR", "error": repr(e)})
        report["vram"] = vram

    if args.mode in ("p2p", "both"):
        try:
            report["p2p"] = p2p_check(torch, devices, args.size_mb, args.out)
        except Exception as e:                   # noqa: BLE001
            log(f"P2P 校验异常: {e!r}")
            report["p2p"] = {"status": "ERROR", "error": repr(e)}

    path = os.path.join(args.out, "20_vram_p2p.json")
    with open(path, "w") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)
    log(f"结果写入 {path}")

    if args.mode in ("vram", "both"):
        bad = [v for v in report.get("vram", []) if v.get("status") != "PASS"]
        log("显存校验总判定: " + ("PASS" if not bad else f"FAIL ({len(bad)} 张卡)"))
    if "p2p" in report and "legacy_enable_ok" in report["p2p"]:
        ok = report["p2p"]["legacy_enable_ok"]
        tot = report["p2p"]["legacy_total_pairs"]
        log(f"legacy P2P 判定: {ok}/{tot}（<100% 不等于不可用，需 nccl-tests 复核）")


if __name__ == "__main__":
    main()
