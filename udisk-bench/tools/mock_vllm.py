#!/usr/bin/env python3
"""mock_vllm.py  本地假 vLLM，用于在没有 GPU 的机器上验证压测脚本本身能跑通。
支持 /v1/chat/completions 流式、/metrics。--tpot 控制每 token 间隔，--ttft 控制首 token 延迟。
用法: python3 tools/mock_vllm.py --port 8100 --ttft 0.15 --tpot 0.03"""
import argparse, json, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

ARGS = None


class H(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def do_GET(self):
        if self.path.startswith("/metrics"):
            body = ("# HELP vllm:num_requests_running\n"
                    "vllm:num_requests_running{model_name=\"mock\"} 3.0\n"
                    "vllm:num_requests_waiting{model_name=\"mock\"} 0.0\n"
                    "vllm:gpu_cache_usage_perc{model_name=\"mock\"} 12.5\n").encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/plain")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        self.send_error(404)

    def do_POST(self):
        n = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(n) or b"{}")
        ntok = min(int(req.get("max_tokens", 16)), 512)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "close")
        self.end_headers()

        def send(obj):
            self.wfile.write(f"data: {json.dumps(obj)}\n\n".encode())
            self.wfile.flush()

        time.sleep(ARGS.ttft)
        try:
            for i in range(ntok):
                send({"choices": [{"index": 0, "delta": {"content": f" tok{i}"}}]})
                time.sleep(ARGS.tpot)
            usage = {"prompt_tokens": ARGS.prompt_tokens, "completion_tokens": ntok,
                     "total_tokens": ARGS.prompt_tokens + ntok}
            send({"choices": [], "usage": usage})
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
        except BrokenPipeError:
            pass


def main():
    global ARGS
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--ttft", type=float, default=0.15)
    ap.add_argument("--tpot", type=float, default=0.03)
    ap.add_argument("--prompt-tokens", type=int, default=1024)
    ARGS = ap.parse_args()
    ThreadingHTTPServer.request_queue_size = 256
    srv = ThreadingHTTPServer(("127.0.0.1", ARGS.port), H)
    print(f"mock vllm on {ARGS.port} ttft={ARGS.ttft}s tpot={ARGS.tpot}s", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
