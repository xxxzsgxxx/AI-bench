#!/usr/bin/env python3
import os
import sys
import termios
import tty
import select
import time
import datetime

LOG_FILE = os.path.expanduser("~/cjk_raw_log.txt")


def log(msg: str) -> None:
    ts = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
    line = f"[{ts}] {msg}"
    with open(LOG_FILE, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    print(line)


def read_raw_stdin(duration: int = 30):
    log("=" * 70)
    log("RAW STDIN READER STARTED")
    log(f"Reading raw bytes from stdin for {duration}s...")
    log(f"sys.stdin.encoding = {sys.stdin.encoding}")
    log("=" * 70)

    fd = sys.stdin.fileno()
    old = termios.tcgetattr(fd)
    try:
        tty.setraw(fd)
        start = time.time()
        buffer = b""
        while (time.time() - start) < duration:
            r, _, _ = select.select([sys.stdin], [], [], 0.05)
            if r:
                byte = os.read(fd, 1)
                if not byte:
                    break
                buffer += byte
                ts = time.time() - start
                log(f"[+{ts:.3f}s] byte: {hex(byte[0])} repr={repr(byte)}")
                if byte in (b"\n", b"\r"):
                    log(f"    >>> Enter detected, flushing buffer")
                    flush_buffer(buffer)
                    buffer = b""
            else:
                if buffer:
                    log(f"    (no new data for 50ms, flushing buffer)")
                    flush_buffer(buffer)
                    buffer = b""
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old)
        log("RAW STDIN READER ENDED")


def flush_buffer(buffer: bytes) -> None:
    if not buffer:
        return
    try:
        text = buffer.decode("utf-8")
        log(
            f"    FLUSH: hex={buffer.hex()} "
            f"len={len(buffer)} "
            f"decoded={repr(text)}"
        )
        for i, c in enumerate(text):
            log(f"      char[{i}]: U+{ord(c):04X} {repr(c)}")
    except UnicodeDecodeError:
        log(
            f"    FLUSH: hex={buffer.hex()} "
            f"len={len(buffer)} "
            f"DECODE FAILED (not valid UTF-8)"
        )


if __name__ == "__main__":
    print("Starting raw stdin reader. Switch to your IME and type CJK characters.")
    print(f"Logging to {LOG_FILE}")
    print(f"Will run for 30 seconds. Press Ctrl+C to stop early.")
    try:
        read_raw_stdin(30)
    except KeyboardInterrupt:
        log("Interrupted by user")
        print("\nDone.")
