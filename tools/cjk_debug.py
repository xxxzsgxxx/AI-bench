#!/usr/bin/env python3
"""
CJK Input Debugger for Textual — logs every event at every level.

Phases:
  1. Raw stdin reader (5s) — captures every byte the terminal sends
  2. Textual app — logs every Key event at App, Input subclass levels

Run: python3 cjk_debug.py
Type CJK characters, then Ctrl+Q to quit and check ~/cjk_debug_log.txt
"""
import os, sys, time, datetime, select, tty, termios, atexit, platform, traceback

LOG_FILE = os.path.expanduser("~/cjk_debug_log.txt")


def log(msg: str) -> None:
    with open(LOG_FILE, "a", encoding="utf-8", buffering=1) as f:
        ts = datetime.datetime.now().strftime("%H:%M:%S.%f")[:-3]
        f.write(f"[{ts}] {msg}\n")


# ── Prelude: clear log + env dump ────────────────────────
open(LOG_FILE, "w").close()
log("=" * 60)
log("=== CJK Debug App Started ===")
log("=" * 60)

log(f"Terminal: {os.environ.get('TERM', 'unknown')}")
log(f"LANG: {os.environ.get('LANG', 'unknown')}")
log(f"LC_ALL: {os.environ.get('LC_ALL', 'unknown')}")
log(f"LC_CTYPE: {os.environ.get('LC_CTYPE', 'unknown')}")
log(f"TERM_PROGRAM: {os.environ.get('TERM_PROGRAM', 'unknown')}")
log(f"TERM_PROGRAM_VERSION: {os.environ.get('TERM_PROGRAM_VERSION', 'unknown')}")
log(f"LC_TERMINAL: {os.environ.get('LC_TERMINAL', 'unknown')}")
log(f"Python: {sys.version}")
log(f"Platform: {platform.platform()}")
log(f"stdin enc: {sys.stdin.encoding}")
log(f"stdout enc: {sys.stdout.encoding}")

try:
    import textual
    log(f"Textual: {textual.__version__}")
except Exception as e:
    log(f"Textual: ERROR importing: {e}")

try:
    import rich
    log(f"Rich: {rich.__version__}")
except Exception as e:
    log(f"Rich: ERROR importing: {e}")


# ═══════════════════════════════════════════════════════════
# Phase 1 — Raw stdin reader
# ═══════════════════════════════════════════════════════════
log("=" * 60)
log("=== Phase 1: Raw stdin reader ===")
log("=" * 60)
print("\n=== Phase 1: Raw stdin reader (5 seconds) ===")
print("Type CJK characters now — every byte will be captured.")
print("(You should see the IME candidate window. Commit characters.)")
print()

fd = sys.stdin.fileno()
old_settings = termios.tcgetattr(fd)


@atexit.register
def _restore_terminal():
    try:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
    except Exception:
        pass


try:
    tty.setraw(fd)
    raw_bytes = bytearray()
    start = time.time()
    while time.time() - start < 5.0:
        remaining = 5.0 - (time.time() - start)
        if remaining <= 0:
            break
        ready, _, _ = select.select([fd], [], [], min(remaining, 0.05))
        if ready:
            chunk = os.read(fd, 4096)
            if chunk:
                raw_bytes.extend(chunk)
                hex_str = " ".join(f"{b:02x}" for b in chunk)
                log(f"[RAW] bytes ({len(chunk)}): [{hex_str}]")
                try:
                    decoded = chunk.decode("utf-8")
                    log(f"[RAW] decoded: {decoded!r}")
                except UnicodeDecodeError as e:
                    log(f"[RAW] partial decode error: {e}")
finally:
    try:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
    except Exception:
        pass

log(f"[RAW] Total bytes ({len(raw_bytes)}): {bytes(raw_bytes)!r}")
log(f"[RAW] Hex: {' '.join(f'{b:02x}' for b in raw_bytes)}")

full_raw = bytes(raw_bytes)
for enc in ("utf-8", "utf-16-le", "utf-16-be", "latin-1"):
    try:
        decoded = full_raw.decode(enc)
        log(f"[RAW] Full decode as {enc}: {decoded!r}")
    except Exception as e:
        log(f"[RAW] Full decode as {enc} error: {e}")

log("=== Phase 1 complete ===")
print(f"\nPhase 1 complete. Captured {len(raw_bytes)} bytes.")
print(f"Log file: {LOG_FILE}")
print()


# ═══════════════════════════════════════════════════════════
# Phase 2 — Textual debug app
# ═══════════════════════════════════════════════════════════
print("=== Phase 2: Textual App ===")
print("Type CJK characters in the Input widget.")
print("Press Ctrl+Q to quit.\n")

from textual.app import App, ComposeResult
from textual.widgets import Input, Static
from textual import events


class DebugInput(Input):
    """Input subclass that logs every key event it receives."""

    async def _on_key(self, event: events.Key) -> None:
        log(
            f"[INPUT._on_key] key={event.key!r} char={event.character!r} "
            f"is_printable={event.is_printable} aliases={event.aliases}"
        )
        await super()._on_key(event)

    def on_key(self, event: events.Key) -> None:
        log(
            f"[INPUT.on_key] key={event.key!r} char={event.character!r} "
            f"is_printable={event.is_printable}"
        )

    def check_consume_key(self, key: str, character: str | None) -> bool:
        result = super().check_consume_key(key, character)
        log(f"[INPUT.check_consume_key] key={key!r} char={character!r} -> {result}")
        return result

    def insert_text_at_cursor(self, text: str) -> None:
        log(f"[INPUT.insert_text_at_cursor] text={text!r}")
        super().insert_text_at_cursor(text)

    def _watch_value(self, value: str) -> None:
        log(f"[INPUT._watch_value] value={value!r}")
        super()._watch_value(value)


class CJKDebugApp(App):
    TITLE = "CJK Debug App"

    BINDINGS = [
        ("ctrl+q", "quit", "Quit"),
        ("escape", "quit", "Quit"),
    ]

    def compose(self):
        yield Static("Type CJK below. Logging to ~/cjk_debug_log.txt")
        yield DebugInput(placeholder="Type here (CJK test)")
        yield Static("", id="debug")
        yield Static("Ctrl+Q to quit", id="hint")

    def on_key(self, event: events.Key) -> None:
        log(
            f"[APP.on_key] key={event.key!r} char={event.character!r} "
            f"is_printable={event.is_printable} aliases={event.aliases}"
        )

    async def _on_key(self, event: events.Key) -> None:
        log(
            f"[APP._on_key] key={event.key!r} char={event.character!r} "
            f"is_printable={event.is_printable}"
        )
        await super()._on_key(event)

    def on_input_changed(self, event: Input.Changed) -> None:
        log(f"[APP.on_input_changed] value={event.value!r}")

    def on_input_submitted(self, event: Input.Submitted) -> None:
        log(f"[APP.on_input_submitted] value={event.value!r}")

    def _on_paste(self, event: events.Paste) -> None:
        log(f"[APP._on_paste] text={event.text!r}")
        return super()._on_paste(event)


if __name__ == "__main__":
    log("=== Phase 2: Textual App Starting ===")
    app = CJKDebugApp()
    try:
        app.run()
    except Exception as e:
        log(f"[EXCEPTION] {e}")
        log(traceback.format_exc())
        raise
    finally:
        log("=== App Exited ===")
        print(f"\nDebug log written to: {LOG_FILE}")
