#!/usr/bin/env python3
"""
chatllm-scott.py — Minimalist LLM TUI Chat (opencode-inspired)

Usage:
  python chatllm-scott.py --base-url https://api.openai.com/v1 --api-key sk-xxx
  python chatllm-scott.py --base-url https://api.openai.com/v1 --api-key sk-xxx --model gpt-4o-mini

Design:
  - Minimal UI: no model selector, no search overlay, no metrics table
  - CJK input: IME composition + bracketed paste on macOS
  - Streaming output with reliable auto-scroll
  - opencode-style clean, dark, minimal aesthetic

Dependencies:
  pip install openai textual
"""

import argparse
import datetime
import os
import platform
import time
from typing import ClassVar, Optional

from openai import OpenAI
from rich.text import Text
from rich.markdown import Markdown

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, ScrollableContainer, Vertical
from textual.css.query import NoMatches
from textual.widgets import Header, Input, Static
from textual.worker import get_current_worker


VERSION = "scott-v1"

# ---------------------------------------------------------------------------
# macOS CJK IME support
# ---------------------------------------------------------------------------
if platform.system() == "Darwin":
    # Disable Kitty keyboard protocol so IME composition works
    try:
        import textual.constants
        textual.constants.DISABLE_KITTY_KEY = True
    except Exception:
        pass


def _restore_iexten() -> None:
    """Restore IEXTEN termios flag on macOS so IME input works.

    Textual clears IEXTEN to support certain key combinations, but on
    macOS that also disables the system's IME composition engine.
    """
    if platform.system() != "Darwin":
        return
    import sys
    import termios
    try:
        fd = sys.stdin.fileno()
        attrs = termios.tcgetattr(fd)
        attrs[3] |= termios.IEXTEN
        termios.tcsetattr(fd, termios.TCSANOW, attrs)
    except Exception:
        pass


# ---------------------------------------------------------------------------
# CJK-aware Input widget
# ---------------------------------------------------------------------------

class CJKInput(Input):
    """Input widget with CJK IME + bracketed paste + history nav support."""

    async def _on_key(self, event) -> None:
        self._restart_blink()
        if event.is_printable:
            event.stop()
            event.prevent_default()
            ch = event.character
            sel = self.selection
            if sel.is_empty:
                self.insert_text_at_cursor(ch)
            else:
                self.replace(ch, *sel)
            return
        # Handle history navigation directly (bypass BINDINGS to avoid
        # propagation issues with parent Input's key handling).
        app = self.app
        if isinstance(app, ChatApp):
            if event.key == "up":
                event.stop()
                app.action_history_prev()
                return
            if event.key == "down":
                event.stop()
                app.action_history_next()
                return

    async def _on_paste(self, event) -> None:
        """Insert IME-committed text (bracketed paste on macOS Terminal.app)."""
        event.stop()
        text = event.text
        # Normalise line-endings; strip control chars
        text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ")
        text = "".join(ch for ch in text if ch >= " " or ch == "\n")
        sel = self.selection
        if sel.is_empty:
            self.insert_text_at_cursor(text)
        else:
            self.replace(text, *sel)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _format_dt(seconds: float) -> str:
    if seconds < 1:
        return f"{seconds * 1000:.0f}ms"
    return f"{seconds:.2f}s"


def _save_markdown(conversation: list[dict]) -> Optional[str]:
    """Save conversation to a timestamped Markdown file."""
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"chat_log_{ts}.md"
    try:
        with open(filename, "w", encoding="utf-8") as f:
            f.write(f"# Chat Log ({datetime.datetime.now().strftime('%Y-%m-%d %H:%M:%S')})\n\n")
            for msg in conversation:
                f.write(f"## {msg['role'].upper()}\n\n{msg['content']}\n\n---\n\n")
        return os.path.abspath(filename)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Main App
# ---------------------------------------------------------------------------

class ChatApp(App[None]):
    """Minimalist LLM chat TUI — no model selector, no search, no metrics."""

    TITLE = f"LLM Chat {VERSION}"
    SUB_TITLE = "type /help for commands"

    BINDINGS: ClassVar[list[Binding]] = [
        Binding("ctrl+q", "quit", "Quit", priority=True),
        Binding("escape", "escape", "Close overlay", priority=True),
    ]

    CSS = """
    Screen { layers: base; }

    #main { layout: vertical; height: 100%; }

    #messages-scroll {
        height: 1fr;
        margin: 0 1;
        overflow-y: auto;
        overflow-x: hidden;
    }
    #messages-container { width: 100%; padding: 0 1; }

    .msg { margin: 0 0 1 0; width: 100%; }
    .msg-user { margin: 1 0 0 0; }
    .msg-assistant { margin: 1 0 0 0; }

    #input-row {
        height: auto;
        min-height: 3;
        dock: bottom;
        margin: 0 1 1 1;
    }
    #chat-input { width: 1fr; }

    #status { height: 1; dock: bottom; padding: 0 1; }
    """

    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__()
        self.args = args
        self.client: Optional[OpenAI] = None
        self.model: str = args.model or ""
        self.conversation: list[dict] = []
        self._input_history: list[str] = []
        self._history_index: int = -1

    # ── Lifecycle ────────────────────────────────────────

    def compose(self) -> ComposeResult:
        yield Header()
        with Vertical(id="main"):
            with ScrollableContainer(id="messages-scroll"):
                yield Vertical(id="messages-container")
            with Horizontal(id="input-row"):
                yield CJKInput(
                    placeholder="Message LLM…  (/help, /clear, /out, /quit)",
                    id="chat-input",
                    disabled=True,
                )
        yield Static(id="status")

    def on_mount(self) -> None:
        _restore_iexten()
        self._init_client()
        self._pick_model()

    def _init_client(self) -> None:
        if self.args.base_url and self.args.api_key:
            self.client = OpenAI(
                base_url=self.args.base_url,
                api_key=self.args.api_key,
            )

    def _set_status(self, msg: str) -> None:
        try:
            self.query_one("#status", Static).update(msg)
        except NoMatches:
            pass

    # ── Model selection ──────────────────────────────────

    def _pick_model(self) -> None:
        if self.model:
            self._start_chat()
            return
        self._set_status("Fetching models…")
        self.run_worker(self._fetch_models, name="fetch-models", thread=True)

    def _fetch_models(self) -> None:
        worker = get_current_worker()
        try:
            resp = self.client.models.list()
            models = sorted(m.id for m in resp.data)
        except Exception as e:
            self.call_from_thread(self._on_fetch_error, str(e))
            return
        if worker.is_cancelled:
            return

        # Auto-pick first model, or use preferred name
        chosen = self.args.model or (models[0] if models else "")
        if chosen:
            self.model = chosen
            self.call_from_thread(self._start_chat)
        else:
            self.call_from_thread(self._set_status, "No models available")

    def _on_fetch_error(self, err: str) -> None:
        self._set_status(f"Model fetch failed: {err}")
        self._msg_system(f"Error: {err} — use /model <name> to set manually")

    def _start_chat(self) -> None:
        self.conversation = [{"role": "system", "content": self.args.system}]
        self.query_one("#messages-container", Vertical).remove_children()
        self._set_status(f"Model: {self.model}")
        inp = self.query_one("#chat-input", Input)
        inp.disabled = False
        inp.focus()

    # ── Message display ──────────────────────────────────

    def _msg_system(self, text: str) -> None:
        mc = self.query_one("#messages-container", Vertical)
        w = Static(Text(text, style="italic dim"), classes="msg")
        mc.mount(w)
        self._scroll_widget_visible(w)

    def _msg_user(self, text: str) -> Static:
        mc = self.query_one("#messages-container", Vertical)
        t = Text.assemble(("You", "bold blue"), "\n", text)
        w = Static(t, classes="msg")
        mc.mount(w)
        self._scroll_widget_visible(w)
        return w

    def _msg_assistant_placeholder(self) -> Static:
        mc = self.query_one("#messages-container", Vertical)
        t = Text.assemble(("Assistant", "bold green"), "\n▌")
        w = Static(t, classes="msg")
        mc.mount(w)
        self._scroll_widget_visible(w)
        return w

    def _msg_assistant_update(self, widget: Static, content: str) -> None:
        body = Markdown(content) if content else Text("▌")
        widget.update(body)
        self._scroll_to_bottom()

    def _msg_assistant_done(self, widget: Static, content: str) -> None:
        body = Markdown(content) if content else Text("(empty)")
        widget.update(body)
        self._scroll_to_bottom()

    def _scroll_to_bottom(self) -> None:
        self.call_after_refresh(self._scroll_now)

    def _scroll_now(self) -> None:
        try:
            self.query_one("#messages-scroll", ScrollableContainer).scroll_end(animate=False)
        except NoMatches:
            pass

    def _scroll_widget_visible(self, widget: Static) -> None:
        self.call_after_refresh(lambda: self._scroll_now())

    # ── Streaming ────────────────────────────────────────

    def _handle_message(self, text: str) -> None:
        self.conversation.append({"role": "user", "content": text})
        self._msg_user(text)

        inp = self.query_one("#chat-input", Input)
        inp.disabled = True
        self._set_status("Streaming…")
        self.run_worker(self._stream_worker, name="stream", thread=True)

    def _stream_worker(self) -> None:
        worker = get_current_worker()
        messages = list(self.conversation)
        widget = self.call_from_thread(self._msg_assistant_placeholder)

        full = ""
        t_start = time.perf_counter()
        t_first: Optional[float] = None

        try:
            stream = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=self.args.temperature,
                stream=True,
                stream_options={"include_usage": True},
            )

            for chunk in stream:
                if worker.is_cancelled:
                    stream.close()
                    return
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                if delta.content:
                    if t_first is None:
                        t_first = time.perf_counter()
                    full += delta.content
                    self.call_from_thread(self._msg_assistant_update, widget, full)

        except Exception as exc:
            err = f"Request failed: {exc}"
            self.call_from_thread(self._msg_assistant_update, widget, f"**{err}**")
            self.call_from_thread(self._on_stream_error, err)
            return

        t_end = time.perf_counter()
        ttft = (t_first - t_start) if t_first else 0.0
        gen_t = (t_end - t_first) if t_first else 0.0
        self.call_from_thread(self._finish_stream, widget, full, ttft, gen_t)

    def _on_stream_error(self, error: str) -> None:
        self._set_status(f"Error: {error}")
        self.conversation.pop()
        inp = self.query_one("#chat-input", Input)
        inp.disabled = False
        inp.focus()

    def _finish_stream(self, widget: Static, content: str, ttft: float, gen_t: float) -> None:
        self._msg_assistant_done(widget, content)
        self.conversation.append({"role": "assistant", "content": content})
        inp = self.query_one("#chat-input", Input)
        inp.disabled = False
        inp.focus()

        if gen_t > 0:
            tok = len(content.split())  # rough word count
            speed = tok / gen_t
            self._set_status(
                f"Model: {self.model}  |  "
                f"TTFT {_format_dt(ttft)}  |  "
                f"{_format_dt(gen_t)}  |  "
                f"~{speed:.1f} tok/s"
            )
        else:
            self._set_status(f"Model: {self.model}")

    def _save_to_history(self, text: str) -> None:
        if not text:
            return
        # Don't duplicate consecutive same entries
        if self._input_history and self._input_history[-1] == text:
            return
        self._input_history.append(text)
        self._history_index = len(self._input_history)

    def _load_history(self, index: int) -> None:
        inp = self.query_one("#chat-input", Input)
        if 0 <= index < len(self._input_history):
            inp.value = self._input_history[index]
            inp.cursor_position = len(inp.value)
        else:
            inp.value = ""
        self._history_index = index

    def action_history_prev(self) -> None:
        if not self._input_history:
            return
        target = self._history_index - 1
        if target < 0:
            target = 0
        self._load_history(target)

    def action_history_next(self) -> None:
        if self._history_index >= len(self._input_history):
            return
        target = self._history_index + 1
        self._load_history(target)

    # ── Input / Commands ─────────────────────────────────

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id != "chat-input":
            return
        text = event.value.strip()
        if not text:
            return

        self._save_to_history(text)
        event.input.clear()
        self._history_index = len(self._input_history)

        if text.startswith("/"):
            self._command(text)
        else:
            self._handle_message(text)

    def _command(self, raw: str) -> None:
        parts = raw.split()
        cmd = parts[0].lower()

        if cmd == "/help":
            self._msg_system(
                "Commands:  /clear  — reset conversation\n"
                "           /model <name>  — switch model\n"
                "           /out  — save log to .md\n"
                "           /quit  — exit"
            )

        elif cmd == "/clear":
            self.conversation = [{"role": "system", "content": self.args.system}]
            self.query_one("#messages-container", Vertical).remove_children()
            self._set_status(f"Model: {self.model} | cleared")

        elif cmd == "/model":
            if len(parts) > 1:
                self.model = parts[1]
                self._set_status(f"Model: {self.model}")
            else:
                self._msg_system(f"Current model: {self.model}")

        elif cmd == "/out":
            path = _save_markdown(self.conversation)
            if path:
                self._msg_system(f"Saved → {path}")
            else:
                self._msg_system("Save failed")

        elif cmd in ("/quit", "/q"):
            self.exit()

        else:
            self._msg_system(f"Unknown: {cmd} — try /help")

    # ── Actions ──────────────────────────────────────────

    def action_escape(self) -> None:
        pass  # no overlays to dismiss (yet)

    def action_quit(self) -> None:
        self.exit()


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=f"Minimal LLM TUI Chat {VERSION}")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--api-key", required=True)
    parser.add_argument("--model", default="", help="Model name (auto-pick first if empty)")
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--system", default="You are a helpful assistant.")
    args = parser.parse_args()

    ChatApp(args).run()


if __name__ == "__main__":
    main()
