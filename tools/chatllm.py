
#!/usr/bin/env python3
"""
chatllm.py — Textual TUI 大模型对话工具 (v2.7)
功能特性：
1. 修复 Markdown 表格显示为源码的问题（自动解包代码块）。
2. 修复表格样式问题：增加完整的外框和竖线（使用 Rich Table SQUARE 样式）。
3. 修复表格内容过长不自动换行的问题。
4. 添加详细的调试信息，确保问题可追踪。
5. 支持流式输出、Esc中断、思考过程折叠、历史记录。
6. 使用 TextArea 替代 Input，支持多行粘贴输入。
7. 多行用户消息在聊天记录中自动折叠显示。
"""
import argparse
import datetime
import json
import os
import time
import platform
from typing import ClassVar, Optional
from openai import OpenAI
from rich.text import Text
from rich.markdown import Markdown
from rich.console import Group
from rich.table import Table
from rich.box import SQUARE
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, ScrollableContainer, Vertical
from textual.screen import ModalScreen
from textual.widgets import Collapsible, Header, Input, Label, ListItem, ListView, Static, TextArea
from textual.worker import get_current_worker
# macOS CJK 输入法兼容
if platform.system() == "Darwin":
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

VERSION = "v2.7"
# ── 工具函数 & 持久化 ─────────────────────────────────────
def _format_time(s: float) -> str:
    return f"{s*1000:.0f}ms" if s < 1 else f"{s:.2f}s"
def _get_hist_path() -> str:
    d = os.path.expanduser("~/.config")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, "chatllm_input.log")
def _load_hist() -> list:
    try:
        with open(_get_hist_path()) as f:
            return [json.loads(line) for line in f if line.strip()]
    except Exception:
        return []
def _save_hist(t: str):
    if t:
        open(_get_hist_path(), "a").write(json.dumps(t, ensure_ascii=False) + "\n")
def _get_conv_dir() -> str:
    d = os.path.expanduser("~/.chatllm/conversations")
    os.makedirs(d, exist_ok=True)
    return d
def _save_conv(conv: list, model: str):
    if len(conv) <= 1:
        return
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    p = os.path.join(_get_conv_dir(), f"chat_{ts}.json")
    try:
        json.dump({"model": model, "messages": conv}, open(p, "w"), ensure_ascii=False, indent=2)
    except Exception:
        pass
def _list_conv() -> list:
    d = _get_conv_dir()
    try:
        return [
            {"file": f, "data": json.load(open(os.path.join(d, f)))}
            for f in sorted(os.listdir(d), reverse=True)
            if f.endswith(".json")
        ]
    except Exception:
        return []
# ── 增强型 Markdown 渲染器 (表格美化核心逻辑) ───────────────────
def parse_markdown_table_to_rich(lines: list) -> Optional[Table]:
    """
    将 Markdown 表格文本行解析为 Rich Table 对象。
    使用最简单的参数组合，确保兼容性。
    """
    if len(lines) < 2:
        return None
    header_line = lines[0]
    if not header_line.strip().startswith("|"):
        return None
    headers = [h.strip() for h in header_line.strip("|").split("|")]
    sep_line = lines[1]
    if not ("---" in sep_line or ":--" in sep_line):
        return None
    try:
        table = Table(box=SQUARE, show_header=True, header_style="bold cyan")
        for h in headers:
            table.add_column(h)
        for line in lines[2:]:
            if not line.strip():
                continue
            if not line.strip().startswith("|"):
                break
            cells = [c.strip() for c in line.strip("|").split("|")]
            while len(cells) < len(headers):
                cells.append("")
            table.add_row(*cells[:len(headers)])
        return table
    except Exception as e:
        print(f"Table creation failed: {e}")
        return None
def smart_render_markdown(text: str):
    """
    智能渲染 Markdown：
    1. 解包代码块中的表格。
    2. 识别裸表格并渲染为带框 Rich Table。
    3. 其他文本保持 Markdown 渲染。
    """
    lines = text.split("\n")
    processed_lines = []
    in_block = False
    block_lang = ""
    buffer = []
    for line in lines:
        if line.strip().startswith("```"):
            if not in_block:
                lang = line.strip()[3:].lower().strip()
                in_block = True
                block_lang = lang
                buffer = []
                continue
            else:
                content = "\n".join(buffer)
                if block_lang in ("markdown", "text", "table", "") and "|" in content and "---" in content:
                    processed_lines.append(content)
                else:
                    processed_lines.append(f"```{block_lang}")
                    processed_lines.append(content)
                    processed_lines.append("```")
                in_block = False
                block_lang = ""
                buffer = []
                continue
        if in_block:
            buffer.append(line)
        else:
            processed_lines.append(line)
    if in_block:
        content = "\n".join(buffer)
        if block_lang in ("markdown", "text", "table", "") and "|" in content:
            processed_lines.append(content)
        else:
            processed_lines.append(f"```{block_lang}")
            processed_lines.append(content)
    final_renderables = []
    text_buffer = []
    table_buffer = []
    in_table = False
    for line in processed_lines:
        if line.strip().startswith("|"):
            if not in_table:
                in_table = True
                table_buffer = []
                if text_buffer:
                    final_renderables.append(Markdown("\n".join(text_buffer)))
                    text_buffer = []
            table_buffer.append(line)
        else:
            if in_table:
                rich_table = parse_markdown_table_to_rich(table_buffer)
                if rich_table:
                    final_renderables.append(rich_table)
                else:
                    final_renderables.append(Markdown("\n".join(table_buffer)))
                in_table = False
                table_buffer = []
            text_buffer.append(line)
    if in_table:
        rich_table = parse_markdown_table_to_rich(table_buffer)
        if rich_table:
            final_renderables.append(rich_table)
        else:
            final_renderables.append(Markdown("\n".join(table_buffer)))
    if text_buffer:
        final_renderables.append(Markdown("\n".join(text_buffer)))
    return Group(*final_renderables)
# ── 组件 ─────────────────────────────────────────────────
class CJKInput(TextArea):
    """多行输入框：Enter提交，Shift+Enter换行，支持CJK和历史导航"""
    def __init__(self, *args, **kwargs):
        # TextArea 不支持 placeholder / disabled 参数，移除
        kwargs.pop("placeholder", None)
        kwargs.pop("disabled", None)
        super().__init__(*args, **kwargs)
        self._disabled = False
    async def _on_key(self, event):
        if self._disabled:
            event.stop()
            event.prevent_default()
            return
        # Enter (无 Shift) = 提交
        # 注意：Textual 中 Shift+Enter 的 key 是 "shift+enter"，不会匹配 "enter"
        if event.key == "enter":
            event.stop()
            event.prevent_default()
            if isinstance(self.app, ChatApp):
                self.app.handle_submit(self.text)
            return
        # 在第一行按 Up = 历史上一条
        if event.key == "up" and self.cursor_location[0] == 0:
            event.stop()
            event.prevent_default()
            if isinstance(self.app, ChatApp):
                self.app.action_history_prev()
            return
        # 在最后一行按 Down = 历史下一条
        if event.key == "down" and self.cursor_location[0] >= self.document.line_count - 1:
            event.stop()
            event.prevent_default()
            if isinstance(self.app, ChatApp):
                self.app.action_history_next()
            return
    async def _on_paste(self, event) -> None:
        """Insert IME-committed text (bracketed paste on macOS Terminal.app)."""
        event.stop()
        text = event.text
        text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ")
        text = "".join(ch for ch in text if ch >= " " or ch == "\n")
        sel = self.selection
        if sel.start == sel.end:
            self.insert(text)
        else:
            self.replace(text, sel.start, sel.end)
    def disable_input(self):
        self._disabled = True
        self.add_class("input-disabled")
    def enable_input(self):
        self._disabled = False
        self.remove_class("input-disabled")
        self.focus()
    def clear_text(self):
        self.text = ""
    def watch_text(self, text):
        try:
            hint = self.app.query_one("#ml-hint", Static)
        except Exception:
            return
        n = self.document.line_count - 2
        if n > 0:
            hint.update(f"▼ {n} more line(s)")
        else:
            hint.update("")
    def set_text_and_focus_end(self, text):
        self.text = text
        last_line = self.document.line_count - 1
        try:
            last_col = len(self.document.get_line(last_line))
        except Exception:
            last_col = 0
        self.move_cursor((last_line, last_col))
class BaseModal(ModalScreen):
    def key_escape(self):
        self.dismiss(None)
class ModelSelect(BaseModal):
    def __init__(self, models, current=None):
        super().__init__()
        self.models = models
    DEFAULT_CSS = """
    ModelSelect { align: center middle; }
    #d { width: 60; height: 80%; border: thick $primary; background: $surface; padding: 1 2; }
    """
    def compose(self) -> ComposeResult:
        with Vertical(id="d"):
            yield Label("Select Model")
            yield Input(placeholder="Filter...", id="s")
            yield ListView(*[ListItem(Label(m)) for m in self.models], id="l")
    def on_mount(self):
        self.query_one(Input).focus()
    def on_input_changed(self, e):
        if e.input.id == "s":
            v = self.query_one(ListView)
            v.clear()
            for m in self.models:
                if e.value.lower() in m.lower():
                    v.append(ListItem(Label(m)))
    def on_list_view_selected(self, e):
        if e.item:
            self.dismiss(e.item.query_one(Label).render().plain)
class ResumeSelect(BaseModal):
    def __init__(self, entries):
        super().__init__()
        self.entries = entries
    DEFAULT_CSS = """
    ResumeSelect { align: center middle; }
    #d { width: 70; height: 80%; border: thick $primary; background: $surface; padding: 1 2; }
    """
    def compose(self) -> ComposeResult:
        with Vertical(id="d"):
            yield Label("Resume Session")
            yield ListView(
                *[ListItem(Label(e["data"].get("model", "?") + " - " + e["file"])) for e in self.entries],
                id="l"
            )
    def on_list_view_selected(self, e):
        if e.item:
            self.dismiss(self.entries[e.list_view.index]["data"])
class SearchModal(BaseModal):
    def __init__(self, msgs):
        super().__init__()
        self.msgs = msgs
        self.idx = []
    DEFAULT_CSS = """
    SearchModal { align: center top; }
    #d { width: 80%; max-height: 60%; margin-top: 3; border: thick $secondary; background: $surface; padding: 1; }
    """
    def compose(self) -> ComposeResult:
        with Vertical(id="d"):
            yield Input(placeholder="Search...", id="s")
            yield ListView(id="l")
    def on_mount(self):
        self.query_one(Input).focus()
    def on_input_changed(self, e):
        if e.input.id == "s":
            v = self.query_one(ListView)
            v.clear()
            self.idx = []
            for i, (r, c) in enumerate(self.msgs):
                if e.value.lower() in c.lower():
                    self.idx.append(i)
                    v.append(ListItem(Label(f"[{r}] {c[:50]}")))
    def on_list_view_selected(self, e):
        self.dismiss(self.idx[e.list_view.index] if self.idx else None)
    def on_input_submitted(self, e):
        e.stop()
# ── 主应用 ────────────────────────────────────────────────
class ChatApp(App):
    TITLE = f"LLM TUI Chat {VERSION}"
    BINDINGS = [
        Binding("ctrl+f", "search", "Search", priority=True),
        Binding("ctrl+q", "quit", "Quit"),
        Binding("escape", "cancel", "Stop/Close", priority=True),
        Binding("pgup", "scroll_page_up", priority=True),
        Binding("pgdn", "scroll_page_down", priority=True),
        Binding("ctrl+up", "scroll_line_up", priority=True),
        Binding("ctrl+down", "scroll_line_down", priority=True),
    ]
    CSS = """
    Screen { layers: base overlay; }
    #main { layout: vertical; height: 100%; }
    #chat { height: 1fr; margin: 0 1; border: round $foreground 30%; overflow-y: auto; }
    #msgs { width: 100%; height: auto; padding: 0 1; }
    .msg { width: 100%; margin: 0 0 1 0; text-align: left; }
    .sep { width: 100%; height: 1; color: $foreground 40%; margin: 0; }
    .new { color: $primary; text-style: bold; margin: 1 0; }
    .meta { color: $foreground 60%; text-style: italic; margin: 0 0 1 0; padding: 0 1; }
    Collapsible { border: round $primary 30%; margin: 0 0 1 0; padding: 0 1; }
    .think { color: $foreground 60%; text-style: italic; }
    #in { dock: bottom; height: auto; margin: 0 1 1 1; }
    #ci {
        height: 4;
        border: round $primary;
        padding: 0 1;
    }
    #ml-hint {
        height: 1;
        color: $accent;
        padding: 0 1;
        text-style: italic;
    }
    #ci.input-disabled {
        border: round $foreground 30%;
        color: $foreground 40%;
    }
    #input-hint {
        dock: bottom;
        height: 1;
        color: $foreground 50%;
        padding: 0 1;
        text-style: italic;
    }
    #st { dock: bottom; height: 1; padding: 0 1; }
    """
    def __init__(self, args):
        super().__init__()
        self.args = args
        self.client = None
        self.model = ""
        self.conv = []
        self.msgs = []
        self.hist = _load_hist()
        self.h_idx = len(self.hist)
        self.h_save = ""
        self.turn = 0
        self.worker = None
    def compose(self) -> ComposeResult:
        yield Header()
        with Vertical(id="main"):
            with ScrollableContainer(id="chat"):
                yield Vertical(id="msgs")
            yield Static("Enter 发送 | Shift+Enter 换行 | Up/Down 历史 | /new /model /resume /quit", id="input-hint")
            with Horizontal(id="in"):
                yield CJKInput(text="", id="ci", soft_wrap=True, show_line_numbers=False)
            yield Static("", id="ml-hint")
            yield Static(id="st")
    def on_mount(self):
        _restore_iexten()
        self.client = OpenAI(base_url=self.args.base_url, api_key=self.args.api_key)
        self.run_worker(self._fetch_models, thread=True)
    def _fetch_models(self):
        try:
            models = sorted(m.id for m in self.client.models.list().data)
        except Exception as e:
            self.call_from_thread(self._update, f"Err: {e}")
            return
        if self.args.model in models:
            self.call_from_thread(self._set_model, self.args.model)
        else:
            self.call_from_thread(lambda: self.push_screen(ModelSelect(models), self._set_model))
    def _set_model(self, m):
        if not m:
            self._update("No model.")
            return
        self.model = m
        self.conv = [{"role": "system", "content": self.args.system}]
        self.msgs = []
        self.turn = 0
        self.query_one("#msgs").remove_children()
        self._update(f"Model: {m}")
        self.query_one(CJKInput).enable_input()
    def _update(self, t):
        self.query_one("#st").update(t)
    def _add(self, role, text, cls="msg"):
        c = self.query_one("#msgs")
        if self.turn > 0 and role == "user":
            c.mount(Static(Text("-" * 50, style="dim"), classes="sep"))
        if role == "new":
            c.mount(Static(Text(f"=== {text} ===", style="bold blue"), classes="new"))
        else:
            h = Text.assemble(
                (role.upper(), "bold green" if role == "assistant" else "bold blue"),
                "\n"
            )
            renderable = smart_render_markdown(text) if role == "assistant" else Markdown(text)
            if role == "system":
                c.mount(Static(Text(f"System: {text}", style="italic dim"), classes=cls))
            elif role == "user" and "\n" in text.strip():
                # ── 多行用户消息：折叠显示 ──
                line_count = text.strip().count("\n") + 1
                first_line = text.strip().split("\n")[0]
                preview = first_line[:50] + ("..." if len(first_line) > 50 else "")
                title = f"USER ({line_count} lines): {preview}"
                content = Static(Group(h, renderable), classes=cls)
                collapsible = Collapsible(
                    content,
                    title=title,
                    collapsed=True
                )
                c.mount(collapsible)
            else:
                c.mount(Static(Group(h, renderable), classes=cls))
        self.turn += 1
        self._scroll()
    def _scroll(self):
        self.call_after_refresh(
            lambda: self.set_timer(0.02, lambda: self.query_one("#chat").scroll_end(animate=False))
        )
    def handle_submit(self, text):
        """处理输入提交（由 CJKInput 的 Enter 键触发）"""
        t = text.strip()
        if not t:
            return
        self._save_hist(t)
        if t.startswith("/"):
            self._cmd(t)
        else:
            self._ask(t)
        self.query_one(CJKInput).clear_text()
    def _cmd(self, c):
        c = c.lower()
        if c in ("/new", "/clear"):
            self._add("new", "NEW SESSION")
            self.conv = [{"role": "system", "content": self.args.system}]
            self.msgs = []
            self.turn = 0
        elif c in ("/model", "/m"):
            try:
                models = [m.id for m in self.client.models.list().data]
                self.push_screen(ModelSelect(models), self._set_model)
            except Exception as e:
                self._update(f"Err: {e}")
        elif c in ("/resume", "/r"):
            self.push_screen(ResumeSelect(_list_conv()), self._resume)
        elif c in ("/out", "/save"):
            ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
            fn = f"chat_{ts}.md"
            try:
                open(fn, "w").write(json.dumps(self.conv, indent=2))
                self._add("system", f"Saved to {fn}")
            except Exception as e:
                self._add("system", f"Save failed: {e}")
        elif c in ("/quit", "/q"):
            self.exit()
        else:
            self._add("system", "Unknown cmd")
    def _resume(self, d):
        if not d:
            return
        self._set_model(d.get("model", self.model))
        msgs = d.get("messages", [])
        for m in msgs:
            if m["role"] != "system":
                self._add(m["role"], m["content"])
                self.msgs.append((m["role"], m["content"]))
        self.conv = msgs
    def _ask(self, text):
        self.conv.append({"role": "user", "content": text})
        self.msgs.append(("user", text))
        self._add("user", text)
        self.query_one(CJKInput).disable_input()
        self._update("Thinking...")
        self.worker = self.run_worker(self._stream, thread=True)
    def _stream(self):
        w = get_current_worker()
        mc = self.query_one("#msgs")

        def _make_widgets():
            th_w = Static(Text("...", style="dim italic"), classes="think")
            th_c = Collapsible(th_w, title="Thinking", collapsed=False)
            ans_w = Static(Group(Text.assemble(("Assistant", "bold green"), "\n"), Text("|")), classes="msg")
            mc.mount(th_c, ans_w)
            self._scroll()
            return th_w, th_c, ans_w

        th_w, th_c, ans_w = self.call_from_thread(_make_widgets)
        full, think, usage = "", "", None
        t_start = time.perf_counter()
        t_first = None
        ts = []
        try:
            stream = self.client.chat.completions.create(
                model=self.model,
                messages=self.conv,
                stream=True,
                temperature=self.args.temperature,
                stream_options={"include_usage": True}
            )
            for chunk in stream:
                if w.is_cancelled:
                    stream.close()
                    break
                if chunk.usage:
                    usage = chunk.usage
                if not chunk.choices:
                    continue
                d = chunk.choices[0].delta
                if (rc := getattr(d, "reasoning_content", None) or getattr(d, "reasoning", None)):
                    think += rc
                    self.call_from_thread(th_w.update, Text(think, style="dim italic"))
                if d.content:
                    now = time.perf_counter()
                    if not t_first:
                        t_first = now
                    ts.append(now)
                    full += d.content
                    self.call_from_thread(
                        ans_w.update,
                        Group(
                            Text.assemble(("Assistant", "bold green"), "\n"),
                            smart_render_markdown(full) if full else Text("|")
                        )
                    )
        except Exception as e:
            self.call_from_thread(self._update, f"Err: {e}")
            return
        t_end = time.perf_counter()
        if w.is_cancelled:
            self.call_from_thread(lambda: setattr(th_c, "collapsed", True) if think else th_c.remove())
        else:
            self.call_from_thread(lambda: setattr(th_c, "collapsed", True))
            ttft = (t_first - t_start) if t_first else 0
            pt, ct = (usage.prompt_tokens, usage.completion_tokens) if usage else (0, len(ts))
            gt = (t_end - t_first) if t_first else 0
            total_t = t_end - t_start
            avg_interval = 0
            if len(ts) >= 2:
                intervals = [ts[i+1] - ts[i] for i in range(len(ts)-1)]
                avg_interval = sum(intervals) / len(intervals)
            speed = (ct / gt) if gt > 0 else 0
            meta = (
                f"TTFT: {_format_time(ttft)}"
                f" | TPOT: {avg_interval*1000:.1f}ms"
                f" | tok/s: {speed:.1f}"
                f" | in: {pt}"
                f" | out: {ct}"
                f" | total: {_format_time(total_t)}"
            )
            self.call_from_thread(lambda: mc.mount(Static(Text(meta, style="dim italic"), classes="meta")))
        self.call_from_thread(self._done, full)
    def _done(self, full):
        self.conv.append({"role": "assistant", "content": full})
        self.msgs.append(("assistant", full))
        self.query_one(CJKInput).enable_input()
        self._update(f"Model: {self.model}")
        _save_conv(self.conv, self.model)
        self.worker = None
    def action_cancel(self):
        if self.worker and self.worker.is_running:
            self.worker.cancel()
            self._update("Stopped.")
        elif self.screen is not self:
            self.pop_screen()
    def action_search(self):
        if self.msgs:
            self.push_screen(SearchModal(self.msgs), lambda i: self._update(f"Found #{i+1}") if i is not None else None)
    def action_scroll_page_up(self):
        self.query_one("#chat").scroll_page_up()
    def action_scroll_page_down(self):
        self.query_one("#chat").scroll_page_down()
    def action_scroll_line_up(self):
        self.query_one("#chat").scroll_relative(y=-3)
    def action_scroll_line_down(self):
        self.query_one("#chat").scroll_relative(y=3)
    def _save_hist(self, t):
        if t and (not self.hist or self.hist[-1] != t):
            self.hist.append(t)
            self.h_idx = len(self.hist)
            _save_hist(t)
    def action_history_prev(self):
        if not self.hist:
            return
        if self.h_idx >= len(self.hist):
            self.h_save = self.query_one(CJKInput).text
        if self.h_idx > 0:
            self.h_idx -= 1
            self.query_one(CJKInput).set_text_and_focus_end(self.hist[self.h_idx])
    def action_history_next(self):
        if self.h_idx < len(self.hist) - 1:
            self.h_idx += 1
            self.query_one(CJKInput).set_text_and_focus_end(self.hist[self.h_idx])
        else:
            self.query_one(CJKInput).set_text_and_focus_end(self.h_save)
            self.h_idx = len(self.hist)
def main():
    parser = argparse.ArgumentParser(description=f"Terminal TUI LLM Chat Tool {VERSION}")
    parser.add_argument("--base-url", required=True, help="API endpoint URL")
    parser.add_argument("--api-key", required=True, help="API Key")
    parser.add_argument("--model", default=None, help="Model name")
    parser.add_argument("--temperature", type=float, default=0.7, help="Temperature")
    parser.add_argument("--system", default="You are a helpful assistant.", help="System prompt")
    args = parser.parse_args()
    app = ChatApp(args)
    app.run()
if __name__ == "__main__":
    main()
