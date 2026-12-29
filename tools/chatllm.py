#!/usr/bin/env python3
"""chatllm.py — Textual TUI 大模型对话工具 (v2.9)

用法：
    python chatllm.py --base-url http://127.0.0.1:8000/v1 --model my-model            # 本地服务可不带 key
    python chatllm.py --base-url http://127.0.0.1:8000/v1 --api-key sk-xxx --model my-model
    python chatllm.py --check-deps      # 只做依赖自检
    python chatllm.py --version

依赖（缺失时脚本会直接提示包名与安装命令后退出）：
    openai  >= 1.0.0     OpenAI 兼容接口客户端
    rich    >= 13.0.0    终端富文本、表格渲染
    textual >= 0.60.0    终端 UI 框架

功能特性：
1. 启动前做依赖自检，缺失时打印缺失包名与 pip 安装命令后退出。
2. 修复流式请求报错后输入框被永久锁死、状态条停在 Thinking... 的问题。
3. 流式渲染按时间节流，长回复不再每个 chunk 都全文重排 Markdown。
4. 表格渲染：Markdown 表格转 Rich Table（SQUARE 边框、自动换行），支持代码块里包裹的表格。
5. 支持流式输出、Esc 中断、思考过程折叠、输入历史、会话恢复、多行粘贴、多行消息折叠。
6. 修复文件句柄泄漏、会话/搜索列表空选崩溃、/out 写出 JSON 却用 .md 后缀等健壮性问题。
7. api-key 不再是必填项，本地不校验 key 的服务可以直接启动。
8. 流式输出时视图与滚动条自动跟随最新内容；手动上翻查看历史时不会抢滚动。
"""
from __future__ import annotations

import argparse
import datetime
import importlib
import json
import os
import platform
import re
import sys
import time
from pathlib import Path
from typing import Optional

VERSION = "v2.9"

# 未提供 api-key 时传给 SDK 的占位值：openai 客户端要求非空字符串，本地服务一般不校验
PLACEHOLDER_API_KEY = "EMPTY"


# ── 依赖自检 ────────────────────────────────────────────────
# (import 名, 安装包名, 最低版本, 用途)
REQUIRED_DEPS = (
    ("openai", "openai", "1.0.0", "OpenAI 兼容接口客户端"),
    ("rich", "rich", "13.0.0", "终端富文本与表格渲染"),
    ("textual", "textual", "0.60.0", "终端 UI 框架"),
)


def _version_tuple(version: str) -> tuple:
    """把 '8.2.7'、'0.60.0b1' 这类版本串切成可比较的整数元组。"""
    parts = []
    for segment in version.split("."):
        match = re.match(r"(\d+)", segment)
        if not match:
            break
        parts.append(int(match.group(1)))
    return tuple(parts)


def _version_lt(current: tuple, minimum: tuple) -> bool:
    """补齐长度后比较两个版本元组。"""
    length = max(len(current), len(minimum))
    left = current + (0,) * (length - len(current))
    right = minimum + (0,) * (length - len(minimum))
    return left < right


def _installed_version(package_name: str) -> Optional[str]:
    try:
        from importlib import metadata

        return metadata.version(package_name)
    except Exception:
        return None


def _collect_dependency_problems():
    missing = []
    outdated = []
    for module_name, package_name, min_version, purpose in REQUIRED_DEPS:
        try:
            importlib.import_module(module_name)
        except Exception:
            missing.append((package_name, module_name, min_version, purpose))
            continue
        installed = _installed_version(package_name)
        if installed and _version_lt(_version_tuple(installed), _version_tuple(min_version)):
            outdated.append((package_name, installed, min_version))
    return missing, outdated


def _report_dependency_problems(missing, outdated) -> None:
    lines = []
    if missing:
        lines.append("chatllm.py 缺少以下依赖库，无法启动：")
        for package_name, module_name, min_version, purpose in missing:
            lines.append(
                f"  - {package_name}（import {module_name}，需要 >= {min_version}，用于 {purpose}）"
            )
        install_args = " ".join(f'"{pkg}>={ver}"' for pkg, _, ver, _ in missing)
        lines.append("")
        lines.append("请先安装（用实际运行本脚本的解释器）：")
        lines.append(f"  {sys.executable} -m pip install {install_args}")
        lines.append("如果使用虚拟环境，先激活环境，或确认 python3 与 pip 指向同一个解释器。")
    for package_name, installed, min_version in outdated:
        lines.append(
            f"提示：{package_name} 版本偏低（已装 {installed}，建议 >= {min_version}），界面可能异常。"
        )
    sys.stderr.write("\n".join(lines) + "\n")


def check_dependencies() -> None:
    """依赖不满足时打印缺失包名与安装命令；缺包直接退出，版本偏低只提示。"""
    missing, outdated = _collect_dependency_problems()
    if not missing and not outdated:
        return
    _report_dependency_problems(missing, outdated)
    if missing:
        raise SystemExit(1)


check_dependencies()

from openai import OpenAI  # noqa: E402
from rich.box import SQUARE  # noqa: E402
from rich.console import Group  # noqa: E402
from rich.markdown import Markdown  # noqa: E402
from rich.table import Table  # noqa: E402
from rich.text import Text  # noqa: E402
from textual.app import App, ComposeResult  # noqa: E402
from textual.binding import Binding  # noqa: E402
from textual.containers import Horizontal, ScrollableContainer, Vertical  # noqa: E402
from textual.screen import ModalScreen  # noqa: E402
from textual.widgets import (  # noqa: E402
    Collapsible,
    Header,
    Input,
    Label,
    ListItem,
    ListView,
    Static,
    TextArea,
)
from textual.worker import get_current_worker  # noqa: E402

# macOS CJK 输入法兼容：关掉 Kitty 键盘协议，否则输入法候选框不弹
if platform.system() == "Darwin":
    try:
        import textual.constants as _textual_constants

        _textual_constants.DISABLE_KITTY_KEY = True
    except Exception:
        pass


def _restore_iexten() -> None:
    """Restore IEXTEN termios flag on macOS so IME input works.

    Textual clears IEXTEN to support certain key combinations, but on
    macOS that also disables the system's IME composition engine.
    """
    if platform.system() != "Darwin":
        return
    import termios

    try:
        fd = sys.stdin.fileno()
        attrs = termios.tcgetattr(fd)
        attrs[3] |= termios.IEXTEN
        termios.tcsetattr(fd, termios.TCSANOW, attrs)
    except Exception:
        pass


# ── 工具函数 & 持久化 ─────────────────────────────────────
def _format_time(seconds: float) -> str:
    return f"{seconds * 1000:.0f}ms" if seconds < 1 else f"{seconds:.2f}s"


def _ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _get_hist_path() -> str:
    directory = _ensure_dir(Path.home() / ".config")
    return str(directory / "chatllm_input.log")


def _load_hist() -> list:
    """读取输入历史；单行损坏跳过，文件不可读时按空历史处理。"""
    path = _get_hist_path()
    if not os.path.exists(path):
        return []
    history = []
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    history.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError as exc:
        sys.stderr.write(f"读取输入历史失败：{exc}\n")
    return history


def _save_hist(text: str) -> bool:
    """追加一条输入历史，返回是否写盘成功。"""
    if not text:
        return False
    try:
        with open(_get_hist_path(), "a", encoding="utf-8") as f:
            f.write(json.dumps(text, ensure_ascii=False) + "\n")
        return True
    except OSError:
        return False


def _get_conv_dir() -> str:
    return str(_ensure_dir(Path.home() / ".chatllm" / "conversations"))


def _save_conv(conv: list, model: str) -> Optional[str]:
    """保存对话快照，返回文件路径；只有系统提示时不保存。"""
    if len(conv) <= 1:
        return None
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(_get_conv_dir(), f"chat_{timestamp}.json")
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"model": model, "messages": conv}, f, ensure_ascii=False, indent=2)
        return path
    except OSError:
        return None


def _list_conv() -> list:
    """列出已保存会话；单个文件损坏不影响其余条目。"""
    directory = _get_conv_dir()
    entries = []
    try:
        names = sorted((n for n in os.listdir(directory) if n.endswith(".json")), reverse=True)
    except OSError:
        return entries
    for name in names:
        try:
            with open(os.path.join(directory, name), encoding="utf-8") as f:
                data = json.load(f)
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(data, dict):
            entries.append({"file": name, "data": data})
    return entries


# ── 增强型 Markdown 渲染器 (表格美化核心逻辑) ───────────────────
_TABLE_SEP_RE = re.compile(r"^\s*\|?\s*:?-{1,}:?\s*(\|\s*:?-{1,}:?\s*)*\|?\s*$")
_ROW_SPLIT_RE = re.compile(r"(?<!\\)\|")
_TABLE_FENCE_LANGS = {"", "md", "markdown", "text", "table"}


def _split_table_row(line: str) -> list:
    """按未转义的 | 切分表格行，只去掉首尾各一个 |，保留空单元格。"""
    text = line.strip()
    if text.startswith("|"):
        text = text[1:]
    if text.endswith("|"):
        text = text[:-1]
    return [cell.strip().replace("\\|", "|") for cell in _ROW_SPLIT_RE.split(text)]


def parse_markdown_table_to_rich(lines: list) -> Optional[Table]:
    """把 Markdown 表格文本行解析成 Rich Table；不是表格则返回 None。"""
    if len(lines) < 2:
        return None
    if not lines[0].strip().startswith("|"):
        return None
    if not _TABLE_SEP_RE.match(lines[1].strip()):
        return None
    headers = _split_table_row(lines[0])
    if not headers:
        return None
    try:
        table = Table(box=SQUARE, show_header=True, header_style="bold cyan")
        for header in headers:
            table.add_column(header)
        for line in lines[2:]:
            stripped = line.strip()
            if not stripped:
                continue
            if not stripped.startswith("|"):
                break
            cells = _split_table_row(line)
            cells = (cells + [""] * len(headers))[: len(headers)]
            table.add_row(*cells)
        return table
    except Exception:
        return None


def _looks_like_table(content: str) -> bool:
    """判断一段文本里是否含 Markdown 表格（有 | 且有分隔行）。"""
    if "|" not in content:
        return False
    lines = [l.strip() for l in content.split("\n") if l.strip()]
    return any(_TABLE_SEP_RE.match(line) for line in lines[:3])


def _emit_fence(out: list, lang: str, buffer: list) -> None:
    """代码块收尾：markdown/text 里包裹的表格解包成裸表格，其余原样补回围栏。"""
    content = "\n".join(buffer)
    if lang in _TABLE_FENCE_LANGS and _looks_like_table(content):
        out.append(content)
    else:
        out.append(f"```{lang}")
        out.append(content)
        out.append("```")


def _unwrap_code_fences(lines: list) -> list:
    """把代码块里包裹的表格解包为裸表格文本，未闭合的代码块也会补齐围栏。"""
    out = []
    buffer = []
    lang = None
    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            if lang is None:
                lang = stripped[3:].strip().lower()
                buffer = []
            else:
                _emit_fence(out, lang, buffer)
                lang = None
                buffer = []
            continue
        if lang is None:
            out.append(line)
        else:
            buffer.append(line)
    if lang is not None:
        _emit_fence(out, lang, buffer)
    return out


def _group_blocks(lines: list) -> list:
    """把行序列切成 ('table' | 'text', 行列表) 块。"""
    blocks = []
    current_kind = None
    buffer = []
    for line in lines:
        kind = "table" if line.strip().startswith("|") else "text"
        if kind != current_kind and buffer:
            blocks.append((current_kind, buffer))
            buffer = []
        current_kind = kind
        buffer.append(line)
    if buffer:
        blocks.append((current_kind, buffer))
    return blocks


def smart_render_markdown(text: str):
    """智能渲染 Markdown：表格转 Rich Table，其余文本仍交给 Rich Markdown。"""
    renderables = []
    for kind, block in _group_blocks(_unwrap_code_fences(text.split("\n"))):
        content = "\n".join(block)
        if not content.strip():
            continue
        if kind == "table":
            table = parse_markdown_table_to_rich(block)
            renderables.append(table if table is not None else Markdown(content))
        else:
            renderables.append(Markdown(content))
    if not renderables:
        return Markdown(text)
    return Group(*renderables)


def _assistant_renderable(text: str):
    """助手消息渲染入口；没有 | 的文本直接走 Rich Markdown，省掉表格扫描。"""
    if "|" not in text:
        return Markdown(text)
    return smart_render_markdown(text)


class _Throttle:
    """按时间间隔放行的简单节流器，用于流式输出时的界面刷新。"""

    def __init__(self, interval: float):
        self.interval = interval
        self.last = 0.0

    def ready(self, force: bool = False) -> bool:
        now = time.perf_counter()
        if force or (now - self.last) >= self.interval:
            self.last = now
            return True
        return False


# ── 组件 ─────────────────────────────────────────────────
class CJKInput(TextArea):
    """多行输入框：Enter 提交，Shift+Enter 换行，支持 CJK 输入法与历史导航。"""

    # #ci 的 CSS 高度是 4 行，这里沿用“可见行数 + 余量”的换算方式提示折叠行数
    HINT_LINE_OFFSET = 2

    def __init__(self, *args, **kwargs):
        # 旧版 TextArea 不认 placeholder / disabled，统一丢掉，禁用状态自己管
        kwargs.pop("placeholder", None)
        kwargs.pop("disabled", None)
        super().__init__(*args, **kwargs)
        self._disabled = False

    async def _on_key(self, event) -> None:
        if self._disabled:
            event.stop()
            event.prevent_default()
            return
        app = self.app
        # Enter（不带 Shift）= 提交。Textual 中 Shift+Enter 的 key 是 "shift+enter"，不会命中 "enter"
        if event.key == "enter":
            event.stop()
            event.prevent_default()
            if isinstance(app, ChatApp):
                app.handle_submit(self.text)
            return
        # 第一行按 Up = 历史上一条
        if event.key == "up" and self.cursor_location[0] == 0:
            event.stop()
            event.prevent_default()
            if isinstance(app, ChatApp):
                app.action_history_prev()
            return
        # 最后一行按 Down = 历史下一条
        if event.key == "down" and self.cursor_location[0] >= self.document.line_count - 1:
            event.stop()
            event.prevent_default()
            if isinstance(app, ChatApp):
                app.action_history_next()
            return

    async def _on_paste(self, event) -> None:
        """插入粘贴/输入法提交的文本（macOS Terminal.app 走 bracketed paste）。"""
        event.stop()
        text = (event.text or "").replace("\r\n", "\n").replace("\r", "\n").replace("\t", " ")
        text = "".join(ch for ch in text if ch >= " " or ch == "\n")
        selection = self.selection
        if selection.start == selection.end:
            self.insert(text)
        else:
            self.replace(text, selection.start, selection.end)

    def disable_input(self) -> None:
        self._disabled = True
        self.add_class("input-disabled")

    def enable_input(self) -> None:
        self._disabled = False
        self.remove_class("input-disabled")
        self.focus()

    def clear_text(self) -> None:
        self.text = ""

    def watch_text(self, text: str) -> None:
        try:
            hint = self.app.query_one("#ml-hint", Static)
        except Exception:
            return
        extra = self.document.line_count - self.HINT_LINE_OFFSET
        hint.update(f"▼ {extra} more line(s)" if extra > 0 else "")

    def set_text_and_focus_end(self, text: str) -> None:
        self.text = text
        last_line = self.document.line_count - 1
        try:
            last_col = len(self.document.get_line(last_line))
        except Exception:
            last_col = 0
        self.move_cursor((last_line, last_col))


class BaseModal(ModalScreen):
    def key_escape(self) -> None:
        self.dismiss(None)


class ModelSelect(BaseModal):
    DEFAULT_CSS = """
    ModelSelect { align: center middle; }
    #d { width: 60; height: 80%; border: thick $primary; background: $surface; padding: 1 2; }
    """

    def __init__(self, models, current=None):
        super().__init__()
        self.models = list(models)
        self.current = current
        self.filtered = list(self.models)

    def compose(self) -> ComposeResult:
        with Vertical(id="d"):
            yield Label("Select Model")
            yield Input(placeholder="Filter...", id="s")
            yield ListView(*[ListItem(Label(m)) for m in self.models], id="l")

    def on_mount(self) -> None:
        self.query_one(Input).focus()
        if self.current in self.models:
            try:
                self.query_one("#l", ListView).index = self.models.index(self.current)
            except Exception:
                pass

    def on_input_changed(self, event) -> None:
        if event.input.id != "s":
            return
        keyword = event.value.strip().lower()
        self.filtered = [m for m in self.models if keyword in m.lower()]
        view = self.query_one("#l", ListView)
        view.clear()
        for model in self.filtered:
            view.append(ListItem(Label(model)))

    def on_list_view_selected(self, event) -> None:
        index = event.list_view.index
        if index is None or index >= len(self.filtered):
            self.dismiss(None)
            return
        self.dismiss(self.filtered[index])


class ResumeSelect(BaseModal):
    DEFAULT_CSS = """
    ResumeSelect { align: center middle; }
    #d { width: 70; height: 80%; border: thick $primary; background: $surface; padding: 1 2; }
    """

    def __init__(self, entries):
        super().__init__()
        self.entries = entries

    def compose(self) -> ComposeResult:
        with Vertical(id="d"):
            yield Label("Resume Session")
            items = []
            for entry in self.entries:
                data = entry.get("data") or {}
                model = data.get("model") or "?"
                messages = [m for m in data.get("messages", []) if isinstance(m, dict)]
                count = sum(1 for m in messages if m.get("role") != "system")
                items.append(ListItem(Label(f"{model} - {entry['file']} ({count} msgs)")))
            yield ListView(*items, id="l")

    def on_list_view_selected(self, event) -> None:
        index = event.list_view.index
        if index is None or index >= len(self.entries):
            self.dismiss(None)
            return
        self.dismiss(self.entries[index].get("data"))


class SearchModal(BaseModal):
    DEFAULT_CSS = """
    SearchModal { align: center top; }
    #d { width: 80%; max-height: 60%; margin-top: 3; border: thick $secondary; background: $surface; padding: 1; }
    """

    def __init__(self, msgs):
        super().__init__()
        self.msgs = msgs
        self.idx = []

    def compose(self) -> ComposeResult:
        with Vertical(id="d"):
            yield Input(placeholder="Search...", id="s")
            yield ListView(id="l")

    def on_mount(self) -> None:
        self.query_one(Input).focus()

    def on_input_changed(self, event) -> None:
        if event.input.id != "s":
            return
        keyword = event.value.strip().lower()
        view = self.query_one("#l", ListView)
        view.clear()
        self.idx = []
        for index, (role, content) in enumerate(self.msgs):
            if keyword in content.lower():
                self.idx.append(index)
                preview = content.replace("\n", " ")[:50]
                view.append(ListItem(Label(f"[{role}] {preview}")))

    def on_list_view_selected(self, event) -> None:
        index = event.list_view.index
        if index is None or index >= len(self.idx):
            self.dismiss(None)
            return
        self.dismiss(self.idx[index])

    def on_input_submitted(self, event) -> None:
        event.stop()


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
    # 流式渲染节流：间隔与最少新增字符数，避免每个 chunk 都重排整段 Markdown
    STREAM_RENDER_INTERVAL = 0.06
    STREAM_RENDER_MIN_CHARS = 24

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
            yield Static(
                "Enter 发送 | Shift+Enter 换行 | Up/Down 历史 | /new /model /resume /out /quit",
                id="input-hint",
            )
            with Horizontal(id="in"):
                yield CJKInput(text="", id="ci", soft_wrap=True, show_line_numbers=False)
            yield Static("", id="ml-hint")
            yield Static(id="st")

    def on_mount(self) -> None:
        _restore_iexten()
        self.client = OpenAI(
            base_url=self.args.base_url,
            api_key=self.args.api_key or PLACEHOLDER_API_KEY,
        )
        self.run_worker(self._fetch_models, thread=True)

    # ── 线程安全的小工具 ────────────────────────────────
    def _safe_ui(self, callback, *args) -> None:
        """从 worker 线程切回主线程更新界面；应用已退出时忽略异常。"""
        try:
            self.call_from_thread(callback, *args)
        except Exception:
            pass

    # ── 模型列表 ────────────────────────────────────────
    def _list_models(self) -> list:
        response = self.client.models.list()
        return sorted(model.id for model in response.data)

    def _fetch_models(self) -> None:
        try:
            models = self._list_models()
        except Exception as exc:
            self._safe_ui(self._update, f"Err: {exc}")
            return
        if not models:
            self._safe_ui(self._update, "模型列表为空，请检查 --base-url 与 --api-key")
            return
        if self.args.model and self.args.model in models:
            self._safe_ui(self._set_model, self.args.model)
        else:
            self._safe_ui(lambda: self.push_screen(ModelSelect(models, self.args.model), self._set_model))

    def _open_model_select(self) -> None:
        """在 worker 线程里拉模型列表，避免 /model 卡住界面。"""
        try:
            models = self._list_models()
        except Exception as exc:
            self._safe_ui(self._update, f"Err: {exc}")
            return
        if not models:
            self._safe_ui(self._update, "模型列表为空，请检查 --base-url 与 --api-key")
            return
        self._safe_ui(lambda: self.push_screen(ModelSelect(models, self.model), self._set_model))

    def _set_model(self, model) -> None:
        if not model:
            self._update("No model.")
            return
        self.model = model
        self.conv = [{"role": "system", "content": self.args.system}]
        self.msgs = []
        self.turn = 0
        self.query_one("#msgs").remove_children()
        self._update(f"Model: {model}")
        self.query_one(CJKInput).enable_input()

    def _update(self, text: str) -> None:
        self.query_one("#st").update(text)

    # ── 消息渲染 ────────────────────────────────────────
    def _add(self, role: str, text: str, cls: str = "msg") -> None:
        container = self.query_one("#msgs")
        if self.turn > 0 and role == "user":
            container.mount(Static(Text("-" * 50, style="dim"), classes="sep"))
        if role == "new":
            container.mount(Static(Text(f"=== {text} ===", style="bold blue"), classes="new"))
        elif role == "system":
            container.mount(Static(Text(f"System: {text}", style="italic dim"), classes=cls))
        else:
            header = Text.assemble(
                (role.upper(), "bold green" if role == "assistant" else "bold blue"),
                "\n",
            )
            renderable = _assistant_renderable(text) if role == "assistant" else Markdown(text)
            body = Static(Group(header, renderable), classes=cls)
            stripped = text.strip()
            if role == "user" and "\n" in stripped:
                # 多行用户消息折叠显示
                lines = stripped.split("\n")
                preview = lines[0][:50] + ("..." if len(lines[0]) > 50 else "")
                container.mount(
                    Collapsible(
                        body,
                        title=f"USER ({len(lines)} lines): {preview}",
                        collapsed=True,
                    )
                )
            else:
                container.mount(body)
        self.turn += 1
        self._scroll()

    def _answer_body(self, text: str):
        header = Text.assemble(("Assistant", "bold green"), "\n")
        if not text:
            return Group(header, Text("|"))
        return Group(header, _assistant_renderable(text))

    def _chat_view(self):
        return self.query_one("#chat", ScrollableContainer)

    def _at_bottom(self) -> bool:
        """视图是否仍贴在最底部；用户手动上翻看历史时返回 False。"""
        try:
            container = self._chat_view()
        except Exception:
            return False
        if not container.max_scroll_y:
            return True
        return container.scroll_offset.y >= container.max_scroll_y - 1

    def _scroll(self) -> None:
        self.call_after_refresh(self._scroll_soon)

    def _scroll_soon(self) -> None:
        self.set_timer(0.02, self._scroll_end)

    def _scroll_end(self) -> None:
        try:
            self._chat_view().scroll_end(animate=False)
        except Exception:
            pass

    def _apply_stream_update(self, widget, renderable) -> None:
        """流式渲染一帧：写入控件内容，视图原本在底部就把滚动条跟到最新内容。"""
        follow = self._at_bottom()
        widget.update(renderable)
        if follow:
            self.call_after_refresh(self._scroll_end)

    # ── 输入提交与命令 ──────────────────────────────────
    def handle_submit(self, text: str) -> None:
        """处理输入提交（由 CJKInput 的 Enter 键触发）。"""
        stripped = text.strip()
        if not stripped:
            return
        self._save_hist(stripped)
        if stripped.startswith("/"):
            self._cmd(stripped)
        else:
            self._ask(stripped)
        self.query_one(CJKInput).clear_text()

    def _cmd(self, cmd: str) -> None:
        cmd = cmd.strip().lower()
        if cmd in ("/new", "/clear"):
            self._add("new", "NEW SESSION")
            self.conv = [{"role": "system", "content": self.args.system}]
            self.msgs = []
            self.turn = 0
        elif cmd in ("/model", "/m"):
            self._update("Loading models...")
            self.run_worker(self._open_model_select, thread=True)
        elif cmd in ("/resume", "/r"):
            entries = _list_conv()
            if not entries:
                self._add("system", "No saved session.")
                return
            self.push_screen(ResumeSelect(entries), self._resume)
        elif cmd in ("/out", "/save"):
            self._export_markdown()
        elif cmd in ("/quit", "/q"):
            self.exit()
        else:
            self._add("system", "Unknown cmd: /new /model /resume /out /quit")

    def _export_markdown(self) -> None:
        """把当前对话导出成 Markdown（文件名与内容格式保持一致）。"""
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        path = f"chat_{timestamp}.md"
        blocks = []
        for message in self.conv:
            role = message.get("role", "unknown")
            content = message.get("content", "")
            blocks.append(f"## {role}\n\n{content}\n")
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write("\n".join(blocks))
            self._add("system", f"Saved to {os.path.abspath(path)}")
        except OSError as exc:
            self._add("system", f"Save failed: {exc}")

    def _resume(self, data) -> None:
        if not data:
            return
        messages = data.get("messages") or []
        model = data.get("model") or self.model
        self.query_one("#msgs").remove_children()
        self.msgs = []
        self.turn = 0
        self.model = model or self.model
        # 保留当前 system 提示，历史里的 system 直接丢掉，避免两份系统提示
        self.conv = [{"role": "system", "content": self.args.system}]
        for message in messages:
            if not isinstance(message, dict):
                continue
            role = message.get("role")
            content = message.get("content")
            if not role or role == "system" or content is None:
                continue
            self.conv.append({"role": role, "content": content})
            self.msgs.append((role, content))
            self._add(role, content)
        self._update(f"Model: {self.model}")
        self.query_one(CJKInput).enable_input()

    # ── 对话请求 ────────────────────────────────────────
    def _ask(self, text: str) -> None:
        # 上一轮要么被中断、要么请求失败，上下文里可能留着没人回答的 user 消息；
        # 用新问题替换掉它，避免给服务端送去连续两条 user
        if self.conv and self.conv[-1].get("role") == "user":
            self.conv.pop()
        self.conv.append({"role": "user", "content": text})
        self.msgs.append(("user", text))
        self._add("user", text)
        self.query_one(CJKInput).disable_input()
        self._update("Thinking...")
        self.worker = self.run_worker(self._stream, thread=True)

    def _open_stream(self):
        """发起流式请求；服务端不认 stream_options 时退回普通流式请求。"""
        kwargs = {
            "model": self.model,
            "messages": self.conv,
            "stream": True,
            "temperature": self.args.temperature,
        }
        try:
            return self.client.chat.completions.create(
                **kwargs, stream_options={"include_usage": True}
            )
        except Exception as exc:
            if "stream_options" not in str(exc).lower():
                raise
            return self.client.chat.completions.create(**kwargs)

    def _mount_stream_widgets(self):
        """主线程里挂载 Thinking 折叠块与 Assistant 消息体。"""
        container = self.query_one("#msgs")
        think_widget = Static(Text("...", style="dim italic"), classes="think")
        think_panel = Collapsible(think_widget, title="Thinking", collapsed=False)
        answer_widget = Static(self._answer_body(""), classes="msg")
        container.mount(think_panel, answer_widget)
        self._scroll()
        return think_widget, think_panel, answer_widget

    def _stream(self) -> None:
        worker = get_current_worker()
        think_widget, think_panel, answer_widget = self.call_from_thread(self._mount_stream_widgets)
        full = ""
        think = ""
        usage = None
        t_start = time.perf_counter()
        t_first = None
        stamps = []
        cancelled = False
        answer_throttle = _Throttle(self.STREAM_RENDER_INTERVAL)
        think_throttle = _Throttle(self.STREAM_RENDER_INTERVAL)
        last_rendered_len = 0
        try:
            stream = self._open_stream()
            try:
                for chunk in stream:
                    if worker.is_cancelled:
                        cancelled = True
                        break
                    chunk_usage = getattr(chunk, "usage", None)
                    if chunk_usage:
                        usage = chunk_usage
                    choices = getattr(chunk, "choices", None) or []
                    if not choices:
                        continue
                    delta = getattr(choices[0], "delta", None)
                    if delta is None:
                        continue
                    now = time.perf_counter()
                    if t_first is None and (getattr(delta, "content", None) or getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)):
                        # 首个 token 可以是思考 token，这样 TTFT 才是真实首字延迟
                        t_first = now
                    reasoning = getattr(delta, "reasoning_content", None) or getattr(delta, "reasoning", None)
                    if reasoning:
                        think += reasoning
                        if think_throttle.ready():
                            self._safe_ui(
                                self._apply_stream_update, think_widget, Text(think, style="dim italic")
                            )
                    content = getattr(delta, "content", None)
                    if content:
                        stamps.append(now)
                        full += content
                        if len(full) - last_rendered_len >= self.STREAM_RENDER_MIN_CHARS and answer_throttle.ready():
                            last_rendered_len = len(full)
                            self._safe_ui(
                                self._apply_stream_update, answer_widget, self._answer_body(full)
                            )
            finally:
                close = getattr(stream, "close", None)
                if callable(close):
                    close()
        except Exception as exc:
            self._safe_ui(self._on_stream_error, str(exc), think_panel, answer_widget)
            return
        t_end = time.perf_counter()
        meta = self._build_metrics(usage, t_start, t_first, t_end, stamps, cancelled)
        self._safe_ui(
            self._finish_stream, full, think, meta, cancelled, think_panel, answer_widget
        )

    def _build_metrics(self, usage, t_start, t_first, t_end, stamps, cancelled) -> str:
        total = max(t_end - t_start, 0.0)
        ttft = (t_first - t_start) if t_first else 0.0
        generate_time = (t_end - t_first) if t_first else 0.0
        prompt_tokens = getattr(usage, "prompt_tokens", None) if usage else None
        completion_tokens = getattr(usage, "completion_tokens", None) if usage else None
        out_tokens = completion_tokens if completion_tokens else len(stamps)
        tpot = 0.0
        if len(stamps) >= 2:
            intervals = [b - a for a, b in zip(stamps, stamps[1:])]
            tpot = sum(intervals) / len(intervals)
        speed = (out_tokens / generate_time) if generate_time > 0 else 0.0
        meta = (
            f"TTFT: {_format_time(ttft)}"
            f" | TPOT: {tpot * 1000:.1f}ms"
            f" | tok/s: {speed:.1f}"
            f" | in: {prompt_tokens if prompt_tokens is not None else '-'}"
            f" | out: {out_tokens}"
            f" | total: {_format_time(total)}"
        )
        if cancelled:
            meta += " | interrupted"
        return meta

    def _finish_stream(self, full, think, meta, cancelled, think_panel, answer_widget) -> None:
        """主线程收尾：补最后一帧内容、折叠思考块、追加指标行。"""
        follow = self._at_bottom()
        answer_widget.update(self._answer_body(full))
        if think:
            think_panel.collapsed = True
        else:
            think_panel.remove()
        self.query_one("#msgs").mount(Static(Text(meta, style="dim italic"), classes="meta"))
        if follow:
            self.call_after_refresh(self._scroll_end)
        self._done(full, cancelled)

    def _on_stream_error(self, message: str, think_panel, answer_widget) -> None:
        """主线程错误处理：清掉占位控件、解锁输入框、撤回未完成的用户消息。"""
        think_panel.remove()
        answer_widget.remove()
        self._update(f"Err: {message}")
        self._add("system", f"请求失败：{message}")
        if self.conv and self.conv[-1].get("role") == "user":
            self.conv.pop()
        self.query_one(CJKInput).enable_input()
        self.worker = None

    def _done(self, full: str, cancelled: bool = False) -> None:
        if full:
            self.conv.append({"role": "assistant", "content": full})
            self.msgs.append(("assistant", full))
        self.query_one(CJKInput).enable_input()
        self._update(f"Model: {self.model}" + (" (stopped)" if cancelled else ""))
        _save_conv(self.conv, self.model)
        self.worker = None

    # ── 事件动作 ────────────────────────────────────────
    def action_cancel(self) -> None:
        if self.worker and self.worker.is_running:
            self.worker.cancel()
            self._update("Stopped.")
        elif self.screen is not self:
            self.pop_screen()

    def action_search(self) -> None:
        if self.msgs:
            self.push_screen(
                SearchModal(self.msgs),
                lambda index: self._update(f"Found #{index + 1}") if index is not None else None,
            )

    def action_scroll_page_up(self) -> None:
        self.query_one("#chat").scroll_page_up()

    def action_scroll_page_down(self) -> None:
        self.query_one("#chat").scroll_page_down()

    def action_scroll_line_up(self) -> None:
        self.query_one("#chat").scroll_relative(y=-3)

    def action_scroll_line_down(self) -> None:
        self.query_one("#chat").scroll_relative(y=3)

    # ── 输入历史 ────────────────────────────────────────
    def _save_hist(self, text: str) -> None:
        if text and (not self.hist or self.hist[-1] != text):
            self.hist.append(text)
            self.h_idx = len(self.hist)
            if not _save_hist(text):
                self._update("历史未落盘（不影响对话）")

    def action_history_prev(self) -> None:
        if not self.hist:
            return
        if self.h_idx >= len(self.hist):
            self.h_save = self.query_one(CJKInput).text
        if self.h_idx > 0:
            self.h_idx -= 1
            self.query_one(CJKInput).set_text_and_focus_end(self.hist[self.h_idx])

    def action_history_next(self) -> None:
        if self.h_idx < len(self.hist) - 1:
            self.h_idx += 1
            self.query_one(CJKInput).set_text_and_focus_end(self.hist[self.h_idx])
        else:
            self.query_one(CJKInput).set_text_and_focus_end(self.h_save)
            self.h_idx = len(self.hist)


def _print_dependency_status() -> None:
    print(f"chatllm {VERSION} | python {sys.version.split()[0]} | {sys.executable}")
    for _, package_name, min_version, _ in REQUIRED_DEPS:
        installed = _installed_version(package_name) or "未知"
        print(f"  {package_name:<9} {installed:<12} 需要 >= {min_version}")


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=f"Terminal TUI LLM Chat Tool {VERSION}")
    parser.add_argument(
        "--base-url",
        default=os.environ.get("OPENAI_BASE_URL"),
        help="API endpoint URL（默认取环境变量 OPENAI_BASE_URL）",
    )
    parser.add_argument(
        "--api-key",
        default=os.environ.get("OPENAI_API_KEY"),
        help="API Key（默认取环境变量 OPENAI_API_KEY；本地服务不校验时可留空）",
    )
    parser.add_argument("--model", default=None, help="Model name")
    parser.add_argument("--temperature", type=float, default=0.7, help="Temperature")
    parser.add_argument("--system", default="You are a helpful assistant.", help="System prompt")
    parser.add_argument("--check-deps", action="store_true", help="只检查依赖后退出")
    parser.add_argument("--version", action="version", version=VERSION)
    args = parser.parse_args(argv)
    if args.check_deps:
        return args
    if not args.base_url:
        parser.error("缺少 --base-url（或环境变量 OPENAI_BASE_URL）")
    # api-key 允许留空：本地不校验 key 的服务直接放行，空字符串统一收敛成 None
    args.api_key = (args.api_key or "").strip() or None
    return args


def main() -> None:
    args = parse_args()
    if args.check_deps:
        _print_dependency_status()
        return
    ChatApp(args).run()


if __name__ == "__main__":
    main()
