"""Terminal UI: one scrolling transcript and a command line.

Plain text is sent to the loaded model; lines starting with `/` are commands (`/help`).
Tab completes commands, model names and options; Up/Down walk the input history;
Esc stops generation; Ctrl+D (on an empty line) or /quit exits.
The terminal's own colors and background are used (ANSI mode), no borders, tabs or buttons."""
from __future__ import annotations

import argparse
import os
import shlex
import shutil
import subprocess
import threading
import time
from pathlib import Path

from rich.markup import escape
from rich.text import Text
from textual import events, work
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, VerticalScroll
from textual.suggester import Suggester
from textual.widgets import Input, Static

from . import store

def _release() -> None:
    from .gpu import release
    release()


POLICIES = {"speed": "ZN4-RS ~1.3x, faster than BF16 at batch 1",
            "balanced": "EH only where needed to fit --budget (default: the GPUs here)",
            "capacity": "EH ~1.43x, smallest, slower",
            "none": "BF16 as is"}


def gib(x: int | float) -> str:
    return f"{x / 2**30:.2f} GiB"


def bar(done: int, total: int, width: int = 28) -> str:
    """`━━━━━━━━━━──────── 52%` like pip/uv progress bars."""
    f = done / total if total else 0.0
    n = int(f * width)
    return f"[green]{'━' * n}[/green][dim]{'─' * (width - n)}[/dim] {f * 100:3.0f}%"


def _text(t: str | Text) -> Text:
    # parse with Rich, not Textual's markup: Textual drops the leading / tag-adjacent spaces used for alignment
    return Text.from_markup(t) if isinstance(t, str) else t


# ---------------------------------------------------------------------- commands
class _ArgError(Exception):
    pass


class _Parser(argparse.ArgumentParser):
    """argparse that raises instead of printing and exiting."""
    def error(self, message):
        raise _ArgError(f"{message}\nusage: {self.format_usage().removeprefix('usage: ').strip()}")

    def exit(self, status=0, message=None):
        raise _ArgError(message or "")


def _load_opts(p: argparse.ArgumentParser) -> None:
    p.add_argument("--gpus", help="e.g. 0,1 (layers fill the GPUs in this order; default all)")
    p.add_argument("--ctx", type=int, default=8192)
    p.add_argument("--no-offload", action="store_true")


def _parsers() -> dict[str, argparse.ArgumentParser]:
    P = lambda name: _Parser(prog="/" + name, add_help=False)
    ps = {}
    ps["pull"] = p = P("pull"); p.add_argument("repo")
    ps["import"] = p = P("import"); p.add_argument("dir"); p.add_argument("repo", nargs="?")
    ps["estimate"] = p = P("estimate"); p.add_argument("source")
    ps["compress"] = p = P("compress"); p.add_argument("source"); p.add_argument("policy", nargs="?", default="speed",
                                                                                  choices=list(POLICIES))
    p.add_argument("--budget", type=float, help="GiB (balanced; default: fit the GPUs here)"); p.add_argument("--name")
    ps["plan"] = p = P("plan"); p.add_argument("model"); _load_opts(p)
    ps["load"] = p = P("load"); p.add_argument("model"); _load_opts(p)
    ps["set"] = p = P("set"); p.add_argument("key", nargs="?"); p.add_argument("value", nargs="*")
    ps["export"] = p = P("export"); p.add_argument("model"); p.add_argument("--check", action="store_true")
    p.add_argument("--out")
    ps["rm"] = p = P("rm"); p.add_argument("names", nargs="+"); p.add_argument("--force", action="store_true")
    p.add_argument("-y", "--yes", action="store_true")
    return ps


HELP = [
    ("/list", "sources and compressed models"),
    ("/gpus", "GPUs and usable VRAM"),
    ("/pull <org/name>", "download from the Hugging Face Hub"),
    ("/import <dir> [org/name]", "register a local HF model directory"),
    ("/estimate <source>", "compressed size of each policy"),
    ("/compress <source> [speed|balanced|capacity|none] [--budget GiB] [--name N]", ""),
    ("/export <model> [--check] [--out DIR]", "rebuild the source checkpoint byte for byte (--check: verify only)"),
    ("/rm <name>... [--force] [-y]", "delete compressed / source models (a source only if restorable)"),
    ("/plan <model> [--gpus 0,1] [--ctx 8192] [--no-offload]", "placement only"),
    ("/load <model> [--gpus 0,1] [--ctx 8192] [--no-offload]", ""),
    ("/unload", ""),
    ("/set [temperature|max_tokens|top_p|top_k|system] [value]", "generation settings"),
    ("/reset", "forget the conversation"),
    ("/clear", "clear the screen"),
    ("/quit", "exit (also Ctrl+D)"),
]
COMMANDS = [h[0].split()[0][1:] for h in HELP] + ["help", "bye", "exit"]
SETTINGS = ["temperature", "max_tokens", "top_p", "top_k", "system"]


class _Complete(Suggester):
    """Inline completion (shown dimmed, accepted with Tab or Right): commands, then model / source names,
    policies, setting names and option flags for the word being typed."""

    def __init__(self, app: "LzllmApp"):
        super().__init__(use_cache=False, case_sensitive=True)
        self.tui = app

    async def get_suggestion(self, value: str) -> str | None:
        if not value.startswith("/"):
            return None
        head, _, word = value.rpartition(" ")
        if not head:
            cands = ["/" + c for c in COMMANDS]
        else:
            words = head.split()
            cmd = words[0][1:]
            pos = sum(1 for w in words[1:] if not w.startswith("--"))     # positional index of `word`
            if word.startswith("-"):
                cands = {"compress": ["--budget", "--name"], "plan": ["--gpus", "--ctx", "--no-offload"],
                         "load": ["--gpus", "--ctx", "--no-offload"], "export": ["--check", "--out"],
                         "rm": ["--force", "--yes"]}.get(cmd, [])
            elif words[-1].startswith("--") and words[-1] not in ("--no-offload", "--check", "--force", "--yes"):
                return None                                               # value of an option
            elif cmd in ("estimate", "compress") and pos == 0:
                cands = [s.name for s in store.list_sources()]
            elif cmd == "compress" and pos == 1:
                cands = list(POLICIES)
            elif cmd in ("plan", "load", "export") and pos == 0:
                cands = [m.name for m in store.list_compressed()]
            elif cmd == "rm":
                cands = [m.name for m in store.list_compressed()] + [s.name for s in store.list_sources()]
            elif cmd == "set" and pos == 0:
                cands = SETTINGS
            else:
                return None
            head += " "
        for c in sorted(cands):
            if c.startswith(word) and c != word:
                return head + c
        return None


class Prompt(Input):
    BINDINGS = [Binding("tab", "complete", show=False, priority=True),
                Binding("up", "history(-1)", show=False), Binding("down", "history(1)", show=False)]

    def __init__(self, **kw):
        super().__init__(**kw)
        self.history: list[str] = []
        self._hpos = 0

    def action_complete(self) -> None:
        if self._suggestion:
            self.value = self._suggestion
            self.cursor_position = len(self.value)

    def action_history(self, d: int) -> None:
        if not self.history:
            return
        self._hpos = max(0, min(len(self.history), self._hpos + d))
        self.value = self.history[self._hpos] if self._hpos < len(self.history) else ""
        self.cursor_position = len(self.value)

    def remember(self, line: str) -> None:
        if line and (not self.history or self.history[-1] != line):
            self.history.append(line)
        self._hpos = len(self.history)


# ---------------------------------------------------------------------- app
def _native_copy(text: str) -> str | None:
    """Put text on the OS clipboard with the desktop's own tool; returns its name, or None if there is none.

    Textual copies with OSC 52 only, which some terminals and multiplexers ignore or block (GNOME Terminal,
    tmux without set-clipboard, ...); the tool works regardless of the terminal."""
    cmds = []
    if os.environ.get("WAYLAND_DISPLAY"):
        cmds.append(["wl-copy"])
    if os.environ.get("DISPLAY"):
        cmds += [["xclip", "-selection", "clipboard"], ["xsel", "--clipboard", "--input"]]
    cmds.append(["pbcopy"])
    for cmd in cmds:
        if shutil.which(cmd[0]):
            try:      # wl-copy / xclip keep serving the selection in the background: do not wait for them
                p = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                     start_new_session=True)
                p.stdin.write(text.encode()); p.stdin.close()
                return cmd[0]
            except OSError:
                continue
    return None


def _status_row(label: str, *parts) -> Text:
    """'label   a · b · c'; a part is a str or (str, rich style)."""
    t = Text(f"{label:<8}", style="bright_black")
    for i, x in enumerate(p for p in parts if p):
        if i:
            t.append(" · ", style="bright_black")
        t.append(*(x if isinstance(x, tuple) else (x,)))
    return t


def status_lines(app) -> list[Text]:
    g = app.gen
    if app.engine is not None:
        devs = sorted(set(app.plan.layers), key=app.plan.layers.index)
        model = _status_row("model", (app.model_name, "bold"), f"ctx {app.plan.ctx}", "+".join(devs),
                            f"weights {app.plan.weights_bytes / 2**30:.2f} GiB")
    else:
        model = _status_row("model", ("no model loaded", "bright_black"), ("/load <model>", "bright_black"))
    sample = _status_row("sample", f"temp {g['temperature']}", f"top_p {g['top_p']}", f"top_k {g['top_k']}",
                         f"max {g['max_tokens']}", (f"last {app.tps}", "green") if app.tps else "")
    if app.busy:
        hint = [] if any("Esc" in v for v in app.busy.values()) else [("Esc stops generation", "bright_black")]
        state = _status_row("busy", *[(f"{v}…", "yellow") for v in app.busy.values()], *hint)
    else:
        state = _status_row("keys", *[(k, "bright_black") for k in (
            "Enter send", "Tab complete", "↑↓ history", "PgUp/PgDn scroll", "/help", "Ctrl+D quit")])
    from .gpustat import rows
    if app.gpus is None:
        gpu = [_status_row("gpu", ("detecting…", "bright_black"))]
    elif not app.gpus:
        gpu = [_status_row("gpu", ("none", "bright_black"))]
    else:
        used = ({int(d.split(":")[1]) for d in app.plan.layers if str(d).startswith("cuda:")}
                if app.engine is not None else set())
        gpu = [Text(f"{'gpu' if i == 0 else '':<8}", style="bright_black") + r
               for i, r in enumerate(rows(app.gpu_load, used))] or [_status_row("gpu", ("reading…", "bright_black"))]
    return [model, sample, state] + gpu


# assets/logo.svg as text (spec/SPEC_23_tui_logo.md): 3 x 3 dots in a rounded box; rust/src/tui.rs draws the same
LOGO_FRAME, LOGO_LIGHT, LOGO_DARK, LOGO_ACCENT = "#525868", "#eceef2", "#6a707e", "#7ece9c"
LOGO_DOTS = ((LOGO_LIGHT, LOGO_DARK, LOGO_LIGHT), (LOGO_DARK, "center", LOGO_DARK), (LOGO_LIGHT, LOGO_DARK, LOGO_ACCENT))


def logo_lines(home: str, n_sources: int, n_models: int) -> list[Text]:
    """The startup banner: the logo, and beside it name, version, data directory, model counts and key hints."""
    try:
        from importlib.metadata import version
        ver = version("lzllm")
    except Exception:
        ver = ""
    hd = str(Path.home())
    if home == hd or home.startswith(hd + "/"):
        home = "~" + home[len(hd):]
    info = [Text.assemble(("lzllm", "bold"), (f" {ver}" if ver else "", "bright_black")),
            Text("lossless-compressed LLM runtime", style="bright_black"),
            Text(f"{home} · {n_sources} sources, {n_models} compressed models", style="bright_black"),
            Text("/help for commands · Tab completes · Esc stops generation · drag to copy · Ctrl+D quits",
                 style="bright_black")]
    rows = [Text("╭───────╮", style=LOGO_FRAME)]
    for dots in LOGO_DOTS:
        t = Text("│", style=LOGO_FRAME)
        for c in dots:
            t.append(" ")
            t.append("●", style=f"bold {LOGO_LIGHT}" if c == "center" else c)
        t.append(" │", style=LOGO_FRAME)
        rows.append(t)
    rows.append(Text("╰───────╯", style=LOGO_FRAME))
    return [r + Text("  ") + i if i is not None else r for r, i in zip(rows, [None] + info)]


class LzllmApp(App):
    TITLE = "lzllm"
    CSS = """
    Screen { background: ansi_default; color: ansi_default; }
    #log { height: 1fr; padding: 0 1; scrollbar-size-vertical: 1; }
    #log > Static { height: auto; }
    #prompt-row { height: 3; padding: 0 1; margin: 1 0 0 0; border: round ansi_bright_black; }
    #ps1 { width: 2; color: ansi_bright_cyan; text-style: bold; }
    Prompt { border: none; height: 1; padding: 0; background: ansi_default; width: 1fr; }
    Prompt:focus { border: none; background: ansi_default; }
    Prompt > .input--suggestion { color: ansi_bright_black; }
    Prompt > .input--placeholder { color: ansi_bright_black; }
    #status { height: 4; padding: 0 2; }
    """
    BINDINGS = [Binding("escape", "stop", show=False), Binding("ctrl+d", "eof", show=False, priority=True),
                Binding("ctrl+l", "clear", show=False), Binding("ctrl+q", "quit", show=False),
                Binding("pageup", "scroll_log(-1)", show=False), Binding("pagedown", "scroll_log(1)", show=False)]

    def __init__(self):
        super().__init__(ansi_color=True)
        self.engine = None
        self.model_name = ""
        self.plan = None
        self.messages: list[dict] = []
        self.stop_flag = threading.Event()
        self.gen = {"temperature": 0.7, "max_tokens": 1024, "top_p": 0.9, "top_k": 40, "system": ""}
        self.busy: dict[str, str] = {}          # group -> what is running ("gpu", "io")
        self.gpus = None
        self.gpu_load = []                      # gpustat.Load per GPU, refreshed every second
        self.tps = ""
        self.parsers = _parsers()
        self._last_copied = ""
        self.pending_rm = None                  # planned deletions waiting for "y"

    def copy_to_clipboard(self, text: str) -> None:
        """Mouse drag selects, Ctrl+C copies (Textual). Besides Textual's OSC 52, also use the OS clipboard
        tool, and say what was copied (a silent no-op looked like copying did not work)."""
        super().copy_to_clipboard(text)
        tool = _native_copy(text)
        self.notify(f"copied {len(text)} characters" + (f" ({tool})" if tool else " (OSC 52)"), timeout=2)

    def on_text_selected(self, event: events.TextSelected) -> None:
        """Copy on select (as herdr, tmux, xterm do outside the TUI): the TUI takes the mouse, so the
        terminal's / multiplexer's own copy-on-select cannot see the drag; finishing one copies it here."""
        text = self.screen.get_selected_text()
        if text and text != self._last_copied:
            self._last_copied = text
            self.copy_to_clipboard(text)

    def on_descendant_focus(self, event) -> None:
        """The input line always has the focus: typing goes there even after clicking or selecting in the log."""
        prompt = self.query_one(Prompt)
        if event.widget is not prompt:
            prompt.focus()

    def action_scroll_log(self, pages: int) -> None:
        log = self.query_one("#log", VerticalScroll)
        log.scroll_relative(y=pages * max(1, log.size.height - 1), animate=False)

    def compose(self) -> ComposeResult:
        log = VerticalScroll(id="log")
        log.can_focus = False      # wheel / scrollbar / PageUp, PageDown scroll it; the focus stays on the prompt
        yield log
        with Horizontal(id="prompt-row"):
            yield Static(">", id="ps1")
            yield Prompt(id="prompt", placeholder="message, or /help", suggester=_Complete(self))
        yield Static("", id="status")

    def on_mount(self) -> None:
        self.theme = "ansi-dark"
        for t in logo_lines(str(store.HOME), len(store.list_sources()), len(store.list_compressed())):
            self.out(t)
        self.update_status()
        self.query_one(Prompt).focus()
        self.detect_gpus()
        self.set_interval(1.0, self.poll_gpus)

    @work(thread=True, exclusive=True, group="gpustat")
    def poll_gpus(self) -> None:
        if not self.gpus:
            return
        from .gpustat import sample
        load = sample(self.gpus)

        def f():
            self.gpu_load = load
            self.update_status()
        self.call_from_thread(f)

    # ---------------------------------------------------------------- output helpers
    def out(self, text: str | Text = "") -> Static:
        """Append a line (Rich markup or Text) to the transcript and keep it scrolled to the end."""
        w = Static(_text(text))
        log = self.query_one("#log", VerticalScroll)
        log.mount(w)
        log.scroll_end(animate=False)
        return w

    def tout(self, text: str | Text = "") -> Static:
        """out() from a worker thread; returns the line so it can be updated in place."""
        return self.call_from_thread(self.out, text)

    def tset(self, w: Static, text: str | Text) -> None:
        def f():
            w.update(_text(text))
            self.query_one("#log", VerticalScroll).scroll_end(animate=False)
        self.call_from_thread(f)

    def err(self, msg: str) -> None:
        self.out(f"[red]error:[/red] {escape(str(msg))}")

    def update_status(self) -> None:
        """Lines under the input box: model and placement / sampling and speed / running jobs or keys / one row
        per GPU (core and VRAM load, refreshed every second)."""
        lines = status_lines(self)
        st = self.query_one("#status", Static)
        st.styles.height = len(lines)
        st.update(Text("\n").join(lines))

    def _begin(self, group: str, what: str) -> bool:
        if group in self.busy:
            self.err(f"busy: {self.busy[group]}")
            return False
        self.busy[group] = what
        self.update_status()
        return True

    def _end(self, group: str) -> None:
        def f():
            self.busy.pop(group, None)
            self.update_status()
        self.call_from_thread(f)

    # ---------------------------------------------------------------- input
    def on_input_submitted(self, ev: Input.Submitted) -> None:
        line = ev.value.strip()
        ev.input.value = ""
        if not line:
            return
        ev.input.remember(line)
        if self.pending_rm is not None:         # answer to "delete …? [y/N]"
            todo, self.pending_rm = self.pending_rm, None
            if line.lower() in ("y", "yes"):
                self._do_rm(todo)
            else:
                self.out("  [dim]cancelled, nothing deleted[/dim]")
            return
        if not line.startswith("/"):
            self.chat(line)
            return
        self.out(f"[bold bright_cyan]>[/bold bright_cyan] {escape(line)}")
        try:
            words = shlex.split(line[1:])
        except ValueError as e:
            self.err(e); return
        cmd, args = (words[0], words[1:]) if words else ("help", [])
        fn = getattr(self, "cmd_" + cmd, None)
        if fn is None:
            self.err(f"unknown command /{cmd} (/help)"); return
        try:
            fn(self.parsers[cmd].parse_args(args)) if cmd in self.parsers else fn()
        except _ArgError as e:
            self.err(e)
        except Exception as e:
            self.err(e)

    def action_stop(self) -> None:
        self.stop_flag.set()

    def action_eof(self) -> None:
        if not self.query_one(Prompt).value:
            self.exit()

    def action_clear(self) -> None:
        self.query_one("#log", VerticalScroll).remove_children()

    # ---------------------------------------------------------------- commands
    def cmd_help(self) -> None:
        w = max(len(c) for c, _ in HELP if _)
        for c, d in HELP:
            self.out(f"  [bold]{escape(c)}[/bold]" + (f"{' ' * (w - len(c))}  [dim]{d}[/dim]" if d else ""))
        self.out("  [dim]anything else is sent to the loaded model[/dim]")

    cmd_quit = cmd_exit = cmd_bye = lambda self: self.exit()

    def cmd_clear(self) -> None:
        self.action_clear()

    def _tables(self, tables) -> None:
        from .listing import render
        for i, t in enumerate(tables):
            if i:
                self.out("")
            for ln in render(t, markup=True):
                self.out(ln)

    def cmd_list(self) -> None:
        from .listing import model_tables
        self._tables(model_tables(self.model_name if self.engine else None))

    def cmd_export(self, a) -> None:
        from .export import restorable
        m = self._model(a.model)
        if not restorable(m):
            raise ValueError(f"{m.name} was compressed before export support; /compress its source again")
        out = None
        if not a.check:
            out = Path(a.out).expanduser() if a.out else store.hf_dir() / m.manifest.get("source", m.name)
            if out.exists() and any(out.glob("*.safetensors")):
                raise ValueError(f"{out} already has safetensors files (--out DIR, or --check to only verify)")
        if self._begin("gpu", f"{'check' if a.check else 'export'} {m.name}"):
            self.export(m, out, a.check)

    @work(thread=True, group="gpu")
    def export(self, m, out, check) -> None:
        from .export import export
        line = self.tout(f"  {escape(m.name)}: starting…")
        t0 = time.time()
        try:
            r = export(m, out, check=check, cb=lambda fn, d, t: self.tset(
                line, f"  {bar(d, t)}  {d}/{t}  [dim]{escape(fn)}  {time.time() - t0:.0f}s[/dim]"))
            bad = [fn for fn, fr in r["files"].items() if not fr["ok"]]
            if r["ok"]:
                self.tset(line, f"  [green]✓[/green] {len(r['files'])} files identical to the source (SHA-256)"
                                + ("" if check else f" → {escape(str(out))}") + f"  ({time.time() - t0:.0f}s)")
            else:
                self.tset(line, f"  [red]mismatch:[/red] {escape(', '.join(bad))}")
        except Exception as e:
            self.tset(line, f"  [red]error:[/red] {escape(str(e))}")
        self._end("gpu")

    def cmd_rm(self, a) -> None:
        from .remove import plan_removal
        if "gpu" in self.busy:          # compress / export / load may be reading what would be deleted
            raise ValueError(f"busy: {self.busy['gpu']} (wait for it to finish)")
        keep = {self.model_name} if self.engine is not None else set()
        plan = plan_removal(a.names, a.force, keep)
        todo = [r for r in plan if r.ok]
        for r in plan:
            if not r.ok:
                self.out(f"  [yellow]{escape(r.describe())}[/yellow]")
        if not todo:
            return
        if a.yes:
            self._do_rm(todo); return
        for r in todo:
            self.out(f"  [bold]{escape(r.describe())}[/bold]")
        total = sum(r.size for r in todo)
        self.out(f"  delete {len(todo)} item(s), {gib(total)}? [bold]y[/bold] to confirm, anything else cancels")
        self.pending_rm = todo

    def _do_rm(self, todo) -> None:
        from .remove import execute
        for r in todo:
            try:
                self.out(f"  [green]✓[/green] {escape(execute(r))}")
            except Exception as e:
                self.err(e)

    @work(thread=True, group="gpus")
    def detect_gpus(self) -> None:
        from .gpu import list_gpus
        self.gpus = list_gpus()
        self.call_from_thread(self.cmd_gpus)

    def cmd_gpus(self) -> None:
        from .listing import gpu_table
        if self.gpus is None:
            self.out("[dim]detecting GPUs…[/dim]"); return
        self._tables([gpu_table(self.gpus)])

    def cmd_pull(self, a) -> None:
        if self._begin("io", f"pull {a.repo}"):
            self.pull(a.repo)

    @work(thread=True, group="io")
    def pull(self, repo: str) -> None:
        from .hub import download
        line = self.tout(f"  {escape(repo)}: fetching file list…")
        t0 = time.time()
        try:
            path = download(repo, lambda d, t: self.tset(line, f"  {bar(d, t)}  {gib(d)} / {gib(t)}  "
                                                                 f"{d / 2**20 / max(time.time() - t0, 1e-3):.0f} MiB/s"))
            self.tset(line, f"  [green]✓[/green] {escape(str(path))}  ({time.time() - t0:.0f}s)")
        except Exception as e:
            self.tset(line, f"  [red]error:[/red] {escape(str(e))}")
        self._end("io")

    def cmd_import(self, a) -> None:
        s = store.register_source(Path(a.dir).expanduser(), a.repo)
        self.out(f"  [green]✓[/green] {escape(s.name)}  {s.arch}  {gib(s.size)}")

    def _source(self, key: str):
        s = next((s for s in store.list_sources() if s.name in (key, key.replace("/", "--"))), None)
        if s is None:
            raise ValueError(f"source not found: {key} (/list)")
        return s

    def _model(self, key: str):
        m = next((m for m in store.list_compressed() if m.name == key), None)
        if m is None:
            raise ValueError(f"compressed model not found: {key} (/list)")
        return m

    def cmd_estimate(self, a) -> None:
        s = self._source(a.source)
        if self._begin("gpu", f"estimate {s.name}"):
            self.estimate(s)

    @work(thread=True, group="gpu")
    def estimate(self, s) -> None:
        from .compress import estimate
        line = self.tout("  measuring…")
        try:
            est = estimate(s.path, cb=lambda p: self.tset(line, f"  {bar(p.done, p.total)}  {p.done}/{p.total}"))
            tot = lambda pick: sum(pick(e) for e in est.values())
            raw = tot(lambda e: e["raw"] or 0)
            spd = tot(lambda e: e["zn4"] or e["eh"] or e["raw"] or 0)
            cap = tot(lambda e: e["eh"] or e["zn4"] or e["raw"] or 0)
            self.tset(line, f"  none      {gib(raw):>10s}\n"
                            f"  speed     {gib(spd):>10s}  {raw / spd:.3f}x\n"
                            f"  capacity  {gib(cap):>10s}  {raw / cap:.3f}x\n"
                            f"  [dim]balanced: --budget between {spd / 2**30:.1f} and {cap / 2**30:.1f} (omit it to fit the GPUs here)[/dim]")
        except Exception as e:
            self.tset(line, f"  [red]error:[/red] {escape(str(e))}")
        _release()
        self._end("gpu")

    def cmd_compress(self, a) -> None:
        s = self._source(a.source)
        name = a.name or f"{s.name}-{a.policy}"
        if self._begin("gpu", f"compress {name}"):
            self.compress(s, a.policy, int(a.budget * 2**30) if a.budget else None, name)

    @work(thread=True, group="gpu")
    def compress(self, s, policy, budget, name) -> None:
        from .compress import compress
        line = self.tout(f"  {escape(name)}: starting…")
        t0 = time.time()
        try:
            def cb(p):
                self.tset(line, f"  {bar(p.done, p.total)}  {p.done}/{p.total}  [dim]{p.phase} "
                                f"{escape(p.tensor[-48:])} {escape(p.message)}  {time.time() - t0:.0f}s[/dim]")
            out = compress(s.path, store.models_dir() / name, policy, budget, cb=cb, source_name=s.name)
            st = store.CompressedModel.open(out).manifest["stats"]
            mf = store.CompressedModel.open(out).manifest
            auto = f"  [dim]budget {mf['budget_bytes'] / 2**30:.1f} GiB (auto)[/dim]" if mf.get("budget_auto") else ""
            self.tset(line, f"  [green]✓[/green] {escape(name)}  {st['ratio']:.3f}x  ({st['seconds']:.0f}s){auto}")
        except Exception as e:
            self.tset(line, f"  [red]error:[/red] {escape(str(e))}")
        _release()
        self._end("gpu")

    def _make_plan(self, a):
        from .placement import make_plan
        m = self._model(a.model)
        if self.gpus is None:
            from .gpu import list_gpus
            self.gpus = list_gpus()
        gs = self.gpus
        if a.gpus:
            idx = [int(x) for x in a.gpus.split(",")]
            gs = [g for i in idx for g in self.gpus if g.index == i]
            if len(gs) != len(idx):
                raise ValueError(f"no such GPU in --gpus {a.gpus} (/gpus)")
        plan = make_plan(m, gs, a.ctx, not a.no_offload)
        from .listing import plan_table
        self._tables([plan_table(plan)])
        return m, plan

    def cmd_plan(self, a) -> None:
        self._make_plan(a)

    def cmd_load(self, a) -> None:
        if "gpu" in self.busy:
            self.err(f"busy: {self.busy['gpu']}"); return
        m, plan = self._make_plan(a)
        if plan.fits and self._begin("gpu", f"load {m.name}"):
            self.load(m, plan)

    @work(thread=True, group="gpu")
    def load(self, m, plan) -> None:
        from .engine import Engine
        self._unload()
        self.call_from_thread(self.update_status)
        line = self.tout("  loading…")
        t0 = time.time()
        try:
            eng = Engine(m, plan, lambda i, n, msg: self.tset(line, f"  {bar(i, n)}  [dim]{escape(msg)}[/dim]"))
            self.tset(line, "  [dim]warming up (compiling kernels)…[/dim]")
            ids = eng.tok.encode("warm up " * 20)
            eng.prefill(ids, 0); eng.forward([ids[0]], len(ids)); eng.reset()
            self.engine, self.model_name, self.plan, self.messages, self.tps = eng, m.name, plan, [], ""
            self.tset(line, f"  [green]✓[/green] loaded {escape(m.name)} ({time.time() - t0:.0f}s)")
        except Exception as e:
            self.tset(line, f"  [red]error:[/red] {escape(str(e))}")
        self._end("gpu")

    def _unload(self) -> None:
        import gc, torch
        self.engine = None
        gc.collect()
        torch.cuda.empty_cache()

    def cmd_unload(self) -> None:
        if "gpu" in self.busy:
            self.err(f"busy: {self.busy['gpu']}"); return
        if self.engine is None:
            self.out("  [dim]no model loaded[/dim]"); return
        self._unload()
        self.out(f"  unloaded {escape(self.model_name)}")
        self.model_name, self.tps = "", ""
        self.update_status()

    def cmd_set(self, a) -> None:
        if a.key is None:
            for k in SETTINGS:
                self.out(f"  {k:12s} {escape(repr(self.gen[k]))}")
            return
        if a.key not in self.gen:
            raise ValueError(f"unknown setting {a.key} ({', '.join(SETTINGS)})")
        v = " ".join(a.value)
        old = self.gen[a.key]
        self.gen[a.key] = v if a.key == "system" else type(old)(v)
        self.out(f"  {a.key} = {escape(repr(self.gen[a.key]))}")
        self.update_status()

    def cmd_reset(self) -> None:
        self.messages = []
        if self.engine:
            self.engine.reset()
        self.out("  [dim]conversation cleared[/dim]")

    # ---------------------------------------------------------------- chat
    def chat(self, text: str) -> None:
        self.out(Text.assemble(("> ", "bold bright_cyan"), (text, "bold")))
        if self.engine is None:
            self.err("no model loaded: /load <model> (/list shows the models)"); return
        if not self._begin("gpu", "generating (Esc stops)"):
            return
        self.messages.append({"role": "user", "content": text})
        self.generate()

    @work(thread=True, group="gpu")
    def generate(self) -> None:
        from .engine import GenParams, GenStats
        eng, g = self.engine, self.gen
        p = GenParams(max_new_tokens=g["max_tokens"], temperature=g["temperature"], top_p=g["top_p"], top_k=g["top_k"])
        msgs = ([{"role": "system", "content": g["system"]}] if g["system"] else []) + self.messages
        self.stop_flag.clear()
        st = GenStats()
        out, last = "", 0.0
        line = self.tout(Text(""))
        try:
            for piece in eng.generate(eng.chat_ids(msgs), p, st, stop=self.stop_flag.is_set):
                out += piece
                now = time.perf_counter()
                if now - last > 0.05:
                    self.tset(line, Text(out + "▌"))
                    last = now
            self.tset(line, Text(out))
            stopped = " · stopped" if self.stop_flag.is_set() else ""
            self.tout(f"[dim]{st.prompt_tokens} prompt tok @ {st.prefill_tps:.0f} tok/s · {st.new_tokens} tok @ "
                      f"{st.decode_tps:.1f} tok/s{stopped}[/dim]\n")
            self.tps = f"{st.decode_tps:.1f} tok/s"
        except Exception as e:
            self.tset(line, Text(out))
            self.tout(f"[red]error:[/red] {escape(str(e))}")
        self.messages.append({"role": "assistant", "content": out})
        self._end("gpu")


def run_tui() -> None:
    LzllmApp().run()
