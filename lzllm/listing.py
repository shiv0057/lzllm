"""Tables for `lzllm list` / `plan` and the TUI's /list, /gpus, /plan: one layout for both front ends.

A table is a title, column headers and rows of cells. A cell is a string or (string, rich style). Widths come
from the plain text (header and cells), so the columns line up whatever the names; numbers are right-aligned.
`render(..., markup=False)` gives plain lines for the CLI, `markup=True` rich markup for the TUI.
"""
from __future__ import annotations

import shutil
from dataclasses import dataclass, field
from pathlib import Path

Cell = "str | tuple[str, str]"


@dataclass
class Table:
    title: str
    headers: list[str]
    right: set[int] = field(default_factory=set)        # right-aligned column indexes
    rows: list[list] = field(default_factory=list)
    empty: str = "(none)"
    footer: list = field(default_factory=list)          # extra lines (str or (str, style)) under the rows
    count: bool = True                                   # show the number of rows after the title


def _plain(c) -> str:
    return c[0] if isinstance(c, tuple) else ("" if c is None else str(c))


def _esc(s: str) -> str:
    from rich.markup import escape
    return escape(s)


def render(t: Table, markup: bool = False, indent: str = "  ") -> list[str]:
    def style(text: str, st: str | None) -> str:
        if not markup:
            return text
        return f"[{st}]{_esc(text)}[/{st}]" if st else _esc(text)

    title = f"{t.title} ({len(t.rows)})" if t.headers and t.count else t.title
    out = [f"[bold]{_esc(title)}[/bold]" if markup else title]
    if t.headers and not t.rows:
        out.append(indent + style(t.empty, "dim"))
    elif t.headers:
        n = len(t.headers)
        w = [max([len(t.headers[i])] + [len(_plain(r[i])) for r in t.rows]) for i in range(n)]

        def line(cells, hdr=False) -> str:
            parts = []
            for i, c in enumerate(cells):
                txt = _plain(c)
                pad = " " * (w[i] - len(txt))
                last = i == n - 1
                st = "dim" if hdr else (c[1] if isinstance(c, tuple) else None)
                cell = style(txt, st)
                parts.append(pad + cell if i in t.right else cell + ("" if last else pad))
            return (indent + "  ".join(parts)).rstrip()

        out.append(line(t.headers, hdr=True))
        out += [line(r) for r in t.rows]
    for f in t.footer:
        txt, st = f if isinstance(f, tuple) else (f, None)
        out.append(indent + style(txt, st))
    return out


def gib(x: float) -> str:
    return f"{x / 2**30:.2f} GiB"


def short_path(p: Path) -> str:
    home = str(Path.home())
    s = str(p)
    return "~" + s[len(home):] if s == home or s.startswith(home + "/") else s


def model_tables(loaded: str | None = None) -> list[Table]:
    """Sources, compressed models and the disk line (what `lzllm list` and /list show)."""
    from . import store
    from .export import restorable
    srcs, cms = store.list_sources(), store.list_compressed()
    ts = Table("Sources", ["NAME", "ARCH", "SIZE", "RESTORABLE FROM", "PATH"], right={2},
               empty="(none: pull or import a model)")
    for s in srcs:
        r = [m.name for m in cms if m.manifest.get("source") == s.name and m.manifest.get("source_verified")]
        ts.rows.append([s.name, s.arch, gib(s.size), (", ".join(r), "green") if r else ("-", "dim"),
                        (short_path(s.path), "dim")])
    tc = Table("Compressed models", ["", "NAME", "POLICY", "SIZE", "RATIO", "EXPORT", "ZN4", "EH", "RAW"],
               right={3, 4, 6, 7, 8}, empty="(none: compress <source>)")
    for m in cms:
        st = m.manifest.get("stats", {})
        cnt = st.get("count", {})
        ex = (("verified", "green") if m.manifest.get("source_verified") else ("restorable", None)) \
            if restorable(m) else ("-", "dim")
        tc.rows.append([("*", "green") if m.name == loaded else "", m.name, m.manifest.get("policy", "?"),
                        gib(m.size), f"{st.get('ratio', 0):.3f}x", ex, str(cnt.get("zn4", 0)), str(cnt.get("eh", 0)),
                        str(cnt.get("raw", 0))])
    if loaded:
        tc.footer.append(("* = loaded", "dim"))
    else:                                    # no mark column when nothing is loaded (CLI)
        tc.headers = tc.headers[1:]
        tc.right = {i - 1 for i in tc.right}
        tc.rows = [r[1:] for r in tc.rows]
    du = shutil.disk_usage(store.HOME if store.HOME.exists() else Path.home())
    pct = du.used / du.total * 100
    col = "red" if pct >= 90 else "yellow" if pct >= 80 else None
    td = Table("Disk", [], footer=[(f"{du.free / 2**30:.0f} GiB free of {du.total / 2**30:.0f} GiB ({pct:.0f}% used)"
                                    f"  {short_path(store.HOME)}", col)])
    return [ts, tc, td]


def plan_table(plan) -> Table:
    t = Table("Placement", ["DEVICE", "CONTENTS", "MEMORY"], right={2}, count=False)
    t.rows = [list(r) for r in plan.summary()]
    t.footer = [f"ctx {plan.ctx}   weights {gib(plan.weights_bytes)}   KV {gib(plan.kv_bytes)}",
                (f"-> {plan.message}", "green" if plan.fits else "red")]
    return t


def gpu_table(gpus) -> Table:
    t = Table("GPUs", ["DEVICE", "NAME", "ARCH", "USABLE", "TOTAL", "NOTE"], right={3, 4},
              empty="(none: PyTorch sees no ROCm / CUDA device)")
    for g in gpus:
        t.rows.append([f"cuda:{g.index}", g.name, g.arch, gib(g.usable), gib(g.total),
                       ("ok", "green") if g.supported else (f"unsupported: {g.note}", "red")])
    return t


def print_tables(tables: list[Table]) -> None:
    for i, t in enumerate(tables):
        if i:
            print()
        print("\n".join(render(t)))
