"""TUI startup banner (spec/SPEC_23_tui_logo.md): text and colours of the five lines from lzllm.tui.logo_lines.

  python tests/test_tui_logo.py"""
from pathlib import Path

from lzllm.tui import LOGO_ACCENT, LOGO_DARK, LOGO_FRAME, LOGO_LIGHT, logo_lines

fails = 0


def ok(tag, cond):
    global fails
    fails += not cond
    print(f"{'ok  ' if cond else 'FAIL'} {tag}")


lines = logo_lines(str(Path.home() / ".lzllm"), 8, 12)
plain = [t.plain for t in lines]
for p in plain:
    print("    " + p)
ok("five lines", len(lines) == 5)
ok("rounded box, 3 x 3 dots", plain[0] == "╭───────╮" and plain[4].startswith("╰───────╯")
   and all(p.startswith("│ ● ● ● │") for p in plain[1:4]))
ok("name and version beside the logo", plain[1].startswith("│ ● ● ● │  lzllm"))
ok("home shortened to ~, model counts", "~/.lzllm · 8 sources, 12 compressed models" in plain[3])
ok("key hints on the last line", "/help for commands" in plain[4])


def dot_colours(t):
    return [str(s.style) for s in t.spans if t.plain[s.start:s.end] == "●"]


want = [[LOGO_LIGHT, LOGO_DARK, LOGO_LIGHT], [LOGO_DARK, f"bold {LOGO_LIGHT}", LOGO_DARK],
        [LOGO_LIGHT, LOGO_DARK, LOGO_ACCENT]]
ok("dot colours as in assets/logo.svg", [dot_colours(t) for t in lines[1:4]] == want)
ok("frame colour", all(str(s.style) == LOGO_FRAME for t in lines for s in t.spans
                       if set(t.plain[s.start:s.end]) <= set("╭╮╰╯─│ ") and t.plain[s.start:s.end].strip()))
print("-> all passed" if not fails else f"-> {fails} FAILED")
raise SystemExit(1 if fails else 0)
