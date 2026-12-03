#!/usr/bin/env python3
"""lzllm TUI 2D Quantum-Dot Lossless Compression Preview (zero dependencies).

Usage:
  python3 web/tui_demo.py                       # Aligned Braille 2x4 folding (default)
  python3 web/tui_demo.py --mode glyph          # 16-row tile glyph matrix (· ∘ • ◉ ✦)
  python3 web/tui_demo.py --mode flow-grid      # Rigid grid conveyor -> [lzllm] -> dense tile
  python3 web/tui_demo.py --mode flow-bits      # Bit-width stream: 16-dot BF16 -> [lzllm] -> 12/11-dot
  python3 web/tui_demo.py --mode inline         # Compact Rust-TUI inline dot strip
  python3 web/tui_demo.py --policy eh --mono    # EH v2 (1.43x) in monochrome ANSI
  python3 web/tui_demo.py --once --comp 0.0     # Print one frame and exit
"""

from __future__ import annotations

import argparse
import math
import random
import sys
import time

BRAILLE_BITS = (
    (0x01, 0x08),
    (0x02, 0x10),
    (0x04, 0x20),
    (0x40, 0x80),
)

ANSI_QUANTUM = {
    "reset": "\033[0m",
    "dim": "\033[38;5;67m",
    "frame": "\033[38;5;68m",
    "cyan": "\033[38;5;51m",
    "violet": "\033[38;5;141m",
    "star": "\033[97;1m",
    "empty": "\033[38;5;237m",
}

ANSI_MONO = {
    "reset": "\033[0m",
    "dim": "\033[2m",
    "frame": "\033[2m",
    "cyan": "\033[0m",
    "violet": "\033[2m",
    "star": "\033[1m",
    "empty": "\033[2m",
}


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def ease(t: float) -> float:
    return 4 * t * t * t if t < 0.5 else 1 - ((-2 * t + 2) ** 3) / 2


def build_grid_roles() -> list[list[tuple[str, float]]]:
    rng = random.Random(314159)
    cols = []
    for _ in range(64):
        col = []
        for _ in range(16):
            v = rng.random()
            role = "escape" if v > 0.945 else "exp" if v > 0.50 else "sm"
            col.append((role, rng.random() * math.tau))
        cols.append(col)
    return cols


def _assemble_flow(
    l_masks: list[int], l_roles: list[int],
    r_masks: list[int], r_roles: list[int],
    top_label: str, bottom_label: str,
    cur_ratio: float, use_eh: bool, t_sec: float, pal: dict,
) -> str:
    side_cols, rows = 30, 18
    pulse_on = math.sin(t_sec * 5.0) > 0
    spark = "*" if pulse_on else "."
    arrow = ">" if pulse_on else "-"
    pol_lbl = "  EH v2   " if use_eh else "  ZN4-RS  "
    ratio_lbl = f" {cur_ratio:.2f}x    "

    center = ["              "] * rows
    center[2] = "  .- CSR --.  "
    center[3] = f" /   {spark} 0%   \\ "
    center[6] = " +----------+ "
    center[7] = " |  lzllm   | "
    center[8] = f"{arrow}|{pol_lbl}|{arrow}"
    center[9] = f"{arrow}|{ratio_lbl}|{arrow}"
    center[10] = " | BITEXACT | "
    center[11] = " +----------+ "

    role_color = ("", pal["frame"], pal["violet"], pal["cyan"], pal["star"])
    rule = "─" * 74
    out = [f"{pal['cyan']}{top_label}{pal['reset']}", f"{pal['dim']}{rule}{pal['reset']}"]
    for r in range(rows):
        left_s = "".join(
            chr(0x2800 + l_masks[r * side_cols + col]) if l_masks[r * side_cols + col] == 0
            else f"{role_color[l_roles[r * side_cols + col]]}{chr(0x2800 + l_masks[r * side_cols + col])}{pal['reset']}"
            for col in range(side_cols)
        )
        right_s = "".join(
            chr(0x2800 + r_masks[r * side_cols + col]) if r_masks[r * side_cols + col] == 0
            else f"{role_color[r_roles[r * side_cols + col]]}{chr(0x2800 + r_masks[r * side_cols + col])}{pal['reset']}"
            for col in range(side_cols)
        )
        c_col = pal["violet"] if r in (2, 3) else pal["star"] if r == 7 else pal["cyan"] if 6 <= r <= 11 else pal["dim"]
        out.append(f"{left_s}{c_col}{center[r]}{pal['reset']}{right_s}")
    out.append(f"{pal['dim']}{rule}{pal['reset']}")
    out.append(f"{pal['dim']}{bottom_label}{pal['reset']}")
    return "\n".join(out)


def render_flow_grid(grid_roles: list[list[tuple[str, float]]], comp: float, t_sec: float, policy: str, pal: dict) -> str:
    side_cols, rows = 30, 18
    side_w, h = side_cols * 2, rows * 4
    use_eh = policy == "eh"
    c = ease(clamp(comp, 0.0, 1.0))

    cur_ratio = lerp(1.0, 1.432 if use_eh else 1.299, c)
    cur_gib = lerp(16.6, 13.1 if use_eh else 14.2, c)
    left_half_h = h * 0.42
    right_half_h = lerp(left_half_h, h * (0.21 if use_eh else 0.26), c)
    mid_y = h * 0.53

    l_masks, l_roles = [0] * (side_cols * rows), [0] * (side_cols * rows)
    r_masks, r_roles = [0] * (side_cols * rows), [0] * (side_cols * rows)

    def plot(masks: list[int], roles: list[int], px: float, py: float, prio: int) -> None:
        x, y = round(px), round(py)
        if 0 <= x < side_w and 0 <= y < h:
            idx = (y >> 2) * side_cols + (x >> 1)
            masks[idx] |= BRAILLE_BITS[y & 3][x & 1]
            if prio > roles[idx]:
                roles[idx] = prio

    for x in range(0, side_w, 2):
        u = x / (side_w - 1)
        funnel = ease((u - 0.72) / 0.28) if u > 0.72 else 0.0
        lh = lerp(left_half_h + 2, right_half_h + 2, funnel)
        plot(l_masks, l_roles, x, mid_y - lh, 1)
        plot(l_masks, l_roles, x, mid_y + lh, 1)
        plot(r_masks, r_roles, x, mid_y - (right_half_h + 2), 1)
        plot(r_masks, r_roles, x, mid_y + (right_half_h + 2), 1)

    col_shift = t_sec * 2.8
    left_pitch = 6.0
    l_frac = col_shift % 1.0
    l_base = int(math.floor(col_shift))

    for ci in range(-1, 12):
        x = (ci + l_frac) * left_pitch
        if x < 0 or x >= side_w:
            continue
        col_data = grid_roles[(l_base - ci) % 64]
        u = x / (side_w - 1)
        funnel = ease((u - 0.72) / 0.28) if u > 0.72 else 0.0
        cur_h = lerp(left_half_h, right_half_h, funnel)
        for r in range(16):
            role, ph = col_data[r]
            y = mid_y + ((r / 15.0) * 2.0 - 1.0) * cur_h
            if role == "escape" and u > 0.65:
                y = lerp(y, 13.0, ease((u - 0.65) / 0.35))
            shimmer = math.sin(t_sec * 2.6 + ph) > 0.72
            prio = 4 if role == "escape" else (4 if shimmer else 3) if role == "sm" else 2
            plot(l_masks, l_roles, x, y, prio)
            if role == "escape":
                plot(l_masks, l_roles, x + 1, y, 4)

    right_pitch = lerp(left_pitch, 2.6 if use_eh else 3.2, c)
    max_cols = int(math.ceil(side_w / right_pitch)) + 2
    for ci in range(-1, max_cols + 1):
        tile_break = (ci // 8) * (c * 1.4)
        x = (ci + l_frac) * right_pitch + tile_break
        if x < 0 or x >= side_w:
            continue
        col_data = grid_roles[(l_base - ci - 11) % 64]
        u = x / (side_w - 1)
        for r in range(16):
            role, _ = col_data[r]
            y = mid_y + ((r / 15.0) * 2.0 - 1.0) * right_half_h
            if role == "escape" and u < 0.28:
                y = lerp(13.0, y, ease(u / 0.28))
            prio = 4 if role == "escape" else 3 if role == "sm" else 2
            plot(r_masks, r_roles, x, y, prio)
            if role == "escape":
                plot(r_masks, r_roles, x + 1, y, 4)

    top_label = f"  BF16 規則行列 (非圧縮 · 16.6 GiB) ──▶  [ lzllm ]  ──▶ 密格子タイル ({cur_gib:.1f} GiB · {cur_ratio:.2f}×)"
    bottom_label = f"  GRID CONVEYOR: 16行×等間隔行列 ──▶ lzllm ({'EH v2' if use_eh else 'ZN4-RS'}) ──▶ 高密度16行タイル · 全ドット保持"
    return _assemble_flow(l_masks, l_roles, r_masks, r_roles, top_label, bottom_label, cur_ratio, use_eh, t_sec, pal)


def render_flow_bits(comp: float, t_sec: float, policy: str, pal: dict) -> str:
    side_cols, rows = 30, 18
    side_w, h = side_cols * 2, rows * 4
    use_eh = policy == "eh"
    c = ease(clamp(comp, 0.0, 1.0))

    cur_ratio = lerp(1.0, 1.432 if use_eh else 1.299, c)
    cur_gib = lerp(16.6, 13.1 if use_eh else 14.2, c)
    l_masks, l_roles = [0] * (side_cols * rows), [0] * (side_cols * rows)
    r_masks, r_roles = [0] * (side_cols * rows), [0] * (side_cols * rows)

    def plot(masks: list[int], roles: list[int], px: float, py: float, prio: int) -> None:
        x, y = round(px), round(py)
        if 0 <= x < side_w and 0 <= y < h:
            idx = (y >> 2) * side_cols + (x >> 1)
            masks[idx] |= BRAILLE_BITS[y & 3][x & 1]
            if prio > roles[idx]:
                roles[idx] = prio

    lane_count, top_y, lane_step = 11, 18.0, 4.6
    for x in range(0, side_w, 3):
        plot(l_masks, l_roles, x, top_y - 4, 1)
        plot(l_masks, l_roles, x, top_y + (lane_count - 1) * lane_step + 4, 1)
        plot(r_masks, r_roles, x, top_y - 4, 1)
        plot(r_masks, r_roles, x, top_y + (lane_count - 1) * lane_step + 4, 1)

    shift_units = t_sec * 1.15
    left_bits, left_stride = 16, 19
    exp_right = round(lerp(8, 3 if use_eh else 4, c))
    right_bits = 1 + exp_right + 7
    right_stride = right_bits + 2

    for lane in range(lane_count):
        y = top_y + lane * lane_step
        w_shift = shift_units + (lane % 3) * 0.16
        base = int(math.floor(w_shift))
        frac = w_shift % 1.0

        for wi in range(-1, 5):
            sx = (wi + frac) * left_stride
            is_esc = (((base - wi) * 7 + lane * 13) & 31) == 0
            for b in range(left_bits):
                x = sx + b
                if 0 <= x < side_w:
                    prio = 4 if b == 0 else 2 if b <= 8 else 3
                    plot(l_masks, l_roles, x, y, prio)
                    if b == 0 or (is_esc and b <= 8):
                        plot(l_masks, l_roles, x, y - 1, 4)
            if is_esc and side_w - 22 < sx < side_w:
                eu = ease((sx - (side_w - 22)) / 22.0)
                plot(l_masks, l_roles, sx + 4, lerp(y, 12.0, eu), 4)
                plot(l_masks, l_roles, sx + 5, lerp(y, 12.0, eu), 4)

        for wi in range(-1, 6):
            sx = (wi + frac) * right_stride
            is_esc = (((base - wi - 3) * 7 + lane * 13) & 31) == 0
            for b in range(right_bits):
                x = sx + b
                if 0 <= x < side_w:
                    prio = 4 if b == 0 else 2 if b <= exp_right else 3
                    plot(r_masks, r_roles, x, y, prio)
                    if b == 0:
                        plot(r_masks, r_roles, x, y - 1, 4)
            if is_esc and 0 <= sx < 20:
                eu = ease(sx / 20.0)
                plot(r_masks, r_roles, sx + 2, lerp(12.0, y, eu), 4)
                plot(r_masks, r_roles, sx + 3, lerp(12.0, y, eu), 4)

    top_label = f"  16-DOT BF16 [白1+紫8+青7]   ──▶  [ lzllm ]  ──▶ {right_bits}-DOT [白1+紫{exp_right}+青7] ({cur_gib:.1f} GiB)"
    bottom_label = f"  BIT-WIDTH STREAM: 紫(指数8b→{exp_right}b)だけ収縮 · 青(仮数7b)完全不変 · 外れ値はCSR無欠損"
    return _assemble_flow(l_masks, l_roles, r_masks, r_roles, top_label, bottom_label, cur_ratio, use_eh, t_sec, pal)


def build_braille_dots(b_w: int, b_h: int) -> list[dict]:
    rng = random.Random(202612)
    dots = []
    # 32 x 16 = 512 exact integer lattice dots (strictly aligned uncompressed & compressed)
    gx, gy = 32, 16
    for iy in range(gy):
        for ix in range(gx):
            u = ix / (gx - 1)
            v = iy / (gy - 1)
            ex = 10 + ix * 4
            ey = 6 + iy * 4
            gap_x = 4 if ix >= 16 else 0
            gap_y = 2 if iy >= 8 else 0
            cx_zn4 = 38 + ix * 2 + gap_x
            cy_zn4 = 12 + iy * 3 + gap_y
            cx_eh = 41 + ix * 2
            cy_eh = 21 + iy * 2
            r = rng.random()
            role = "escape" if r > 0.945 else "exp" if r > 0.52 else "sm"
            dots.append({
                "ex": ex, "ey": ey,
                "cx_zn4": cx_zn4, "cy_zn4": cy_zn4,
                "cx_eh": cx_eh, "cy_eh": cy_eh,
                "role": role,
                "delay": u * 0.28 + abs(v - 0.5) * 0.14,
                "phase": rng.random() * math.tau,
            })
    return dots


def render_braille(dots: list[dict], comp: float, scan: float, t_sec: float, policy: str, pal: dict) -> str:
    cols, rows = 72, 18
    b_w, b_h = cols * 2, rows * 4
    masks = [0] * (cols * rows)
    roles = [0] * (cols * rows)

    def set_px(px: float, py: float, prio: int) -> None:
        x, y = round(px), round(py)
        if 0 <= x < b_w and 0 <= y < b_h:
            idx = (y >> 2) * cols + (x >> 1)
            masks[idx] |= BRAILLE_BITS[y & 3][x & 1]
            if prio > roles[idx]:
                roles[idx] = prio

    c = ease(clamp(comp, 0.0, 1.0))
    use_eh = policy == "eh"
    bx0 = round(lerp(6, 37 if use_eh else 34, c))
    bx1 = round(lerp(138, 107 if use_eh else 108, c))
    by0 = round(lerp(3, 18 if use_eh else 9, c))
    by1 = round(lerp(69, 54 if use_eh else 62, c))

    for x in range(bx0, bx1 + 1, 2):
        set_px(x, by0, 1)
        set_px(x, by1, 1)
    for y in range(by0, by1 + 1, 2):
        set_px(bx0, y, 1)
        set_px(bx1, y, 1)

    for d in dots:
        loc = ease(clamp((comp - d["delay"] * 0.35) / 0.65, 0.0, 1.0))
        tx = d["cx_eh"] if use_eh else d["cx_zn4"]
        ty = d["cy_eh"] if use_eh else d["cy_zn4"]
        arc = math.sin(loc * math.pi)
        x = lerp(d["ex"], tx, loc)
        y = lerp(d["ey"], ty, loc) - (arc * 5.0 if d["role"] == "escape" else 0.0)
        shimmer = math.sin(t_sec * 2.4 + d["phase"]) > 0.84
        prio = 4 if d["role"] == "escape" else (4 if shimmer else 3) if d["role"] == "sm" else 2
        if scan >= 0 and abs(x - (bx0 + scan * (bx1 - bx0))) < 5.0:
            prio = 4
        set_px(x, y, prio)
        if d["role"] == "escape" and 0.05 < loc < 0.95:
            set_px(x + 1, y, 4)

    role_color = ("", pal["frame"], pal["violet"], pal["cyan"], pal["star"])
    cur_gib = lerp(16.6, 13.1 if use_eh else 14.2, c)
    ratio = lerp(1.0, 1.432 if use_eh else 1.299, c)
    filled = round(c * 20)
    bar = "━" * filled + "─" * (20 - filled)
    tag = "VRAM FUSED GEMV         " if scan >= 0 else ("EH v2 FOLDING           " if use_eh else "ZN4-RS FOLDING          ") if c > 0.05 else "FULL BF16 MATRIX (32×16)"

    rule = "─" * 72
    out = [
        f"{pal['cyan']}▸ lzllm :: 2D BRAILLE QUANTUM MATRIX [{'EH v2' if use_eh else 'ZN4-RS'}]   {tag}{pal['reset']}",
        f"{pal['dim']}{rule}{pal['reset']}",
    ]
    for r in range(rows):
        line = []
        for col in range(cols):
            idx = r * cols + col
            m = masks[idx]
            ch = chr(0x2800 + m)
            line.append(ch if m == 0 else f"{role_color[roles[idx]]}{ch}{pal['reset']}")
        out.append("".join(line))
    out.append(f"{pal['dim']}{rule}{pal['reset']}")
    out.append(f"{pal['dim']}  DOTS 512/512 · {cur_gib:4.1f} GiB ({ratio:.2f}×) · [{bar}] · Δ=0.000000{pal['reset']}")
    return "\n".join(out)


def render_glyph(comp: float, scan: float, t_sec: float, policy: str, pal: dict) -> str:
    rng = random.Random(7711)
    c = ease(clamp(comp, 0.0, 1.0))
    use_eh = policy == "eh"
    total_w = 48
    active_w = round(lerp(total_w, 32 if use_eh else 36, c))
    scan_col = round(scan * active_w) if scan >= 0 else -1

    rule = "─" * 70
    out = [
        f"{pal['cyan']}▸ lzllm :: 2D GLYPH TILE MATRIX (layout: t16)   {'EH v2' if use_eh else 'ZN4-RS'}{pal['reset']}",
        f"{pal['dim']}{rule}{pal['reset']}",
    ]
    for r in range(16):
        row_roles = []
        for _ in range(total_w):
            v = rng.random()
            row_roles.append(("escape" if v > 0.94 else "exp" if v > 0.5 else "sm", rng.random() * math.tau))
        parts = [f"{pal['dim']}r{r:02d} │ {pal['reset']}"]
        for x in range(total_w):
            if x < active_w:
                role, ph = row_roles[min(47, int((x / active_w) * 48))]
                pulse = math.sin(t_sec * 3.0 + ph) > 0.35
                if scan_col >= 0 and abs(x - scan_col) <= 1:
                    ch, col = "✦", pal["star"]
                elif role == "escape":
                    ch, col = ("✦" if c > 0.5 else "◈"), pal["star"]
                elif role == "exp":
                    ch, col = ("◉" if c > 0.55 else ("•" if pulse else "∘")), pal["violet"]
                else:
                    ch, col = ("●" if c > 0.55 else ("•" if pulse else "·")), pal["cyan"]
                parts.append(f"{col}{ch}{pal['reset']}")
            else:
                ch = "▏" if (x == active_w and c > 0.15) else "·"
                col = pal["cyan"] if (x == active_w and c > 0.15) else pal["empty"]
                parts.append(f"{col}{ch}{pal['reset']}")
        saved = round(((total_w - active_w) / total_w) * 100)
        parts.append(f"{pal['dim']} │ {f'-{saved:2d}% VRAM' if saved else ' FULL  '}{pal['reset']}")
        out.append("".join(parts))
    out.append(f"{pal['dim']}{rule}{pal['reset']}")
    out.append(f"{pal['dim']}  ●/• sm(8b)  ◉/∘ exp  ✦ CSR escape  · freed VRAM · Δ=0.000000{pal['reset']}")
    return "\n".join(out)


def render_inline(comp: float, t_sec: float, policy: str, pal: dict) -> str:
    c = ease(clamp(comp, 0.0, 1.0))
    use_eh = policy == "eh"
    cols, rows = 64, 4
    w, h = cols * 2, rows * 4
    masks = [0] * (cols * rows)
    roles = [0] * (cols * rows)

    def plot(px: float, py: float, prio: int) -> None:
        ix, iy = round(px), round(py)
        if 0 <= ix < w and 0 <= iy < h:
            idx = (iy >> 2) * cols + (ix >> 1)
            masks[idx] |= BRAILLE_BITS[iy & 3][ix & 1]
            if prio > roles[idx]:
                roles[idx] = prio

    active_w = lerp(w - 4, w * (0.62 if use_eh else 0.72), c)
    for i in range(160):
        u = i / 159
        x = 2 + u * active_w
        wave = math.sin(u * 14 + t_sec * 2.8) * (h * 0.34) * (1 - c * 0.35)
        prio = 4 if i % 17 == 0 else 3 if i % 2 == 0 else 2
        plot(x, h * 0.5 + wave, prio)
        if c > 0.45:
            plot(x, h * 0.5 - wave * 0.55, 2 if prio == 3 else 3)

    role_color = ("", pal["frame"], pal["violet"], pal["cyan"], pal["star"])
    cur_gib = lerp(16.6, 13.1 if use_eh else 14.2, c)
    ratio = lerp(1.0, 1.432 if use_eh else 1.299, c)
    done_w = round(c * 28)
    bar = "━" * done_w + "─" * (28 - done_w)

    lines = [
        f"{pal['cyan']}>{pal['reset']} /compress Qwen--Qwen3-8B {pal['violet']}{'capacity' if use_eh else 'speed'}{pal['reset']}",
        f"{pal['dim']}  [BF16 quantum field -> {'EH v2 32-lane Huffman' if use_eh else 'ZN4-RS 16x256 tiled'} · bit-exact lossless]{pal['reset']}",
    ]
    for r in range(rows):
        row = ["  "]
        for col in range(cols):
            idx = r * cols + col
            m = masks[idx]
            row.append(" " if m == 0 else f"{role_color[roles[idx]]}{chr(0x2800 + m)}{pal['reset']}")
        lines.append("".join(row))
    lines.append(f"  {pal['cyan']}{bar}{pal['reset']}  {pal['star']}{round(c*100):3d}%{pal['reset']}  {cur_gib:.2f} / 16.60 GiB  {pal['violet']}{ratio:.3f}×{pal['reset']}  {pal['star']}Δ=0.000000{pal['reset']}")
    lines.append(f"{pal['dim']}Qwen--Qwen3-8B-{'capacity' if use_eh else 'speed'} │ ctx 8192 │ cuda:0 │ bit-exact BF16 │ {pal['cyan']}{'17.0' if use_eh else '57.9'} tok/s{pal['reset']}")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description="lzllm TUI 2D quantum-dot visualizer")
    ap.add_argument("--mode", choices=("braille", "glyph", "flow-grid", "flow-bits", "inline"), default="braille")
    ap.add_argument("--policy", choices=("zn4", "eh"), default="zn4")
    ap.add_argument("--mono", action="store_true", help="Use monochrome terminal ANSI")
    ap.add_argument("--once", action="store_true", help="Render a single frame and exit")
    ap.add_argument("--comp", type=float, default=1.0, help="Compression ratio (0..1) for --once")
    args = ap.parse_args()

    pal = ANSI_MONO if args.mono else ANSI_QUANTUM
    dots = build_braille_dots(144, 72)
    grid_roles = build_grid_roles()

    def frame(comp: float, scan: float, t_sec: float) -> str:
        if args.mode == "flow-grid":
            return render_flow_grid(grid_roles, 1.0 if not args.once else comp, t_sec, args.policy, pal)
        if args.mode == "flow-bits":
            return render_flow_bits(1.0 if not args.once else comp, t_sec, args.policy, pal)
        if args.mode == "braille":
            return render_braille(dots, comp, scan, t_sec, args.policy, pal)
        if args.mode == "glyph":
            return render_glyph(comp, scan, t_sec, args.policy, pal)
        return render_inline(comp, t_sec, args.policy, pal)

    if args.once:
        print(frame(clamp(args.comp, 0.0, 1.0), 0.55 if args.comp > 0.85 else -1.0, 1.2))
        return

    sys.stdout.write("\033[?25l\033[2J")
    t0 = time.monotonic()
    try:
        while True:
            t_sec = time.monotonic() - t0
            p = (t_sec / 11.0) % 1.0
            if p < 0.18:
                comp, scan = 0.0, -1.0
            elif p < 0.44:
                comp, scan = (p - 0.18) / 0.26, -1.0
            elif p < 0.74:
                comp, scan = 1.0, ((p - 0.44) / 0.30 * 2.0) % 1.15 - 0.08
            elif p < 0.90:
                comp, scan = 1.0 - (p - 0.74) / 0.16, -1.0
            else:
                comp, scan = 0.0, -1.0
            sys.stdout.write("\033[H" + frame(comp, scan, t_sec) + "\n\033[2mCtrl+C で終了\033[0m")
            sys.stdout.flush()
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        sys.stdout.write("\033[?25h\033[0m\n")


if __name__ == "__main__":
    main()
