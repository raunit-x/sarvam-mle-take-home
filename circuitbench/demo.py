"""Helpers for synthetic_data.ipynb: make samples step by step and show each step.

`build` follows make(..., look="notebook") exactly, but keeps the steps in between.
"""

from __future__ import annotations

import html
import random
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from IPython.display import HTML
from PIL import Image

from . import sketch
from .erc import check
from .netlist import parse_netlist
from .show import _img, _page
from .synth import MISTAKES, Layout, _nets, random_circuit, to_netlist

COLORS = ["#257de0", "#d9480f", "#2b8a3e", "#9c36b5", "#c92a2a", "#0b7285", "#e67700", "#5f3dc4", "#a61e4d", "#5c940d"]
GROUND = "#495057"


@dataclass
class Steps:
    seed: int
    mistake: str
    layout: Layout
    netlist: str
    drawing: sketch.Sketch
    photo: Image.Image


def build(seed: int, mistake: str = "random", size: int | None = None, long_side: int = 1024) -> Steps:
    """`mistake`: "random" (1 drawing in 5 gets one), "none", or one of MISTAKES. `size`: 1 (small) to 4."""
    if mistake not in ("random", "none", *MISTAKES):
        raise ValueError(f"mistake must be random, none or one of {MISTAKES}")
    rng = random.Random(seed)
    kind = rng.choice(MISTAKES) if rng.random() < 0.2 else None
    if mistake != "random":
        kind = None if mistake == "none" else mistake
    if kind == "shorted_part" and size == 1:
        size = 2  # the smallest circuits have no part to spare for this mistake
    lay, text = random_circuit(rng, "Ω", kind, size, bridges=0.1, round_values=True)
    drawing = sketch.draw(lay, rng)
    return Steps(seed, kind or "none", lay, text, drawing, sketch.photograph(drawing, rng, long_side))


def ink_only(drawing: sketch.Sketch, side: int = 900) -> Image.Image:
    """The pen strokes on plain white, before any paper or camera."""
    x0, y0, x1, y1 = drawing.boxes()
    scale = side / max(x1 - x0, y1 - y0)
    size = (int((x1 - x0) * scale) + 40, int((y1 - y0) * scale) + 40)
    ink = drawing.ink(size, scale, (20 - x0 * scale, 20 - y0 * scale)) * drawing.pen.layers
    page = np.exp(np.minimum(ink, 2.6)[..., None] * np.log(np.array(drawing.pen.tint)))
    return Image.fromarray((page * 255).astype(np.uint8))


# ---- the grid, coloured by net ------------------------------------------------

def net_names(lay: Layout) -> dict:
    """Internal net -> the number it gets in the netlist."""
    lines = {line.split()[0]: line.split() for line in to_netlist(lay).splitlines()}  # also names the parts
    net, _ = _nets(lay)
    names = {}
    for e in lay.edges:
        if e.is_part:
            first, second = lines[e.name][1:3]
            a, b = (second, first) if e.flip else (first, second)
            names[net(e.a, e)], names[net(e.b, e)] = a, b
    return names


def grid(lay: Layout, title: str = "", cell: int = 125) -> str:
    """SVG of a layout: parts as boxes, and everything on the same net in the same colour."""
    names, (net, _) = net_names(lay), _nets(lay)
    color = lambda n: GROUND if n == "0" else COLORS[(int(n) - 1) % len(COLORS)] if n else "#adb5bd"
    at = lambda p: (60 + p[1] * cell, 45 + p[0] * cell * 0.85)
    name = lambda p, e=None: names.get(net(p, e))
    out = []
    for r in range(lay.rows):
        for c in range(lay.cols):
            x, y = at((r, c))
            out.append(f'<circle cx="{x}" cy="{y}" r="2.5" fill="#ced4da"/>')
    labels, dots = [], {}
    for e in lay.edges:
        (x0, y0), (x1, y1) = at(e.a), at(e.b)
        line = lambda t0, t1, col: out.append(
            f'<line x1="{x0 + (x1 - x0) * t0:.0f}" y1="{y0 + (y1 - y0) * t0:.0f}" x2="{x0 + (x1 - x0) * t1:.0f}" '
            f'y2="{y0 + (y1 - y0) * t1:.0f}" stroke="{col}" stroke-width="5" stroke-linecap="round"/>')
        ca, cb = color(name(e.a, e)), color(name(e.b, e))
        if e.what == "wire":
            line(0, 1, ca)
        elif e.what == "gap":
            line(0, 0.36, ca)
            line(0.64, 1, cb)
        else:
            line(0, 0.5, ca)
            line(0.5, 1, cb)
            mx, my = (x0 + x1) / 2, (y0 + y1) / 2
            first = e.b if e.flip else e.a
            fx, fy = at(first)
            d = ((fx - mx) ** 2 + (fy - my) ** 2) ** 0.5
            labels.append(f'<rect x="{mx - 30}" y="{my - 17}" width="60" height="34" rx="5" fill="white" stroke="#191919"/>'
                          f'<text x="{mx}" y="{my - 3}" text-anchor="middle" font-weight="600">{e.name}</text>'
                          f'<text x="{mx}" y="{my + 11}" text-anchor="middle">{html.escape(e.value)}</text>')
            if e.what in "VID":  # which end is written first
                px, py = mx + (fx - mx) / d * 39, my + (fy - my) / d * (26 if abs(fx - mx) < 1 else 39)
                labels.append(f'<text x="{px + (9 if abs(fx - mx) < 1 else 0):.0f}" y="{py + (4 if abs(fx - mx) < 1 else -6):.0f}" text-anchor="middle" font-weight="700">+</text>'
                              if e.what == "V" else f'<circle cx="{px:.0f}" cy="{py:.0f}" r="3.5" fill="#191919"/>')
        for p in (e.a, e.b):
            if p not in lay.crossings:
                dots[p] = name(p, e)
    for g in lay.grounds:
        x, y = at(g)
        out += [f'<line x1="{x}" y1="{y}" x2="{x}" y2="{y + 18}" stroke="{GROUND}" stroke-width="3"/>'] + [
            f'<line x1="{x - w}" y1="{y + 18 + k * 5}" x2="{x + w}" y2="{y + 18 + k * 5}" stroke="{GROUND}" stroke-width="3"/>'
            for k, w in enumerate((13, 8, 3))]
    for p, n in dots.items():
        x, y = at(p)
        labels.append(f'<circle cx="{x}" cy="{y}" r="10" fill="{color(n)}"/>'
                      f'<text x="{x}" y="{y + 4}" text-anchor="middle" fill="white" font-weight="700">{n or ""}</text>')
    w, h = 120 + (lay.cols - 1) * cell, 95 + (lay.rows - 1) * cell * 0.85
    head = f"<b>{html.escape(title)}</b>" if title else ""
    return (f'{head}<svg viewBox="0 0 {w:.0f} {h:.0f}" style="width:100%;max-width:{w:.0f}px;display:block" '
            f'font-family="system-ui,sans-serif" font-size="12" fill="#191919">{"".join(out + labels)}</svg>')


# ---- pages --------------------------------------------------------------------

def _pre(text: str) -> str:
    return f"<pre>{html.escape(text)}</pre>"


def _columns(cells: list[str], least: int = 270) -> str:
    cells = "".join(f'<div class="card">{c}</div>' for c in cells)
    return f'<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax({least}px,1fr));gap:12px">{cells}</div>'


def walk(s: Steps) -> HTML:
    """One sample from grid to photo."""
    return _page(_columns([
        grid(s.layout, "1. Grid") + '<div class="m">Same colour = same net</div>',
        f"<b>2. Netlist, read from the grid</b>{_pre(s.netlist)}",
        f"<b>3. Pen strokes</b>{_img(ink_only(s.drawing))}",
        f"<b>4. Photo</b>{_img(s.photo)}",
    ], 380))


def grids(layouts: dict[str, Layout]) -> HTML:
    """Grids with their netlists, side by side."""
    return _page(_columns([grid(lay, title) + _pre(to_netlist(lay)) for title, lay in layouts.items()], 300))


def cards(samples: list[Steps]) -> HTML:
    """Photo, netlist, and what the rule checker says about it."""
    cells = []
    for s in samples:
        wrong = "" if s.mistake == "none" else f' <span class="bad">{s.mistake}</span>'
        found = "".join(f'<div class="m">check: {html.escape(v.detail)}</div>' for v in check(parse_netlist(s.netlist)) if v.severity == "error")
        cells.append(f"{_img(s.photo)}<b>seed {s.seed}</b>{wrong}{_pre(s.netlist)}{found}")
    return _page(_columns(cells))


def pictures(images: dict[str, Image.Image]) -> HTML:
    return _page(_columns([f'{_img(im)}<div class="m">{html.escape(name)}</div>' for name, im in images.items()], 230))


def save(samples: list[Steps], folder: str | Path) -> Path:
    """One .jpg and one .cir per sample."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for s in samples:
        s.photo.save(folder / f"{s.seed}.jpg", quality=92)
        (folder / f"{s.seed}.cir").write_text(f"* seed: {s.seed}\n* mistake: {s.mistake}\n{s.netlist}\n")
    return folder
