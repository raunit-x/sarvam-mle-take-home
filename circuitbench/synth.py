"""Synthetic training data: random circuits drawn in a handwritten style.

A circuit is laid out on a grid. Each grid edge is empty, a wire, or a component. The
picture and the netlist both come from that one layout, so the label cannot disagree with
the drawing, including when the drawing has a mistake in it.

    make(seed) -> Sample(image, netlist text, info)

Same seed, same sample. The benchmark photos are never used here, and `is_benchmark_copy`
lets a caller drop any random circuit that happens to equal a benchmark one.
"""

from __future__ import annotations

import io
import random
from dataclasses import dataclass, field
from functools import lru_cache
from math import cos, hypot, pi, sin
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

from . import sketch
from .erc import check
from .netlist import Netlist, parse_netlist
from .score import score

FONTS = Path(__file__).resolve().parents[1] / "assets" / "fonts"
# Fonts that have an ohm sign, and which of the two Unicode characters they use for it.
OHM = {"Kalam-Regular.ttf": "\u2126", "PatrickHand-Regular.ttf": "\u03a9", "ReenieBeanie.ttf": "\u03a9"}
MISTAKES = ("no_ground", "missing_value", "shorted_part", "broken_wire", "dangling", "parallel_sources")
LOOKS = ("classic", "notebook")
E12 = ["1", "1.2", "1.5", "1.8", "2.2", "2.7", "3.3", "3.9", "4.7", "5.6", "6.8", "8.2"]

Point = tuple[int, int]  # row, column


@dataclass
class Edge:
    a: Point
    b: Point
    what: str  # "wire", "gap" (a broken wire) or a component kind
    value: str = ""  # netlist form, e.g. 4.7k
    text: str = ""  # as drawn, e.g. 4.7 kΩ
    flip: bool = False  # polar parts: the first terminal is at b instead of a
    name: str = ""

    @property
    def is_part(self) -> bool:
        return self.what in "RCLVID"


@dataclass
class Layout:
    rows: int
    cols: int
    edges: list[Edge]
    grounds: list[Point] = field(default_factory=list)
    crossings: set[Point] = field(default_factory=set)  # wires cross here without joining


@dataclass
class Sample:
    image: Image.Image
    netlist: str
    info: dict


# ---- circuits ---------------------------------------------------------------

def _value(rng: random.Random, kind: str, units: bool, ohm: str) -> tuple[str, str]:
    """(netlist form, drawn form)."""
    base = rng.choice(E12)
    num = f"{float(base) * rng.choice([1, 1, 10, 10, 100]):g}"
    if rng.random() < 0.15:
        num = str(rng.randint(1, 99))
    if kind == "V":
        num = rng.choice(["1.5", "2", "3", "3.3", "4.5", "5", "6", "8", "9", "10", "12", "15", "18", "20", "24", "30"])
        suffix = "m" if rng.random() < 0.04 else ""
    else:
        suffix = {
            "R": rng.choices(["", "k", "Meg"], [25, 65, 10])[0],
            "C": rng.choices(["p", "n", "u"], [2, 5, 5])[0],
            "L": rng.choices(["u", "m"], [1, 3])[0],
            "I": rng.choices(["", "m", "u"], [2, 7, 1])[0],
        }[kind]
    drawn = {"Meg": rng.choice(["M", "M", "Meg"]), "k": rng.choice(["k", "K"]), "u": rng.choice(["µ", "µ", "u"])}.get(suffix, suffix)
    unit = {"R": ohm, "C": "F", "L": "H", "V": "V", "I": "A"}[kind] if units or kind == "V" else ""
    if kind == "I" and not suffix:
        unit = "A"
    return num + suffix, num + (" " if rng.random() < 0.12 else "") + drawn + unit


def _random_layout(rng: random.Random, size: int) -> Layout:
    """`size` 1 to 4: roughly how many columns of parts."""
    cols = size + 1
    style = rng.choices(["ladder", "bypass", "mesh"], [60, 20, 20] if size > 1 else [100, 0, 0])[0]
    rows = 2 if style == "ladder" else 3
    top = rows - 2  # row of the main upper rail
    part = lambda: rng.choices("RCLDIV", [52, 19, 9, 10, 4, 6])[0]
    edges = []
    add = lambda a, b, what: edges.append(Edge(a, b, what))

    for c in range(cols - 1):
        add((top, c), (top, c + 1), part() if rng.random() < 0.62 else "wire")
        add((rows - 1, c), (rows - 1, c + 1), part() if rng.random() < 0.07 else "wire")
    for c in range(cols):
        last = c in (0, cols - 1)
        what = rng.choices(["V", "I"], [88, 12])[0] if c == 0 else part()
        if c == 0 and rng.random() < 0.08:
            what = "wire"
        if last or rng.random() < 0.85:
            add((top, c), (rows - 1, c), what)
    if style == "bypass":
        i = rng.randrange(cols - 1)
        j = rng.randint(i + 1, cols - 1)
        add((0, i), (1, i), "wire")
        add((0, j), (1, j), "wire")
        k = rng.randrange(i, j)
        for c in range(i, j):
            add((0, c), (0, c + 1), part() if c == k else "wire")
    if style == "mesh":
        for c in range(cols - 1):
            if rng.random() < 0.75:
                add((0, c), (0, c + 1), part() if rng.random() < 0.6 else "wire")
        for c in range(cols):
            if rng.random() < 0.6:
                add((0, c), (1, c), part() if rng.random() < 0.65 else "wire")

    if rng.random() < 0.3:  # draw the source on the right instead of the left
        for e in edges:
            e.a, e.b = (e.a[0], cols - 1 - e.a[1]), (e.b[0], cols - 1 - e.b[1])
            if e.a[0] == e.b[0]:
                e.a, e.b = e.b, e.a
    lay = Layout(rows, cols, edges)
    _drop_bare_loops(lay)
    _prune(lay)
    if style == "mesh" and rng.random() < 0.5:
        spots = [p for p in {e.a for e in lay.edges} if p[0] == 1 and len(_at(lay, p)) == 4]
        if spots:
            lay.crossings.add(rng.choice(sorted(spots)))
    return lay


def _at(lay: Layout, p: Point) -> list[Edge]:
    return [e for e in lay.edges if p in (e.a, e.b)]


def _prune(lay: Layout) -> None:
    """Drop anything left hanging by one end."""
    while True:
        loose = [e for e in lay.edges if len(_at(lay, e.a)) == 1 or len(_at(lay, e.b)) == 1]
        if not loose:
            return
        lay.edges = [e for e in lay.edges if e not in loose]


def _drop_bare_loops(lay: Layout) -> None:
    """Remove wires whose two ends are already joined by other wires."""
    parent: dict = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            x = parent[x]
        return x

    keep = []
    for e in lay.edges:
        if e.what == "wire":
            if find(e.a) == find(e.b):
                continue
            parent[find(e.a)] = find(e.b)
        keep.append(e)
    lay.edges = keep


def _nets(lay: Layout):
    """Function (point, edge) -> net, from what is joined on the page."""
    parent: dict = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            x = parent[x]
        return x

    def key(p: Point, e: Edge | None):
        if p in lay.crossings and e is not None:
            return (p, "h" if e.a[0] == e.b[0] else "v")
        return (p, "")

    for e in lay.edges:
        x, y = key(e.a, e), key(e.b, e)
        find(x), find(y)
        if e.what == "wire":
            parent[find(x)] = find(y)
    for g in lay.grounds:
        parent[find((g, ""))] = find("gnd")
    return lambda p, e=None: find(key(p, e)), find


def to_netlist(lay: Layout) -> str:
    net, find = _nets(lay)
    names = {find("gnd"): "0"} if lay.grounds else {}
    count: dict[str, int] = {}
    lines = []
    parts = [e for e in lay.edges if e.is_part]
    # Reading order: left to right, then top to bottom.
    for e in sorted(parts, key=lambda e: (e.a[1] + e.b[1], e.a[0] + e.b[0])):
        count[e.what] = count.get(e.what, 0) + 1
        e.name = f"{e.what}{count[e.what]}"
        ends = [net(e.a, e), net(e.b, e)]
        if e.flip:
            ends.reverse()
        for n in ends:
            names.setdefault(n, str(len(names) + (0 if lay.grounds else 1)))
        lines.append(" ".join([e.name, *(names[n] for n in ends), *([e.value] if e.what != "D" else [])]))
    return "\n".join(lines)


def _fill_values(lay: Layout, rng: random.Random, ohm: str) -> None:
    units = rng.random() < 0.6
    for e in lay.edges:
        if e.is_part:
            e.flip = rng.random() < (0.15 if e.what == "V" else 0.5) and e.what in "VID"
            if e.what != "D":
                e.value, e.text = _value(rng, e.what, units, ohm)


def _finish(lay: Layout, rng: random.Random, ohm: str) -> None:
    _fill_values(lay, rng, ohm)
    bottom = lay.rows - 1
    spots = sorted({p for e in lay.edges for p in (e.a, e.b) if p[0] == bottom})
    rail = [e for e in lay.edges if e.a[0] == e.b[0] == bottom]
    if rail and all(e.what == "wire" for e in rail) and rng.random() < 0.15:
        # No return wire: every branch gets its own ground symbol.
        lay.edges = [e for e in lay.edges if e not in rail]
        lay.grounds = [p for p in spots if _at(lay, p)]
        return
    net, _ = _nets(lay)
    first = rng.choice([spots[0], spots[0], rng.choice(spots)])
    lay.grounds = [first] + [p for p in spots if p != first and net(p) == net(first) and rng.random() < 0.12]


def _bridge(rng: random.Random, ohm: str) -> Layout:
    """Four parts in a diamond: a diode rectifier, or a resistor bridge with a part across it."""
    diodes = rng.random() < 0.5
    top, left, right, low = (0, 2), (1, 1), (1, 3), (2, 2)
    edges = [Edge((0, 0), (2, 0), "V" if diodes or rng.random() < 0.85 else "I"),
             Edge((0, 0), (0, 2), "R" if rng.random() < 0.5 else "wire"), Edge((2, 0), (2, 2), "wire")]
    if diodes:
        edges += [Edge(top, right, "D"), Edge(low, right, "D"), Edge(left, top, "D"), Edge(left, low, "D")]
        lay = Layout(3, rng.choice([5, 5, 6]), edges)
        grounds = [left]
        for c in range(4, lay.cols):
            edges.append(Edge((1, c - 1), (1, c), "wire" if c == 4 else rng.choice("RRL")))
            edges.append(Edge((1, c), (2, c), rng.choice("CR") if c < lay.cols - 1 else "R"))
            grounds.append((2, c))
    else:
        edges += [Edge(top, left, "R"), Edge(top, right, "R"), Edge(left, low, "R"), Edge(right, low, rng.choice("RRRC")),
                  Edge(left, right, rng.choice("RRRCD"))]
        lay, grounds = Layout(3, 4, edges), [rng.choice([(2, 0), low])]
    _fill_values(lay, rng, ohm)
    for e in edges:
        if e.what == "D" and diodes:
            e.flip = False
    if diodes and rng.random() < 0.25:  # one diode the wrong way round, as drawn
        rng.choice([e for e in edges if e.what == "D"]).flip = True
    lay.grounds = grounds
    return lay


def _round_values(lay: Layout, rng: random.Random) -> None:
    """Hand-drawn exercises use round numbers more often than real part values: 1k, 2k, 100n."""
    for e in lay.edges:
        number = e.value.rstrip("pnumkMeg")
        if e.is_part and e.what not in "VD" and rng.random() < 0.45:
            new = rng.choice(["1", "1", "2", "3", "5", "10", "10", "20", "30", "50", "100", "100", "0.1" if e.what in "CR" else "1"])
            e.value, e.text = new + e.value[len(number):], new + e.text[len(number):]


def _spoil(lay: Layout, rng: random.Random, kind: str) -> bool:
    """Put one mistake into the drawing. False if this layout has no place for it."""
    parts = [e for e in lay.edges if e.is_part]
    down = [e for e in parts if e.a[0] != e.b[0]]
    wires = [e for e in lay.edges if e.what == "wire"]
    if kind == "no_ground":
        lay.grounds = []
    elif kind == "missing_value":
        options = [e for e in parts if e.what != "D"]
        e = rng.choice(options)
        e.value, e.text = "?", ""
    elif kind == "shorted_part" and len(down) > 2:
        e = rng.choice(down[1:])
        e.what, e.value, e.text = "wire", "", ""
    elif kind == "broken_wire" and wires:
        rng.choice(wires).what = "gap"
    elif kind == "dangling":
        used = {p for e in lay.edges for p in (e.a, e.b)}
        row, col = lay.rows - 2, lay.cols
        if (row, col - 1) not in used:
            return False
        e = Edge((row, col - 1), (row, col), "R")
        e.value, e.text = _value(rng, "R", False, "")
        lay.edges.append(e)
        lay.cols += 1
    elif kind == "parallel_sources" and len(down) > 1:
        e = rng.choice(down)
        e.what = "V"
        e.value, e.text = _value(rng, "V", True, "")
    else:
        return False
    return True


def random_circuit(rng: random.Random, ohm: str, mistake: str | None, size: int | None = None,
                   bridges: float = 0.0, round_values: bool = False) -> tuple[Layout, str]:
    """Keep drawing until the rule checker agrees the circuit is sound, or flawed, as asked."""
    while True:
        bridge = bool(bridges) and size is None and rng.random() < bridges
        lay = _bridge(rng, ohm) if bridge else _random_layout(rng, size or rng.choices([1, 2, 3, 4], [20, 35, 30, 15])[0])
        kinds = [e.what for e in lay.edges if e.is_part]
        if len(kinds) < 2 or len(kinds) > 11 or not {"V", "I"} & set(kinds):
            continue
        if not bridge:
            _finish(lay, rng, ohm)
        if round_values:
            _round_values(lay, rng)
        if mistake and not _spoil(lay, rng, mistake):
            continue
        text = to_netlist(lay)
        rules = {v.rule for v in check(parse_netlist(text))}
        if bool(rules - {"inductor_loop"}) == bool(mistake) and "disconnected_parts" not in rules:
            return lay, text


def is_benchmark_copy(netlist: str, benchmark: list[Netlist]) -> bool:
    nl = parse_netlist(netlist)
    return any(score(nl, b).exact for b in benchmark)


# ---- drawing ----------------------------------------------------------------

@lru_cache(maxsize=64)
def _font(name: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(FONTS / name), size)


class Pen:
    """Draws shaky lines on a mask: 0 is clean paper, 255 is full ink."""

    def __init__(self, size: tuple[int, int], rng: random.Random, width: float, shake: float):
        self.mask = Image.new("L", size, 0)
        self.d = ImageDraw.Draw(self.mask)
        self.rng, self.width, self.shake = rng, width, shake

    def line(self, pts: list[tuple[float, float]], shake: float = 1.0, width: float = 1.0) -> None:
        out = []
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            length = hypot(x1 - x0, y1 - y0)
            n = max(2, int(length / 14))
            amp = self.shake * shake * min(1, length / 60)
            f1, f2 = self.rng.uniform(0.5, 1.5), self.rng.uniform(2, 4)
            p1, p2 = self.rng.uniform(0, 2 * pi), self.rng.uniform(0, 2 * pi)
            nx, ny = (-(y1 - y0) / length, (x1 - x0) / length) if length else (0, 0)
            for i in range(n + 1):
                t = i / n
                off = amp * sin(pi * t) * (sin(2 * pi * f1 * t + p1) + 0.4 * sin(2 * pi * f2 * t + p2))
                out.append((x0 + (x1 - x0) * t + nx * off, y0 + (y1 - y0) * t + ny * off))
        w = max(2, round(self.width * width * self.rng.uniform(0.88, 1.12)))
        self.d.line(out, fill=255, width=w, joint="curve")
        r = w / 2
        for x, y in (out[0], out[-1]):
            self.d.ellipse((x - r, y - r, x + r, y + r), fill=255)

    def blob(self, x: float, y: float, r: float) -> None:
        a, b = r * self.rng.uniform(0.85, 1.2), r * self.rng.uniform(0.85, 1.2)
        self.d.ellipse((x - a, y - b, x + a, y + b), fill=255)


def _symbol(pen: Pen, e: Edge, p, q, s: float, style: dict) -> float:
    """Draw one part between pixel points p and q. Returns how far it sticks out sideways."""
    rng = pen.rng
    length = hypot(q[0] - p[0], q[1] - p[1])
    ux, uy = (q[0] - p[0]) / length, (q[1] - p[1]) / length
    slide = rng.uniform(-0.06, 0.06) * length
    cx, cy = (p[0] + q[0]) / 2 + ux * slide, (p[1] + q[1]) / 2 + uy * slide
    at = lambda u, v: (cx + ux * u - uy * v, cy + uy * u + ux * v)
    j = lambda a: a * rng.uniform(0.88, 1.12)
    sign = -1 if e.flip else 1  # the first terminal is at -sign
    half, out = 30 * s, 18 * s

    if e.what == "R" and style["box"]:
        half, w = j(34 * s), j(12 * s)
        pen.line([at(-half, -w), at(half, -w), at(half, w), at(-half, w), at(-half, -w)], 0.4)
    elif e.what == "R":
        half, n = j(36 * s), rng.choice([5, 6, 7, 8])
        pts = [at(-half, 0)]
        pts += [at(-half + (i + 0.5) * 2 * half / n, (1 if i % 2 else -1) * j(15 * s)) for i in range(n)]
        pen.line(pts + [at(half, 0)], 0.2)
    elif e.what == "L":
        half, n = j(42 * s), rng.choice([3, 4, 5])
        pts = []
        steps = 16 * n
        for i in range(steps + 1):
            t = i / steps
            if style["loops"]:
                a = 2 * pi * n * t
                pts.append(at(-half + 2 * half * t - 9 * s * sin(a), -9 * s * (1 - cos(a))))
            else:
                pts.append(at(-half + 2 * half * t, -15 * s * abs(sin(pi * n * t))))
        pen.line(pts, 0.1)
    elif e.what == "C":
        half, w, out = j(7 * s), j(25 * s), 27 * s
        for side in (-half, half):
            pen.line([at(side, -w), at(side + rng.uniform(-2, 2) * s, w)], 0.6)
    elif e.what == "D":
        half, w = j(15 * s), j(15 * s)
        tri = [at(-half * sign, -w), at(-half * sign, w), at(half * sign, 0)]
        if style["filled"]:
            pen.d.polygon(tri, fill=255)
        pen.line([*tri, tri[0]], 0.3)
        pen.line([at(half * sign, -w), at(half * sign, w)], 0.3)
    elif e.what == "I" or not style["battery"]:
        half = out = j(27 * s)
        a0 = rng.uniform(0, 2 * pi)
        pen.line([at(half * cos(a0 + i * 2 * pi / 28), half * sin(a0 + i * 2 * pi / 28)) for i in range(30)], 0.1)
        if e.what == "I":
            tip = 14 * s * sign
            pen.line([at(-tip, 0), at(tip, 0)], 0.3)
            pen.line([at(tip - 9 * s * sign, -7 * s), at(tip, 0), at(tip - 9 * s * sign, 7 * s)], 0.2)
        else:
            m = 6 * s
            x, y = at(-11 * s * sign, 0)
            pen.line([(x - m, y), (x + m, y)], 0.2, 0.8)
            pen.line([(x, y - m), (x, y + m)], 0.2, 0.8)
            x, y = at(12 * s * sign, 0)
            pen.line([(x - m, y), (x + m, y)], 0.2, 0.8)
    else:  # battery: the long plate is +
        cells = style["cells"]
        gap, long, short = j(11 * s), j(29 * s), j(14 * s)
        half, out = gap * (2 * cells - 1) / 2, 30 * s
        for i in range(2 * cells):
            w = short if i % 2 else long
            pen.line([at(sign * (-half + i * gap), -w), at(sign * (-half + i * gap), w)], 0.4)
        if style["marks"]:
            m, v = 7 * s, style["mark_side"] * 24 * s
            x, y = at(-sign * (half + 15 * s), v)
            pen.line([(x - m, y), (x + m, y)], 0.2, 0.8)
            pen.line([(x, y - m), (x, y + m)], 0.2, 0.8)
            x, y = at(sign * (half + 15 * s), v)
            pen.line([(x - m, y), (x + m, y)], 0.2, 0.8)
    pen.line([p, at(-half, 0)])
    pen.line([at(half, 0), q])
    return out


def _write(pen: Pen, text: str, x: float, y: float, anchor: str, font: str, size: int, taken: list) -> None:
    f = _font(font, size)
    box = pen.d.textbbox((x, y), text, font=f, anchor=anchor)
    pad = 8
    tile = Image.new("L", (int(box[2] - box[0]) + 2 * pad, int(box[3] - box[1]) + 2 * pad), 0)
    ImageDraw.Draw(tile).text((pad - (box[0] - x), pad - (box[1] - y)), text, font=f, anchor=anchor, fill=255,
                              stroke_width=1 if pen.width > 5 else 0, stroke_fill=255)
    tile = tile.rotate(pen.rng.uniform(-5, 5), Image.Resampling.BICUBIC)
    pen.mask.paste(255, (int(box[0]) - pad, int(box[1]) - pad), tile)
    taken.append(box)


def draw(lay: Layout, rng: random.Random, font: str) -> Image.Image:
    """Ink mask of the circuit, before paper and lighting."""
    cell_w, cell_h = rng.uniform(190, 250), rng.uniform(190, 260)
    s = rng.uniform(0.85, 1.15)
    margin = 320  # room for any label; trimmed to the ink at the end
    size = (int(margin * 2 + cell_w * (lay.cols - 1)), int(margin * 2 + cell_h * (lay.rows - 1)))
    pen = Pen(size, rng, rng.uniform(3.2, 6.5), rng.uniform(1.0, 3.2))
    at = {}
    for r in range(lay.rows):
        for c in range(lay.cols):
            at[r, c] = (margin + c * cell_w + rng.uniform(-9, 9), margin + r * cell_h + rng.uniform(-9, 9))
    style = {
        "box": rng.random() < 0.25, "loops": rng.random() < 0.5, "filled": rng.random() < 0.35,
        "battery": rng.random() < 0.5, "cells": rng.choice([1, 1, 1, 2]), "marks": rng.random() < 0.88,
        "mark_side": rng.choice([-1, 1]),
    }
    size_pt = int(rng.uniform(34, 46) * (1.25 if font in ("ReenieBeanie.ttf", "Caveat.ttf") else 1))
    names = rng.random()  # below 0.15: name and value; 0.15 to 0.2: name=value
    side_h, side_v = rng.choice([-1, -1, 1]), rng.choice([-1, 1, 1])
    taken: list = []
    for e in lay.edges:
        p, q = at[e.a], at[e.b]
        if e.what == "wire":
            pen.line([p, q])
            continue
        if e.what == "gap":
            t, g = rng.uniform(0.35, 0.65), rng.uniform(0.09, 0.15)
            mix = lambda k: (p[0] + (q[0] - p[0]) * k, p[1] + (q[1] - p[1]) * k)
            pen.line([p, mix(t - g)])
            pen.line([mix(t + g), q])
            continue
        out = _symbol(pen, e, p, q, s, style)
        text = e.text
        if names < 0.15 or (e.what == "D" and names < 0.4) or (not text and e.what != "D" and rng.random() < 0.5):
            text = f"{e.name} {text}".strip()
        elif names < 0.2 and text:
            text = f"{e.name}={text}"
        if not text:
            continue
        mx, my = (p[0] + q[0]) / 2, (p[1] + q[1]) / 2
        if e.a[0] == e.b[0]:
            _write(pen, text, mx, my + side_h * (out + 8), "mt" if side_h > 0 else "mb", font, size_pt, taken)
        else:
            extra = 12 * s if e.what == "V" and style["battery"] and style["marks"] else 0
            _write(pen, text, mx + side_v * (out + 10 + extra), my, "lm" if side_v > 0 else "rm", font, size_pt, taken)

    dots = rng.random() < 0.88
    for p in at:
        n = len(_at(lay, p)) + (p in lay.grounds)
        if p not in lay.crossings and (n >= 4 or (n == 3 and dots) or (n == 2 and rng.random() < 0.04)):
            pen.blob(*at[p], pen.width * rng.uniform(1.1, 1.8))
    for g in lay.grounds:
        x, y = at[g]
        drop = rng.uniform(18, 48)
        pen.line([(x, y), (x, y + drop)])
        for k, w in enumerate((26, 16, 7)):
            yy = y + drop + k * 10 * s
            pen.line([(x - w * s, yy), (x + w * s, yy + rng.uniform(-2, 2))], 0.4)
    if rng.random() < 0.2:
        spots = [p for p in at if p[0] == lay.rows - 2 and _at(lay, p) and p not in lay.crossings]
        if spots:
            x, y = at[rng.choice(spots)]
            _write(pen, rng.choice(["out", "a", "b", "Vout", "in", "x"]), x + 8, y - 12, "lb", font, size_pt, taken)
    x0, y0, x1, y1 = pen.mask.getbbox()
    pad = rng.randint(25, 90)
    return pen.mask.crop((x0 - pad, y0 - pad, x1 + pad, y1 + pad))


INKS = [(25, 40, 130), (25, 40, 130), (30, 30, 35), (60, 60, 65), (150, 30, 35), (25, 100, 60)]


def photograph(mask: Image.Image, rng: random.Random, long_side: int = 1024) -> Image.Image:
    """Put the ink on paper, then take a believable phone photo of it."""
    nrng = np.random.default_rng(rng.getrandbits(32))
    w0, h0 = mask.size
    w, h = int(w0 * rng.uniform(1.0, 1.5)), int(h0 * rng.uniform(1.0, 1.7))
    ink = Image.new("L", (w, h), 0)
    ink.paste(mask, (rng.randint(0, w - w0), rng.randint(0, h - h0)))
    ink = ink.rotate(rng.gauss(0, 2), Image.Resampling.BICUBIC)

    paper = np.ones((h, w, 3), np.float32) * np.array(
        [rng.uniform(222, 248), rng.uniform(216, 242), rng.uniform(200, 234)], np.float32)
    kind = rng.choices(["lined", "graph", "plain"], [60, 15, 25])[0]
    if kind != "plain":
        gap = rng.uniform(55, 110) if kind == "lined" else rng.uniform(28, 50)
        tone = 1 - rng.uniform(0.15, 0.5) * np.array([1, 0.9, 0.75], np.float32)
        lines = Image.new("L", (w, h), 0)
        d = ImageDraw.Draw(lines)
        tilt = rng.uniform(-0.02, 0.02) * w
        for y in np.arange(rng.uniform(0, gap), h, gap):
            d.line([(0, y), (w, y + tilt)], fill=255, width=2)
        if kind == "graph":
            for x in np.arange(rng.uniform(0, gap), w, gap):
                d.line([(x, 0), (x - tilt * h / w, h)], fill=255, width=2)
        a = np.asarray(lines, np.float32)[..., None] / 255
        paper *= 1 - a * (1 - tone)
    if rng.random() < 0.25:  # writing showing through from the other side
        ghost = np.asarray(ink.transpose(Image.Transpose.FLIP_LEFT_RIGHT).filter(ImageFilter.GaussianBlur(3)), np.float32)
        paper *= 1 - rng.uniform(0.04, 0.12) * ghost[..., None] / 255
    strength = rng.uniform(0.75, 0.97)
    a = strength * np.asarray(ink, np.float32)[..., None] / 255
    img = paper * (1 - a) + np.array(rng.choice(INKS), np.float32) * a

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    angle = rng.uniform(0, 2 * pi)
    ramp = (xx / w - 0.5) * cos(angle) + (yy / h - 0.5) * sin(angle)
    light = rng.uniform(0.6, 1.0) * (1 + rng.uniform(0, 0.5) * ramp)
    if rng.random() < 0.2:
        light *= 1 - rng.uniform(0.1, 0.35) / (1 + np.exp(-(ramp - rng.uniform(-0.3, 0.3)) / 0.03))
    img = img * light[..., None] + nrng.normal(0, rng.uniform(1, 6), (h, w, 1))
    im = Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))

    if rng.random() < 0.6:  # camera not square to the page
        k = 0.07
        src = [(0, 0), (w, 0), (w, h), (0, h)]
        dst = [(x + (1 if x == 0 else -1) * rng.uniform(0, k) * w, y + (1 if y == 0 else -1) * rng.uniform(0, k) * h) for x, y in src]
        rows, rhs = [], []
        for (x, y), (u, v) in zip(dst, src):
            rows += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
            rhs += [u, v]
        coeffs = np.linalg.solve(np.array(rows, float), np.array(rhs, float))
        desk = tuple(rng.randint(20, 110) for _ in range(3))
        im = im.transform((w, h), Image.Transform.PERSPECTIVE, coeffs.tolist(), Image.Resampling.BICUBIC, fillcolor=desk)
    im.thumbnail((long_side, long_side), Image.Resampling.LANCZOS)
    if rng.random() < 0.4:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.2)))
    if rng.random() < 0.1:
        im = im.transpose(rng.choice([Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_270]))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=rng.randint(45, 92))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def make(seed: int, mistake_rate: float = 0.2, size: int | None = None, long_side: int = 1024,
         look: str = "classic") -> Sample:
    """`look`: "classic" (fonts on tinted paper) or "notebook" (see sketch.py, closer to the benchmark)."""
    if look not in LOOKS:
        raise ValueError(f"look must be one of {LOOKS}")
    rng = random.Random(seed)
    if look == "notebook":
        mistake = rng.choice(MISTAKES) if rng.random() < mistake_rate else None
        lay, text = random_circuit(rng, "\u03a9", mistake, size, bridges=0.1, round_values=True)
        return _sample(sketch.photograph(sketch.draw(lay, rng), rng, long_side), seed, mistake, lay, text)
    font = rng.choice(sorted(p.name for p in FONTS.glob("*.ttf")))
    mistake = rng.choice(MISTAKES) if rng.random() < mistake_rate else None
    lay, text = random_circuit(rng, OHM.get(font, ""), mistake, size)
    image = photograph(draw(lay, rng, font), rng, long_side)
    return _sample(image, seed, mistake, lay, text)


def _sample(image: Image.Image, seed: int, mistake: str | None, lay: Layout, text: str) -> Sample:
    return Sample(image, text, {"seed": seed, "mistake": mistake or "none", "parts": len(text.splitlines()),
                                "crossing": bool(lay.crossings)})
