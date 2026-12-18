"""The "notebook" look: synthetic drawings that resemble the benchmark photos more closely.

The colours, pen widths, ruled lines and lighting were set by eye and by measurement against the
10 DEV photos only. The test photos were never used.

    sketch = draw(layout, rng)     # pen strokes, as vectors
    image = photograph(sketch, rng)

Ink is modelled as a thin dark film: paper shows through it, and where two strokes overlap it
gets darker. That is what gives a real pen line its uneven colour.
"""

from __future__ import annotations

import io
import random
from dataclasses import dataclass
from math import cos, hypot, pi, sin

import numpy as np
from PIL import Image, ImageDraw
from scipy.ndimage import gaussian_filter, map_coordinates

from .handwriting import Writer

CANVAS = 1400  # long side while drawing, before the photo is scaled down


@dataclass
class Pen:
    """`tint`: how much red, green and blue light one layer of ink lets through."""

    tint: tuple[float, float, float]
    width: float  # as a share of the distance between ruled lines
    layers: float  # how heavily the ink flows
    grain: float  # how much the paper's texture breaks up the line
    nib: float  # how much the width depends on the direction of the stroke


def pick_pen(rng: random.Random) -> Pen:
    u = rng.uniform
    kind = rng.choices(["felt", "ballpoint", "black", "grey", "pencil", "red", "green", "purple"],
                       [48, 15, 15, 6, 7, 4, 2, 3])[0]
    tint, width, layers, grain, nib = {
        "felt": ((.18, .18, .5), u(.04, .07), u(.95, 1.5), .12, u(.1, .5)),
        "ballpoint": ((.22, .27, .62), u(.03, .048), u(.8, 1.3), .2, u(0, .15)),
        "black": ((.15, .15, .16), u(.032, .065), u(.9, 1.5), .15, u(0, .4)),
        "grey": ((.33, .30, .26), u(.04, .065), u(.9, 1.3), .2, u(0, .4)),
        "pencil": ((.47, .47, .48), u(.032, .06), u(.9, 1.5), .38, u(0, .2)),
        "red": ((.75, .16, .18), u(.032, .06), u(.9, 1.5), .2, u(0, .3)),
        "green": ((.14, .42, .27), u(.032, .06), u(.9, 1.5), .2, u(0, .3)),
        "purple": ((.36, .17, .5), u(.032, .06), u(.9, 1.5), .2, u(0, .3)),
    }[kind]
    return Pen(tuple(min(.85, max(.06, t * u(.8, 1.2))) for t in tint), width, layers, grain, nib)


class Sketch:
    """A drawing as a list of pen strokes: (points, width at each point, ink at each point)."""

    def __init__(self, rng: random.Random, gap: float):
        self.rng, self.gap, self.pen = rng, gap, pick_pen(rng)
        self.width = self.pen.width * gap
        self.nrng = np.random.default_rng(rng.getrandbits(32))
        self.shake = rng.uniform(0.2, 1.0) if rng.random() < 0.75 else rng.uniform(1.0, 2.6)  # most people draw straight
        self.retrace = rng.choice([0, 0.05, 0.15, 0.35])  # how often a line is gone over twice
        self.nib_angle = rng.uniform(-0.4, 0.4)
        self.strokes: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.ruled_from: float | None = None  # height of a ruled line, if the circuit was drawn along them

    def _wander(self, n: int, amount: float) -> np.ndarray:
        """Slow random change along a stroke."""
        knots = self.nrng.normal(0, amount, max(2, n // 9 + 2))
        return np.interp(np.linspace(0, len(knots) - 1, n), np.arange(len(knots)), knots)

    def path(self, pts, width: float = 1.0, ink: float = 1.0) -> None:
        """Ink along the given points, exactly as given."""
        pts = np.asarray(pts, float)
        seg = np.hypot(*np.diff(pts, axis=0).T)
        along = np.concatenate([[0], np.cumsum(seg)])
        if along[-1] < 1e-6:
            return self.dot(*pts[0], self.width * 0.6)
        n = max(3, int(along[-1] / 5))
        at = np.unique(np.concatenate([np.linspace(0, along[-1], n), along]))  # keep the corners sharp
        out = np.column_stack([np.interp(at, along, pts[:, k]) for k in (0, 1)])
        d = np.gradient(out, axis=0)
        across = np.abs(np.sin(np.arctan2(d[:, 1], d[:, 0]) - self.nib_angle))
        w = self.width * width * self.rng.uniform(0.88, 1.12) * (1 - self.pen.nib / 2 + self.pen.nib * across)
        w = w * (1 + self._wander(len(at), 0.07))
        level = ink * self.rng.uniform(0.85, 1.1) * (1 + self._wander(len(at), 0.1))
        self.strokes.append((out, np.maximum(w, 1.2), np.clip(level, 0.35, 1.5)))

    def line(self, pts, shake: float = 1.0, width: float = 1.0) -> None:
        """Straight segments by hand: a slight bow and wobble, sometimes gone over twice."""
        out, rng = [], self.rng
        for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
            length = hypot(x1 - x0, y1 - y0)
            if length < 1e-6:
                continue
            t = np.linspace(0, 1, max(2, int(length / 12)))
            amp = self.shake * shake * min(1, length / 70)
            off = amp * np.sin(pi * t) * (rng.gauss(0, 1.1) + 0.7 * np.sin(2 * pi * rng.uniform(.6, 2.4) * t + rng.uniform(0, 6.3)))
            out.append(np.column_stack([x0 + (x1 - x0) * t - (y1 - y0) / length * off, y0 + (y1 - y0) * t + (x1 - x0) / length * off]))
        if not out:
            return
        self.path(np.vstack(out), width)
        (x0, y0), (x1, y1) = pts[0], pts[-1]
        if len(pts) == 2 and hypot(x1 - x0, y1 - y0) > 40 and rng.random() < self.retrace:
            a, b = sorted((rng.uniform(0, .5), rng.uniform(.5, 1)))
            spread = self.width * 0.6
            p = lambda t: (x0 + (x1 - x0) * t + rng.uniform(-spread, spread), y0 + (y1 - y0) * t + rng.uniform(-spread, spread))
            self.path([p(a), p(b)], width * 0.9, 0.8)

    def dot(self, x: float, y: float, r: float) -> None:
        turn = np.linspace(0, 2 * pi, 7)
        self.path(np.column_stack([x + r * .45 * np.cos(turn), y + r * .45 * np.sin(turn)]), max(1.0, r * 1.15 / self.width), 1.3)

    def boxes(self) -> np.ndarray:
        """x0, y0, x1, y1 of all the ink."""
        every = np.vstack([s[0] for s in self.strokes])
        pad = self.width
        return np.array([*(every.min(0) - pad), *(every.max(0) + pad)])

    def ink(self, size: tuple[int, int], scale: float, shift: tuple[float, float]) -> np.ndarray:
        """Layers of ink at each pixel."""
        out = np.zeros((size[1], size[0]), np.float32)
        for pts, widths, levels in self.strokes:
            p, w = pts * scale + shift, widths * scale
            pad = w.max() + 2
            x0, y0 = np.floor(p.min(0) - pad).astype(int)
            x1, y1 = np.ceil(p.max(0) + pad).astype(int)
            tile = Image.new("L", (2 * (x1 - x0), 2 * (y1 - y0)), 0)  # twice the size, for smooth edges
            d = ImageDraw.Draw(tile)
            q = (p - [x0, y0]) * 2
            fill = np.clip(levels * 160, 1, 255).astype(int)
            for i in range(len(q)):
                r = w[i]
                if i:
                    d.line([*q[i - 1], *q[i]], fill=int(fill[i]), width=max(1, round(2 * r)))
                d.ellipse([q[i][0] - r, q[i][1] - r, q[i][0] + r, q[i][1] + r], fill=int(fill[i]))
            a = np.asarray(tile.reduce(2), np.float32) / 160
            u0, v0, u1, v1 = max(x0, 0), max(y0, 0), min(x1, size[0]), min(y1, size[1])
            if u1 > u0 and v1 > v0:
                out[v0:v1, u0:u1] += a[v0 - y0:v1 - y0, u0 - x0:u1 - x0]
        return out


# ---- text ---------------------------------------------------------------------

def label_strokes(writer: Writer, text: str, height: float):
    """Strokes of a label and its box, tilted a little."""
    strokes, _ = writer.write(text, height)
    a = writer.rng.gauss(0, 0.035)
    turn = np.array([[cos(a), sin(a)], [-sin(a), cos(a)]])
    strokes = [(kind, pts @ turn) for kind, pts in strokes]
    every = np.vstack([p for _, p in strokes])
    return strokes, np.array([*every.min(0), *every.max(0)])


# ---- symbols --------------------------------------------------------------------

def pick_style(rng: random.Random) -> dict:
    return {
        "box": rng.random() < 0.25, "loops": rng.random() < 0.6, "filled": rng.random() < 0.25,
        "battery": rng.random() < 0.55, "cells": rng.choices([1, 2, "dots"], [72, 13, 15])[0],
        "marks": rng.random() < 0.9, "mark_side": rng.choice([-1, 1]),
        "peaks": rng.randint(3, 8), "lean": rng.uniform(0.25, 0.75), "turns": rng.randint(3, 7),
        "dot": rng.choices([0, rng.uniform(1.2, 1.7), rng.uniform(1.7, 2.2)], [12, 50, 38])[0],
        "ground_width": rng.uniform(22, 42), "ground_tilt": rng.gauss(0, 0.05), "ground_stem": rng.uniform(15, 60),
        "ground_bars": rng.choices([3, 4], [92, 8])[0],
    }


def _plus(sk: Sketch, x: float, y: float, m: float) -> None:
    sk.line([(x - m, y), (x + m, y)], 0.2, 0.9)
    sk.line([(x, y - m), (x, y + m)], 0.2, 0.9)


def symbol(sk: Sketch, e, p, q, s: float, style: dict) -> float:
    """Draw one part between points p and q. Returns how far it sticks out sideways."""
    rng = sk.rng
    length = hypot(q[0] - p[0], q[1] - p[1])
    ux, uy = (q[0] - p[0]) / length, (q[1] - p[1]) / length
    slide = rng.uniform(-0.09, 0.09) * length
    cx, cy = (p[0] + q[0]) / 2 + ux * slide, (p[1] + q[1]) / 2 + uy * slide
    at = lambda u, v: (cx + ux * u - uy * v, cy + uy * u + ux * v)
    j = lambda a, by=0.14: a * rng.uniform(1 - by, 1 + by)
    sign = -1 if e.flip else 1  # the first terminal is at -sign
    out = 18 * s

    if e.what == "R" and style["box"]:
        half, w = j(32 * s), j(12 * s)
        c = lambda a, b: at(a * j(half, .05), b * j(w, .1))
        first = c(-1, -1)
        sk.line([first, c(1, -1), c(1, 1), c(-1, 1), first], 0.4)
        out = w + 4 * s
    elif e.what == "R":
        n = max(3, style["peaks"] + rng.choice([-1, 0, 0, 1]))
        half = j((20 + 3.2 * n) * s)
        step, tall = 2 * half / n, j(14 * s)
        pts = [at(-half, 0)]
        for i in range(n):  # up, then down: one tooth, usually leaning to one side
            pts.append(at(-half + (i + style["lean"] * .5 + rng.uniform(-.05, .05)) * step, -j(tall)))
            pts.append(at(-half + (i + .5 + style["lean"] * .5 + rng.uniform(-.05, .05)) * step, j(tall)))
        sk.path(pts + [at(half, 0)])
        out = tall + 5 * s
    elif e.what == "L":
        n = max(3, style["turns"] + rng.choice([-1, 0, 1]))
        half, r = j((18 + 5 * n) * s), j(12 * s)
        pts = []
        for t in np.linspace(0, 1, 14 * n + 1):
            if style["loops"]:
                a = 2 * pi * n * t
                pts.append(at(-half + 2 * half * t - r * .75 * sin(a), r * (cos(a) - .55) * (1 + .1 * sin(5 * t))))
            else:
                pts.append(at(-half + 2 * half * t, -1.3 * r * abs(sin(pi * n * t))))
        sk.path(pts)
        pts = [pts[0], pts[-1]]
        sk.line([at(-half, 0), pts[0]]) if style["loops"] else None
        sk.line([pts[1], at(half, 0)]) if style["loops"] else None
        out = 18 * s
    elif e.what == "C":
        half, w = j(6.5 * s), j(24 * s)
        for side in (-half, half):
            mid, tilt = rng.uniform(-3, 3) * s, rng.gauss(0, 1.2) * s
            sk.line([at(side - tilt, mid - w), at(side + tilt, mid + w)], 0.5)
        out = w + 2 * s
    elif e.what == "D":
        half, w = j(14 * s), j(14 * s)
        a, b, tip = at(-half * sign, -w), at(-half * sign, w), at(half * sign, 0)
        if style["filled"]:
            for k in np.linspace(0, 1, max(4, int(2 * w / sk.width * 1.6))):
                sk.path([(a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k), tip])
        sk.line([a, b, tip, a], 0.4)
        bar = j(w, .2)
        sk.line([at(half * sign, -bar), at(half * sign, bar)], 0.4)
    elif e.what == "I" or not style["battery"]:
        half = out = j(25 * s)
        a0, squash = rng.uniform(0, 2 * pi), rng.uniform(0.88, 1.12)
        turn = np.linspace(0, 2 * pi * rng.uniform(1.0, 1.06), 34)
        sk.path([at(half * (1 + .05 * sin(a + a0)) * cos(a + a0), half * squash * sin(a + a0)) for a in turn])
        if e.what == "I":
            tip, head = 13 * s * sign, j(8 * s)
            sk.line([at(-tip, 0), at(tip, 0)], 0.3)
            sk.line([at(tip - head * sign, -head * .8), at(tip, 0), at(tip - head * sign, head * .8)], 0.2)
        else:
            m, away = j(6 * s), rng.uniform(7, 12) * s
            x, y = at(-away * sign, 0)
            _plus(sk, x, y, m)
            x, y = at(away * sign, 0)
            sk.line([(x - m, y), (x + m, y)], 0.2, 0.9)
    else:  # battery: the long plate is +
        cells = style["cells"]
        gap, long, short = j(10 * s), j(27 * s), j(13 * s)
        if cells == "dots":  # + plate pair, dots, then another pair
            spots = [(-3.2, long), (-2.2, short), (2.2, long), (3.2, short)]
            for k in (-1, 0, 1):
                sk.dot(*at(k * gap * .9, rng.uniform(-1, 1) * s), sk.width * .8)
            half = 3.2 * gap
        else:
            half = gap * (2 * cells - 1) / 2
            spots = [(-half / gap + i, short if i % 2 else long) for i in range(2 * cells)]
        for u, w in spots:
            tilt = rng.gauss(0, 1) * s
            sk.line([at(sign * u * gap - tilt, -w), at(sign * u * gap + tilt, w)], 0.5, rng.uniform(1, 1.25) if w == short else 1)
        out = 29 * s
        if style["marks"] or cells == "dots":
            m, v = j(6 * s), style["mark_side"] * rng.uniform(19, 27) * s
            x, y = at(-sign * (half + rng.uniform(12, 19) * s), v)
            _plus(sk, x, y, m)
            x, y = at(sign * (half + rng.uniform(12, 19) * s), v)
            sk.line([(x - m, y), (x + m, y)], 0.2)
    sk.line([p, at(-half, 0)])
    sk.line([at(half, 0), q])
    return out


def ground(sk: Sketch, x: float, y: float, s: float, style: dict, aside: int = 0) -> None:
    """`aside`: first go that way (-1 left, 1 right), then down."""
    rng = sk.rng
    drop = style["ground_stem"] * rng.uniform(0.75, 1.25)
    if aside:
        side = aside * rng.uniform(35, 65) * s
        sk.line([(x, y), (x, y + drop * .6), (x + side, y + drop * .6), (x + side, y + drop + 8 * s)], 0.5)
        x, y = x + side, y + 8 * s
    else:
        sk.line([(x, y), (x, y + drop)])
    bars = style["ground_bars"]
    for k in range(bars):
        w = style["ground_width"] * s * (1 - k / (bars + rng.uniform(-.3, .4))) * rng.uniform(.85, 1.1)
        yy, off = y + drop + k * rng.uniform(8, 11) * s, rng.uniform(-4, 4) * s
        tilt = w * style["ground_tilt"]
        sk.line([(x + off - w, yy + tilt), (x + off + w, yy - tilt)], 0.6)


# ---- the whole drawing -------------------------------------------------------------

def draw(lay, rng: random.Random) -> Sketch:
    gap = rng.uniform(62, 100)  # between ruled lines
    s = rng.uniform(0.85, 1.2)
    sk, writer, style = Sketch(rng, gap), Writer(rng), pick_style(rng)
    height = rng.uniform(25, 34) * rng.choice([1, 1, 1.15])
    along_rules = rng.random() < 0.65
    cell_h = gap * max(2, round(rng.uniform(185, 255) / gap)) if along_rules else rng.uniform(185, 260)

    names = rng.random()  # below 0.15: name and value; 0.15 to 0.2: name=value
    texts = {}
    for i, e in enumerate(lay.edges):
        if not e.is_part:
            continue
        text = e.text
        if names < 0.15 or (e.what == "D" and names < 0.5) or (not text and e.what != "D" and rng.random() < 0.5):
            text = f"{e.name}  {text}".strip()
        elif names < 0.2 and text:
            text = f"{e.name}={text}"
        if text:
            texts[i] = label_strokes(writer, text, height * rng.uniform(0.94, 1.06))
    widest = max((box[2] - box[0] for _, box in texts.values()), default=0)
    cell_w = max(rng.uniform(170, 260), widest + 85 * s)

    jitter = 4 if along_rules else 9
    col = [c * cell_w * rng.uniform(0.97, 1.03) for c in range(lay.cols)]
    at = {(r, c): (col[c] + rng.uniform(-9, 9), r * cell_h + rng.uniform(-jitter, jitter))
          for r in range(lay.rows) for c in range(lay.cols)}
    if along_rules:
        sk.ruled_from = rng.gauss(0, 3)
    touching = {p: [e for e in lay.edges if p in (e.a, e.b)] for p in at}

    out = {}
    for i, e in enumerate(lay.edges):
        p, q = at[e.a], at[e.b]
        if e.what == "wire":
            over = min(0.03, rng.uniform(0, 5) / hypot(q[0] - p[0], q[1] - p[1]))  # hands overshoot corners a little
            sk.line([p, (q[0] + (q[0] - p[0]) * over, q[1] + (q[1] - p[1]) * over)])
        elif e.what == "gap":
            t, g = rng.uniform(0.35, 0.65), rng.uniform(0.09, 0.15)
            mix = lambda k: (p[0] + (q[0] - p[0]) * k, p[1] + (q[1] - p[1]) * k)
            sk.line([p, mix(t - g)])
            sk.line([mix(t + g), q])
        else:
            out[i] = symbol(sk, e, p, q, s, style)

    for p in at:
        n = len(touching[p]) + (p in lay.grounds)
        size = style["dot"] or (1.5 if n >= 4 else 0)  # four ways always get a dot: it tells joined from crossing
        if size and p not in lay.crossings and (n >= 3 or (n == 2 and rng.random() < 0.04)):
            sk.dot(*at[p], max(4, sk.width * size * rng.uniform(0.85, 1.15)))
    for g in lay.grounds:
        free = [d for d in (-1, 1) if not any((g[0], g[1] + d) in (e.a, e.b) for e in touching[g])]
        ground(sk, *at[g], s, style, rng.choice(free) if free and g[0] == lay.rows - 1 and rng.random() < 0.15 else 0)

    # Labels last, each on the side where it runs into the least ink.
    side_h, side_v = rng.choice([-1, -1, -1, 1]), rng.choice([-1, 1, 1])

    written: list = []  # boxes of the labels so far

    def place(strokes, box, spots) -> None:
        ink = np.vstack([p for p, _, _ in sk.strokes])
        w, h = box[2] - box[0], box[3] - box[1]
        best = None
        for x, y, ax, ay in spots:  # ax, ay: which point of the box goes at x, y
            x0, y0 = x - ax * w, y - ay * h
            hits = ((ink[:, 0] > x0 - 5) & (ink[:, 0] < x0 + w + 5) & (ink[:, 1] > y0 - 4) & (ink[:, 1] < y0 + h + 4)).sum()
            for a, b, c, d in written:  # a label too near another one could be read as belonging to it
                hits += 40 * (x0 - 16 < c and x0 + w + 16 > a and y0 - 13 < d and y0 + h + 13 > b)
            if best is None or hits < best[0]:
                best = (hits, x0, y0)
            if not hits:
                break
        written.append((best[1], best[2], best[1] + w, best[2] + h))
        pen = min(1.0, height * 0.135 / sk.width)  # a fat pen would close up the small letters
        for kind, pts in strokes:
            pts = pts - box[:2] + best[1:]
            if kind == ".":
                sk.dot(*pts[0], max(0.105 * height, pen * sk.width * 0.8))  # a decimal point must be readable
            else:
                sk.path(pts, pen)

    slanted = [at[p] for e in lay.edges for p in (e.a, e.b) if e.a[0] != e.b[0] and e.a[1] != e.b[1]]
    middle = np.mean(slanted, 0) if slanted else (0, 0)  # of a bridge: its labels go on the outside
    for i, (strokes, box) in texts.items():
        e = lay.edges[i]
        (px, py), (qx, qy) = at[e.a], at[e.b]
        mx, my, away = (px + qx) / 2, (py + qy) / 2, out[i] + rng.uniform(7, 13)
        # Keep off the battery's own + and -: a "-" next to "10V" would read as minus ten volts.
        marks = {1: 0, -1: 0}
        if e.what == "V" and style["battery"]:
            marks[style["mark_side"] * (1 if e.a[0] == e.b[0] else -1)] = 20 * s
        if e.a[0] == e.b[0]:
            spots = [(mx + dx, my + v * (away + far + marks[v]), .5, 0 if v > 0 else 1)
                     for far in (0, 12) for v in (side_h, -side_h) for dx in (0, -28, 28)]
        elif e.a[1] == e.b[1]:
            spots = [(mx + v * (away + far + marks[v]), my + dy, 0 if v > 0 else 1, .5)
                     for far in (0, 14) for v in (side_v, -side_v) for dy in (0, -24, 24, -44)]
        else:  # diagonal: step off at a right angle
            nx, ny = -(qy - py), qx - px
            nx, ny = nx / hypot(nx, ny), ny / hypot(nx, ny)
            outside = 1 if nx * (mx - middle[0]) + ny * (my - middle[1]) > 0 else -1
            spots = [(mx + v * nx * (away + far), my + v * ny * (away + far), 0 if v * nx > 0 else 1, 0 if v * ny > 0 else 1)
                     for v in (outside, -outside) for far in (-8, 4, 16)]
        place(strokes, box, spots)
    if rng.random() < 0.3:
        nodes = [p for p in at if p[0] == lay.rows - 2 and touching[p] and p not in lay.crossings]
        if nodes:
            x, y = at[rng.choice(nodes)]
            strokes, box = label_strokes(writer, rng.choice(["out", "out", "in", "a", "b", "x", "Vout", "Vref"]), height)
            place(strokes, box, [(x + dx, y - 12, ax, 1) for dx, ax in ((8, 0), (-8, 1), (0, .5), (30, 0), (-30, 1))])
    return sk


# ---- the photo -------------------------------------------------------------------

def _cloud(nrng, shape, size: float) -> np.ndarray:
    """Soft random field, one standard deviation high, with blobs of about `size` pixels."""
    h, w = shape
    k = max(1, int(size / 2))
    small = gaussian_filter(nrng.normal(0, 1, (h // k + 3, w // k + 3)).astype(np.float32), size / k)
    small /= small.std() + 1e-6
    big = Image.fromarray(small).resize((w + 2 * k, h + 2 * k), Image.Resampling.BICUBIC)
    return np.asarray(big, np.float32)[k:k + h, k:k + w]


def _desk(nrng, rng, h: int, w: int, yy, xx) -> np.ndarray:
    kind = rng.choices(["ribbed", "wood", "plain", "cloth"], [45, 20, 20, 15])[0]
    if kind == "ribbed":
        base = np.array(rng.choice([(40, 46, 36), (34, 36, 40), (58, 50, 42), (70, 72, 76)]), np.float32)
        a, pitch = rng.uniform(-.5, .5) + rng.choice([0, pi / 2]), rng.uniform(9, 20)
        wave = np.sin(2 * pi * (xx * cos(a) + yy * sin(a) + 5 * _cloud(nrng, (h, w), 60)) / pitch)
        tone = 1 + .45 * wave + .14 * _cloud(nrng, (h, w), 3)
    elif kind == "wood":
        base = np.array(rng.choice([(150, 108, 70), (96, 62, 40), (190, 160, 120), (60, 42, 32)]), np.float32)
        a = rng.uniform(-.2, .2)
        grain = np.sin((yy * cos(a) + xx * sin(a)) / rng.uniform(7, 16) + 2.5 * _cloud(nrng, (h, w), 130))
        tone = 1 + .07 * grain + .05 * _cloud(nrng, (h, w), 3)
    else:
        base = np.array([rng.uniform(30, 215)] * 3, np.float32) * np.array([rng.uniform(.85, 1.1) for _ in range(3)], np.float32)
        tone = 1 + (.1 if kind == "cloth" else .02) * _cloud(nrng, (h, w), 2)
    return base * np.clip(tone, .15, 2)[..., None]


def _homography(src, dst) -> np.ndarray:
    rows, rhs = [], []
    for (x, y), (u, v) in zip(src, dst):
        rows += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        rhs += [u, v]
    return np.append(np.linalg.solve(np.array(rows, float), np.array(rhs, float)), 1).reshape(3, 3)


def photograph(sk: Sketch, rng: random.Random, long_side: int = 1024) -> Image.Image:
    """Put the sketch on a notebook page and take a phone photo of it."""
    nrng = np.random.default_rng(rng.getrandbits(32))
    x0, y0, x1, y1 = sk.boxes()
    bw, bh = x1 - x0, y1 - y0
    aspect = rng.choices([4 / 3, 3 / 4, 1, 16 / 9], [52, 34, 7, 7])[0]
    if bw > 800 and aspect < 1.3:  # upright photos of wide circuits would make the text unreadable
        aspect = 4 / 3
    fill = rng.uniform(.8, .95) if bw > 560 else rng.uniform(.62, .95)  # wide circuits need the whole page
    fw = max(bw / fill, bh / min(.95, fill + .1) * aspect)
    fh = fw / aspect
    scale = CANVAS / max(fw, fh)
    fw, fh = int(fw * scale), int(fh * scale)
    m = int(.09 * CANVAS)  # extra page around the frame, so that turning the camera never runs out of it
    w, h = fw + 2 * m, fh + 2 * m
    left = (fw - bw * scale) * rng.betavariate(2, 2)
    top = (fh - bh * scale) * (rng.betavariate(1.5, 3) if aspect < 1 else rng.betavariate(2, 2.5))
    shift = (m + left - x0 * scale, m + top - y0 * scale)
    box = (m + left, m + top, m + left + bw * scale, m + top + bh * scale)  # the ink on the canvas
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)

    # Paper
    color = rng.choices([(238, 233, 220), (244, 243, 240), (228, 226, 222), (244, 232, 168), (222, 234, 216)], [55, 24, 12, 5, 4])[0]
    page = np.ones((h, w, 3), np.float32) * np.array([c * rng.uniform(.975, 1.02) for c in color], np.float32)
    relief = sum(a * _cloud(nrng, (h, w), b) for a, b in ((.5, 1.3), (.9, 3), (rng.uniform(.2, 1), 8)))
    a = rng.uniform(0, 2 * pi)
    texture = gaussian_filter(relief, .6)
    texture = np.gradient(texture, axis=1) * cos(a) + np.gradient(texture, axis=0) * sin(a)
    texture /= texture.std()
    page *= (1 + rng.uniform(.005, .018) * texture)[..., None]

    # Printed lines. `printed` works like ink: layers of a tinted film.
    gap = sk.gap * scale
    kind = rng.choices(["lined", "graph", "dots", "plain"], [68, 12, 3, 17])[0]
    if kind != "plain":
        tint, dark = rng.choices([((.3, .28, .27), (.7, 1.1)), ((.45, .58, .8), (.4, 1)), ((.62, .62, .64), (.4, 1)), ((.8, .55, .55), (.4, .9))],
                                 [58, 22, 15, 5])[0]
        printed = Image.new("L", (2 * w, 2 * h), 0)
        d = ImageDraw.Draw(printed)
        tilt = rng.gauss(0, .004) if sk.ruled_from is not None else rng.gauss(0, .012)
        thick = max(1, round(2 * rng.uniform(.9, 2.2)))
        first = shift[1] + (sk.ruled_from if sk.ruled_from is not None else rng.uniform(0, sk.gap)) * scale
        step = gap if kind == "lined" else gap / rng.choice([1, 2])
        ys = np.arange(first - (first // step + 2) * step, h + step, step)
        xs = np.arange(rng.uniform(0, step), w, step)
        if kind == "dots":
            for y in ys:
                for x in xs:
                    d.ellipse([2 * x - thick, 2 * y - thick, 2 * x + thick, 2 * y + thick], fill=255)
        else:
            for y in ys:
                d.line([(0, 2 * (y - tilt * w / 2)), (2 * w, 2 * (y + tilt * w / 2))], fill=255, width=thick)
            for x in xs if kind == "graph" else []:
                d.line([(2 * (x + tilt * h / 2), 0), (2 * (x - tilt * h / 2), 2 * h)], fill=255, width=thick)
        layers = np.asarray(printed.reduce(2), np.float32) / 255 * rng.uniform(*dark) * np.clip(1 + .12 * texture + .15 * _cloud(nrng, (h, w), 80), .2, 2)
        page *= np.exp(layers[..., None] * np.log(np.array(tint, np.float32)))
        if kind == "lined" and rng.random() < .15:  # red margin, kept clear of the circuit
            x = rng.uniform(.2, .8) * box[0]
            page *= 1 - np.exp(-((xx - x) / 1.3) ** 2)[..., None] * np.array([.12, .5, .5], np.float32)

    # Writing from the other side, pen specks and creases
    if rng.random() < .35:
        back = sk.ink((w, h), scale, (shift[0] + rng.uniform(-80, 80), shift[1] + rng.uniform(-60, 60)))[:, ::-1]
        page *= 1 - rng.uniform(.03, .1) * np.clip(gaussian_filter(back, rng.uniform(2, 4)), 0, 1)[..., None]
    for _ in range(rng.choice([0, 0, 0, 1, 2])):
        a, b = rng.uniform(0, pi), rng.uniform(.2, .8)
        far = (xx - b * w) * cos(a) + (yy - b * h) * sin(a) + 3 * _cloud(nrng, (h, w), 120)
        page *= (1 + rng.uniform(.02, .06) * np.where(far > 0, 1, -1) * np.exp(-np.abs(far) / rng.uniform(2, 30)))[..., None]

    # Ink
    ink = gaussian_filter(sk.ink((w, h), scale, shift), rng.uniform(.4, .8)) * sk.pen.layers
    ink *= np.clip(1 + sk.pen.grain * (.5 * texture + .5 * _cloud(nrng, (h, w), 1.5)), .35, 2)
    page *= np.exp(np.minimum(ink, 2.6)[..., None] * np.log(np.array(sk.pen.tint, np.float32)))

    # Edge of the page, with the desk behind it
    lift = np.zeros((h, w), np.float32) - 1e4  # distance beyond the page, in pixels
    if rng.random() < .5:
        for side in rng.sample(["bottom", "top", "left", "right"], rng.choice([1, 1, 2])):
            slope, pad = rng.uniform(-.035, .035), 26 + .02 * CANVAS
            if side in ("bottom", "top"):
                ink_edge, end, pos, cross, mid = (box[3], m + fh, yy, xx, w / 2) if side == "bottom" else (box[1], m, yy, xx, w / 2)
            else:
                ink_edge, end, pos, cross, mid = (box[2], m + fw, xx, yy, h / 2) if side == "right" else (box[0], m, xx, yy, h / 2)
            way = 1 if side in ("bottom", "right") else -1
            room = (end - ink_edge) * way - pad
            if room < 10:
                continue
            edge = ink_edge + way * (pad + room * rng.uniform(.25, 1))
            lift = np.maximum(lift, way * (pos - edge - slope * (cross - mid)) + 2 * _cloud(nrng, (h, w), 200))
            if side in ("left", "right") and rng.random() < .55:  # spiral binding
                pitch, inside = rng.uniform(30, 52), edge - way * rng.uniform(10, 16)
                phase = np.abs((yy + rng.uniform(0, pitch)) % pitch - pitch / 2)
                holes = (phase < pitch * .27) & ((xx - inside - slope * (yy - mid)) * way > 0)
                page[holes] *= .16
                wire = (np.abs(phase - pitch * .1) < 2) & (np.abs(xx - inside - slope * (yy - mid)) < 16)
                page[wire] = page[wire] * .4 + 70
    if lift.max() > 0:
        off = np.clip(lift + .5, 0, 1)[..., None]
        desk = _desk(nrng, rng, h, w, yy, xx) * (1 - .55 * np.exp(-np.maximum(lift, 0) / rng.uniform(8, 35)))[..., None]
        page = page * (1 - off) + desk * off

    # Light: falls off towards the corners, leans to one side, sometimes with a shadow
    cx, cy = rng.uniform(.3, .7) * w, rng.uniform(.25, .65) * h
    far2 = ((xx - cx) ** 2 + (yy - cy) ** 2) / (w * w + h * h) * 4
    a = rng.uniform(0, 2 * pi)
    ramp = (xx / w - .5) * cos(a) + (yy / h - .5) * sin(a)
    light = 1 / (1 + rng.uniform(.2, 1.35) * far2) * (1 + rng.uniform(0, .4) * ramp) * (1 + .02 * _cloud(nrng, (h, w), 250))
    if rng.random() < .22:
        a = rng.uniform(0, 2 * pi)
        edge = (xx / w - .5) * cos(a) + (yy / h - .5) * sin(a) - rng.uniform(-.3, .35) + .02 * _cloud(nrng, (h, w), 200)
        light *= 1 - rng.uniform(.12, .4) / (1 + np.exp(-edge / rng.uniform(.006, .05)))
    warm, drift = rng.gauss(.025, .03), rng.uniform(-.03, .03) * ramp  # indoor light is warm, window light is not
    tone = np.stack([1 + .4 * (warm + drift), np.ones_like(drift), 1 - .9 * (warm + drift)], -1)
    on_page = np.median((light * (lift < 0))[box_slice(box)])
    light = np.minimum(light / max(on_page, .1), 1.3)
    img = page / 255 * light[..., None] * rng.uniform(.64, .92) * tone

    # Camera: tilt, small turn, and paper that does not lie flat
    k = rng.choice([0, .3, .6, 1]) * .07
    corners = [(0, 0), (fw, 0), (fw, fh), (0, fh)]
    for turn in (rng.gauss(0, .018), 0):
        quad = []
        for x, y in corners:
            u = x + (1 if x else -1) * rng.uniform(0, k) * fw * .9 - fw / 2
            v = y + (1 if y else -1) * rng.uniform(0, k) * fh * .9 - fh / 2
            quad.append((u * cos(turn) - v * sin(turn) + fw / 2 + m, u * sin(turn) + v * cos(turn) + fh / 2 + m))
        back = _homography(quad, corners)  # where the ink's corners end up in the photo
        seen = np.array([(x, y, 1) for x in (box[0], box[2]) for y in (box[1], box[3])]) @ back.T
        seen = seen[:, :2] / seen[:, 2:]
        if (seen > 12).all() and (seen < np.array([fw, fh]) - 12).all():
            break
    size = np.array([fw, fh]) * long_side / CANVAS
    ow, oh = max(1, round(size[0])), max(1, round(size[1]))
    over = 2 if long_side < CANVAS * .6 else 1  # avoid jagged lines in small previews
    gy, gx = np.mgrid[0:oh * over, 0:ow * over].astype(np.float32)
    gx, gy = (gx + .5) * fw / (ow * over), (gy + .5) * fh / (oh * over)
    H = _homography(corners, quad)
    z = H[2, 0] * gx + H[2, 1] * gy + H[2, 2]
    sx, sy = (H[0, 0] * gx + H[0, 1] * gy + H[0, 2]) / z, (H[1, 0] * gx + H[1, 1] * gy + H[1, 2]) / z
    bend = rng.uniform(0, 5)
    sx, sy = sx + bend * .5 * _cloud(nrng, gx.shape, 300 * over), sy + bend * _cloud(nrng, gx.shape, 300 * over)
    blur = .5 * CANVAS / (long_side * over) - .25
    img = np.stack([map_coordinates(gaussian_filter(img[..., c], blur), [sy, sx], order=1, mode="nearest") for c in range(3)], -1)
    if over > 1:
        img = img.reshape(oh, over, ow, over, 3).mean((1, 3))

    # Phone processing: contrast, sharpening, sensor noise, JPEG
    img = np.clip(img, 0, 1.15)
    c = rng.uniform(0, .55)
    img = img * (1 - c) + c * img * img * (3 - 2 * np.minimum(img, 1.1))
    soft = rng.random() < .25
    if soft:
        img = gaussian_filter(img, (*(rng.uniform(.4, 1.2),) * 2, 0))
    else:
        img += rng.uniform(.3, 1.1) * (img - gaussian_filter(img, (1.2, 1.2, 0)))
    img += nrng.normal(0, rng.uniform(.002, .014), (oh, ow, 1)) + nrng.normal(0, rng.uniform(0, .006), (oh, ow, 3))
    im = Image.fromarray((np.clip(img, 0, 1) * 255).astype(np.uint8))
    if rng.random() < 0.05:
        im = im.transpose(rng.choice([Image.Transpose.ROTATE_90, Image.Transpose.ROTATE_270]))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=rng.randint(50, 95))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def box_slice(box) -> tuple[slice, slice]:
    return slice(int(box[1]), int(box[3]) + 1), slice(int(box[0]), int(box[2]) + 1)
