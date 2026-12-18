"""Turn a photo of a drawing on ruled paper into one on graph paper.

Only adds faint grid lines, aligned with the printed rules; nothing is erased or redrawn,
so the netlist label stays correct. (Erasing the rules to fake plain paper was tried and
dropped: many wires are drawn along a rule, and erasing it cut those wires.)
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage as ndi

STRIP = 40  # columns per strip when following a rule across the page
DESK = 0.23  # in these photos the desk is below this share of the paper brightness; shadowed paper is above
DEFAULT_GAP = 120.0  # rule spacing in pixels, used when no rules are found


def _resize(a: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    return ndi.zoom(a, (shape[0] / a.shape[0], shape[1] / a.shape[1]), order=1, grid_mode=True, mode="nearest")


def _darkness_and_page(a: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How much darker each pixel is than the paper around it, and where the paper is."""
    g = a.mean(2)
    small = g[::4, ::4]
    paper = ndi.gaussian_filter(ndi.percentile_filter(small, 75, size=21), 5)
    local = ndi.median_filter(small, size=9)  # ignores ink, but keeps the page edge sharp
    bright = np.pad(local > DESK * np.percentile(paper, 80), 4, mode="edge")
    labels, n = ndi.label(ndi.binary_opening(bright, iterations=3))
    if n:
        bright = labels == 1 + np.argmax(ndi.sum(bright, labels, range(1, n + 1)))
    page = ndi.binary_erosion(bright, iterations=2, border_value=1)[4:-4, 4:-4]
    darkness = np.clip(1 - g / np.maximum(_resize(paper, g.shape), 1), 0, 1)
    return darkness, _resize(page.astype(float), g.shape) > 0.5


def _slope(d: np.ndarray) -> tuple[float, float]:
    """Slope that best lines up horizontal rules, and how well it does."""
    h, w = d.shape
    cols = np.arange(0, w, 16)
    rows = np.arange(h)[:, None]
    best = (0.0, -1.0)
    for s in np.linspace(-0.3, 0.3, 121):
        shifted = np.clip(rows + np.round(s * (cols - w / 2)).astype(int), 0, h - 1)
        energy = float((np.clip(d[shifted, cols].mean(1), 0, None) ** 2).mean())
        if energy > best[1]:
            best = (float(s), energy)
    return best


def _rules(d: np.ndarray, slope: float) -> list[np.ndarray]:
    """Each printed rule as y at every column, top to bottom."""
    h, w = d.shape
    n = w // STRIP
    centre = (np.arange(n) + 0.5) * STRIP
    tilt = np.round(slope * (np.arange(STRIP) - STRIP / 2)).astype(int)
    rows = np.arange(h)[:, None]
    peaks = []
    for i in range(n):
        block = d[np.clip(rows + tilt, 0, h - 1), i * STRIP + np.arange(STRIP)]
        p = ndi.gaussian_filter1d(np.percentile(block, 35, axis=1), 1)
        peaks.append(np.flatnonzero((p == ndi.maximum_filter1d(p, 15)) & (p > 0.06)))

    used: set[tuple[int, int]] = set()
    found = []
    for start in sorted(range(n), key=lambda i: abs(i - n / 2)):
        for y0 in peaks[start]:
            if (start, int(y0)) in used:
                continue
            points = [(start, int(y0))]
            for step in (1, -1):
                y, s, last = float(y0), slope, start
                for i in range(start + step, n if step == 1 else -1, step):
                    if abs(i - last) > 6:
                        break
                    guess = y + s * STRIP * (i - last)
                    near = peaks[i][np.abs(peaks[i] - guess) < 5]
                    if len(near):
                        c = int(near[np.argmin(np.abs(near - guess))])
                        s = 0.8 * s + 0.2 * (c - y) / ((i - last) * STRIP)
                        y, last = float(c), i
                        points.append((i, c))
            used.update(points)
            if len(points) >= 0.45 * n:
                idx, ys = np.array(points, float).T
                found.append(np.polyval(np.polyfit(centre[idx.astype(int)], ys, 2), np.arange(w)))
    found.sort(key=lambda y: y[w // 2])
    if len(found) < 3:
        return []
    gap = np.median([np.median(q - p) for p, q in zip(found, found[1:])])
    rules = [found[0]]
    for y in found[1:]:
        if np.median(y - rules[-1]) > 0.6 * gap:  # drops doubles and page edges
            rules.append(y)
    return rules


def graph_paper(a: np.ndarray) -> np.ndarray:
    """RGB float array in, same array with a grid added. Squares are half a rule apart."""
    views = []
    for turned in (False, True):  # the rules may run up the photo
        v = a.transpose(1, 0, 2) if turned else a
        darkness, page = _darkness_and_page(v)
        d = darkness * page
        d = d - ndi.gaussian_filter1d(d, 8, axis=0)
        slope, energy = _slope(d)
        views.append((energy, turned, v, darkness, page, d, slope))
    _, turned, v, darkness, page, d, slope = max(views, key=lambda t: t[0])

    h, w = page.shape
    xs = np.arange(w)
    rules = _rules(d, slope)
    strength = 0.35
    if rules:
        gap = float(np.median([np.median(q - p) for p, q in zip(rules, rules[1:])]))
        on_rule = [darkness[np.clip(np.round(y).astype(int), 0, h - 1), xs] for y in rules]
        strength = float(np.clip(np.median(on_rule) * 0.75, 0.15, 0.45))
        new = []
        for p, q in zip(rules, rules[1:]):
            k = max(1, round(float(np.median(q - p)) / (gap / 2)))
            new += [p + (q - p) * i / k for i in range(1, k)]
        for edge, step in ((rules[0], -gap / 2), (rules[-1], gap / 2)):
            y = edge + step
            while y.max() > 0 and y.min() < h:
                new.append(y)
                y = y + step
    else:
        gap, slope = DEFAULT_GAP, 0.0
        new = [np.full(w, y) for y in np.arange(gap / 4, h, gap / 2)]

    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    grid = np.zeros((h, w), np.float32)
    for y in new:
        grid = np.maximum(grid, np.clip(1.6 - np.abs(yy - y.astype(np.float32)), 0, 1))
    across = (xx - w / 2) + slope * (yy - h / 2)  # square to the rules
    grid = np.maximum(grid, np.clip(1.6 - np.abs((across + gap / 4) % (gap / 2) - gap / 4), 0, 1))
    grid = ndi.gaussian_filter(grid, 0.6) * page
    out = v * (1 - strength * grid[..., None])
    return out.transpose(1, 0, 2) if turned else out
