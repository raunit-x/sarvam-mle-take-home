"""Synthetic photo distortions for the robustness set.

These images do NOT add benchmark items: each is another view of the same circuit,
used only to measure the paired score drop against the `clean` condition.

Every distortion keeps the netlist label correct: nothing is mirrored or cropped, and
strengths are fixed so values stay readable. Randomness is seeded per (circuit,
distortion), so the set is reproducible.
"""

from __future__ import annotations

import io
import zlib
from collections.abc import Callable

import numpy as np
from PIL import Image, ImageFilter, ImageOps

from .paper import graph_paper as add_grid

LONG_SIDE = 1600  # every condition, including clean, uses the same resolution
FILL = (70, 66, 60)  # desk-like background around a tilted page


def _rng(item_id: str, name: str) -> np.random.Generator:
    return np.random.default_rng(zlib.crc32(f"{item_id}/{name}".encode()))


def _to_image(a: np.ndarray) -> Image.Image:
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def prepare(im: Image.Image) -> Image.Image:
    im = ImageOps.exif_transpose(im).convert("RGB")
    im.thumbnail((LONG_SIDE, LONG_SIDE), Image.Resampling.LANCZOS)
    return im


def clean(im: Image.Image, rng: np.random.Generator) -> Image.Image:
    return im


def rotate90(im: Image.Image, rng: np.random.Generator) -> Image.Image:
    """A quarter turn clockwise."""
    return im.transpose(Image.Transpose.ROTATE_270)


def perspective_corners(w: int, h: int, rng: np.random.Generator) -> list[tuple[float, float]]:
    """Where the page corners land (TL, TR, BR, BL). Always inside the frame: no cropping."""
    inset = rng.uniform(0.14, 0.20)  # how much narrower the far edge is, per side
    drop = rng.uniform(0.10, 0.16)  # foreshortening: the far edge also moves closer
    skew = rng.uniform(-0.05, 0.05)
    tl, tr = (inset + skew) * w, (1 - inset + skew) * w
    return [(tl, drop * h), (tr, (drop + abs(skew)) * h), (w - 1, h - 1), (0, h - 1)]


def perspective(im: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Page seen from a low angle: the far edge is narrower, plus a little shear."""
    w, h = im.size
    src = [(0, 0), (w - 1, 0), (w - 1, h - 1), (0, h - 1)]
    rows, rhs = [], []
    # PIL wants the output -> input mapping.
    for (x, y), (u, v) in zip(perspective_corners(w, h, rng), src):
        rows += [[x, y, 1, 0, 0, 0, -u * x, -u * y], [0, 0, 0, x, y, 1, -v * x, -v * y]]
        rhs += [u, v]
    coeffs = np.linalg.solve(np.array(rows, float), np.array(rhs, float))
    return im.transform(
        im.size, Image.Transform.PERSPECTIVE, coeffs.tolist(), Image.Resampling.BICUBIC, fillcolor=FILL
    )


def dim_shadow(im: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Low light with a soft-edged shadow across part of the page."""
    a = np.asarray(im, np.float32)
    h, w = a.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    angle = rng.uniform(0, 2 * np.pi)
    d = (xx / w - 0.5) * np.cos(angle) + (yy / h - 0.5) * np.sin(angle)
    edge = 1 / (1 + np.exp(-(d - rng.uniform(-0.1, 0.1)) / 0.02))  # 0 = lit, 1 = shadow
    light = 0.65 * (1 - 0.45 * edge)
    return _to_image(a * light[..., None])


def blur_grain(im: Image.Image, rng: np.random.Generator) -> Image.Image:
    """Slightly out of focus, sensor grain, then heavy JPEG compression."""
    a = np.asarray(im.filter(ImageFilter.GaussianBlur(2.0)), np.float32)
    grain = rng.normal(0, 16, a.shape[:2])[..., None] + rng.normal(0, 6, a.shape)
    buf = io.BytesIO()
    _to_image(a + grain).save(buf, "JPEG", quality=25)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def graph_paper(im: Image.Image, rng: np.random.Generator) -> Image.Image:
    """The same page with grid lines added between and across the printed rules."""
    return _to_image(add_grid(np.asarray(im, np.float32)))


CONDITIONS: dict[str, Callable[[Image.Image, np.random.Generator], Image.Image]] = {
    "clean": clean,
    "rotate90": rotate90,
    "perspective": perspective,
    "dim_shadow": dim_shadow,
    "blur_grain": blur_grain,
    "graph_paper": graph_paper,
}


def distort(im: Image.Image, item_id: str, name: str) -> Image.Image:
    """Apply one condition to an original photo."""
    return CONDITIONS[name](prepare(im), _rng(item_id, name))
