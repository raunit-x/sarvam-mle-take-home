"""Train on the real dev photos, without ever scoring a model on a photo it has seen.

The dev photos are split into 5 pairs (folds). For fold i, pair i is held out: the model
trains on the other 8 photos and is scored on those 2. Over the 5 folds every dev photo is
scored exactly once, by a model that never saw it. Test photos are refused.
"""

from __future__ import annotations

import io
import random

import numpy as np
from PIL import Image, ImageFilter

from . import load_item
from .env import CircuitEnv
from .netlist import BenchmarkItem
from .synth import Sample
from .vlm import ROOT, load_photo

FOLDS = 5


def dev_photos() -> list[BenchmarkItem]:
    items = [load_item(p) for p in sorted((ROOT / "benchmark/netlists").glob("*.cir"))]
    return [i for i in items if i.meta["split"] == "dev"]


def held_out(fold: int) -> list[BenchmarkItem]:
    """Photos i and i + 5: pairs an earlier (easier) circuit with a later one."""
    return dev_photos()[fold::FOLDS]


def label_text(item: BenchmarkItem) -> str:
    """The label as a model should write it: nodes renumbered in order of appearance."""
    names, lines = {"0": "0"}, []
    for line in item.path.read_text().splitlines():
        if not line.strip() or line.startswith("*"):
            continue
        name, a, b, *value = line.split()
        for n in (a, b):
            names.setdefault(n, str(len(names)))
        lines.append(" ".join([name, names[a], names[b], *value]))
    return "\n".join(lines)


def another_view(im: Image.Image, rng: random.Random, long_side: int) -> Image.Image:
    """A slightly different photo of the same page. Never mirrored, never cropped."""
    im = im.convert("RGB")
    im.thumbnail((long_side, long_side), Image.Resampling.LANCZOS)
    scale = rng.uniform(0.75, 1.0)
    im = im.resize((round(im.width * scale), round(im.height * scale)), Image.Resampling.LANCZOS)
    edge = tuple(int(v) for v in np.median(np.asarray(im)[:8].reshape(-1, 3), axis=0))
    im = im.rotate(rng.gauss(0, 2), Image.Resampling.BICUBIC, expand=True, fillcolor=edge)
    a = np.asarray(im, np.float32) / 255
    h, w = a.shape[:2]
    ramp = np.linspace(-0.5, 0.5, w)[None, :, None] * rng.uniform(-0.3, 0.3) + np.linspace(-0.5, 0.5, h)[:, None, None] * rng.uniform(-0.3, 0.3)
    a = a ** rng.uniform(0.8, 1.25) * rng.uniform(0.75, 1.15) * (1 + ramp) * np.array([rng.uniform(0.94, 1.06) for _ in range(3)])
    im = Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8))
    if rng.random() < 0.3:
        im = im.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=rng.randint(55, 95))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


class PhotoEnv(CircuitEnv):
    """Same interface as CircuitEnv, but task(seed) is a new view of a real training photo."""

    def __init__(self, fold: int, **kwargs):
        super().__init__(**kwargs)
        if fold not in range(FOLDS):
            raise ValueError(f"fold must be 0 to {FOLDS - 1}")
        out = {i.id for i in held_out(fold)}
        self.items = [i for i in dev_photos() if i.id not in out]
        assert all(i.meta["split"] == "dev" for i in self.items)
        self.photos = {i.id: load_photo(i.id) for i in self.items}

    def _sample(self, seed: int) -> Sample:
        turn, place = divmod(seed, len(self.items))
        order = random.Random(turn).sample(self.items, len(self.items))  # every photo once per round
        item = order[place]
        image = another_view(self.photos[item.id], random.Random(seed), self.long_side)
        return Sample(image, label_text(item), {"seed": seed, "mistake": item.mistake, "id": item.id})
