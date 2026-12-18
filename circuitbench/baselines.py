"""Every untrained model on the dev photos, each with every way of asking it supports.

Dev only, on purpose: this picks a model and a setup, so it must not see test results.
"""

from __future__ import annotations

import pandas as pd

from . import load_item
from .evaluate import evaluate
from .gemini_reader import GeminiReader
from .vlm import MODELS, ROOT, SETUPS, THINKING, Reader


def dev_items() -> list:
    items = [load_item(p) for p in sorted((ROOT / "benchmark/netlists").glob("*.cir"))]
    return [i for i in items if i.meta["split"] == "dev"]


def setups_for(model: str) -> list[str]:
    """"thinking" only where the model was built for it."""
    return ["direct", "steps"] + (["thinking"] if MODELS[model][0] in THINKING else [])


def load() -> pd.DataFrame:
    """One row per model, setup and photo, from saved answers only. Nothing is run."""
    rows = []
    plan = [(name, Reader(*MODELS[name]), setups_for(name)) for name in MODELS]
    plan.append(("Gemini 4 Neon (API)", GeminiReader(), ["direct"]))
    for name, reader, setups in plan:
        for setup in setups:
            for item in dev_items():
                if rec := reader.saved(item, SETUPS[setup]):
                    # Gemini always reasons before it answers, so calling its row "direct" would mislead.
                    shown = "built-in reasoning" if isinstance(reader, GeminiReader) else setup
                    rows.append({"model": name, "setup": shown, "tokens": rec["tokens"],
                                 "looped": rec.get("looped", False),
                                 **evaluate(item, rec, SETUPS[setup].thinking)})
    return pd.DataFrame(rows)


def summary(df: pd.DataFrame) -> pd.DataFrame:
    """One row per model and setup. `photos` below 10 means the run is not finished."""
    g = df.groupby(["model", "setup"], sort=False)
    t = g[["correct", "format_ok", "parts", "wiring"]].mean()
    t.insert(0, "photos", g.size())
    t.insert(1, "fully correct", g.correct.sum().astype(int))
    t["typical tokens"] = g.tokens.median().astype(int)
    t["most tokens"] = g.tokens.max()
    t["hit the limit"] = g.truncated.sum().astype(int)
    t["stuck in a loop"] = g.looped.sum().astype(int)
    t["seconds per photo"] = g.seconds.median().round(0).astype(int)
    return t


def pick(df: pd.DataFrame, model: str) -> str:
    """Rule fixed before the long-reasoning runs: most fully correct, ties by parts + wiring."""
    t = summary(df).loc[model]
    if (missing := set(setups_for(model)) - set(t.index[t.photos == len(dev_items())])):
        raise RuntimeError(f"{model}: not finished yet: {', '.join(sorted(missing))}")
    return t.assign(partial=t.parts + t.wiring).sort_values(["fully correct", "partial"], ascending=False).index[0]
