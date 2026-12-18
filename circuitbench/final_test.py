"""The one run on the 30 test photos: what is run, and how the saved answers are read.

Fixed on dev before any open model saw a test photo. Do not change prompts, checkpoint or scoring
after looking at the results. Choosing between models stays in baselines.py, which only sees dev.
"""

from __future__ import annotations

import pandas as pd

from . import load_item
from .evaluate import evaluate, wilson
from .gemini_reader import GeminiReader
from .vlm import MODELS, ROOT, SETUPS, Reader

QWEN = "Qwen3.5-4B"
CHECKPOINT = ROOT / "runs/sft1/step-0150"  # supervised, 600 circuits: the best on dev

# name on the command line -> (name in tables, setup, trained weights)
RUNS = {
    "direct": ("Qwen untrained, direct", "direct", None),
    "trained": ("Qwen trained on 600 drawings, direct", "direct", CHECKPOINT),
    "thinking": ("Qwen untrained, thinking", "thinking", None),
}
REFERENCE = "Gemini 4 Neon (reference)"


def test_items() -> list:
    items = [load_item(p) for p in sorted((ROOT / "benchmark/netlists").glob("*.cir"))]
    return [i for i in items if i.meta["split"] == "test"]


def reader_for(run: str) -> Reader:
    return Reader(*MODELS[QWEN], adapter=RUNS[run][2])


def load() -> pd.DataFrame:
    """One row per run and photo, from saved answers only. Nothing is run."""
    # Without its weights (they are not in git) a checkpoint's answers cannot be verified, so skip it.
    plan = [(shown, reader_for(run), setup) for run, (shown, setup, adapter) in RUNS.items()
            if adapter is None or (adapter / "adapter_model.safetensors").exists()]
    plan.append((REFERENCE, GeminiReader(), "direct"))
    rows = []
    for shown, reader, setup in plan:
        for item in test_items():
            if rec := reader.saved(item, SETUPS[setup]):
                rows.append({"run": shown, "tokens": rec["tokens"], "dtype": rec.get("dtype", "API"),
                             **evaluate(item, rec, SETUPS[setup].thinking)})
    return pd.DataFrame(rows)


def summary(df: pd.DataFrame) -> pd.DataFrame:
    """One row per run. `photos` below 30 means the run is not finished."""
    g = df.groupby("run", sort=False)
    t = g[["correct", "format_ok", "parts", "wiring"]].mean()
    t.insert(0, "photos", g.size())
    t.insert(1, "fully correct", g.correct.sum().astype(int))
    t.insert(2, "95% interval", ["{:.0%} to {:.0%}".format(*wilson(k, n)) for k, n in zip(t["fully correct"], t.photos)])
    t["mistakes kept"] = [f"{int(k.sum())}/{k.count()}" for _, k in g.mistake_kept]
    t["typical tokens"] = g.tokens.median().astype(int)
    t["cut off"] = g.truncated.sum().astype(int)
    t["number format"] = g.dtype.agg(lambda s: ", ".join(sorted(set(s))))
    return t
