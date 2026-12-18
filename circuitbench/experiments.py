"""The training experiments: what each one asks, how they are ranked, and where the best model is.

    python scripts/experiment.py list
    python scripts/experiment.py run synthetic-600 synthetic-2400
    python scripts/experiment.py board

To try something new, add a line to EXPERIMENTS. Nothing finished is ever run twice.
"""

from __future__ import annotations

import json
import re
import shutil
from dataclasses import asdict, dataclass

import pandas as pd

from .track import EVALS
from .vlm import ROOT

RUNS = ROOT / "runs"
BEST = RUNS / "best"
UNTRAINED = "Qwen3.5-4B"


@dataclass(frozen=True)
class Experiment:
    name: str
    question: str
    data: str  # "photos" (real dev photos, in folds), "notebook" or "classic" (synthetic)
    steps: int
    every: int  # a checkpoint, and a score, every so many steps
    method: str = "sft"
    start: str | None = None  # None: the untrained model. "best sft": best supervised checkpoint so far
    lr: float | None = None


EXPERIMENTS = {e.name: e for e in (
    # Data ablation. Each step sees 4 drawings.
    Experiment("real-photos", "Are a few real photos enough?", "photos", steps=50, every=25),
    Experiment("synthetic-600", "Do drawings modelled on real ones work?", "notebook", steps=150, every=75),
    Experiment("synthetic-2400", "Does four times more of them help?", "notebook", steps=600, every=150),
    Experiment("classic-600", "Did making the drawings more realistic help?", "classic", steps=150, every=75),
    # Method ablation.
    Experiment("rl", "Does RL improve the best supervised model?", "notebook", steps=100, every=50, method="grpo", start="best sft"),
    Experiment("rl-only", "Does RL need supervised training first?", "notebook", steps=100, every=50, method="grpo"),
    # Each step learns from 8 answers, like `rl`: 4 pairs here, 2 groups of 4 there.
    Experiment("dpo", "Do pairs of right and wrong answers beat RL?", "notebook", steps=100, every=50, method="dpo", start="best sft"),
)}


def is_complete(row: dict) -> bool:
    """Older scores lack some checks. They stay in the file but are not ranked."""
    return "dev_reward" in row and "synthetic_notebook" in row


def ranking_score(dev_reward: float, classic_reward: float, notebook_reward: float) -> float:
    """Half real photos, half synthetic. Fixed before any of these experiments were run.

    Real photos are what matters, but ten are too few to choose by alone: picking the luckiest
    of many checkpoints on 10 photos would mostly pick luck.
    """
    return dev_reward / 2 + (classic_reward + notebook_reward) / 4


def board() -> pd.DataFrame:
    """Every scored checkpoint, best first. The folds of one experiment become one row."""
    rows = [json.loads(x) for x in EVALS.read_text().splitlines()] if EVALS.exists() else []
    latest = {r["name"]: r for r in rows if is_complete(r)}
    groups: dict[tuple[str, int], list[dict]] = {}
    for name, r in latest.items():
        m = re.fullmatch(r"(.+?)(?:-fold\d)?-step-(\d+)", name)
        groups.setdefault((m[1], int(m[2])) if m else (name, 0), []).append(r)
    out = []
    for (name, step), rs in groups.items():
        e = EXPERIMENTS.get(name)
        folds = 5 if e and e.data == "photos" else 1
        mean = lambda get, n: sum(get(r) * r[n] for r in rs) / sum(r[n] for r in rs)
        row = {
            "experiment": name, "step": step, "data": e.data if e else "", "method": e.method if e else "",
            "drawings seen": step * 4 if e and e.method == "sft" else None,
            "dev correct": sum(r["dev_correct"] for r in rs), "dev photos": sum(r["dev_n"] for r in rs),
            "dev reward": mean(lambda r: r["dev_reward"], "dev_n"),
            "dev wiring": mean(lambda r: r["dev_wiring"], "dev_n"),
            "classic correct": mean(lambda r: r["synthetic"]["exact"], "synthetic_n"),
            "notebook correct": mean(lambda r: r["synthetic_notebook"]["exact"], "synthetic_n"),
            "finished": len(rs) == folds, "one model": folds == 1,
        }
        row["score"] = ranking_score(
            row["dev reward"], mean(lambda r: r["synthetic"]["reward"], "synthetic_n"),
            mean(lambda r: r["synthetic_notebook"]["reward"], "synthetic_n"))
        out.append(row)
    df = pd.DataFrame(out)
    return df.sort_values("score", ascending=False, ignore_index=True) if len(df) else df


def best(method: str | None = None) -> dict | None:
    """Best trained checkpoint so far. Fold runs cannot win: they are five models, not one."""
    df = board()
    if not len(df):
        return None
    df = df[df["one model"] & (df.step > 0) & df.experiment.isin(list(EXPERIMENTS))]
    if method:
        df = df[df.method == method]
    return df.iloc[0].to_dict() if len(df) else None


def checkpoint(row: dict):
    return RUNS / row["experiment"] / f"step-{row['step']:04d}"


def keep_best() -> list[str]:
    """Copy the winner overall, and per method, to runs/best/, each with a card saying what it is."""
    kept = []
    for label, row in (("overall", best()), ("sft", best("sft")), ("grpo", best("grpo")), ("dpo", best("dpo"))):
        if row is None or not checkpoint(row).exists():
            continue
        folder, card = BEST / label, {
            "checkpoint": f"{row['experiment']}/step-{row['step']:04d}", "base_model": UNTRAINED,
            "experiment": asdict(EXPERIMENTS[row["experiment"]]),
            "scores": {k: round(float(row[k]), 3) for k in ("score", "dev correct", "dev photos", "dev reward", "classic correct", "notebook correct")},
        }
        old = json.loads((folder / "card.json").read_text()) if (folder / "card.json").exists() else {}
        if old != card:
            shutil.rmtree(folder, ignore_errors=True)
            shutil.copytree(checkpoint(row), folder)
            (folder / "card.json").write_text(json.dumps(card, indent=1))
        kept.append(f"{label}: {card['checkpoint']} (score {row['score']:.3f}, dev {row['dev correct']}/{row['dev photos']})")
    return kept
