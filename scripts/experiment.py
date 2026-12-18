"""Run training experiments and keep the best model. See circuitbench/experiments.py.

    python scripts/experiment.py list
    python scripts/experiment.py run real-photos synthetic-600     # train, score, update the best
    python scripts/experiment.py board                             # every checkpoint, ranked

Safe to stop and start again: finished training and scores are skipped, and a run that was
cut off continues from its last checkpoint.
"""

import argparse
import json
import subprocess
import sys

import pandas as pd

from circuitbench.experiments import BEST, EXPERIMENTS, RUNS, UNTRAINED, best, board, checkpoint, keep_best
from circuitbench.hub import push
from circuitbench.photos import FOLDS
from circuitbench.vlm import ROOT


def train(*args) -> None:
    subprocess.run([sys.executable, "-W", "ignore", "-u", "scripts/train.py", *map(str, args)], cwd=ROOT, check=True)


def starting_point(e, run):
    """Chosen once and written down, so that resuming does not switch to a newer best model."""
    if e.start is None:
        return None
    note = run / "start.json"
    if not note.exists():
        row = best("sft")
        if row is None:
            raise SystemExit(f"{e.name} starts from the best supervised model, and there is none yet: run one first")
        run.mkdir(parents=True, exist_ok=True)
        note.write_text(json.dumps({"adapter": str(checkpoint(row).relative_to(ROOT))}))
    return json.loads(note.read_text())["adapter"]


def run(name: str) -> None:
    e = EXPERIMENTS[name]
    print(f"\n=== {name}: {e.question}", flush=True)
    for fold in range(FOLDS) if e.data == "photos" else [None]:
        folder = RUNS / (name if fold is None else f"{name}-fold{fold}")
        extra = ["--look", e.data] if fold is None else ["--fold", fold]
        start = starting_point(e, folder)
        train(e.method, "--run", folder.name, "--steps", e.steps, "--every", e.every, "--resume", *extra,
              *(["--adapter", start] if start else []), *(["--lr", e.lr] if e.lr else []))
        for step in range(e.every, e.steps + 1, e.every):
            train("eval", "--adapter", f"runs/{folder.name}/step-{step:04d}", *([] if fold is None else ["--fold", fold]))
    kept = keep_best()
    if kept:
        push(BEST, message=f"best models after {name}")
    print("\nbest so far:\n  " + "\n  ".join(kept or ["nothing yet"]), flush=True)


def show() -> None:
    df = board()
    if not len(df):
        return print("nothing scored yet")
    pd.set_option("display.width", 250, "display.max_columns", 20)
    print(df.drop(columns=["one model"]).round(2).to_string(index=False))


ap = argparse.ArgumentParser()
ap.add_argument("what", choices=["list", "run", "board"])
ap.add_argument("names", nargs="*")
args = ap.parse_args()
if unknown := set(args.names) - set(EXPERIMENTS):
    raise SystemExit(f"unknown: {', '.join(unknown)}. Choose from: {', '.join(EXPERIMENTS)}")
if args.what == "list":
    for e in EXPERIMENTS.values():
        print(f"{e.name:16} {e.question:48} {e.method}, {e.data}, {e.steps} steps" + (f", from {e.start}" if e.start else ""))
elif args.what == "board":
    show()
else:
    train("eval")  # the untrained model, on the same checks
    for name in args.names:
        run(name)
    show()
