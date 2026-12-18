"""Train a LoRA adapter on synthetic circuits.

    python scripts/train.py sft  --run sft  --steps 300
    python scripts/train.py grpo --run grpo --steps 100 --adapter runs/sft/step-0300
    python scripts/train.py dpo  --run dpo  --steps 100 --adapter runs/sft/step-0300
    python scripts/train.py eval --adapter runs/grpo/step-0100     # synthetic validation + real dev
    python scripts/train.py upload --run sft                       # send a finished run to W&B

Never reads the test photos.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from circuitbench.evaluate import evaluate
from circuitbench.experiments import is_complete
from circuitbench.hub import push_scores
from circuitbench.photos import FOLDS, dev_photos, held_out
from circuitbench.reward import reward
from circuitbench.synth import LOOKS
from circuitbench.track import Tracker, saved_eval, upload
from circuitbench.train import Trainer, seed_everything, validate
from circuitbench.vlm import MODELS, ROOT, SETUPS, Reader

ap = argparse.ArgumentParser()
ap.add_argument("kind", choices=["sft", "grpo", "dpo", "eval", "upload"])
ap.add_argument("--model", default="Qwen3.5-4B", choices=list(MODELS))
ap.add_argument("--run", default=None)
ap.add_argument("--adapter", type=Path, default=None)
ap.add_argument("--resume", action="store_true", help="continue from the last checkpoint of --run, if any")
ap.add_argument("--steps", type=int, default=100)
ap.add_argument("--lr", type=float, default=None)
ap.add_argument("--accumulate", type=int, default=None)
ap.add_argument("--first-seed", type=int, default=None)
ap.add_argument("--look", default="classic", choices=LOOKS, help="style of the training drawings (sft, grpo, dpo); eval uses both")
ap.add_argument("--fold", type=int, default=None, help="train on real dev photos with this fold held out, or score on that fold")
ap.add_argument("--every", type=int, default=50)
ap.add_argument("--k", type=int, default=None, help="answers sampled per photo (default: 4 for grpo, 8 for dpo)")
ap.add_argument("--n", type=int, default=40, help="synthetic validation circuits (eval)")
args = ap.parse_args()
seed_everything()

if args.kind == "upload":
    start = f"{args.adapter.parent.name}-{args.adapter.name}" if args.adapter else args.model
    upload(args.run, start, {"model": args.model, "start": start})
elif args.kind == "eval":
    reader = Reader(*MODELS[args.model], adapter=args.adapter)
    if (done := saved_eval(reader.name)) and is_complete(done):
        print(f"{reader.name}: already scored")
        raise SystemExit(0)
    # A fold is scored on its own two photos and on its own fifth of the synthetic circuits.
    dev = dev_photos() if args.fold is None else held_out(args.fold)
    n, first = (args.n, 0) if args.fold is None else (args.n // FOLDS, args.fold * (args.n // FOLDS))
    recs = reader.run(dev, SETUPS["direct"])
    df = pd.DataFrame([evaluate(i, recs[i.id], thinking=False) for i in dev])
    print(df[["id", "tier", "mistake", "outcome", "parts", "wiring"]].round(2).to_string(index=False))
    result = {"name": reader.name, "dev_correct": int(df.correct.sum()), "dev_n": len(df),
              "dev_parts": round(df.parts.mean(), 3), "dev_wiring": round(df.wiring.mean(), 3),
              "dev_reward": round(sum(reward(recs[i.id]["output"], i.netlist) for i in dev) / len(dev), 3),
              "synthetic_n": n, "synthetic": validate(reader, n, "classic", first),
              "synthetic_notebook": validate(reader, n, "notebook", first)}
    out = ROOT / "results" / "training_evals.jsonl"
    with open(out, "a") as f:
        f.write(json.dumps(result) + "\n")
    print(json.dumps(result, indent=1))
    if args.adapter:  # add the scores to the run that made this checkpoint
        tracker = Tracker(args.adapter.parent.name)
        tracker.eval(int(args.adapter.name.split("-")[-1]), result)
        tracker.finish()
    push_scores(reader.name)
else:
    options = {k: v for k, v in {"accumulate": args.accumulate, "first_seed": args.first_seed, "k": args.k}.items() if v is not None}
    if args.resume and (ROOT / "runs" / (args.run or args.kind) / f"step-{args.steps:04d}" / "adapter_model.safetensors").exists():
        print(f"{args.run or args.kind}: already trained")
        raise SystemExit(0)
    trainer = Trainer(args.model, ROOT / "runs" / (args.run or args.kind), args.adapter,
                      lr=args.lr or {"sft": 1e-4, "grpo": 2e-5, "dpo": 2e-5}[args.kind], resume=args.resume, look=args.look, fold=args.fold)
    if args.kind == "sft":
        trainer.sft(args.steps, every=args.every, **options)
    else:
        {"grpo": trainer.grpo, "dpo": trainer.dpo}[args.kind](args.steps, every=args.every, **options)
    trainer.tracker.finish()
