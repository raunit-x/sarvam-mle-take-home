"""Does the model copy odd drawings or correct them? See circuitbench/pairs.py.

    python scripts/pair_test.py --adapter runs/sft1/step-0150 --n 20
    python scripts/pair_test.py --n 20                    # the untrained model

Answers are saved in results/pairs/ and reused, so a stopped run continues where it was.
"""

from __future__ import annotations

import argparse
import json
from hashlib import sha256
from pathlib import Path

import pandas as pd

from circuitbench.pairs import ODDITIES, grade, make_pair, summary
from circuitbench.synth import LOOKS
from circuitbench.vlm import MODELS, ROOT, SETUPS, Reader

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen3.5-4B", choices=list(MODELS))
ap.add_argument("--adapter", type=Path, default=None)
ap.add_argument("--look", default="classic", choices=LOOKS)
ap.add_argument("--n", type=int, default=20, help="pairs per odd change")
ap.add_argument("--kinds", nargs="+", default=list(ODDITIES), choices=list(ODDITIES))
args = ap.parse_args()

reader = Reader(*MODELS[args.model], adapter=args.adapter)
out = ROOT / "results" / "pairs" / f"{reader.name}-{args.look}.jsonl"
out.parent.mkdir(parents=True, exist_ok=True)
rows = [json.loads(line) for line in out.read_text().splitlines()] if out.exists() else []
saved = {(r["oddity"], r["seed"], r["images"]): r for r in rows}

grades = []
for seed in range(args.n):  # all kinds in turn, so that a partial run is still balanced
    for oddity in args.kinds:
        pair = make_pair(seed, oddity, args.look)
        images = sha256(pair.normal.tobytes() + pair.odd.tobytes() + SETUPS["direct"].prompt.encode()).hexdigest()[:16]
        rec = saved.get((oddity, seed, images))
        if rec is None:
            answers = [reader.generate(im, SETUPS["direct"]) for im in (pair.normal, pair.odd)]
            rec = {"oddity": oddity, "seed": seed, "images": images,
                   "normal_label": pair.normal_netlist, "odd_label": pair.odd_netlist,
                   "normal_answer": answers[0]["output"], "odd_answer": answers[1]["output"],
                   "seconds": answers[0]["seconds"] + answers[1]["seconds"]}
            with open(out, "a") as f:
                f.write(json.dumps(rec) + "\n")
        grades.append(grade(pair, rec["normal_answer"], rec["odd_answer"]))
    print(f"{seed + 1}/{args.n}", flush=True)

table = pd.DataFrame(summary(grades) + [r | {"oddity": "ALL"} for r in summary(grades, lambda g: "all")])
print(f"\n{reader.name}, {args.look} drawings\n{table.to_string(index=False)}")
print("\ncopied, corrected, other: the odd drawing, where the normal twin was read fully right."
      "\nodd_invented, corrected_all: each direction of the swap, over all pairs.")
