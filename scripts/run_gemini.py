"""Evaluate the Gemini baseline.

    python scripts/run_gemini.py dev direct     # the reported runs; saved answers are reused for free
    python scripts/run_gemini.py test direct
    python scripts/run_gemini.py test direct --conditions rotate90 blur_grain    # not run yet, costs money

Results and cost: docs/gemini-baseline.md
"""

from __future__ import annotations

import argparse
from collections import Counter

from circuitbench import load_item
from circuitbench.augment import CONDITIONS
from circuitbench.evaluate import evaluate, wilson
from circuitbench.gemini_reader import MODEL_ID, GeminiReader
from circuitbench.vlm import ROOT, SETUPS

ap = argparse.ArgumentParser()
ap.add_argument("split", choices=["dev", "test"])
ap.add_argument("setups", nargs="+", choices=["direct", "steps"])
ap.add_argument("--conditions", nargs="+", default=["clean"], choices=list(CONDITIONS))
ap.add_argument("--model", default=MODEL_ID)
args = ap.parse_args()

items = [load_item(p) for p in sorted((ROOT / "benchmark/netlists").glob("*.cir"))]
items = [i for i in items if i.meta["split"] == args.split]
reader = GeminiReader(args.model)

for name in args.setups:
    for cond in args.conditions:
        recs = reader.run(items, SETUPS[name], cond)
        rows = [evaluate(i, recs[i.id], thinking=False) for i in items]
        n, k = len(rows), int(sum(r["correct"] for r in rows))
        lo, hi = wilson(k, n)
        mean = lambda key: sum(r[key] for r in rows) / n
        print(f"\n== {args.model} {args.split} {name}/{cond}: {k}/{n} correct (95% {lo:.0%}-{hi:.0%}), "
              f"format {mean('format_ok'):.0%}, parts {mean('parts'):.3f}, wiring {mean('wiring'):.3f}")
        print("  ", dict(Counter(r["outcome"] for r in rows)))
        kept = [r for r in rows if r["mistake_kept"] is not None]
        print(f"   drawn mistake kept: {int(sum(r['mistake_kept'] for r in kept))}/{len(kept)}")
        tok = lambda key: sum(recs[i.id].get(key, 0) for i in items)
        print(f"   tokens: {tok('input_tokens')} in, {tok('tokens')} out ({tok('reasoning_tokens')} reasoning), {mean('seconds'):.0f}s per photo")
        for r in rows:
            if not r["correct"]:
                print(f"   {r['id']} [{r['tier']}, {r['mistake']}] {r['outcome']}: parts {r['parts']:.2f} wiring {r['wiring']:.2f}")
