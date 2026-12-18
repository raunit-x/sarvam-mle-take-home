"""Answer the 30 TEST photos, once, with the runs fixed in circuitbench/final_test.py.

    python scripts/run_test.py                    # all three
    python scripts/run_test.py direct trained     # the two quick ones

Needs an NVIDIA GPU: use test_on_colab.ipynb. Answers are saved after every photo, and photos
that already have one are not run again.
"""

import argparse
import gc

import pandas as pd
import torch

from circuitbench.final_test import RUNS, load, reader_for, summary, test_items
from circuitbench.hub import push
from circuitbench.vlm import PREDICTIONS, SETUPS

ap = argparse.ArgumentParser()
ap.add_argument("runs", nargs="*", help=f"from: {', '.join(RUNS)}")
ap.add_argument("--batch", type=int, default=None, help="photos answered at once when thinking")
args = ap.parse_args()
if unknown := set(args.runs) - set(RUNS):
    ap.error(f"unknown run: {', '.join(sorted(unknown))}")

for run in args.runs or RUNS:
    shown, name, adapter = RUNS[run]
    if adapter and not (adapter / "adapter_model.safetensors").exists():
        raise SystemExit(f"{shown}: no trained weights in {adapter}")
    reader, setup = reader_for(run), SETUPS[name]
    todo = [i for i in test_items() if not reader.saved(i, setup)]
    print(f"{shown}: {len(todo)} photos to run", flush=True)
    if not todo:
        continue
    if not torch.cuda.is_available():
        raise SystemExit("This needs an NVIDIA GPU. Run it on Colab with test_on_colab.ipynb.")
    # Direct answers run one at a time, as on dev. Thinking: as many as fit next to the model.
    big = torch.cuda.get_device_properties(0).total_memory > 20e9
    reader.run(todo, setup, batch=1 if name == "direct" else args.batch or (10 if big else 5))
    push(PREDICTIONS / reader.name / name, message=f"test answers, {run}")
    reader._model = None  # free the weights before the next run
    gc.collect()
    torch.cuda.empty_cache()

pd.set_option("display.width", 250, "display.max_columns", 20)
print(summary(load()).round(2).to_string())
