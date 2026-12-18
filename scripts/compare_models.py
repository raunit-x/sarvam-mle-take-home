"""Run open models of about the same size on the DEV photos.

    python scripts/compare_models.py                                    # everything not yet saved
    python scripts/compare_models.py "Qwen3.5-4B" --setups thinking     # just one

Reasoning setups may write up to 32,000 tokens per photo, so use a real GPU for them
(baselines_on_colab.ipynb). Answers are saved after every photo.
"""

import argparse
import gc

import pandas as pd

from circuitbench.baselines import dev_items, load, setups_for, summary
from circuitbench.vlm import MODELS, SETUPS, Reader

ap = argparse.ArgumentParser()
ap.add_argument("models", nargs="*", help=f"from: {', '.join(MODELS)}")
ap.add_argument("--setups", nargs="+", choices=list(SETUPS), default=list(SETUPS))
ap.add_argument("--batch", type=int, default=None, help="photos answered at once by the reasoning setups")
args = ap.parse_args()


def batch_size() -> int:
    """As many long answers as fit next to the model: 10 on an L4 or A100, 5 on a T4."""
    import torch

    if not torch.cuda.is_available():
        return 1
    return 10 if torch.cuda.get_device_properties(0).total_memory > 20e9 else 5



for name in args.models or MODELS:
    reader = Reader(*MODELS[name])
    for setup in setups_for(name):
        if setup in args.setups:
            todo = [i for i in dev_items() if not reader.saved(i, SETUPS[setup])]
            print(f"{name}, {setup}: {len(todo)} photos to run", flush=True)
            # Direct answers are short, and stay exactly repeatable when run one at a time.
            batch = 1 if setup == "direct" or not todo else args.batch or batch_size()
            reader.run(todo, SETUPS[setup], batch=batch)
    if reader._model is not None:  # free the weights before the next model
        import torch

        reader._model = None
        gc.collect()
        torch.cuda.empty_cache() if torch.cuda.is_available() else torch.mps.empty_cache()

pd.set_option("display.width", 250, "display.max_columns", 20)
print(summary(load()).round(2).to_string())
