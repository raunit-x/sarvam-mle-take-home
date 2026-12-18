"""How fast does this GPU write long answers? Takes a few minutes. Run it on Colab, not on a laptop.

    python scripts/speed_check.py
"""

import gc
import time
from dataclasses import replace

import torch

from circuitbench.baselines import dev_items
from circuitbench.vlm import MODELS, SETUPS, Reader, model_input

if not torch.cuda.is_available():
    raise SystemExit("This check needs an NVIDIA GPU. Run it on Colab.")

PHOTOS = 10  # what a full comparison has to get through
images = [model_input(i.id, "clean", 1024) for i in dev_items()]
setup = SETUPS["thinking"]
print(torch.cuda.get_device_name(0))
formats = [True] if torch.cuda.is_bf16_supported(including_emulation=False) else [False, True]
for precise in formats:
    reader = Reader(*MODELS["Qwen3.5-4B"])
    reader.precise = precise
    for batch in (1, 5, 10):
        seconds = {}
        try:
            for length in (10, 10, 160):  # the first is a warm-up; the second is time spent reading the photos
                start = time.time()
                reader.generate_batch(images[:batch], replace(setup, max_new_tokens=length))
                seconds[length] = time.time() - start
        except RuntimeError as e:
            print(f"  {batch:2} at once: {str(e)[:70]}", flush=True)
            continue
        rate = 150 * batch / (seconds[160] - seconds[10])
        print(f"  {str(reader._model.dtype)[6:]:9} {batch:2} at once: {rate:6.0f} tokens/s in total, "
              f"about {PHOTOS * 4500 / rate / 60:.0f} min for {PHOTOS} answers of 4,500 tokens", flush=True)
    del reader
    gc.collect()
    torch.cuda.empty_cache()
