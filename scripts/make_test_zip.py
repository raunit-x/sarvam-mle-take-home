"""Pack what test_on_colab.ipynb needs into circuit_test_colab.zip.

    python scripts/make_test_zip.py

Separate from make_colab_zip.py, so that the zip used for training never holds a test photo.
Photos go in as the exact pixels the model sees (1024 px, lossless PNG). JPEGs can decode a little
differently on another machine, and then the answers would not be recognised back here.
"""

import io
import zipfile

from circuitbench.final_test import CHECKPOINT, test_items
from circuitbench.vlm import PREDICTIONS, ROOT, SETUPS, model_input

items = test_items()
side = {s.max_side for s in SETUPS.values()}
assert len(side) == 1, "setups use different image sizes"
files = [
    ROOT / "pyproject.toml", ROOT / "scripts/run_test.py",
    *(ROOT / "benchmark/netlists" / f"{i.id}.cir" for i in items),
    *sorted((ROOT / "circuitbench").glob("*.py")), *sorted((ROOT / "assets/fonts").iterdir()),
    CHECKPOINT / "adapter_config.json", CHECKPOINT / "adapter_model.safetensors",
    # Test answers that already exist: Gemini as the reference, and any finished Qwen run.
    *(p for i in items for p in sorted(PREDICTIONS.glob(f"*/*/clean/{i.id}.json"))),
]
out = ROOT / "circuit_test_colab.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for f in files:
        z.write(f, f.relative_to(ROOT))
    for i in items:
        png = io.BytesIO()
        model_input(i.id, "clean", *side).save(png, "PNG")
        z.writestr(f"benchmark/images/{i.id}.png", png.getvalue())
print(f"{out.name}: {len(files) + len(items)} files, {out.stat().st_size / 1e6:.0f} MB, {len(items)} test photos")
