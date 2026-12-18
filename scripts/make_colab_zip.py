"""Pack what both Colab notebooks need (baselines and training) into circuit_colab.zip.

    python scripts/make_colab_zip.py

Left out on purpose: API keys, checkpoints, and the test photos, so that training cannot touch
the test set even by accident. All labels are included: synthetic circuits are checked against them.
"""

import zipfile

from circuitbench import load_item
from circuitbench.vlm import IMAGES, ROOT

labels = sorted((ROOT / "benchmark/netlists").glob("*.cir"))
dev = [p.stem for p in labels if load_item(p).meta["split"] == "dev"]
files = [
    ROOT / "pyproject.toml", ROOT / "scripts/train.py", ROOT / "scripts/compare_models.py", ROOT / "scripts/experiment.py", ROOT / "scripts/speed_check.py",
    ROOT / "results/training_evals.jsonl", *labels,
    *sorted((ROOT / "circuitbench").glob("*.py")), *sorted((ROOT / "assets/fonts").iterdir()),
    *(next(IMAGES.glob(f"{i}.*")) for i in dev),
    *(p for p in sorted((ROOT / "results/predictions").glob("*/*/clean/*.json")) if p.stem in dev),
]
out = ROOT / "circuit_colab.zip"
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for f in files:
        z.write(f, f.relative_to(ROOT))
print(f"{out.name}: {len(files)} files, {out.stat().st_size / 1e6:.0f} MB, dev photos only ({len(dev)})")
