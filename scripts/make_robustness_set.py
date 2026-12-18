"""Build benchmark/robustness/<condition>/cNN.jpg from the TEST photos.

    python scripts/make_robustness_set.py

Labels are the same benchmark/netlists/cNN.cir files. `clean` is the same photo at the
same resolution, so each distortion is compared like for like. Report the paired score
drop per condition; never count these images as extra benchmark items.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image

from circuitbench import load_item
from circuitbench.augment import CONDITIONS, distort

ROOT = Path(__file__).resolve().parents[1] / "benchmark"


def main() -> None:
    items = [load_item(p) for p in sorted((ROOT / "netlists").glob("*.cir"))]
    test = [i for i in items if i.meta.get("split") == "test"]
    out = ROOT / "robustness"
    for name in CONDITIONS:
        (out / name).mkdir(parents=True, exist_ok=True)
        for old in (out / name).glob("c[0-9][0-9].jpg"):
            old.unlink()  # drop images of circuits that left the test split
    for item in test:
        photos = [p for p in (ROOT / "images").glob(f"{item.id}.*")]
        if len(photos) != 1:
            raise SystemExit(f"{item.id}: expected one photo, found {len(photos)}")
        with Image.open(photos[0]) as im:
            im.load()
            for name in CONDITIONS:
                distort(im, item.id, name).save(out / name / f"{item.id}.jpg", "JPEG", quality=92)
    print(f"{len(test)} test circuits x {len(CONDITIONS)} conditions -> {out}")


if __name__ == "__main__":
    main()
