"""Draw docs/synthetic_notebook.jpg: real dev photos (top row) above "notebook" drawings.

    python scripts/draw_synthetic_samples.py
"""

from PIL import Image, ImageOps

from circuitbench.synth import make
from circuitbench.vlm import IMAGES, ROOT

DEV = ["c04", "c16", "c28", "c40"]  # never test photos
SEEDS = [1, 5, 25, 29, 41, 42, 46, 49]
W, H = 480, 370

tiles = [ImageOps.exif_transpose(Image.open(next(IMAGES.glob(f"{i}.*")))).convert("RGB") for i in DEV]
tiles += [make(seed, look="notebook").image for seed in SEEDS]
sheet = Image.new("RGB", (4 * W, 3 * H), "white")
for n, tile in enumerate(tiles):
    tile.thumbnail((W - 10, H - 10))
    sheet.paste(tile, (n % 4 * W + (W - tile.width) // 2, n // 4 * H + (H - tile.height) // 2))
sheet.save(ROOT / "docs/synthetic_notebook.jpg", quality=88)
