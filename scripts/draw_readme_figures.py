"""Draw the two photo figures in the README: the example at the top and the benchmark gallery.

    python scripts/draw_readme_figures.py

Writes docs/figures/example.jpg and docs/figures/benchmark.jpg. The netlists in the
example are the saved answers in results/predictions, not retyped. The diagrams in
docs/figures/*.svg are drawn by hand and are not made here.
"""

import json
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "docs" / "figures"

# Drawn at twice the size GitHub shows them, so they stay sharp on high-density screens.
INK = (31, 35, 40)
MUTED = (89, 99, 110)
LINE = (209, 217, 224)
CARD = (246, 248, 250)
RED = (207, 34, 46)
RED_BG = (255, 235, 233)
GREEN = (26, 127, 55)
GREEN_BG = (230, 246, 234)


def font(name, size, index=0):
    for folder in ("/System/Library/Fonts", "/Library/Fonts"):
        path = Path(folder) / name
        if path.exists():
            return ImageFont.truetype(str(path), size, index=index)
    return ImageFont.load_default(size)


SANS = lambda size: font("HelveticaNeue.ttc", size, 0)
SANS_MED = lambda size: font("HelveticaNeue.ttc", size, 10)
MONO = lambda size: font("Menlo.ttc", size, 0)


def photo(cid):
    """The benchmark photo, upright."""
    return ImageOps.exif_transpose(Image.open(ROOT / "benchmark" / "images" / f"{cid}.JPEG")).convert("RGB")


def photo_fit(cid, box, size):
    """The photo cropped to box, first widened to the aspect of size so nothing in box is cut."""
    im = photo(cid)
    w, h = im.size
    x0, y0, x1, y1 = box[0] * w, box[1] * h, box[2] * w, box[3] * h
    aspect = size[0] / size[1]
    if (x1 - x0) / (y1 - y0) < aspect:
        grow = (y1 - y0) * aspect - (x1 - x0)
        x0, x1 = x0 - grow / 2, x1 + grow / 2
    else:
        grow = (x1 - x0) / aspect - (y1 - y0)
        y0, y1 = y0 - grow / 2, y1 + grow / 2
    # Slide the window back inside the photo; if it is still too big, fit() trims the excess.
    if x0 < 0: x1, x0 = x1 - x0, 0
    if x1 > w: x0, x1 = max(0, x0 - (x1 - w)), w
    if y0 < 0: y1, y0 = y1 - y0, 0
    if y1 > h: y0, y1 = max(0, y0 - (y1 - h)), h
    return ImageOps.fit(im.crop((int(x0), int(y0), int(x1), int(y1))), size, Image.LANCZOS)


def rounded(im, radius):
    mask = Image.new("L", im.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, im.width - 1, im.height - 1), radius, fill=255)
    out = Image.new("RGBA", im.size)
    out.paste(im, (0, 0), mask)
    return out


def answer(model, cid):
    text = json.loads((ROOT / "results" / "predictions" / model / "direct" / "clean" / f"{cid}.json").read_text())["output"]
    return [line for line in text.strip().strip("`").splitlines() if line.strip()]


def label(cid):
    lines = (ROOT / "benchmark" / "netlists" / f"{cid}.cir").read_text().splitlines()
    return [line for line in lines if line.strip() and not line.startswith("*")]


def draw_example():
    """c20: a wire shorts the capacitor. The label keeps the short; untrained Qwen removes it."""
    cid = "c20"
    W, pad, gap = 1760, 40, 28
    rows = [
        ("As drawn (the label)", label(cid), None, None),
        ("Qwen3.5-4B, untrained", answer("Qwen3.5-4B", cid), "short removed", RED),
        ("Qwen3.5-4B, fine-tuned", answer("sft1-step-0150", cid), "short kept", GREEN),
    ]
    code_f, head_f, tag_f = MONO(28), SANS_MED(24), SANS_MED(23)
    line_h, card_pad, card_gap = 38, 18, 14
    card_h = card_pad * 2 + 34 + 8 + line_h * 3
    H = pad * 2 + card_h * 3 + card_gap * 2

    pic_h = H - pad * 2
    pic = photo_fit(cid, (0.02, 0.13, 0.98, 0.50), (int(pic_h * 1.8), pic_h))
    canvas = Image.new("RGB", (W, H), "white")
    canvas.paste(rounded(pic, 18), (pad, pad), rounded(pic, 18))
    d = ImageDraw.Draw(canvas)
    d.rounded_rectangle((pad, pad, pad + pic.width, pad + pic.height), 18, outline=LINE, width=2)

    x0 = pad + pic.width + gap
    drawn = [re.sub(r"\s+", " ", line) for line in rows[0][1]]
    for i, (title, lines, verdict, colour) in enumerate(rows):
        y0 = pad + i * (card_h + card_gap)
        d.rounded_rectangle((x0, y0, W - pad, y0 + card_h), 14, fill=CARD, outline=LINE, width=2)
        d.text((x0 + card_pad, y0 + card_pad), title, font=head_f, fill=MUTED)
        if verdict:
            tw = d.textlength(verdict, font=tag_f)
            bg = RED_BG if colour == RED else GREEN_BG
            px1, py0 = W - pad - card_pad, y0 + card_pad - 6
            d.rounded_rectangle((px1 - tw - 48, py0, px1, py0 + 38), 19, fill=bg)
            cx, cy = px1 - tw - 28, py0 + 19
            d.ellipse((cx - 7, cy - 7, cx + 7, cy + 7), fill=colour)
            d.text((px1 - tw - 13, py0 + 7), verdict, font=tag_f, fill=colour)
        for j, line in enumerate(lines):
            ly = y0 + card_pad + 34 + 8 + j * line_h
            wrong = colour == RED and re.sub(r"\s+", " ", line) != drawn[j].replace("n1", "1")
            if wrong:
                d.rounded_rectangle((x0 + card_pad - 8, ly - 4, W - pad - card_pad, ly + line_h - 8), 6, fill=RED_BG)
            d.text((x0 + card_pad, ly), line, font=code_f, fill=RED if wrong else INK)

    OUT.mkdir(parents=True, exist_ok=True)
    canvas.save(OUT / "example.jpg", quality=90, subsampling=0)


GALLERY = [
    ("c14", (0.00, 0.05, 1.00, 0.68), "Red pen, slanted, low resolution"),
    ("c23", (0.02, 0.22, 0.95, 0.92), "Wheatstone bridge"),
    ("c29", (0.04, 0.00, 1.00, 0.58), "Diode bridge, three grounds"),
    ("c05", (0.12, 0.02, 0.88, 0.92), "Inductor, polarity unmarked"),
    ("c38", (0.00, 0.03, 1.00, 0.48), "Mistake: broken wire"),
    ("c31", (0.03, 0.22, 0.99, 0.63), "Mistake: source shorted"),
]


def draw_gallery():
    W, pad, gap, cols = 1760, 0, 20, 3
    tw = (W - pad * 2 - gap * (cols - 1)) // cols
    th = int(tw * 0.62)
    cap_f, id_f = SANS(26), SANS_MED(26)
    cap_h = 52
    rows = (len(GALLERY) + cols - 1) // cols
    H = pad * 2 + rows * (th + cap_h) + (rows - 1) * gap
    canvas = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(canvas)
    for k, (cid, box, caption) in enumerate(GALLERY):
        x = pad + (k % cols) * (tw + gap)
        y = pad + (k // cols) * (th + cap_h + gap)
        tile = rounded(photo_fit(cid, box, (tw, th)), 14)
        canvas.paste(tile, (x, y), tile)
        d.rounded_rectangle((x, y, x + tw, y + th), 14, outline=LINE, width=2)
        d.text((x + 2, y + th + 14), cid, font=id_f, fill=INK)
        d.text((x + 2 + d.textlength(cid + "  ", font=id_f), y + th + 14), caption, font=cap_f, fill=MUTED)
    canvas.save(OUT / "benchmark.jpg", quality=88, subsampling=0)


if __name__ == "__main__":
    draw_example()
    draw_gallery()
    print("wrote", OUT / "example.jpg", "and", OUT / "benchmark.jpg")
