"""Build benchmark/redraw_sheet.html: the four drawings still needed (c12, c14, c21, c23).

    python scripts/draw_redraw_sheet.py

Uses the symbols and checks from draw_reference_circuits.py. The expected netlists are
only checked here; the real labels are written from the photos, as drawn.
"""

from __future__ import annotations

import base64
import html
import io
import sys
from pathlib import Path

from draw_reference_circuits import NOTE, Sheet, verify
from PIL import Image

BENCH = Path(__file__).resolve().parents[1] / "benchmark"
OUT = BENCH / "redraw_sheet.html"


def c23():
    s = Sheet(470, 340)
    T, A, B, G = (260, 70), (160, 180), (360, 180), (260, 290)
    s.comp("V", (60, 140), (60, 220), "10V")
    s.wire((60, 140), (60, 70), T)
    s.wire((60, 220), (60, 290), G)
    s.gnd(60, 290)
    s.comp("R", T, A, "1k", side=-1)
    s.comp("R", T, B, "2.2k")
    s.comp("R", A, G, "3.3k", side=-1)
    s.comp("R", B, G, "4.7k")
    s.comp("R", A, B, "10k")
    s.dot(T, A, B, G)
    s.ring(178, 251, 25)
    s.note(150, 325, "big, clear decimal point here", anchor="start")
    return s, """V1 n1 0 10
R1 n1 n2 1k
R2 n1 n3 2.2k
R3 n2 n3 10k
R4 n2 0 3.3k
R5 n3 0 4.7k"""


def c12():
    s = Sheet(560, 300)
    s.comp("V", (60, 120), (60, 200), "5V")
    s.wire((60, 120), (60, 80))
    s.wire((60, 200), (60, 240), (440, 240))
    s.gnd(60, 240)
    s.comp("IEC", (60, 80), (250, 80), "1k")
    s.comp("C", (250, 80), (250, 240), "100n")
    s.comp("IEC", (250, 80), (440, 80), "2.2k")
    s.comp("C", (440, 80), (440, 240), "220p")
    s.text(250, 66, "a", italic=True, size=16)
    s.text(452, 72, "b", italic=True, size=16)
    s.dot((250, 80), (250, 240))
    return s, """V1 n1 0 5
R1 n1 a 1k
C1 a 0 100n
R2 a b 2.2k
C2 b 0 220p"""


def c14():
    s = Sheet(640, 310)
    s.comp("V", (60, 120), (60, 200), "9V")
    s.wire((60, 120), (60, 70))
    s.wire((60, 200), (60, 250), (540, 250))
    s.gnd(60, 250)
    s.comp("R", (60, 70), (210, 70), "10k")
    s.wire((210, 70), (540, 70))
    s.comp("R", (210, 70), (210, 250), "4.7k")
    s.comp("C", (320, 70), (320, 250), "47n")
    s.comp("C", (430, 70), (430, 250), "100p")
    s.comp("R", (540, 70), (540, 250), "22k")
    s.dot(*[(x, y) for x in (210, 320, 430) for y in (70, 250)])
    return s, """V1 n1 0 9
R1 n1 n2 10k
R2 n2 0 4.7k
C1 n2 0 47n
C2 n2 0 100p
R3 n2 0 22k"""


def c21():
    s = Sheet(560, 360)
    s.comp("V", (50, 140), (50, 230), "12V")
    s.wire((50, 140), (50, 60), (260, 60))
    s.wire((50, 230), (50, 310), (470, 310))
    s.gnd(50, 310)
    s.comp("R", (140, 60), (140, 180), "1k")
    s.wire((140, 180), (470, 180))
    s.comp("R", (260, 60), (260, 150), "3.3k")
    s.wire((260, 150), (260, 210))
    s.comp("R", (260, 210), (260, 310), "6.8k")
    s.comp("R", (370, 180), (370, 310), "2.2k")
    s.comp("C", (470, 180), (470, 310), "10n")
    s.dot((140, 60), (370, 180), (260, 310), (370, 310))
    s.ring(260, 180)
    s.note(282, 170, "wires cross: NO dot", anchor="start")
    return s, """V1 n1 0 12
R1 n1 n2 1k
R2 n1 n3 3.3k
R3 n3 0 6.8k
R4 n2 0 2.2k
C1 n2 0 10n"""


# id, function, kind, title, why, paper, pen, camera, "check before you shoot"
CARDS = [
    ("c23", c23, "redraw", "Wheatstone bridge",
     "The 3.3k reads as 33k in the current photo, so a model that reads the page correctly would be marked wrong.",
     "plain", "black or blue pen", "tilted about 30 degrees",
     ["The decimal points in 2.2k, 3.3k and 4.7k are all easy to see.",
      "No a/b node labels on this one."]),
    ("c12", c12, "new", "Two-stage RC ladder",
     "Empty slot. It also adds a third drawing with box resistors and brings the dev set to 10.",
     "graph", "blue pen or pencil", "straight from above",
     ["Both resistors are plain boxes, not zigzags.", "The letters a and b are written at their nodes.",
      "220p: the 0 and the p are separate and readable."]),
    ("c14", c14, "new", "Divider with a load and two small capacitors",
     "Empty slot. It also adds another p (pico) value.",
     "plain", "black pen", "tilted about 40 degrees",
     ["47n and 100p sit next to their own capacitors.", "The n and the p can't be confused."]),
    ("c21", c21, "new", "One crossing without a dot",
     "Empty slot. It also adds a third plain crossing.",
     "lined or plain", "red or green pen", "turned sideways (90 degrees)",
     ["Where the two wires cross there is no dot and no hump: they go straight through.",
      "The other four junctions do have dots."]),
]


def bad_crop() -> str:
    """The unclear value in the current c23 photo, as a data URI (empty if already replaced)."""
    path = BENCH / "unused_photos" / "c23_unclear_decimal.JPEG"
    path = path if path.exists() else BENCH / "images" / "c23.JPEG"
    im = Image.open(path).convert("RGB")
    k = max(im.size) / 1100
    im = im.crop([int(v * k) for v in (340, 385, 460, 455)]).resize((360, 210))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


STYLE = f"""
 body {{ font-family: Helvetica, Arial, sans-serif; margin: 0; background: #f4f3ef; color: #1b1b1b; line-height: 1.5; }}
 main {{ max-width: 900px; margin: auto; padding: 28px 24px 60px; }}
 h1 {{ font-size: 25px; margin: 0 0 8px; }} h2 {{ font-size: 19px; margin: 0; }}
 .red {{ color: {NOTE}; font-style: italic; }}
 section {{ background: #fff; border: 1px solid #ddd; border-radius: 8px; padding: 18px 22px; margin: 18px 0; break-inside: avoid; }}
 .id {{ font-family: ui-monospace, Menlo, monospace; }}
 .chip {{ font-size: 12px; font-weight: normal; padding: 2px 9px; border-radius: 10px; background: #e6effc; color: #1c4f9c; vertical-align: middle; }}
 .chip.redraw {{ background: #fde7e7; color: #a11; }}
 svg {{ display: block; margin: 12px auto; height: auto; max-width: 100%; }}
 table {{ border-collapse: collapse; margin: 8px 0 12px; }} td {{ padding: 2px 18px 2px 0; vertical-align: top; }}
 td:first-child {{ color: #666; }}
 figure {{ margin: 12px 0; }} figure img {{ width: 220px; max-width: 100%; border-radius: 6px; display: block; }} figcaption {{ font-size: 13px; color: #666; }}
 label {{ display: block; margin: 5px 0; }}
 ol, ul {{ padding-left: 22px; }} code {{ background: #eee; padding: 1px 5px; border-radius: 4px; }}
"""


def main() -> int:
    problems, cards = [], []
    for cid, fn, kind, title, why, paper, pen, camera, checks in CARDS:
        sheet, netlist = fn()
        problems += verify(cid, "none", netlist) + [f"{cid}: {p}" for p in sheet.overlaps()]
        crop = (f'<figure><img src="{bad_crop()}" alt="Handwritten value that looks like 33k">'
                "<figcaption>Current photo: meant to be 3.3k</figcaption></figure>") if cid == "c23" else ""
        boxes = "".join(f'<label><input type="checkbox"> {html.escape(c)}</label>' for c in checks)
        cards.append(f"""<section id="{cid}">
 <h2><span class="id">{cid}</span> {html.escape(title)} <span class="chip {kind}">{kind}</span></h2>
 <p>{html.escape(why)}</p>{crop}
 {sheet.svg()}
 <table><tr><td>Paper</td><td>{paper}</td></tr><tr><td>Pen</td><td>{pen}</td></tr><tr><td>Photo</td><td>{camera}</td></tr></table>
 <b>Check before you take the photo</b>{boxes}
</section>""")
    if problems:
        print("\n".join(problems))
        return 1
    OUT.write_text(f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Redraw sheet: 4 circuits</title><style>{STYLE}</style></head><body><main>
<h1>Redraw sheet: 4 circuits</h1>
<p>One redraw (c23) and three new drawings (c12, c14, c21). Together they complete the 40.</p>
<ul>
 <li><b>Copy only the black ink.</b> <span class="red">Red notes and dashed rings</span> are reminders, so leave them off the paper.</li>
 <li>One circuit per page. Don't write the circuit number or the netlist on it.</li>
 <li>Draw at your normal neatness, and keep the whole circuit in frame.</li>
 <li>Use the normal phone camera: no scan app, no filters. If you don't have the suggested paper or pen, use what you have.</li>
</ul>
{"".join(cards)}
<section><h2>When you're done</h2>
<ol><li>Put the four photos in <code>benchmark/incoming/</code>. Any file names and any rotation are fine.</li>
<li>Tell Claude they're there. If you changed a value or a connection on purpose, say which one.</li></ol>
<p>Claude will then match each photo to its slot, write the labels from what is actually on the page, and run the checks.</p>
</section></main></body></html>""")
    print(f"wrote {OUT} ({len(CARDS)} circuits, all netlists pass the rule check)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
