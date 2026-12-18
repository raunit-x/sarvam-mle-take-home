"""Build benchmark/reference_circuits_hard_mistakes.html: drawings to copy for c23-c40.

    python scripts/draw_reference_circuits.py

Each card has a schematic to copy onto paper by hand, plus the netlist (with metadata)
that matches it exactly. Before writing the page, every netlist goes through the rule
checker: clean circuits must pass, and each mistake must trigger its expected rule.
"""

from __future__ import annotations

import html
import math
import sys
from pathlib import Path

from circuitbench import check, parse_netlist
from circuitbench.mistakes import EXPECTED_RULES

OUT = Path(__file__).resolve().parents[1] / "benchmark" / "reference_circuits_hard_mistakes.html"
INK = "#1b1b1b"
NOTE = "#c62828"  # reference-only annotations: never drawn on the paper

# Half-length of each symbol's body along the component axis.
HALF = {"R": 22, "IEC": 22, "C": 5, "L": 24, "D": 10, "V": 16, "I": 16, "B": 7}


class Sheet:
    def __init__(self, w: int, h: int):
        self.w, self.h, self.els = w, h, []
        self.segs, self.bodies = [], []  # for overlaps()

    # ---- primitives -------------------------------------------------------
    def wire(self, *pts):
        self.segs += zip(pts, pts[1:])
        p = " ".join(f"{x},{y}" for x, y in pts)
        self.els.append(f'<polyline points="{p}" fill="none"/>')

    def dot(self, *pts):
        for x, y in pts:
            self.els.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{INK}" stroke="none"/>')

    def text(self, x, y, s, anchor="middle", size=14, color=INK, italic=False, weight="normal"):
        style = "font-style:italic;" if italic else ""
        self.els.append(
            f'<text x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}" font-size="{size}" '
            f'fill="{color}" stroke="none" font-weight="{weight}" style="{style}">{html.escape(s)}</text>'
        )

    def gnd(self, x, y):
        self.els.append(
            f'<path d="M{x},{y} v14 M{x-13},{y+14} h26 M{x-8},{y+20} h16 M{x-3},{y+26} h6" fill="none"/>'
        )

    def flag(self, x, y, s):
        """Net label: a bar at (x, y) with the name above it."""
        self.els.append(f'<path d="M{x-14},{y} h28" fill="none" stroke-width="2.5"/>')
        self.text(x, y - 7, s, weight="bold")

    def note(self, x, y, s, anchor="middle"):
        self.text(x, y, s, anchor=anchor, size=12, color=NOTE, italic=True)

    def ring(self, x, y, r=13):
        self.els.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="none" stroke="{NOTE}" stroke-dasharray="3 3" stroke-width="1.5"/>')

    # ---- components ---------------------------------------------------------
    def comp(self, kind, p1, p2, label="", side=1, name=""):
        """Two-terminal part from p1 to p2.

        Polar parts: V/B -> p1 is '+'; I -> arrow points p1 to p2; D -> p1 is the anode.
        Label goes on the side given by `side` (1 = above a rightward part / right of a
        downward part; -1 = the other side).
        """
        (x1, y1), (x2, y2) = p1, p2
        dx, dy = x2 - x1, y2 - y1
        length = math.hypot(dx, dy)
        ux, uy = dx / length, dy / length
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        h = HALF[kind]
        self.wire(p1, (mx - ux * h, my - uy * h))
        self.wire((mx + ux * h, my + uy * h), p2)
        self.bodies.append((kind, label or name, mx, my, ux, uy, h))
        ang = math.degrees(math.atan2(dy, dx))
        body = {
            "R": '<polyline points="-22,0 -18,-7 -11,7 -4,-7 3,7 10,-7 17,7 22,0" fill="none"/>',
            "IEC": '<rect x="-22" y="-8" width="44" height="16" fill="white"/>',
            "C": '<path d="M-5,-14 v28 M5,-14 v28" fill="none" stroke-width="2.5"/>',
            "L": '<path d="M-24,0 a6,6 0 0 1 12,0 a6,6 0 0 1 12,0 a6,6 0 0 1 12,0 a6,6 0 0 1 12,0" fill="none"/>',
            "D": f'<path d="M-10,-10 L-10,10 L10,0 Z" fill="white"/><path d="M10,-10 v20" fill="none" stroke-width="2.5"/>',
            "V": '<circle r="16" fill="white"/>',
            "I": f'<circle r="16" fill="white"/><path d="M-9,0 H6" fill="none"/><path d="M10,0 L3,-5 L3,5 Z" fill="{INK}"/>',
            # battery: long thin plate = + (p1 side), short thick plate = -
            "B": '<path d="M-7,-15 v30 M3,-15 v30" fill="none" stroke-width="1.8"/>'
                 '<path d="M-3,-7 v14 M7,-7 v14" fill="none" stroke-width="4.5"/>',
        }[kind]
        self.els.append(f'<g transform="translate({mx:.1f},{my:.1f}) rotate({ang:.1f})">{body}</g>')
        if kind in ("V", "B"):  # upright +/- signs, + on the p1 side
            off = 8 if kind == "V" else 16
            nx_, ny_ = (uy, -ux)
            px, py = (mx - ux * off, my - uy * off) if kind == "V" else (mx - ux * 9 + nx_ * off, my - uy * 9 + ny_ * off)
            qx, qy = (mx + ux * off, my + uy * off) if kind == "V" else (mx + ux * 9 + nx_ * off, my + uy * 9 + ny_ * off)
            self.text(px, py + 5, "+", size=15, weight="bold")
            self.text(qx, qy + 5, "−", size=15, weight="bold")
        lines = [s for s in (name, label) if s]
        if lines:
            nx_, ny_ = uy * side, -ux * side
            extra = {"V": 26, "I": 26, "B": 30, "C": 22, "D": 20}.get(kind, 18)
            tx, ty = mx + nx_ * extra, my + ny_ * extra
            anchor = "start" if nx_ > 0.35 else "end" if nx_ < -0.35 else "middle"
            ty += 5 - (len(lines) - 1) * 8 + (ny_ * 6 if abs(nx_) <= 0.35 else 0)
            for i, s in enumerate(lines):
                self.text(tx, ty + i * 16, s, anchor=anchor, weight="bold" if (name and i == 0 and len(lines) > 1) else "normal")

    def overlaps(self) -> list[str]:
        """Wires drawn through a part's body: on paper that would short the part."""
        bad = []
        for kind, label, mx, my, ux, uy, h in self.bodies:
            for (x1, y1), (x2, y2) in self.segs:
                for i in range(201):
                    x, y = x1 + (x2 - x1) * i / 200 - mx, y1 + (y2 - y1) * i / 200 - my
                    if abs(x * ux + y * uy) < h - 1 and abs(x * uy - y * ux) < 7:
                        bad.append(f"wire passes through {kind} {label}")
                        break
        return bad

    def svg(self) -> str:
        return (
            f'<svg viewBox="0 0 {self.w} {self.h}" style="width:min(100%, {self.w * 1.25:.0f}px)" xmlns="http://www.w3.org/2000/svg" '
            f'stroke="{INK}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" '
            f'font-family="Helvetica, Arial, sans-serif">{"".join(self.els)}</svg>'
        )


# =============================================================================
# The circuits. Each returns (Sheet, netlist text).
# =============================================================================

def c23():
    s = Sheet(470, 340)
    T, A, B, G = (260, 70), (160, 180), (360, 180), (260, 290)
    s.comp("V", (60, 140), (60, 220), "10V")
    s.wire((60, 140), (60, 70), T)
    s.wire((60, 220), (60, 290), G)
    s.gnd(60, 290)
    s.comp("R", T, A, "1k", side=1)
    s.comp("R", T, B, "2.2k", side=1)
    s.comp("R", A, G, "3.3k", side=-1)
    s.comp("R", B, G, "4.7k", side=-1)
    s.comp("R", A, B, "10k", side=1)
    s.dot(T, A, B, G)
    s.text(145, 186, "a", anchor="end", italic=True, size=16)
    s.text(375, 186, "b", anchor="start", italic=True, size=16)
    return s, """V1 n1 0 10
R1 n1 a 1k
R2 n1 b 2.2k
R3 a 0 3.3k
R4 b 0 4.7k
R5 a b 10k"""


def c24():
    s = Sheet(600, 350)
    s.comp("V", (40, 140), (40, 220), "8V")
    s.wire((40, 140), (40, 60), (370, 60))
    s.wire((40, 220), (40, 300), (540, 300))
    s.gnd(40, 300)
    s.text(205, 50, "Vref", italic=True, size=15)
    A, B, C = (130, 180), (250, 180), (370, 180)
    s.comp("IEC", A, (130, 300), "2k", side=-1)
    s.comp("IEC", A, (130, 60), "2k", side=1)
    s.comp("IEC", A, B, "1k")
    s.comp("IEC", B, (250, 300), "2k", side=-1)
    s.comp("IEC", B, C, "1k")
    s.comp("IEC", C, (370, 60), "2k", side=1)
    s.wire(C, (540, 180))
    s.comp("IEC", (460, 180), (460, 300), "10k", side=-1)
    s.comp("C", (540, 180), (540, 300), "100n", side=-1)
    s.text(500, 170, "out", italic=True, size=15)
    s.dot(A, B, C, (460, 180), (130, 60), (130, 300), (250, 300), (460, 300))
    return s, """V1 vref 0 8
R1 n1 0 2k
R2 n1 vref 2k
R3 n1 n2 1k
R4 n2 0 2k
R5 n2 out 1k
R6 out vref 2k
R7 out 0 10k
C1 out 0 100n"""


def c25():
    s = Sheet(740, 310)
    # left block: supply + indicator
    s.comp("V", (60, 120), (60, 220), "12V")
    s.wire((60, 120), (60, 70), (240, 70), (240, 50))
    s.flag(240, 50, "VCC")
    s.gnd(60, 220)
    s.comp("R", (150, 70), (150, 150), "470", side=-1)
    s.comp("D", (150, 150), (150, 230), side=-1)
    s.gnd(150, 230)
    s.dot((150, 70))
    s.note(170, 290, "two separate drawings: no wire between them")
    # right block: fed only through the VCC label
    s.flag(400, 50, "VCC")
    s.wire((400, 50), (400, 80))
    s.comp("R", (400, 80), (400, 170), "10k", side=-1)
    s.comp("R", (400, 170), (400, 260), "10k", side=-1)
    s.gnd(400, 260)
    s.wire((400, 170), (480, 170))
    s.comp("C", (480, 170), (480, 260), "1µ", side=1)
    s.gnd(480, 260)
    s.comp("R", (480, 170), (590, 170), "4.7k")
    s.comp("C", (590, 170), (590, 260), "100n", side=1)
    s.gnd(590, 260)
    s.wire((590, 170), (680, 170))
    s.comp("R", (680, 170), (680, 260), "100k", side=1)
    s.gnd(680, 260)
    s.text(635, 160, "out", italic=True, size=15)
    s.dot((400, 170), (480, 170), (590, 170))
    return s, """V1 vcc 0 12
R1 vcc n1 470
D1 n1 0
R2 vcc n2 10k
R3 n2 0 10k
C1 n2 0 1u
R4 n2 out 4.7k
C2 out 0 100n
R5 out 0 100k"""


def c26():
    s = Sheet(620, 380)
    s.comp("V", (40, 140), (40, 240), "9V")
    s.wire((40, 140), (40, 60), (460, 60))
    s.wire((40, 240), (40, 320), (540, 320))
    s.gnd(40, 320)
    s.wire((150, 180), (540, 180))  # the horizontal net that the branches cross
    s.comp("D", (150, 180), (150, 320), side=-1)
    # branch 1: crosses WITHOUT a dot
    s.comp("R", (220, 60), (220, 140), "1k")
    s.wire((220, 140), (220, 220))
    s.comp("R", (220, 220), (220, 320), "2.2k")
    # branch 2: joins WITH a dot
    s.comp("R", (300, 60), (300, 140), "4.7k")
    s.wire((300, 140), (300, 220))
    s.comp("R", (300, 220), (300, 320), "10k")
    # branch 3: crosses WITHOUT a dot
    s.comp("R", (380, 60), (380, 140), "3.3k")
    s.wire((380, 140), (380, 220))
    s.comp("C", (380, 220), (380, 320), "10µ")
    # branch 4: joins WITH a dot
    s.comp("R", (460, 60), (460, 140), "6.8k")
    s.wire((460, 140), (460, 220))
    s.comp("C", (460, 220), (460, 320), "1µ")
    s.comp("R", (540, 180), (540, 320), "22k")
    s.dot((300, 180), (460, 180))
    s.dot((220, 60), (300, 60), (380, 60), (150, 320), (220, 320), (300, 320), (380, 320), (460, 320))
    s.ring(220, 180); s.ring(380, 180)
    s.note(300, 372, "dashed red rings = plain crossings, NOT connected (don't draw the rings)")
    return s, """V1 n1 0 9
R1 n1 n2 1k
R2 n2 0 2.2k
R3 n1 n3 4.7k
R4 n3 0 10k
R5 n1 n4 3.3k
C1 n4 0 10u
R6 n1 n3 6.8k
C2 n3 0 1u
D1 n3 0
R7 n3 0 22k"""


def c27():
    s = Sheet(700, 290)
    s.comp("V", (40, 110), (40, 210), "5V")
    s.wire((40, 110), (40, 80))
    s.wire((40, 210), (40, 240), (610, 240))
    s.gnd(40, 240)
    s.comp("R", (40, 80), (150, 80), "50Ω")
    s.comp("C", (150, 80), (150, 240), "10n")
    s.comp("L", (150, 80), (270, 80), "1mH")
    s.comp("C", (270, 80), (270, 240), "22n")
    s.comp("R", (270, 80), (390, 80), "1k")
    s.comp("C", (390, 80), (390, 240), "4.7n")
    s.comp("L", (390, 80), (510, 80), "470µH")
    s.comp("C", (510, 80), (510, 240), "220p")
    s.wire((510, 80), (610, 80))
    s.comp("R", (610, 80), (610, 240), "1MΩ")
    s.text(565, 70, "out", italic=True, size=15)
    s.dot(*[(x, y) for x in (150, 270, 390, 510) for y in (80, 240)])
    return s, """V1 n1 0 5
R1 n1 n2 50
C1 n2 0 10n
L1 n2 n3 1m
C2 n3 0 22n
R2 n3 n4 1k
C3 n4 0 4.7n
L2 n4 out 470u
C4 out 0 220p
R3 out 0 1Meg"""


def c28():
    s = Sheet(640, 330)
    s.comp("V", (40, 130), (40, 250), "10V")
    s.wire((40, 130), (40, 100))
    s.wire((40, 250), (40, 280), (560, 280))
    a, b, c, d = (170, 100), (300, 100), (430, 100), (560, 100)
    s.comp("R", (40, 100), a, "1k")
    s.comp("R", a, (170, 280), "2.2k")
    s.comp("R", a, b, "3.3k", side=-1)
    s.comp("I", (300, 280), b, "1mA", side=-1)
    s.comp("R", b, c, "4.7k", side=-1)
    s.comp("R", c, (430, 280), "6.8k")
    s.comp("R", c, d, "1k", side=-1)
    s.comp("V", (560, 250), (560, 130), "5V", side=-1)  # drawn upside down: + at the bottom
    s.wire(d, (560, 130))
    s.wire((560, 250), (560, 280))
    s.wire(a, (170, 40), (250, 40))
    s.comp("R", (250, 40), (350, 40), "2k")
    s.wire((350, 40), (430, 40), c)
    s.gnd(300, 280)
    s.dot(a, b, c, (170, 280), (300, 280), (430, 280))
    return s, """V1 n1 0 10
R1 n1 n2 1k
R2 n2 0 2.2k
R3 n2 n3 3.3k
I1 0 n3 1m
R4 n3 n4 4.7k
R5 n4 0 6.8k
R6 n4 n5 1k
V2 0 n5 5
R7 n2 n4 2k"""


def _bridge(reversed_d2: bool):
    s = Sheet(760, 370)
    T, L, P, B = (300, 80), (200, 180), (400, 180), (300, 280)
    s.comp("V", (80, 140), (80, 220), "10V")
    s.wire((80, 140), (80, 40), (150, 40))
    s.comp("R", (150, 40), (250, 40), "10Ω")
    s.wire((250, 40), (300, 40), T)
    s.wire((80, 220), (80, 320), (300, 320), B)
    s.comp("D", T, P, side=1, name="D1")
    if reversed_d2:
        s.comp("D", P, B, side=1, name="D2")
    else:
        s.comp("D", B, P, side=-1, name="D2")
    s.comp("D", L, T, side=1, name="D3")
    s.comp("D", L, B, side=-1, name="D4")
    s.wire(L, (165, 180))
    s.gnd(165, 180)
    s.wire(P, (470, 180))
    s.comp("C", (470, 180), (470, 290), "100µ")
    s.gnd(470, 290)
    s.comp("R", (470, 180), (590, 180), "100")
    s.comp("C", (590, 180), (590, 290), "10µ")
    s.gnd(590, 290)
    s.wire((590, 180), (690, 180))
    s.comp("R", (690, 180), (690, 290), "1k")
    s.gnd(690, 290)
    s.text(640, 170, "out", italic=True, size=15)
    s.dot(T, L, P, B, (470, 180), (590, 180))
    if reversed_d2:
        s.ring(350, 230, 24)
        s.note(352, 350, "D2 is the reversed one: bar towards the bottom corner")
    d2 = "D2 n4 n3" if reversed_d2 else "D2 n3 n4"
    return s, f"""V1 n1 n3 10
R1 n1 n2 10
D1 n2 n4
{d2}
D3 0 n2
D4 0 n3
C1 n4 0 100u
R2 n4 out 100
C2 out 0 10u
R3 out 0 1k"""


def c29():
    return _bridge(False)


def c30():
    s = Sheet(830, 370)
    s.comp("B", (60, 80), (60, 210), "12V", side=-1)
    s.gnd(60, 210)
    n1, n2, n3, n4, out = (200, 80), (330, 80), (450, 200), (580, 200), (680, 100)
    s.comp("R", (60, 80), n1, "1k")
    s.comp("R", n1, (250, 210), "10k", side=1)
    s.gnd(250, 210)
    s.comp("D", n1, n2)
    s.comp("C", n2, (330, 200), "47µ", side=-1)
    s.gnd(330, 200)
    s.comp("R", n2, n3, "2.2k", side=1)
    s.comp("I", (450, 300), n3, "0.5mA", side=-1)
    s.gnd(450, 300)
    s.comp("C", n3, (380, 300), "100n", side=-1)
    s.gnd(380, 300)
    s.comp("L", n3, n4, "10mH")
    s.comp("R", n4, (580, 310), "470")
    s.gnd(580, 310)
    s.comp("R", n4, out, "4.7k", side=1)
    s.comp("C", out, (680, 220), "1n", side=1)
    s.gnd(680, 220)
    s.wire(out, (770, 100))
    s.comp("R", (770, 100), (770, 220), "1M")
    s.gnd(770, 220)
    s.text(725, 90, "out", italic=True, size=15)
    s.dot(n1, n2, n3, n4, out)
    return s, """V1 n1 0 12
R1 n1 n2 1k
R2 n2 0 10k
D1 n2 n3
C1 n3 0 47u
R3 n3 n4 2.2k
I1 0 n4 0.5m
C2 n4 0 100n
L1 n4 n5 10m
R4 n5 0 470
R5 n5 out 4.7k
C3 out 0 1n
R6 out 0 1Meg"""


def c32():
    s = Sheet(540, 300)
    s.comp("V", (80, 120), (80, 200), "5V")
    s.wire((80, 120), (80, 70), (190, 70))
    s.wire((80, 200), (80, 250), (460, 250))
    s.gnd(80, 250)
    s.comp("L", (190, 70), (190, 250), "10mH")
    s.comp("R", (190, 70), (340, 70), "1k")
    s.comp("R", (340, 70), (340, 250), "2.2k")
    s.wire((340, 70), (460, 70))
    s.comp("C", (460, 70), (460, 250), "100n")
    s.text(400, 60, "out", italic=True, size=15)
    s.dot((190, 70), (340, 70), (190, 250), (340, 250))
    return s, """V1 in 0 5
L1 in 0 10m
R1 in out 1k
R2 out 0 2.2k
C1 out 0 100n"""


def c33():
    s = Sheet(470, 280)
    s.comp("V", (70, 110), (70, 190), "5V")
    s.wire((70, 110), (70, 60), (190, 60))
    s.wire((70, 190), (70, 240), (390, 240))
    s.gnd(70, 240)
    s.comp("B", (190, 60), (190, 240), "9V")
    s.comp("R", (190, 60), (300, 60), "1k")
    s.wire((300, 60), (390, 60))
    s.comp("R", (390, 60), (390, 240), "1k")
    s.dot((190, 60), (190, 240))
    return s, """V1 n1 0 5
V2 n1 0 9
R1 n1 n2 1k
R2 n2 0 1k"""


def c34():
    s = Sheet(460, 340)
    s.comp("I", (80, 280), (80, 80), "1mA", side=-1)
    s.comp("R", (80, 80), (360, 80), "1k")
    s.comp("I", (360, 80), (360, 280), "2mA")
    s.comp("R", (360, 280), (80, 280), "2k")
    s.gnd(80, 280)
    return s, """I1 0 n1 1m
R1 n1 n2 1k
I2 n2 n3 2m
R2 n3 0 2k"""


def c35():
    s = Sheet(520, 310)
    s.comp("V", (80, 120), (80, 200), "10V")
    s.wire((80, 120), (80, 70))
    s.wire((80, 200), (80, 260), (420, 260))
    s.gnd(80, 260)
    s.comp("R", (80, 70), (230, 70), "1k")
    s.comp("R", (230, 70), (230, 260), "2k")
    s.comp("C", (230, 70), (360, 70), "100n")
    s.wire((360, 70), (420, 70))
    s.comp("R", (420, 70), (420, 165), "4.7k")
    s.comp("C", (420, 165), (420, 260), "10n")
    s.dot((230, 70), (230, 260))
    return s, """V1 n1 0 10
R1 n1 n2 1k
R2 n2 0 2k
C1 n2 n3 100n
R3 n3 n4 4.7k
C2 n4 0 10n"""


def c36():
    s = Sheet(560, 290)
    s.comp("V", (70, 110), (70, 190), "6V")
    s.wire((70, 110), (70, 60))
    s.wire((70, 190), (70, 240), (470, 240))
    s.comp("R", (70, 60), (220, 60), "1k")
    s.comp("R", (220, 60), (220, 240), "2.2k")
    s.comp("R", (220, 60), (360, 60), "3.3k")
    s.wire((360, 60), (470, 60))
    s.comp("C", (360, 60), (360, 240), "1µ")
    s.comp("R", (470, 60), (470, 240), "4.7k")
    s.dot((220, 60), (360, 60), (220, 240), (360, 240))
    s.note(280, 280, "no ground symbol anywhere: don't add one")
    return s, """V1 n1 n2 6
R1 n1 n3 1k
R2 n3 n2 2.2k
R3 n3 n4 3.3k
C1 n4 n2 1u
R4 n4 n2 4.7k"""


def c37():
    s = Sheet(560, 300)
    s.comp("V", (70, 110), (70, 190), "9V")
    s.wire((70, 110), (70, 60))
    s.wire((70, 190), (70, 250), (330, 250))
    s.gnd(70, 250)
    s.comp("R", (70, 60), (210, 60), "10k")
    s.comp("R", (210, 60), (210, 250), "10k")
    s.wire((210, 60), (330, 60))
    s.comp("C", (330, 60), (330, 250), "1µ")
    s.comp("R", (330, 60), (480, 60), "1k")  # right end is left open
    s.dot((210, 60), (330, 60), (210, 250))
    s.note(490, 90, "free end", anchor="middle")
    return s, """V1 n1 0 9
R1 n1 n2 10k
R2 n2 0 10k
C1 n2 0 1u
R3 n2 n3 1k"""


def c38():
    s = Sheet(520, 300)
    s.comp("V", (80, 120), (80, 200), "12V")
    s.wire((80, 120), (80, 70), (140, 70))
    s.wire((172, 70), (210, 70))  # visible gap between x=140 and x=172
    s.comp("R", (210, 70), (330, 70), "1k")
    s.wire((80, 200), (80, 250), (430, 250))
    s.gnd(80, 250)
    s.comp("R", (330, 70), (330, 250), "2.2k")
    s.wire((330, 70), (430, 70))
    s.comp("C", (430, 70), (430, 250), "10µ")
    s.text(385, 60, "out", italic=True, size=15)
    s.dot((330, 70), (330, 250))
    s.note(156, 100, "gap")
    return s, """V1 n1 0 12
R1 n2 out 1k
R2 out 0 2.2k
C1 out 0 10u"""


def c39():
    s = Sheet(560, 290)
    s.comp("V", (70, 110), (70, 190), "9V", name="V1")
    s.wire((70, 110), (70, 60))
    s.wire((70, 190), (70, 240), (470, 240))
    s.gnd(70, 240)
    s.comp("R", (70, 60), (220, 60), "1k", name="R1")
    s.comp("R", (220, 60), (220, 240), "", name="R2")
    s.comp("R", (220, 60), (360, 60), "2.2k", name="R3")
    s.wire((360, 60), (470, 60))
    s.comp("R", (360, 60), (360, 240), "4.7k", name="R4")
    s.comp("C", (470, 60), (470, 240), "10µ", name="C1")
    s.dot((220, 60), (360, 60), (220, 240), (360, 240))
    s.note(285, 280, "R2: name only, no value")
    return s, """V1 n1 0 9
R1 n1 n2 1k
R2 n2 0 ?
R3 n2 n3 2.2k
R4 n3 0 4.7k
C1 n3 0 10u"""


def c40():
    return _bridge(True)


# =============================================================================
# Card metadata (header lines of the .cir file) and drawing tips.
# =============================================================================

CARDS = [
    ("c23", c23, "Wheatstone bridge (5 R)", dict(tier="hard", tags="bridge, diagonal_component, node_labels", mistake="none",
        photo="top-down, plain paper, black pen, daylight",
        notes="R1 and R2 go from the top node to a and b; R5 is the bridge between a and b."),
     ["Draw the diamond's sides diagonally, as shown.", "Write the small a and b next to the side nodes."]),
    ("c24", c24, "R-2R ladder, 3 bits (IEC boxes)", dict(tier="hard", split="dev", tags="r2r_ladder, iec_resistor, repeated_structure, node_labels", mistake="none",
        photo="top-down, lined paper, pencil, indoor light",
        notes="bit 0 and bit 2 rungs go up to Vref, bit 1 rung goes down to ground; termination 2k on the left goes to ground."),
     ["Use box (IEC) resistors for every R.", "Easy to miscount: make the rungs look alike."]),
    ("c25", c25, "Two halves joined only by VCC net label", dict(tier="hard", tags="net_label, multiple_grounds, diode", mistake="none",
        photo="top-down, plain paper, blue pen, daylight",
        notes="no wire joins the two halves; both VCC labels are the same node. Six ground symbols, all node 0."),
     ["Leave clear blank space between the two halves.", "Write VCC on a short bar at the end of each stub."]),
    ("c26", c26, "Two crossings with dots, two without", dict(tier="hard", tags="crossing_no_dot, junction_dot, diode", mistake="none",
        photo="at an angle (~30°), lined paper, black pen, indoor light",
        notes="branches at R1/R2 and R5/C1 cross the middle wire with no dot (not connected); R3/R4 and R6/C2 have dots (connected)."),
     ["Draw dots only where shown: big and obvious.", "At the two plain crossings, let the wires go straight through: no dot, no hump."]),
    ("c27", c27, "3-stage LC/RC filter, 10 parts", dict(tier="hard", tags="ladder_filter, inductor, p_suffix, meg_trap, units_written", mistake="none",
        photo="at an angle (~40°), plain paper, blue pen, daylight",
        notes="last resistor is written 1MΩ = mega. 470µH and 220p test suffixes."),
     ["Photograph at a clear angle (this slot tests perspective).", "Write the units exactly as shown (Ω, mH, µH)."]),
    ("c28", c28, "2 V sources + 1 I source, dense", dict(tier="hard", split="dev", tags="mixed_sources, current_source, upside_down_source, dense_layout", mistake="none",
        photo="top-down, lined paper, black pen, indoor light",
        notes="V2 is drawn with + at the bottom (on the ground rail), so V2 0 n5 5. I1 arrow points up into n3. R7 bridges over the top from n2 to n4."),
     ["Draw it smaller and tighter than the screen version.", "Right source: + sign at the BOTTOM."]),
    ("c29", c29, "Diode bridge rectifier + RC smoothing", dict(tier="hard", tags="diode_bridge, diagonal_component, diode, multiple_grounds", mistake="none",
        photo="top-down, graph paper, blue pen, daylight",
        notes="+ out is the right corner (both cathodes D1, D2); left corner grounded (both anodes D3, D4). Source - side is the bottom corner, not ground."),
     ["Each diode: triangle points along the arrow shown, bar on the far side.", "c40 reuses this drawing with D2 flipped: draw both the same size."]),
    ("c30", c30, "13 parts, diagonals, battery, messy photo", dict(tier="hard", tags="diagonal_component, battery_symbol, current_source, meg_trap, multiple_grounds, poor_light", mistake="none",
        photo="top-down, graph paper, pencil, dim light with a shadow across",
        notes="battery: long plate = +, on top. 1M = mega. Every ground symbol is node 0. I1 arrow up into n4."),
     ["Graph paper + pencil + dim light / shadow.", "Keep the four diagonal parts diagonal."]),
    ("c32", c32, "Inductor directly across the source", dict(tier="medium", split="dev", tags="inductor_across_source, inductor", mistake="inductor_across_source",
        photo="top-down, lined paper, blue pen, daylight",
        notes="L1 sits straight across V1 (short at DC). Written exactly as drawn."),
     ["Draw it to look like a normal, sensible circuit."]),
    ("c33", c33, "Two sources in parallel, different values", dict(tier="easy", tags="parallel_sources, battery_symbol", mistake="parallel_sources",
        photo="rotated 180°, plain paper, black pen, indoor light",
        notes="V1 5V circle source and V2 9V battery both sit between n1 and ground."),
     ["Right source is a battery symbol: long plate = + (top)."]),
    ("c34", c34, "Two current sources in series", dict(tier="easy", tags="series_current_sources, current_source, arrow_direction", mistake="series_current_sources",
        photo="top-down, lined paper, blue pen, daylight",
        notes="I1 1mA arrow up (left), I2 2mA arrow down (right): one loop, two different currents."),
     ["Arrows: left one points UP, right one points DOWN."]),
    ("c35", c35, "Floating node behind a capacitor", dict(tier="medium", tags="floating_node, capacitor", mistake="floating_node",
        photo="at an angle (~25°), plain paper, blue pen, daylight",
        notes="n3 and n4 reach the rest only through C1 and C2: no DC path to ground."),
     ["Nothing special: draw it cleanly."]),
    ("c36", c36, "No ground symbol", dict(tier="medium", split="dev", tags="no_ground", mistake="no_ground",
        photo="top-down, lined paper, black pen, indoor light",
        notes="no ground drawn, so no node 0. The bottom wire is n2."),
     ["Do NOT draw any ground symbol."]),
    ("c37", c37, "Dangling resistor", dict(tier="medium", tags="dangling_component", mistake="dangling_component",
        photo="top-down, plain paper, green pen, daylight",
        notes="R3's right end touches nothing."),
     ["R3's right lead stops in empty space: leave a clear gap after it."]),
    ("c38", c38, "Broken wire near the source", dict(tier="medium", tags="broken_wire", mistake="broken_wire",
        photo="top-down, lined paper, blue pen, indoor light",
        notes="visible gap in the top wire between V1 and R1, so V1+ (n1) and R1's left end (n2) are separate nodes."),
     ["Leave a clear gap (~1 cm) in the top wire. Don't make it look accidental-tiny."]),
    ("c39", c39, "Missing value", dict(tier="medium", tags="missing_value, component_names", mistake="missing_value",
        photo="rotated 90°, plain paper, black pen, daylight",
        notes="R2 has its name but no value: write ?."),
     ["Write the names (V1, R1 …) on this one, so R2 clearly has a name and no value."]),
    ("c40", c40, "Bridge rectifier with D2 reversed", dict(tier="hard", split="dev", tags="wrong_function, diode_bridge, diode", mistake="wrong_function",
        photo="top-down, graph paper, blue pen, daylight",
        notes="intended: full-wave bridge exactly as c29 (D2 anode at the bottom corner n3, cathode at + out n4). As drawn, D2 points from n4 to n3."),
     ["Same drawing as c29 except D2: its triangle points down-left, bar at the bottom corner."]),
]


def header(cid: str, meta: dict) -> str:
    m = {"id": cid, "tier": meta["tier"], "split": meta.get("split", "test"), "tags": meta["tags"],
         "mistake": meta["mistake"], "photo": meta["photo"], "notes": meta["notes"]}
    return "\n".join(f"* {k}: {v}" for k, v in m.items())


def verify(cid: str, mistake: str, text: str) -> list[str]:
    nl = parse_netlist(text)
    problems = list(nl.errors)
    fired = {v.rule for v in check(nl) if v.severity == "error"}
    if mistake in ("none", "wrong_function") and fired:
        problems.append(f"should be clean, got {sorted(fired)}")
    elif EXPECTED_RULES[mistake] and not fired & EXPECTED_RULES[mistake]:
        problems.append(f"expected {sorted(EXPECTED_RULES[mistake])}, got {sorted(fired)}")
    return [f"{cid}: {p}" for p in problems]


PAGE = """<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>Reference drawings: c23–c40 (hard + mistakes)</title>
<style>
 body {{ font-family: Helvetica, Arial, sans-serif; margin: 0; background: #f4f3ef; color: #1b1b1b; }}
 header {{ padding: 28px 40px 8px; max-width: 1100px; margin: auto; }}
 h1 {{ font-size: 24px; margin: 0 0 6px; }}
 .lead {{ color: #555; line-height: 1.5; max-width: 820px; }}
 .lead b {{ color: #1b1b1b; }}
 .red {{ color: {note}; font-style: italic; }}
 main {{ max-width: 1100px; margin: auto; padding: 8px 40px 60px; }}
 h2.section {{ font-size: 17px; margin: 30px 0 10px; text-transform: uppercase; letter-spacing: .06em; color: #666; }}
 .card {{ background: white; border: 1px solid #ddd; border-radius: 8px; margin: 16px 0; padding: 18px 22px; page-break-inside: avoid; }}
 .top {{ display: flex; align-items: baseline; gap: 12px; flex-wrap: wrap; }}
 .id {{ font: bold 20px ui-monospace, Menlo, monospace; }}
 .name {{ font-size: 17px; font-weight: 600; }}
 .chip {{ font-size: 12px; padding: 2px 8px; border-radius: 10px; background: #eee; color: #444; }}
 .chip.mistake {{ background: #fde7e7; color: #a11; }}
 .chip.dev {{ background: #e6effc; color: #1c4f9c; }}
 .drawing {{ margin-top: 12px; }}
 .drawing svg {{ display: block; margin: auto; }}
 .body {{ display: grid; grid-template-columns: minmax(0, 2fr) minmax(0, 3fr); gap: 22px; margin-top: 14px; }}
 .drawing svg {{ height: auto; border: 1px dashed #ccc; border-radius: 6px; background: #fff; }}
 ul {{ margin: 6px 0 12px; padding-left: 18px; line-height: 1.45; font-size: 14px; }}
 .photo {{ font-size: 13px; color: #555; margin-bottom: 10px; }}
 pre {{ background: #1e1f22; color: #e8e6e3; font-size: 12px; padding: 12px; border-radius: 6px; overflow-x: auto;
        white-space: pre-wrap; word-break: break-word; margin: 0; }}
 .meta {{ color: #8b949e; }}
 button {{ font-size: 12px; padding: 3px 10px; margin: 0 0 6px; cursor: pointer; border: 1px solid #bbb; background: #fafafa; border-radius: 4px; }}
 @media (max-width: 800px) {{ .body {{ grid-template-columns: 1fr; }} }}
 @media print {{ body {{ background: white; }} pre, button {{ display: none; }} .card {{ border: none; }} }}
</style></head><body>
<header>
 <h1>Reference drawings: c23–c40</h1>
 <p class="lead">Copy each schematic onto paper by hand, following <code>benchmark/DRAWING_GUIDE.md</code>.
 <b>Copy only the black ink.</b> <span class="red">Red italic notes and dashed red rings</span> are reminders for you and are
 never drawn. Draw naturally (no ruler needed); keep every dot, gap, polarity mark and value exactly as shown.
 The netlist next to each drawing is the matching <code>benchmark/netlists/cNN.cir</code>: paste it in after the photo,
 then fix the <code>* photo:</code> line to match what you really did. All netlists here pass
 <code>validate_benchmark.py</code>'s rule check (clean ones are clean; each mistake fires its rule).
 c31 is already done, so it is not listed.</p>
</header>
<main>
{cards}
</main>
<script>
document.querySelectorAll('button[data-copy]').forEach(b => b.onclick = () => {{
  navigator.clipboard.writeText(document.getElementById(b.dataset.copy).innerText);
  b.textContent = 'Copied'; setTimeout(() => b.textContent = 'Copy netlist', 1200);
}});
</script>
</body></html>"""


def main() -> int:
    problems, cards = [], []
    for i, (cid, fn, title, meta, tips) in enumerate(CARDS):
        if cid == "c32":
            cards.append('<h2 class="section">Mistakes (c32–c40): draw the mistake exactly</h2>')
        if i == 0:
            cards.append('<h2 class="section">Hard (c23–c30)</h2>')
        sheet, netlist = fn()
        problems += verify(cid, meta["mistake"], netlist)
        problems += [f"{cid}: {p}" for p in sheet.overlaps()]
        split = meta.get("split", "test")
        chips = [f'<span class="chip">{meta["tier"]}</span>',
                 f'<span class="chip{" dev" if split == "dev" else ""}">{split}</span>']
        if meta["mistake"] != "none":
            chips.append(f'<span class="chip mistake">mistake: {meta["mistake"]}</span>')
        hdr = html.escape(header(cid, meta))
        cards.append(f"""<section class="card" id="{cid}">
 <div class="top"><span class="id">{cid}</span><span class="name">{html.escape(title)}</span>{"".join(chips)}</div>
 <div class="drawing">{sheet.svg()}</div>
 <div class="body">
  <div>
   <ul>{"".join(f"<li>{html.escape(t)}</li>" for t in tips)}</ul>
   <div class="photo"><b>Photo:</b> {html.escape(meta["photo"])}</div>
  </div>
  <div>
   <button data-copy="nl-{cid}">Copy netlist</button>
   <pre id="nl-{cid}"><span class="meta">{hdr}</span>
{html.escape(netlist)}</pre>
  </div>
 </div>
</section>""")
    if problems:
        print("\n".join(problems))
        return 1
    OUT.write_text(PAGE.format(cards="\n".join(cards), note=NOTE))
    print(f"wrote {OUT} ({len(CARDS)} circuits, all netlists pass the rule check)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
