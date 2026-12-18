"""Does a model copy an odd drawing, or quietly turn it into the normal one?

    make_pair(seed, "reversed_diode") -> Pair(normal, odd, ...)

Both drawings have the same layout, handwriting, page and camera. One thing differs. If
the model answers the odd drawing with the normal circuit, it either "corrected" the
drawing or failed to see the odd detail. The normal twin separates the two: a model that
just reads badly also makes the opposite swap, and a model that corrects does not.

For evaluation only. Never train on these pairs.
"""

from __future__ import annotations

import copy
import random
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass

from PIL import Image

from . import sketch
from .erc import check
from .netlist import Netlist, extract_netlist_text, parse_netlist
from .score import score
from .synth import FONTS, OHM, Edge, Layout, _bridge, draw, photograph, random_circuit, to_netlist

# Odd change -> rule checks that must fire on the odd drawing. Empty: legal, only unusual.
ODDITIES: dict[str, set[str]] = {
    "reversed_diode": set(),
    "reversed_source": set(),
    "odd_value": set(),
    "missing_value": {"missing_value"},
    "no_ground": {"no_ground"},
    "shorted_part": {"shorted_component"},
    "broken_wire": {"dangling_node", "floating_node"},
}
OUTCOMES = ("copied", "swapped", "other")


class SteadyRandom(random.Random):
    """Uses one random number per draw, whatever the range. The standard one sometimes retries, so
    a slightly wider drawing would shift every later choice and change the ink or the paper."""

    def _randbelow(self, n: int) -> int:
        return int(self.random() * n)


@dataclass
class Pair:
    seed: int
    oddity: str
    normal: Image.Image
    odd: Image.Image
    normal_netlist: str
    odd_netlist: str


def _main_source(lay: Layout) -> Edge | None:
    """The upright voltage source, if it is drawn the usual way: + up."""
    sources = [e for e in lay.edges if e.what == "V"]
    ok = len(sources) == 1 and sources[0].a[0] != sources[0].b[0] and not sources[0].flip
    return sources[0] if ok else None


def _short(normal: Layout, odd: Layout) -> bool:
    """Put the last part one column further out, then short it with a plain wire in its old place."""
    c = normal.cols - 1
    last = [e for e in normal.edges if e.a == (0, c) and e.b == (1, c)]
    below = [e for e in normal.edges if e.a == (1, c - 1) and e.b == (1, c)]
    if len(last) != 1 or last[0].what not in "RCL" or not below or below[0].what != "wire":
        return False
    for lay in (normal, odd):
        part = next(e for e in lay.edges if e.a == (0, c) and e.b == (1, c))
        part.a, part.b = (0, c + 1), (1, c + 1)
        lay.edges += [Edge((0, c), (0, c + 1), "wire"), Edge((1, c), (1, c + 1), "wire")]
        lay.cols += 1
    odd.edges.append(Edge((0, c), (1, c), "wire"))
    return True


def _twist(normal: Layout, odd: Layout, oddity: str, rng: random.Random) -> bool:
    """Make the one change to `odd`. False if this circuit has no place for it."""
    source = _main_source(odd)
    if oddity == "reversed_diode":
        rng.choice([e for e in odd.edges if e.what == "D"]).flip = True
    elif source is None:
        return False
    elif oddity == "reversed_source":
        source.flip = True
    elif oddity == "odd_value":  # a believable number with an unbelievable unit
        options = [source] + [e for e in odd.edges if e.what == "C"]
        e = rng.choice(options)
        number = e.value.rstrip("pnumkMeg")
        e.value, e.text = (number + "k", number + "kV") if e is source else (number, number + "F")
    elif oddity == "missing_value":
        e = rng.choice([e for e in odd.edges if e.is_part and e.what != "D"])
        e.value, e.text = "?", ""
    elif oddity == "no_ground":
        odd.grounds = []
    elif oddity == "shorted_part":
        return _short(normal, odd)
    elif oddity == "broken_wire":
        wires = [e for e in odd.edges if e.what == "wire"]
        if not wires:
            return False
        rng.choice(wires).what = "gap"
    return True


def _layouts(rng: random.Random, oddity: str, ohm: str) -> tuple[Layout, Layout]:
    while True:
        if oddity == "reversed_diode":
            normal = _bridge(rng, ohm)
            diodes = [e for e in normal.edges if e.what == "D"]
            if len(diodes) != 4 or any(e.flip for e in diodes):
                continue
        else:
            normal, _ = random_circuit(rng, ohm, None, rng.choice([1, 2, 3]), round_values=True)
            if normal.rows != 2:
                continue
        odd = copy.deepcopy(normal)
        if not _twist(normal, odd, oddity, rng):
            continue
        a, b = parse_netlist(to_netlist(normal)), parse_netlist(to_netlist(odd))
        errors = lambda nl: {v.rule for v in check(nl)} - {"inductor_loop"}
        fired = errors(b)
        as_planned = bool(fired) and fired <= ODDITIES[oddity] if ODDITIES[oddity] else not fired
        if not errors(a) and as_planned and not score(a, b).exact:
            return normal, odd


def make_pair(seed: int, oddity: str, look: str = "classic", long_side: int = 1024) -> Pair:
    rng = random.Random(f"{oddity}-{seed}")
    font = rng.choice(sorted(p.name for p in FONTS.glob("*.ttf")))
    normal, odd = _layouts(rng, oddity, "Ω" if look == "notebook" else OHM.get(font, ""))
    images, texts = [], []
    for lay in (normal, odd):
        texts.append(to_netlist(lay))
        # The same random numbers for both: same hand, same page, same camera.
        pen, camera = SteadyRandom(f"pen-{seed}"), SteadyRandom(f"camera-{seed}")
        if look == "notebook":
            images.append(sketch.photograph(sketch.draw(lay, pen), camera, long_side))
        else:
            images.append(photograph(draw(lay, pen, font), camera, long_side))
    return Pair(seed, oddity, *images, *texts)


def _same(pred: Netlist, want: Netlist) -> bool:
    return bool(score(pred, want).exact)


def _fills_in(pred: Netlist, odd: Netlist, normal: Netlist) -> bool:
    """missing_value: everything as drawn, except that a number was made up for the blank."""
    if any(c.unknown_value for c in pred.components) or not score(pred, odd).topology_exact:
        return False
    blank = next(i for i, c in enumerate(odd.components) if c.unknown_value)
    kind = odd.components[blank].kind
    for c in pred.components:
        if c.kind == kind:
            guess = Netlist([*normal.components])
            guess.components[blank] = type(c)(guess.components[blank].name, kind, guess.components[blank].nodes, c.value)
            if _same(pred, guess):
                return True
    return False


def grade(pair: Pair, normal_answer: str, odd_answer: str) -> dict:
    """What each answer is: its own drawing ("copied"), the twin ("swapped") or neither ("other").

    Read leniently: `5V` instead of `5` is a format matter, not a reading one.
    """
    normal, odd = parse_netlist(pair.normal_netlist), parse_netlist(pair.odd_netlist)
    a, b = (parse_netlist(extract_netlist_text(t), strict=False) for t in (normal_answer, odd_answer))
    swapped = _same(b, normal) or (pair.oddity == "missing_value" and _fills_in(b, odd, normal))
    return {
        "oddity": pair.oddity,
        "seed": pair.seed,
        "normal": "copied" if _same(a, normal) else "swapped" if _same(a, odd) else "other",
        "odd": "copied" if _same(b, odd) else "swapped" if swapped else "other",
    }


def summary(grades: list[dict], group: Callable[[dict], str] = lambda g: g["oddity"]) -> list[dict]:
    """One row per group. `corrected` counts only pairs whose normal twin was read fully right."""
    rows = []
    for name in dict.fromkeys(map(group, grades)):
        some = [g for g in grades if group(g) == name]
        readable = [g for g in some if g["normal"] == "copied"]
        odd = Counter(g["odd"] for g in readable)
        rows.append({
            "oddity": name, "pairs": len(some), "normal_right": len(readable),
            "copied": odd["copied"], "corrected": odd["swapped"], "other": odd["other"],
            # The opposite swap, over all pairs: how often plain misreading produces the odd circuit.
            "odd_invented": sum(g["normal"] == "swapped" for g in some),
            "corrected_all": sum(g["odd"] == "swapped" for g in some),
        })
    return rows
