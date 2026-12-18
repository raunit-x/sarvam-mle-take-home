"""Score model outputs against labels, and say in plain words what went wrong."""

from __future__ import annotations

from collections import Counter
from itertools import permutations
from math import perm, sqrt

from .erc import check
from .mistakes import EXPECTED_RULES
from .netlist import POLAR, BenchmarkItem, Component, Netlist, extract_netlist_text, parse_netlist
from .score import score
from .vlm import split_answer

# Every answer gets exactly one outcome: the first that applies, in this order.
OUTCOMES = [
    "correct",
    "format only",     # right circuit, but the text breaks the output format
    "no answer",       # nothing usable, or cut off before the netlist
    "wrong parts",     # a component is missing, invented or of the wrong type
    "wrong wiring",    # right parts, joined in the wrong places
    "wrong polarity",  # right wiring, but a source or diode is the wrong way round
    "wrong value",     # right circuit, misread number
]


def _unpolarised(nl: Netlist) -> Netlist:
    """Treat V, I and D as if direction did not matter."""
    comps = []
    for c in nl.components:
        comps.append(c)
        if c.kind in POLAR:
            comps.append(Component(c.name + "_rev", c.kind, c.nodes[::-1], c.value, c.unknown_value))
    return Netlist(comps)


def outcome(pred: Netlist, lenient: Netlist, gt: Netlist) -> str:
    if pred.format_ok and score(pred, gt).exact:
        return "correct"
    if not lenient.components:
        return "no answer"
    s = score(lenient, gt)
    if s.exact:
        return "format only"
    if Counter(c.kind for c in lenient.components) != Counter(c.kind for c in gt.components):
        return "wrong parts"
    if s.topology_exact:
        return "wrong value"
    if score(_unpolarised(lenient), _unpolarised(gt)).topology_exact:
        return "wrong polarity"
    return "wrong wiring"


def evaluate(item: BenchmarkItem, rec: dict, thinking: bool) -> dict:
    """One row of results.

    `correct` is the headline and is strict about format. The partial scores use the
    lenient reading, so `5V` instead of `5` does not hide whether the model saw the circuit.
    """
    text = extract_netlist_text(split_answer(rec["output"], thinking))
    strict, lenient = parse_netlist(text), parse_netlist(text, strict=False)
    s = score(lenient, item.netlist)
    out = outcome(strict, lenient, item.netlist)
    fired = {v.rule for v in check(lenient)}
    expected = EXPECTED_RULES[item.mistake]
    return {
        "id": item.id,
        "tier": item.meta["tier"],
        "mistake": item.mistake,
        "correct": float(out == "correct"),
        "format_ok": float(strict.format_ok),
        "parts": s.component_f1,
        "wiring": s.net_f1,
        "outcome": out,
        # Did the drawn mistake survive into the netlist? None where no rule can tell.
        "mistake_kept": float(bool(fired & expected)) if expected else None,
        "seconds": rec["seconds"],
        "truncated": rec["truncated"],
        "text": text.strip(),
    }


def wilson(k: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% interval for a proportion. Behaves at 0 of n, unlike the usual formula."""
    if n == 0:
        return (0.0, 1.0)
    p, d = k / n, 1 + z * z / n
    mid, half = (p + z * z / (2 * n)) / d, z * sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, mid - half), min(1.0, mid + half)


def align(pred: Netlist, gt: Netlist, limit: int = 50_000) -> tuple[list[bool], list[Component]]:
    """For display only: rename predicted nodes to fit the label as well as possible.

    Returns (is each predicted component right?, label components nobody matched).
    """
    def key(c: Component, names: dict[str, str]) -> tuple:
        ends = [names.get(n, "~" + n) for n in c.nodes]
        return (c.label, *(ends if c.kind in POLAR else sorted(ends)))

    want = Counter(key(c, {n: n for n in gt.nodes}) for c in gt.components)
    p_nodes, g_nodes = sorted(pred.nodes - {"0"}), sorted(gt.nodes - {"0"})
    # Pad so that every predicted node can also stay unmatched.
    targets = g_nodes + [f"~{i}" for i in range(max(0, len(p_nodes) - len(g_nodes)))]
    best, best_names = -1, {}
    if perm(len(targets), len(p_nodes)) <= limit:
        for choice in permutations(targets, len(p_nodes)):
            names = {"0": "0", **dict(zip(p_nodes, choice))}
            hits = sum((Counter(key(c, names) for c in pred.components) & want).values())
            if hits > best:
                best, best_names = hits, names
    left, ok = want.copy(), []
    for c in pred.components:
        k = key(c, best_names)
        ok.append(left[k] > 0)
        left[k] -= ok[-1]
    missing = []
    for c in gt.components:
        k = key(c, {n: n for n in gt.nodes})
        if left[k] > 0:
            missing.append(c)
            left[k] -= 1
    return ok, missing
