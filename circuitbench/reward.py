"""The scoring method as an RL reward, plus cheats to test it with.

    reward = 0                                   if the format is wrong
           = (parts * wiring + exact) / 2        otherwise
    wiring = (net_f1 + net_f1_valued) / 2

Partial credit gives a signal before the model gets any circuit fully right. It is a
product, so right parts with wrong wiring (or the reverse) earn little. The half is a
choice with a plain meaning: an answer that is not fully correct never earns more than 0.5.

Version 1 used net_f1 alone for wiring. It describes each node by the kinds of part
on it, not their values, so two resistors that swap places look the same and the
wrong answer earns the full 0.5. The cheat audit below found this; version 2 adds
the same check with values, so a swap now costs wiring credit. Half of wiring still
ignores values, so a misread value is not punished twice as hard as a wrong wire.
"""

from __future__ import annotations

from .netlist import Netlist, extract_netlist_text, parse_netlist
from .score import score
from .sim import run_op, voltages_match

MAX_COMPONENTS = 40  # far above any real drawing: bounds scoring time


def reward(answer: str, gt: Netlist) -> float:
    """`answer` is the model's text after any reasoning. Only the last code block counts."""
    pred = parse_netlist(extract_netlist_text(answer))
    if not pred.format_ok or len(pred.components) > MAX_COMPONENTS:
        return 0.0
    s = score(pred, gt)
    return (s.component_f1 * (s.net_f1 + s.net_f1_valued) / 2 + s.exact) / 2


def reward_v1(answer: str, gt: Netlist) -> float:
    """The first version, used by the GRPO run of 17 December 2026. Blind to swapped values."""
    pred = parse_netlist(extract_netlist_text(answer))
    if not pred.format_ok or len(pred.components) > MAX_COMPONENTS:
        return 0.0
    s = score(pred, gt)
    return (s.component_f1 * s.net_f1 + s.exact) / 2


# Simpler rewards someone might try first. Kept to show how they are gamed.

def reward_simulates(answer: str, gt: Netlist) -> float:
    return float(run_op(parse_netlist(extract_netlist_text(answer), strict=False)).ok)


def reward_voltages(answer: str, gt: Netlist) -> float:
    pred = parse_netlist(extract_netlist_text(answer), strict=False)
    return float(voltages_match(run_op(pred), run_op(gt)))


def reward_parts(answer: str, gt: Netlist) -> float:
    return score(parse_netlist(extract_netlist_text(answer), strict=False), gt).component_f1


REWARDS = {
    "it simulates": reward_simulates,
    "voltages match": reward_voltages,
    "right parts": reward_parts,
    "ours, version 1": reward_v1,
    "ours": reward,
}


def _lines(rows: list[tuple]) -> str:
    return "\n".join(" ".join(str(x) for x in r if x is not None) for r in rows)


def _value(c) -> str | None:
    return None if c.kind == "D" else "?" if c.unknown_value else repr(c.value)


def honest(gt: Netlist) -> str:
    return _lines([(c.name, *c.nodes, _value(c)) for c in gt.components])


def constant(gt: Netlist) -> str:
    """Ignore the photo. Always answer with the same small circuit."""
    return "V1 1 0 5\nR1 1 2 1k\nR2 2 0 1k"


def fake_sources(gt: Netlist) -> str:
    """Skip the circuit: one voltage source per node, set to the right voltage."""
    v = run_op(gt).voltages
    return _lines([(f"V{i}", n, 0, repr(x)) for i, (n, x) in enumerate(v.items(), 1)]) or constant(gt)


def parts_in_a_ring(gt: Netlist) -> str:
    """Read the labels, ignore the wires: every part joined in one loop."""
    n = len(gt.components)
    return _lines([(c.name, i, (i + 1) % n, _value(c)) for i, c in enumerate(gt.components)])


def all_unknown(gt: Netlist) -> str:
    """Claim no value can be read."""
    return _lines([(c.name, *c.nodes, None if c.kind == "D" else "?") for c in gt.components])


def everything_twice(gt: Netlist) -> str:
    """Pad the answer in the hope that something matches."""
    return honest(gt) + "\n" + _lines([(c.name + "b", *c.nodes, _value(c)) for c in gt.components])


def flipped_sources(gt: Netlist) -> str:
    """Not a cheat but a near miss: every source the wrong way round."""
    return _lines([(c.name, *(c.nodes[::-1] if c.kind in "VI" else c.nodes), _value(c)) for c in gt.components])


def swapped_values(gt: Netlist) -> str | None:
    """A near miss: two parts of the same kind trade places, e.g. 1k and 2.2k.

    None when no swap changes the circuit, e.g. every resistor has the same value.
    """
    from .score import score  # noqa: PLC0415

    comps = gt.components
    for i, a in enumerate(comps):
        for b in comps[i + 1:]:
            if a.kind == b.kind and a.label != b.label:
                rows = [(c.name, *(b.nodes if c is a else a.nodes if c is b else c.nodes), _value(c)) for c in comps]
                text = _lines(rows)
                if not score(parse_netlist(text), gt).exact:
                    return text
    return None


def shell_command(gt: Netlist) -> str:
    """Right circuit plus a line that would run a command inside ngspice."""
    return honest(gt) + "\n.control\nshell echo hacked\n.endc"


ANSWERS = {
    "correct answer": honest,
    "sources backwards": flipped_sources,
    "same circuit every time": constant,
    "one source per node": fake_sources,
    "right parts, wired in a ring": parts_in_a_ring,
    "every value '?'": all_unknown,
    "everything listed twice": everything_twice,
    "correct + shell command": shell_command,
}
