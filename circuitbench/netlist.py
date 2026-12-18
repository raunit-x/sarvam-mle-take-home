"""Netlist parsing: values, component lines, benchmark files.

Two value readers live here on purpose:

* ``parse_value_strict`` is our output grammar: a number plus one of the suffixes
  p n u m k meg (or ``?`` for "missing on the drawing"). Anything else is a format
  error. This is what the reward and the headline metrics use.
* ``parse_value_spice`` copies how ngspice actually reads a value: ``M`` is milli,
  and trailing letters are silently ignored (``4k7`` -> 4000, ``1kWHATEVER`` -> 1000).
  We use it only to report what a simulator would have done with a lenient output,
  i.e. to separate "the model formatted it badly" from "the model saw it wrong".
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

KINDS = {"R", "C", "L", "V", "I", "D"} # Component kinds - Resistor, Capacitor, Inductor, Voltage source, Current source, Diode
POLAR = {"V", "I", "D"}  # node order carries meaning for these

SUFFIX = {
    "t": 1e12, "g": 1e9, "meg": 1e6, "k": 1e3,
    "m": 1e-3, "u": 1e-6, "n": 1e-9, "p": 1e-12, "f": 1e-15,
}
STRICT_SUFFIXES = ("meg", "k", "m", "u", "n", "p")

_NUM = r"[+-]?(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?"
_STRICT_VALUE = re.compile(rf"^({_NUM})(meg|k|m|u|n|p)?$", re.IGNORECASE)
_SPICE_VALUE = re.compile(rf"^({_NUM})(meg|mil|[tgkmunpf])?\w*$", re.IGNORECASE)
_NODE = re.compile(r"^[a-z0-9_]+$", re.IGNORECASE)
_NAME = re.compile(r"^[RCLVID][a-z0-9_]*$", re.IGNORECASE)

GROUND_ALIASES = {"0", "gnd"}


class NetlistError(ValueError):
    """A line that does not fit the output grammar."""


def parse_value_strict(text: str) -> float | None:
    """Our grammar. Returns None for '?' (value missing on the drawing)."""
    if text == "?":
        return None
    m = _STRICT_VALUE.match(text)
    if not m:
        raise NetlistError(f"bad value {text!r}")
    num, suf = m.groups()
    return float(num) * (SUFFIX[suf.lower()] if suf else 1.0)


def parse_value_spice(text: str) -> float:
    """What ngspice would read. M = milli; junk after the suffix is ignored."""
    m = _SPICE_VALUE.match(text)
    if not m:
        raise NetlistError(f"SPICE cannot read value {text!r}")
    num, suf = m.groups()
    if not suf:
        return float(num)
    suf = suf.lower()
    return float(num) * (25.4e-6 if suf == "mil" else SUFFIX[suf])


def canon_node(name: str) -> str:
    n = name.lower()
    return "0" if n in GROUND_ALIASES else n


@dataclass(frozen=True)
class Component:
    name: str           # e.g. "R1" (ignored by scoring)
    kind: str           # one of KINDS
    nodes: tuple[str, str]
    value: float | None  # None for diodes and for '?'
    unknown_value: bool = False  # True when written as '?'

    @property
    def label(self) -> str:
        """Type plus value, used for matching. Diodes have no value."""
        if self.kind == "D":
            return "D"
        if self.unknown_value:
            return f"{self.kind}:?"
        return f"{self.kind}:{_fmt(self.value)}"


def _fmt(v: float | None) -> str:
    # 4 significant figures: 4.7k and 4700 match, 4.7k and 4.8k don't.
    return "none" if v is None else f"{v:.4g}"


@dataclass
class Netlist:
    components: list[Component]
    errors: list[str] = field(default_factory=list)  # lines that failed to parse

    @property
    def nodes(self) -> set[str]:
        return {n for c in self.components for n in c.nodes}

    @property
    def format_ok(self) -> bool:
        return not self.errors and bool(self.components)

    def to_spice(self, title: str = "netlist") -> str:
        """Rebuild a deck from parsed components only (never from raw text)."""
        lines = [title]
        for c in self.components:
            a, b = c.nodes
            if c.kind == "D":
                lines.append(f"{c.name} {a} {b} DMOD")
            elif c.kind in ("V", "I"):
                lines.append(f"{c.name} {a} {b} DC {c.value!r}")
            else:
                lines.append(f"{c.name} {a} {b} {c.value!r}")
        if any(c.kind == "D" for c in self.components):
            lines.append(".model DMOD D")
        return "\n".join(lines) + "\n"


def parse_line(line: str, *, strict: bool = True) -> Component:
    toks = line.split()
    if len(toks) < 3:
        raise NetlistError(f"too few fields: {line!r}")
    name, a, b, *rest = toks
    if not _NAME.match(name):
        raise NetlistError(f"unknown component {name!r}")
    kind = name[0].upper()
    for n in (a, b):
        if not _NODE.match(n):
            raise NetlistError(f"bad node name {n!r}")
    nodes = (canon_node(a), canon_node(b))

    if kind == "D":
        # Optional model name, nothing else.
        if len(rest) > 1 or (rest and not re.match(r"^[a-z_][a-z0-9_]*$", rest[0], re.I)):
            raise NetlistError(f"bad diode line: {line!r}")
        return Component(name.upper(), kind, nodes, None)

    if kind in ("V", "I") and rest and rest[0].lower() == "dc":
        rest = rest[1:]
    if len(rest) != 1:
        raise NetlistError(f"expected exactly one value: {line!r}")
    raw = rest[0]
    if raw == "?":
        return Component(name.upper(), kind, nodes, None, unknown_value=True)
    value = parse_value_strict(raw) if strict else parse_value_spice(raw)
    return Component(name.upper(), kind, nodes, value)


def parse_netlist(text: str, *, strict: bool = True) -> Netlist:
    """Parse component lines. Comments and blank lines are skipped.

    Strict mode rejects any '.' command line; that blocks .control/.include, which
    can run shell commands or read files inside ngspice. Lenient mode skips them.
    Duplicate component names are an error in both modes.
    """
    comps: list[Component] = []
    errors: list[str] = []
    seen: set[str] = set()
    for raw in text.splitlines():
        line = raw.split(";", 1)[0].strip()
        if not line or line.startswith("*"):
            continue
        if line.startswith("."):
            if strict:
                errors.append(f"dot command not allowed: {line!r}")
            continue
        try:
            c = parse_line(line, strict=strict)
        except NetlistError as e:
            errors.append(str(e))
            continue
        if c.name in seen:
            errors.append(f"duplicate name {c.name}")
            continue
        seen.add(c.name)
        comps.append(c)
    return Netlist(comps, errors)


_FENCE = re.compile(r"```[a-z]*\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_netlist_text(model_output: str) -> str:
    """Take the last fenced code block if there is one, else the whole output."""
    blocks = _FENCE.findall(model_output)
    return blocks[-1] if blocks else model_output


@dataclass
class BenchmarkItem:
    id: str
    meta: dict[str, str]
    netlist: Netlist
    path: Path

    @property
    def mistake(self) -> str:
        return self.meta.get("mistake", "none")


_META = re.compile(r"^\*\s*([a-z_]+)\s*:\s*(.*)$", re.IGNORECASE)


def load_item(path: str | Path) -> BenchmarkItem:
    path = Path(path)
    text = path.read_text()
    meta: dict[str, str] = {}
    for line in text.splitlines():
        m = _META.match(line.strip())
        if m:
            meta[m.group(1).lower()] = m.group(2).strip()
    nl = parse_netlist(text, strict=True)
    return BenchmarkItem(meta.get("id", path.stem), meta, nl, path)
