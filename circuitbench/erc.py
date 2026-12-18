"""Electrical rule checks (ERC).

ngspice does not fail loudly on broken circuits: it clamps a 0-ohm short to 1e-12,
or falls back to other solving methods on a floating node, and still prints
numbers (see spice_playground/). So "it simulated" says little. These checks look
at the circuit's structure instead.

At DC: capacitors are open circuits and inductors are short circuits.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

import networkx as nx

from .netlist import Netlist


@dataclass(frozen=True)
class Violation:
    rule: str
    severity: str  # "error" (cannot be a valid circuit) or "warning" (suspicious)
    detail: str


def _graph(nl: Netlist, kinds: set[str]) -> nx.MultiGraph:
    g = nx.MultiGraph()
    g.add_nodes_from(nl.nodes)
    for c in nl.components:
        if c.kind in kinds:
            g.add_edge(*c.nodes, name=c.name)
    return g


def check(nl: Netlist) -> list[Violation]:
    out: list[Violation] = []
    comps = nl.components
    if not comps:
        return [Violation("empty", "error", "no components")]

    # Ground
    if "0" not in nl.nodes:
        out.append(Violation("no_ground", "error", "no node 0 / ground"))

    # Component with both ends on the same node
    for c in comps:
        if c.nodes[0] == c.nodes[1]:
            out.append(Violation("shorted_component", "error", f"{c.name} has both ends on node {c.nodes[0]}"))

    # Dangling: a node touched by only one component terminal
    degree = Counter(n for c in comps for n in c.nodes)
    for node, d in sorted(degree.items()):
        if d == 1:
            who = next(c.name for c in comps if node in c.nodes)
            out.append(Violation("dangling_node", "error", f"node {node} only touches {who}"))

    # Loop made only of voltage sources and inductors (a V source fixes a voltage;
    # an inductor is 0 V at DC). Covers V parallel V and an inductor across V.
    # (A wire straight across V is the shorted_component case above.)
    # A component is in such a loop if its ends stay connected through the other
    # V/L parts. Two inductors in parallel are legal, so that is only a warning.
    vl = [c for c in comps if c.kind in ("V", "L") and c.nodes[0] != c.nodes[1]]
    looped = []
    for c in vl:
        g = nx.MultiGraph()
        g.add_nodes_from(c.nodes)
        g.add_edges_from(x.nodes for x in vl if x is not c)
        if nx.has_path(g, *c.nodes):
            looped.append(c)
    if any(c.kind == "V" for c in looped):
        names = ", ".join(c.name for c in looped)
        out.append(Violation("voltage_source_loop", "error", f"loop of only V sources/inductors: {names}"))
    elif looped:
        names = ", ".join(c.name for c in looped)
        out.append(Violation("inductor_loop", "warning", f"inductors form a loop: {names}"))

    # Current source with no DC path between its ends once current sources and
    # capacitors are removed (I in series with I, I feeding only a capacitor).
    dc_path = _graph(nl, {"R", "L", "V", "D"})
    for c in comps:
        if c.kind == "I" and c.nodes[0] != c.nodes[1] and not nx.has_path(dc_path, *c.nodes):
            out.append(Violation("current_source_cutset", "error", f"{c.name} has no DC path between its ends"))

    # Floating: no DC path to ground (current sources don't fix a voltage).
    if "0" in nl.nodes:
        reach = nx.node_connected_component(dc_path, "0")
        for n in sorted(nl.nodes - reach):
            out.append(Violation("floating_node", "error", f"node {n} has no DC path to ground"))

    # Separate pieces that no wire or component joins at all
    parts = nx.number_connected_components(_graph(nl, {"R", "C", "L", "V", "I", "D"}))
    if parts > 1:
        out.append(Violation("disconnected_parts", "warning", f"circuit is in {parts} separate pieces"))

    for c in comps:
        if c.unknown_value:
            out.append(Violation("missing_value", "error", f"{c.name} has no value"))
        elif c.value is not None and c.value == 0 and c.kind in ("R", "C", "L"):
            out.append(Violation("zero_value", "warning", f"{c.name} is 0"))

    return out


def errors(nl: Netlist) -> list[Violation]:
    return [v for v in check(nl) if v.severity == "error"]
