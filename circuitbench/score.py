"""Compare a predicted netlist with the correct one.

Node names, component names and line order are arbitrary, so text comparison is
meaningless. A netlist is turned into a graph with one vertex per component and
one per node (net); an edge joins a component to each net it touches. Edges carry
the terminal role, so swapping + and - on a source or anode and cathode on a diode
changes the graph. Ground is a special net, because it is the reference.

Metrics (each in [0, 1]):
  exact           same graph, same values: the circuit is fully right.
  topology_exact  same graph ignoring values: wiring and polarity right.
  component_f1    multiset F1 over (type, value): parts and values, ignoring wiring.
  net_f1          multiset F1 over nets, each described by the (type, role) of
                  every terminal on it: partial credit for wiring, ignoring values.
  net_f1_valued   the same, but each terminal also carries its part's value, so
                  two resistors that swap places no longer look alike.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass

import networkx as nx
from networkx.algorithms.isomorphism import categorical_multiedge_match, categorical_node_match

from .netlist import Component, Netlist

ROLES = {"V": ("+", "-"), "I": ("from", "to"), "D": ("anode", "cathode")}


def _roles(c: Component) -> tuple[str, str]:
    return ROLES.get(c.kind, ("t", "t"))


def to_graph(nl: Netlist) -> nx.MultiGraph:
    g = nx.MultiGraph()
    for net in nl.nodes:
        lab = "gnd" if net == "0" else "net"
        g.add_node(("n", net), full=lab, kind=lab)
    for i, c in enumerate(nl.components):
        g.add_node(("c", i), full=c.label, kind=c.kind)
        for node, role in zip(c.nodes, _roles(c)):
            g.add_edge(("c", i), ("n", node), role=role)
    return g


def _iso(a: nx.MultiGraph, b: nx.MultiGraph, attr: str) -> bool:
    if a.number_of_nodes() != b.number_of_nodes() or a.number_of_edges() != b.number_of_edges():
        return False
    return nx.is_isomorphic(
        a, b,
        node_match=categorical_node_match(attr, None),
        edge_match=categorical_multiedge_match("role", None),
    )


def _f1(pred: Counter, gt: Counter) -> float:
    tp = sum((pred & gt).values())
    n_pred, n_gt = sum(pred.values()), sum(gt.values())
    if n_pred == 0 and n_gt == 0:
        return 1.0
    if tp == 0:
        return 0.0
    p, r = tp / n_pred, tp / n_gt
    return 2 * p * r / (p + r)


def _net_signatures(nl: Netlist, values: bool = False) -> Counter:
    nets: dict[str, list[str]] = {n: [] for n in nl.nodes}
    for c in nl.components:
        for node, role in zip(c.nodes, _roles(c)):
            nets[node].append(f"{c.label if values else c.kind}.{role}")
    return Counter(("gnd" if n == "0" else "net", tuple(sorted(t))) for n, t in nets.items())


@dataclass
class Score:
    format_ok: bool
    exact: float
    topology_exact: float
    component_f1: float
    net_f1: float
    net_f1_valued: float
    n_pred: int
    n_gt: int

    def as_dict(self) -> dict:
        return asdict(self)


def score(pred: Netlist, gt: Netlist) -> Score:
    gp, gg = to_graph(pred), to_graph(gt)
    topo = _iso(gp, gg, "kind")
    return Score(
        format_ok=pred.format_ok,
        exact=float(topo and _iso(gp, gg, "full")),
        topology_exact=float(topo),
        component_f1=_f1(Counter(c.label for c in pred.components), Counter(c.label for c in gt.components)),
        net_f1=_f1(_net_signatures(pred), _net_signatures(gt)),
        net_f1_valued=_f1(_net_signatures(pred, values=True), _net_signatures(gt, values=True)),
        n_pred=len(pred.components),
        n_gt=len(gt.components),
    )


__all__ = ["Score", "score", "to_graph"]
