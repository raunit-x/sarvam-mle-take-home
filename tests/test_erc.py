import pytest

from circuitbench import check, parse_netlist


def rules(text):
    return {v.rule for v in check(parse_netlist(text)) if v.severity == "error"}


def test_clean_circuit_has_no_errors():
    assert rules("V1 in 0 10\nR1 in out 1k\nR2 out 0 2k\nC1 out 0 100n") == set()


@pytest.mark.parametrize("text,rule", [
    ("V1 0 0 5\nR1 0 a 1k\nR2 a 0 1k", "shorted_component"),            # wire across source
    ("V1 a 0 5\nL1 a 0 10m\nR1 a 0 1k", "voltage_source_loop"),         # inductor across source
    ("V1 a 0 5\nV2 a 0 9\nR1 a 0 1k", "voltage_source_loop"),           # parallel sources
    ("I1 0 a 1m\nI2 a b 2m\nR1 b 0 1k", "current_source_cutset"),       # series current sources
    ("V1 in 0 10\nC1 in mid 100n\nR1 mid x 1k\nC2 x 0 1n", "floating_node"),  # only caps to ground
    ("V1 a b 5\nR1 a b 1k", "no_ground"),
    ("V1 a 0 5\nR1 a 0 1k\nR2 a x 1k", "dangling_node"),
    ("V1 a 0 5\nR1 a 0 ?", "missing_value"),
])
def test_mistakes_are_caught(text, rule):
    assert rule in rules(text)


def test_reversed_diode_is_not_an_erc_error():
    # A reversed diode is a legal circuit: only checking against intent catches it.
    assert rules("V1 a 0 5\nR1 a b 330\nD1 0 b") == set()


def test_parallel_inductors_only_warn():
    vs = check(parse_netlist("V1 a 0 5\nR1 a b 1k\nL1 b 0 1m\nL2 b 0 1m"))
    assert {v.rule for v in vs} == {"inductor_loop"} and all(v.severity == "warning" for v in vs)
