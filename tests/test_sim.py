import pytest

from circuitbench import parse_netlist
from circuitbench.sim import ngspice_available, run_op, voltages_match

pytestmark = pytest.mark.skipif(not ngspice_available(), reason="ngspice not installed")

BRIEF = "V1 in 0 10\nR1 in out 1k\nR2 out 0 2k\nC1 out 0 100n"


def test_brief_operating_point():
    r = run_op(parse_netlist(BRIEF))
    assert r.ok
    assert r.voltages["out"] == pytest.approx(20 / 3, rel=1e-4)
    assert r.voltages["in"] == pytest.approx(10)


def test_diode_circuit_runs():
    r = run_op(parse_netlist("V1 a 0 5\nR1 a b 330\nD1 b 0"))
    assert r.ok and 0.5 < r.voltages["b"] < 0.9


def test_dc_voltages_cannot_see_capacitors():
    # Why simulation can't be the main score: dropping C1 changes nothing at DC.
    full = run_op(parse_netlist(BRIEF))
    no_cap = run_op(parse_netlist("V1 in 0 10\nR1 in out 1k\nR2 out 0 2k"))
    assert voltages_match(full, no_cap)


def test_values_scaled_together_also_fool_it():
    # 1k/2k and 10k/20k give the same divider voltages.
    a = run_op(parse_netlist("V1 in 0 10\nR1 in out 1k\nR2 out 0 2k"))
    b = run_op(parse_netlist("V1 in 0 10\nR1 in out 10k\nR2 out 0 20k"))
    assert voltages_match(a, b)


def test_missing_value_does_not_run():
    assert not run_op(parse_netlist("V1 a 0 5\nR1 a 0 ?")).ok
