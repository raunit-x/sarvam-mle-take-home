import pytest

from circuitbench.netlist import NetlistError, extract_netlist_text, parse_netlist, parse_value_spice, parse_value_strict


@pytest.mark.parametrize("text,val", [
    ("1k", 1e3), ("1000", 1e3), ("1e3", 1e3), ("4.7k", 4.7e3), ("100n", 1e-7),
    ("1Meg", 1e6), ("1MEG", 1e6), ("2.2u", 2.2e-6), ("10", 10.0), (".5", 0.5),
    ("1M", 1e-3), ("1m", 1e-3),  # M is milli: legal grammar, but not mega
])
def test_strict_values(text, val):
    assert parse_value_strict(text) == pytest.approx(val)


@pytest.mark.parametrize("text", ["4k7", "1kOhm", "10V", "2.2µF", "1K5", "abc", ""])
def test_strict_rejects(text):
    with pytest.raises(NetlistError):
        parse_value_strict(text)


@pytest.mark.parametrize("text,val", [
    ("4k7", 4e3),          # the 7 is silently dropped
    ("1kWHATEVER", 1e3),   # trailing junk ignored
    ("1M", 1e-3), ("1MHz", 1e-3), ("1F", 1e-15), ("100uF", 1e-4), ("10V", 10.0),
])
def test_spice_reader_matches_ngspice(text, val):
    # These match what ngspice did in spice_playground/traps.cir.
    assert parse_value_spice(text) == pytest.approx(val)


def test_question_mark_is_missing_value():
    nl = parse_netlist("R1 a 0 ?")
    assert nl.format_ok and nl.components[0].unknown_value


def test_parse_basic_and_ground_alias():
    nl = parse_netlist("V1 in GND DC 10\nR1 in out 1k\nR2 out 0 2k\nC1 out 0 100n\nD1 out 0 DMOD")
    assert nl.format_ok
    assert [c.kind for c in nl.components] == ["V", "R", "R", "C", "D"]
    assert nl.components[0].nodes == ("in", "0")


def test_dot_commands_rejected_in_strict_mode():
    nl = parse_netlist("R1 a 0 1k\n.control\nshell rm -rf ~\n.endc")
    assert not nl.format_ok
    assert any("dot command" in e for e in nl.errors)


def test_duplicate_names_rejected():
    assert not parse_netlist("R1 a 0 1k\nR1 a 0 2k").format_ok


def test_empty_is_not_ok():
    assert not parse_netlist("").format_ok


def test_extract_from_fence():
    out = "Here you go:\n```spice\nR1 a 0 1k\n```\nDone."
    assert extract_netlist_text(out).strip() == "R1 a 0 1k"
