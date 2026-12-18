from circuitbench import parse_netlist, score

BRIEF = "V1 in 0 10\nR1 in out 1k\nR2 out 0 2k\nC1 out 0 100n"


def s(pred, gt=BRIEF):
    return score(parse_netlist(pred), parse_netlist(gt))


def test_renamed_and_reordered_is_exact():
    pred = "C9 vo gnd 0.1u\nRB vo 0 2000\nRA n1 vo 1e3\nVS n1 0 DC 10"
    r = s(pred)
    assert r.exact == 1 and r.topology_exact == 1 and r.component_f1 == 1 and r.net_f1 == 1


def test_wrong_value_keeps_topology():
    r = s(BRIEF.replace("2k", "3k"))
    assert r.exact == 0 and r.topology_exact == 1 and r.component_f1 < 1 and r.net_f1 == 1


def test_mega_trap_is_a_wrong_value():
    gt = "V1 a 0 5\nR1 a 0 1Meg"
    r = s("V1 a 0 5\nR1 a 0 1M", gt)
    assert r.format_ok and r.exact == 0 and r.topology_exact == 1


def test_flipped_source_polarity_is_caught():
    r = s(BRIEF.replace("V1 in 0 10", "V1 0 in 10"))
    assert r.topology_exact == 0


def test_flipped_diode_is_caught():
    gt = "V1 a 0 5\nR1 a b 330\nD1 b 0"
    r = s("V1 a 0 5\nR1 a b 330\nD1 0 b", gt)
    assert r.topology_exact == 0 and r.component_f1 == 1


def test_resistor_orientation_does_not_matter():
    assert s(BRIEF.replace("R1 in out", "R1 out in")).exact == 1


def test_wrong_wiring():
    # Capacitor moved from out-to-ground to across R1
    r = s(BRIEF.replace("C1 out 0", "C1 in out"))
    assert r.exact == 0 and r.component_f1 == 1 and 0 < r.net_f1 < 1


def test_missing_component():
    r = s("V1 in 0 10\nR1 in out 1k\nR2 out 0 2k")
    assert r.exact == 0 and 0 < r.component_f1 < 1


def test_ground_is_special():
    # Same shape, but the reference node is moved
    r = s("V1 in x 10\nR1 in out 1k\nR2 out x 2k\nC1 out x 100n\nR9 x 0 1k", "V1 in 0 10\nR1 in out 1k\nR2 out 0 2k\nC1 out 0 100n\nR9 x in 1k")
    assert r.topology_exact == 0


def test_shorted_source_must_be_copied():
    gt = "V1 0 0 5\nR1 0 a 1k\nR2 a 0 1k"  # drawn with a wire across V1
    fixed = "V1 b 0 5\nR1 b a 1k\nR2 a 0 1k"  # model "repaired" it
    assert s(gt, gt).exact == 1
    assert s(fixed, gt).exact == 0
