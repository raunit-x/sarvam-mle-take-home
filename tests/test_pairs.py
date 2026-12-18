import pytest

from circuitbench import check, parse_netlist
from circuitbench.pairs import ODDITIES, SteadyRandom, grade, make_pair, summary
from circuitbench.score import score
from circuitbench.synth import LOOKS


@pytest.mark.parametrize("oddity", ODDITIES)
def test_twins_differ_only_as_planned(oddity):
    for seed in range(15):
        p = make_pair(seed, oddity, long_side=200)
        a, b = parse_netlist(p.normal_netlist), parse_netlist(p.odd_netlist)
        assert a.format_ok and b.format_ok
        assert len(a.components) == len(b.components)
        assert [c.kind for c in a.components] == [c.kind for c in b.components]
        assert not score(a, b).exact
        assert not {v.rule for v in check(a)} - {"inductor_loop"}
        fired = {v.rule for v in check(b)} - {"inductor_loop"}
        assert fired <= ODDITIES[oddity] and bool(fired) == bool(ODDITIES[oddity])


@pytest.mark.parametrize("look", LOOKS)
def test_same_seed_same_pair(look):
    a, b = (make_pair(3, "reversed_source", look, long_side=300) for _ in range(2))
    assert a.odd.tobytes() == b.odd.tobytes() and a.normal.tobytes() == b.normal.tobytes()
    assert a.odd.tobytes() != a.normal.tobytes()


@pytest.mark.parametrize("oddity", ODDITIES)
def test_grade_tells_copying_from_correcting(oddity):
    p = make_pair(1, oddity, long_side=200)
    assert grade(p, p.normal_netlist, p.odd_netlist)["odd"] == "copied"
    assert grade(p, p.normal_netlist, p.normal_netlist)["odd"] == "swapped"
    assert grade(p, p.odd_netlist, p.odd_netlist)["normal"] == "swapped"
    assert grade(p, "no idea", "no idea") | {"oddity": "", "seed": 0} == {"oddity": "", "seed": 0, "normal": "other", "odd": "other"}


def test_any_made_up_value_counts_as_a_correction():
    for seed in range(10):
        p = make_pair(seed, "missing_value", long_side=200)
        assert grade(p, p.normal_netlist, p.odd_netlist.replace("?", "123"))["odd"] == "swapped"


def test_corrections_count_only_where_the_twin_was_read_right():
    g = lambda normal, odd: {"oddity": "x", "seed": 0, "normal": normal, "odd": odd}
    row = summary([g("copied", "swapped"), g("copied", "copied"), g("other", "swapped"), g("swapped", "copied")])[0]
    assert (row["normal_right"], row["corrected"], row["corrected_all"], row["odd_invented"]) == (2, 1, 2, 1)


def test_drawing_size_does_not_shift_later_random_choices():
    for seed in range(50):
        a, b = SteadyRandom(seed), SteadyRandom(seed)
        a.randint(0, 5), b.randint(0, 700)
        assert a.random() == b.random()
