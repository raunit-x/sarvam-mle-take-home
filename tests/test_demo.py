import pytest

from circuitbench import check, parse_netlist
from circuitbench.demo import build, grid, save
from circuitbench.synth import MISTAKES, make


def test_steps_match_what_training_uses():
    for seed in (1, 42):
        a, b = build(seed, long_side=300), make(seed, look="notebook", long_side=300)
        assert a.netlist == b.netlist and a.photo.tobytes() == b.image.tobytes()


@pytest.mark.parametrize("size", [None, 1, 2, 3, 4])
@pytest.mark.parametrize("mistake", ["none", *MISTAKES])
def test_every_choice_of_options_works(mistake, size):
    s = build(5, mistake, size, long_side=120)
    assert any(v.severity == "error" for v in check(parse_netlist(s.netlist))) == (mistake != "none")
    assert grid(s.layout).count("<rect") == len(s.netlist.splitlines())


def test_save(tmp_path):
    save([build(3, long_side=120)], tmp_path)
    assert (tmp_path / "3.jpg").exists() and parse_netlist((tmp_path / "3.cir").read_text()).format_ok
