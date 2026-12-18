import random

import pytest

from circuitbench import check, parse_netlist
from circuitbench.env import VALIDATION, CircuitEnv
from circuitbench.netlist import Netlist
from circuitbench.handwriting import GLYPHS, Writer
from circuitbench.synth import LOOKS, Edge, Layout, _bridge, is_benchmark_copy, make, random_circuit, to_netlist


@pytest.fixture(scope="module")
def env():
    return CircuitEnv(long_side=400)


def test_label_follows_the_drawing():
    """A divider: source, wire, resistor down, resistor down, with one ground."""
    r = lambda a, b, v: Edge(a, b, "R", v, v)
    lay = Layout(3, 2, [
        Edge((0, 0), (2, 0), "V", "5", "5V"), Edge((0, 0), (0, 1), "wire"),
        r((0, 1), (1, 1), "1k"), r((1, 1), (2, 1), "2k"), Edge((2, 0), (2, 1), "wire"),
    ], grounds=[(2, 0)])
    assert to_netlist(lay).splitlines() == ["V1 1 0 5", "R1 1 2 1k", "R2 2 0 2k"]
    lay.edges[1].what = "gap"  # a broken wire splits the node
    assert to_netlist(lay).splitlines() == ["V1 1 0 5", "R1 2 3 1k", "R2 3 0 2k"]


def test_wires_that_cross_without_a_dot_do_not_join():
    edges = [Edge((1, 0), (1, 1), "R", "1", "1"), Edge((1, 1), (1, 2), "R", "2", "2"),
             Edge((0, 1), (1, 1), "R", "3", "3"), Edge((1, 1), (2, 1), "R", "4", "4")]
    joined = parse_netlist(to_netlist(Layout(3, 3, edges)))
    crossed = parse_netlist(to_netlist(Layout(3, 3, edges, crossings={(1, 1)})))
    assert len(joined.nodes) == 5 and len(crossed.nodes) == 6


@pytest.mark.parametrize("look, n", [("classic", 150), ("notebook", 60)])
def test_samples_are_valid_and_mistakes_are_real(look, n):
    for seed in range(n):
        s = make(seed, long_side=200, look=look)
        nl = parse_netlist(s.netlist)
        assert nl.format_ok, (seed, nl.errors)
        rules = {v.rule for v in check(nl)} - {"inductor_loop"}
        assert bool(rules) == (s.info["mistake"] != "none"), (seed, s.info, rules)


@pytest.mark.parametrize("look", LOOKS)
def test_same_seed_same_sample(look):
    a, b = make(7, long_side=300, look=look), make(7, long_side=300, look=look)
    assert a.netlist == b.netlist and a.image.tobytes() == b.image.tobytes()


def test_env_rewards_the_target_and_hides_nothing_in_the_task(env):
    for seed in range(20):
        g = env.grade(seed, env.target(seed))
        assert g["reward"] == pytest.approx(1.0) and g["extra_parts"] == g["extra_unknowns"] == g["repaired"] == 0
        assert env.sample(seed).netlist not in env.task(seed).prompt
    assert env.grade(0, "no idea")["reward"] == 0


def test_no_training_or_validation_circuit_is_a_benchmark_circuit(env):
    for seed in [*range(100), *range(VALIDATION, VALIDATION + 40)]:
        assert not is_benchmark_copy(env.sample(seed).netlist, env.benchmark)


def test_benchmark_copy_is_recognised(env):
    nl: Netlist = env.benchmark[0]
    assert is_benchmark_copy("\n".join(f"{c.name} {c.nodes[0]} {c.nodes[1]} {c.value!r}" for c in nl.components), [nl])


def test_bridges_are_sound_circuits():
    for seed in range(60):
        nl = parse_netlist(to_netlist(_bridge(random.Random(seed), "")))
        assert nl.format_ok and not [v for v in check(nl) if v.severity == "error"], seed


def test_every_label_character_can_be_handwritten():
    for seed in range(300):
        lay, _ = random_circuit(random.Random(seed), "\u03a9", None, bridges=0.1, round_values=True)
        for e in lay.edges:
            assert set(e.text + e.name) <= {*GLYPHS, " "}, e


def test_writer_keeps_letters_apart():
    for seed in range(40):
        strokes, _ = Writer(random.Random(seed)).write("1.5", 30)
        dot = next(p for kind, p in strokes if kind == ".")[0, 0]
        left = [p[:, 0].max() for kind, p in strokes if p[:, 0].max() < dot]
        assert left and dot - max(left) > 7  # letters are 30 high, the dot's radius is about 3: a decimal point must not merge with its neighbour
