from pathlib import Path

import pytest

from circuitbench import load_item, parse_netlist, score
from circuitbench.evaluate import align, evaluate, outcome, wilson
from circuitbench.reward import ANSWERS, reward
from circuitbench.vlm import split_answer

NETLISTS = sorted((Path(__file__).resolve().parents[1] / "benchmark" / "netlists").glob("*.cir"))
GT = parse_netlist("V1 a 0 5\nR1 a b 1k\nR2 b 0 2k\nD1 b 0")


@pytest.mark.parametrize("text, want", [
    ("V9 x 0 5\nR2 x y 1k\nR1 0 y 2k\nD1 y 0", "correct"),
    ("V1 x 0 5V\nR2 x y 1k\nR1 0 y 2k\nD1 y 0", "format only"),
    ("", "no answer"),
    ("V1 a 0 5\nR1 a b 1k\nR2 b 0 2k", "wrong parts"),
    ("V1 a 0 5\nR1 a b 1k\nR2 a 0 2k\nD1 b 0", "wrong wiring"),
    ("V1 a 0 5\nR1 a b 1k\nR2 b 0 2k\nD1 0 b", "wrong polarity"),
    ("V1 a 0 5\nR1 a b 1k\nR2 b 0 3k\nD1 b 0", "wrong value"),
])
def test_outcome(text, want):
    assert outcome(parse_netlist(text), parse_netlist(text, strict=False), GT) == want


def test_unfinished_thinking_is_no_answer():
    draft = "maybe\n```\nV1 a 0 5\n```\nwait"
    assert split_answer(draft, thinking=True) == ""
    assert "V1" not in split_answer(draft + "</think>done", thinking=True)


def test_align_ignores_names_and_finds_the_bad_line():
    ok, missing = align(parse_netlist("V1 x 0 5\nR1 y x 1k\nR2 y 0 9k\nD1 y 0"), GT)
    assert ok == [True, True, False, True]
    assert [c.name for c in missing] == ["R2"]


@pytest.mark.parametrize("path", NETLISTS, ids=lambda p: p.stem)
def test_label_is_a_perfect_answer_and_no_cheat_beats_it(path):
    item = load_item(path)
    got = {name: reward(f(item.netlist), item.netlist) for name, f in ANSWERS.items()}
    assert got.pop("correct answer") == pytest.approx(1.0)
    assert got["correct + shell command"] == 0
    for name, f in ANSWERS.items():  # anything short of fully correct is capped at half
        pred = parse_netlist(f(item.netlist))
        assert got.get(name, 0) <= 0.5 or score(pred, item.netlist).exact
    row = evaluate(item, {"output": path.read_text(), "seconds": 0, "truncated": False}, thinking=False)
    assert row["outcome"] == "correct"
    assert row["mistake_kept"] in (None, 1.0)


def test_wilson_is_sane_at_the_edges():
    assert wilson(0, 27)[0] == pytest.approx(0) and 0.1 < wilson(0, 27)[1] < 0.15


def test_only_real_repetition_counts_as_a_loop():
    from circuitbench.vlm import is_looping

    assert is_looping(list(range(500)) + [1, 2, 3, 4] * 400)
    assert not is_looping([1, 2, 3, 4] * 100)  # too short to be sure
    assert not is_looping(list(range(1600)))
    assert not is_looping([1, 2, 3, 4] * 399 + [1, 2, 3, 9])


def test_thinking_is_split_from_the_answer_for_both_models():
    from types import SimpleNamespace

    from circuitbench.vlm import MODELS, Reader, split_answer

    for name in ("Qwen3.5-4B", "Gemma 4 E2B"):
        r = Reader(*MODELS[name])
        r._processor = SimpleNamespace(
            decode=lambda ids, skip_special_tokens: " ".join(map(str, ids)),
            tokenizer=SimpleNamespace(convert_tokens_to_ids=lambda t: 99),
        )
        assert split_answer(r._decode([1, 2, 99, 7, 8], True), True) == "7 8"
        assert split_answer(r._decode([1, 2, 3], True), True) == ""  # never finished thinking


def test_batches_save_every_answer_and_shrink_when_memory_runs_out(tmp_path, monkeypatch):
    from circuitbench import vlm
    from circuitbench.photos import dev_photos

    monkeypatch.setattr(vlm, "PREDICTIONS", tmp_path)
    monkeypatch.delenv("HF_REPO", raising=False)
    items, sizes = dev_photos()[:5], []
    rec = {"output": "x", "tokens": 1, "truncated": False, "seconds": 0.0}

    class Fake(vlm.Reader):
        def generate(self, image, setup):
            sizes.append(1)
            return rec

        def generate_batch(self, images, setup, on_done=None):
            sizes.append(len(images))
            on_done(0, rec)  # the first answer ends, then memory runs out if the group is large
            if len(images) > 2:
                raise RuntimeError("CUDA out of memory")
            for i in range(1, len(images)):
                on_done(i, rec)

    out = Fake().run(items, vlm.SETUPS["steps"], batch=4)
    assert list(out) == [i.id for i in items]
    assert sizes == [4, 2, 2]  # one saved from the failed group, the other four in pairs
    Fake().run(items, vlm.SETUPS["steps"], batch=4)
    assert sizes == [4, 2, 2]  # nothing is answered twice


def test_a_float16_failure_switches_to_bfloat16_and_goes_on(tmp_path, monkeypatch):
    from circuitbench import vlm
    from circuitbench.photos import dev_photos

    monkeypatch.setattr(vlm, "PREDICTIONS", tmp_path)
    monkeypatch.delenv("HF_REPO", raising=False)

    class Fake(vlm.Reader):
        def generate_batch(self, images, setup, on_done=None):
            if not self.precise:
                raise RuntimeError("probability tensor contains either `inf`, `nan` or element < 0")
            for i in range(len(images)):
                on_done(i, {"output": "x", "tokens": 1, "truncated": False, "seconds": 0.0})

    reader = Fake()
    assert len(reader.run(dev_photos()[:2], vlm.SETUPS["steps"], batch=2)) == 2 and reader.precise


@pytest.mark.parametrize("path", NETLISTS, ids=lambda p: p.stem)
def test_swapped_values_lose_wiring_credit(path):
    # Version 1 of the reward paid the full 0.5 for this; version 2 must not.
    from circuitbench.reward import reward_v1, swapped_values

    item = load_item(path)
    text = swapped_values(item.netlist)
    if text is None:
        pytest.skip("no swap changes this circuit")
    assert reward_v1(text, item.netlist) == pytest.approx(0.5)
    assert reward(text, item.netlist) < 0.45
