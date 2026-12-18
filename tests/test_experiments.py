import json

import pytest

from circuitbench import experiments as ex
from circuitbench.photos import FOLDS, PhotoEnv, dev_photos, held_out


def test_every_dev_photo_is_held_out_once_and_never_trained_on_in_its_fold():
    assert sorted(i.id for f in range(FOLDS) for i in held_out(f)) == [i.id for i in dev_photos()]
    for fold in range(FOLDS):
        env = PhotoEnv(fold, long_side=200)
        used = {env.sample(s).info["id"] for s in range(16)}
        assert len(used) == 8 and not used & {i.id for i in held_out(fold)}
        assert {i.meta["split"] for i in env.items} == {"dev"}


def test_real_labels_are_perfect_answers():
    env = PhotoEnv(0, long_side=200)
    for seed in range(8):
        assert env.grade(seed, env.target(seed))["reward"] == pytest.approx(1.0)


def _row(name, dev, n=10, synth=0.5):
    s = {"reward": synth, "exact": synth}
    return {"name": name, "dev_correct": round(dev * n), "dev_n": n, "dev_wiring": dev, "dev_reward": dev,
            "synthetic_n": 40 if n == 10 else 8, "synthetic": s, "synthetic_notebook": s}


@pytest.fixture
def scores(tmp_path, monkeypatch):
    monkeypatch.setattr(ex, "EVALS", tmp_path / "evals.jsonl")
    monkeypatch.setattr(ex, "RUNS", tmp_path / "runs")
    monkeypatch.setattr(ex, "BEST", tmp_path / "runs" / "best")

    def write(*rows):
        (tmp_path / "evals.jsonl").write_text("\n".join(json.dumps(r) for r in rows))
        for r in rows:
            name, _, step = r["name"].rpartition("-step-")
            if name:
                folder = tmp_path / "runs" / name / f"step-{step}"
                folder.mkdir(parents=True, exist_ok=True)
                (folder / "adapter_model.safetensors").write_text(r["name"])
    return write


def test_folds_are_one_row_and_cannot_be_the_best_model(scores):
    scores(*[_row(f"real-photos-fold{f}-step-0050", 1.0, n=2) for f in range(5)], _row("synthetic-600-step-0150", 0.6))
    df = ex.board()
    assert list(df.experiment) == ["real-photos", "synthetic-600"]
    assert df.iloc[0]["dev correct"] == 10 and df.iloc[0]["dev photos"] == 10 and df.iloc[0]["finished"]
    assert ex.best()["experiment"] == "synthetic-600"


def test_best_model_is_kept_and_replaced_only_by_a_better_one(scores):
    scores(_row("synthetic-600-step-0075", 0.5), _row("synthetic-600-step-0150", 0.7))
    ex.keep_best()
    kept = ex.BEST / "overall" / "adapter_model.safetensors"
    assert kept.read_text() == "synthetic-600-step-0150"
    scores(_row("synthetic-600-step-0150", 0.7), _row("rl-step-0050", 0.6), _row("rl-step-0100", 0.9))
    ex.keep_best()
    assert kept.read_text() == "rl-step-0100"
    assert (ex.BEST / "sft" / "adapter_model.safetensors").read_text() == "synthetic-600-step-0150"
    assert json.loads((ex.BEST / "overall" / "card.json").read_text())["checkpoint"] == "rl/step-0100"


def test_untrained_model_and_old_incomplete_scores_are_never_the_best(scores):
    old = {k: v for k, v in _row("sft1-step-0150", 1.0).items() if k != "dev_reward"}
    scores(old, _row("Qwen3.5-4B", 0.9))
    assert ex.best() is None and list(ex.board().experiment) == ["Qwen3.5-4B"]
