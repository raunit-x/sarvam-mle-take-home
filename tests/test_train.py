import json
from types import SimpleNamespace

import pytest
import torch

from circuitbench.train import Trainer, advantages, dpo_loss, pick_pair


def test_equal_answers_teach_nothing():
    assert advantages([0.5, 0.5, 0.5, 0.5]) is None
    assert advantages([0.0, 0.0]) is None


def test_small_differences_get_small_pushes():
    big, small = advantages([0.0, 1.0]), advantages([0.48, 0.50])
    assert big == pytest.approx([-0.5, 0.5])
    assert small == pytest.approx([-0.01, 0.01])


def right(yes):
    return {"exact": float(yes)}


def test_pair_is_a_right_answer_against_the_most_common_mistake():
    answers = ["a", "b", "ok", "b"]
    assert pick_pair(answers, [right(a == "ok") for a in answers], [True] * 4) == (2, 1)


def test_no_right_answer_means_use_the_label_and_no_wrong_one_means_no_pair():
    assert pick_pair(["a", "b"], [right(False)] * 2, [True] * 2) == (None, 0)
    assert pick_pair(["ok", "ok"], [right(True)] * 2, [True] * 2) is None
    assert pick_pair(["ok", "b"], [right(True), right(False)], [False, True]) == (None, 1)  # right, but never ended


def test_dpo_raises_the_good_answer_and_lowers_the_bad_one():
    good, bad = torch.tensor([-1.0, -2.0], requires_grad=True), torch.tensor([-1.0, -1.0], requires_grad=True)
    loss, margin = dpo_loss(good, bad, -3.0, -2.0, sft=0.0)
    assert margin.item() == 0 and loss.item() == pytest.approx(0.6931, abs=1e-4)
    loss.backward()
    assert (good.grad < 0).all() and (bad.grad > 0).all()  # descent moves against the gradient


class Tok:
    """One token per character. 0 ends an answer."""
    def __call__(self, text, add_special_tokens=False):
        return SimpleNamespace(input_ids=[ord(c) for c in text])

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids if i)


class Env:
    """The right answer is always "good"."""
    def task(self, seed):
        return SimpleNamespace(image=seed, prompt="")

    def target(self, seed):
        return "good"

    def grade(self, seed, text):
        return right(text == "good")


def small_trainer(run, stop_after=None):
    """The real dpo loop around a model of one table: a score for each next character."""
    t = object.__new__(Trainer)
    t.model = torch.nn.Embedding(128, 128)
    torch.nn.init.zeros_(t.model.weight)
    t.model.device = torch.device("cpu")
    t.params, t.scale, t.lr = list(t.model.parameters()), 1.0, 0.05
    t.opt = torch.optim.AdamW(t.params, lr=t.lr, weight_decay=0.0)
    t.env, t.run, t.tok, t.end, t.done, t.seed, t.tracker = Env(), run, Tok(), 0, 0, None, None
    t.reader = SimpleNamespace(encode=lambda image, prompt: image)
    t._track = lambda **kw: None
    t._checkpointing = lambda on: None
    t.sample = lambda inputs, k, temperature: [torch.tensor([ord(c) for c in w] + [0]) for w in ("good", "goof", "goof", "bad")]

    def logp(inputs, ids):
        before = torch.cat([torch.tensor([[1]]), ids[:, :-1]], 1)
        return torch.log_softmax(t.model(before), -1).gather(-1, ids[..., None])[..., 0]

    def keep(step, seed, last=False):
        torch.save({"step": step, "seed": seed, "model": t.model.state_dict(), "opt": t.opt.state_dict()}, run / "small.pt")
        if step == stop_after:
            raise KeyboardInterrupt

    t.answer_logp, t.save, t.save_state = logp, keep, keep
    return t


def test_dpo_learns_and_a_stopped_run_ends_up_the_same(tmp_path):
    whole, parts = tmp_path / "whole", tmp_path / "parts"
    whole.mkdir(), parts.mkdir()
    t = small_trainer(whole)
    t.dpo(40, accumulate=2, rounds=2, every=20)
    rows = [json.loads(x) for x in (whole / "log.jsonl").read_text().splitlines()]
    assert rows[0]["margin"] == pytest.approx(0, abs=1e-4) and rows[20]["margin"] == pytest.approx(0, abs=1e-4)  # new round, new reference
    assert rows[19]["margin"] > 1 and rows[19]["good_drift"] > 0
    one, two = (json.loads((whole / f"pairs-{i}.json").read_text()) for i in (1, 2))
    assert not {p["seed"] for p in one["pairs"]} & {p["seed"] for p in two["pairs"]}

    for stop in (10, 20, 30, None):  # in a round, between rounds, in the next round
        u = small_trainer(parts, stop)
        if (parts / "small.pt").exists():
            saved = torch.load(parts / "small.pt", weights_only=True)
            u.model.load_state_dict(saved["model"]), u.opt.load_state_dict(saved["opt"])
            u.done, u.seed = saved["step"], saved["seed"]
        if stop:
            with pytest.raises(KeyboardInterrupt):
                u.dpo(40, accumulate=2, rounds=2, every=20)
        else:
            u.dpo(40, accumulate=2, rounds=2, every=20)
    assert torch.allclose(u.model.weight, t.model.weight, atol=1e-5)


def test_dpo_rounds_must_end_on_a_save():
    with pytest.raises(ValueError):
        Trainer.dpo(object.__new__(Trainer), 50, rounds=2)
