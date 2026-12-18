from types import SimpleNamespace as NS

import pytest

from circuitbench import load_item, vlm
from circuitbench.evaluate import evaluate
from circuitbench.gemini_reader import GeminiReader
from circuitbench.vlm import ROOT, SETUPS

ITEMS = [load_item(ROOT / f"benchmark/netlists/{i}.cir") for i in ("c04", "c20")]
ANSWER = "```\nV1 a 0 5\nR1 a 0 10k\nC1 a 0 1u\n```"


class FakeClient:
    def __init__(self, reason="STOP"):
        self.calls, self.reason, self.models = 0, reason, self

    def generate_content(self, **kw):
        self.calls += 1
        usage = NS(candidates_token_count=9, thoughts_token_count=3, prompt_token_count=5)
        return NS(candidates=[NS(finish_reason=NS(name=self.reason))], text=ANSWER, usage_metadata=usage, model_version="fake")


def reader(client):
    r = GeminiReader("fake-model", workers=2)
    r._model = client
    return r


def test_scores_then_reuses_the_cache_without_a_client(tmp_path, monkeypatch):
    monkeypatch.setattr(vlm, "PREDICTIONS", tmp_path)
    client = FakeClient()
    recs = reader(client).run(ITEMS, SETUPS["direct"])
    assert client.calls == 2
    assert evaluate(ITEMS[0], recs["c04"], False)["outcome"] == "correct"
    assert evaluate(ITEMS[1], recs["c20"], False)["outcome"] != "correct"

    def no_key(self):
        raise AssertionError("cached results must not need an API key")
    monkeypatch.setattr(GeminiReader, "_load", no_key)
    assert GeminiReader("fake-model").run(ITEMS, SETUPS["direct"]) == recs


def test_blocked_answers_are_not_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(vlm, "PREDICTIONS", tmp_path)
    with pytest.raises(RuntimeError):
        reader(FakeClient("SAFETY")).run(ITEMS, SETUPS["direct"])
    assert not list(tmp_path.rglob("*.json"))
