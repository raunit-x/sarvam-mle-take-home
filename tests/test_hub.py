from types import SimpleNamespace

import huggingface_hub
import pytest

from circuitbench import hub


class FakeApi:
    private, fail, calls = True, False, []

    def create_repo(self, repo, private, exist_ok):
        assert private

    def repo_info(self, repo):
        return SimpleNamespace(private=self.private)

    def upload_folder(self, **kw):
        if self.fail:
            raise ConnectionError
        self.calls.append(kw)


@pytest.fixture
def api(monkeypatch):
    monkeypatch.setattr(huggingface_hub, "HfApi", FakeApi)
    monkeypatch.setattr(FakeApi, "calls", [])
    monkeypatch.setenv("HF_REPO", "someone/test")
    return FakeApi


def test_state_goes_where_pull_will_find_it(api):
    hub.push_state(hub.ROOT / "runs" / "x", 10)
    assert api.calls[0]["path_in_repo"] == "runs/x"
    assert set(api.calls[0]["allow_patterns"]) == {"state.pt", "log.jsonl", "start.json", "pairs-*.json"}


def test_never_uploads_to_a_public_repo(api, monkeypatch):
    monkeypatch.setattr(api, "private", False)
    hub.push_state(hub.ROOT / "runs" / "x", 10)
    assert api.calls == []


def test_a_failed_upload_does_not_stop_training(api, monkeypatch, capsys):
    monkeypatch.setattr(api, "fail", True)
    hub.push_state(hub.ROOT / "runs" / "x", 10)
    assert "failed" in capsys.readouterr().out


def test_off_without_a_repo(api, monkeypatch):
    monkeypatch.delenv("HF_REPO")
    hub.push_state(hub.ROOT / "runs" / "x", 10)
    assert api.calls == []
