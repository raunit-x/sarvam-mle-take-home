"""Keep training runs in a private Hugging Face repo, so a lost Colab session loses little.

Off unless HF_REPO is set (the Colab notebook sets it), e.g. HF_REPO=<user>/circuit-to-spice-lora.
Sends checkpoints, training logs and scores: no photos and no code.
"""

from __future__ import annotations

import os
from pathlib import Path

from .vlm import PREDICTIONS, ROOT


def push(*folders: Path, message: str) -> None:
    """Never raises: a failed upload must not stop training. The next one sends what is missing."""
    repo = os.environ.get("HF_REPO")
    if not repo:
        return
    try:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo, private=True, exist_ok=True)
        if not api.repo_info(repo).private:
            print(f"Hugging Face: {repo} is public, so nothing was uploaded. Make it private or use another name.")
            return
        for folder in folders:
            api.upload_folder(repo_id=repo, folder_path=folder, path_in_repo=str(folder.relative_to(ROOT)),
                              commit_message=message, ignore_patterns=["*.tmp"],
                              delete_patterns=None if (folder / "state.pt").exists() else ["state.pt"])
        print(f"Hugging Face: saved {message}", flush=True)
    except Exception as e:
        print(f"Hugging Face upload failed ({type(e).__name__}); it is only on this machine for now", flush=True)


def push_run(run: Path, step: int) -> None:
    push(run, message=f"{run.name} step {step}")


def push_state(run: Path, step: int) -> None:
    """Only what is needed to continue after a lost session. Never raises."""
    repo = os.environ.get("HF_REPO")
    if not repo:
        return
    try:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(repo, private=True, exist_ok=True)
        if not api.repo_info(repo).private:
            print(f"Hugging Face: {repo} is public, so nothing was uploaded")
            return
        api.upload_folder(repo_id=repo, folder_path=run, path_in_repo=str(run.relative_to(ROOT)),
                          commit_message=f"{run.name} state at step {step}", allow_patterns=["state.pt", "log.jsonl", "start.json", "pairs-*.json"])
        print(f"Hugging Face: can resume {run.name} from step {step}", flush=True)
    except Exception as e:
        print(f"Hugging Face upload failed ({type(e).__name__}); trying again at the next save", flush=True)


def push_scores(name: str) -> None:
    push(PREDICTIONS / name, message=f"answers of {name}")
    repo = os.environ.get("HF_REPO")
    if repo:
        try:
            from huggingface_hub import HfApi

            HfApi().upload_file(repo_id=repo, path_or_fileobj=ROOT / "results/training_evals.jsonl",
                                path_in_repo="results/training_evals.jsonl", commit_message=f"scores of {name}")
        except Exception as e:
            print(f"Hugging Face upload failed ({type(e).__name__})")


def pull() -> None:
    """Fetch everything saved so far, at the start of a new session."""
    repo = os.environ.get("HF_REPO")
    if not repo:
        return
    from huggingface_hub import HfApi, snapshot_download

    if not HfApi().repo_exists(repo):
        print(f"{repo} does not exist yet: starting fresh")
        return
    snapshot_download(repo, local_dir=ROOT, allow_patterns=["runs/*", "results/*"])
    print("saved answers found:", len(list(ROOT.glob("results/predictions/*/*/*/*.json"))))
    print("checkpoints found:", ", ".join(sorted(str(p.parent.relative_to(ROOT / "runs")) for p in ROOT.glob("runs/*/step-*/adapter_model.safetensors"))) or "none")
