"""Live training charts on Weights & Biases. Optional: without a key, training just runs.

Only numbers and settings are sent: no photos, code, git details or file paths. The local
runs/<run>/log.jsonl stays the source of truth, and upload() can rebuild a chart from it.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

from .vlm import ROOT

PROJECT = "circuit-to-spice"
EVALS = ROOT / "results" / "training_evals.jsonl"


def _key() -> str | None:
    if key := os.environ.get("WANDB_API_KEY"):
        return key
    env = ROOT / ".env"
    for line in env.read_text().splitlines() if env.exists() else []:
        name, _, value = line.partition("=")
        if name.strip() in ("WANDB_API_KEY", "WANDB"):
            return value.strip().strip("\"'") or None
    return None


class Tracker:
    """One W&B run per training run. Never raises: a chart must not stop training."""

    def __init__(self, run: str, config: dict | None = None):
        self.run = None
        key = _key()
        if not key or os.environ.get("WANDB_MODE") == "disabled":
            print("W&B is off (no key)" if not key else "W&B is off")
            return
        try:
            import wandb

            os.environ["WANDB_API_KEY"] = key  # wandb.login() would also write it to ~/.netrc
            (ROOT / "runs").mkdir(exist_ok=True)
            self.run = wandb.init(
                project=PROJECT, id=run, name=run, resume="allow", config=config or {}, dir=str(ROOT / "runs"),
                settings=wandb.Settings(disable_git=True, disable_code=True, console="off", x_disable_meta=True,
                                        x_disable_machine_info=True, init_timeout=60),
            )
            # Own x-axes, so evals can be added to a run after its training has ended.
            for kind in ("sft", "grpo", "dpo", "eval"):
                self.run.define_metric(f"{kind}/step")
                self.run.define_metric(f"{kind}/*", step_metric=f"{kind}/step")
        except Exception as e:
            self.run = None
            print(f"W&B is off ({type(e).__name__}); training continues and logs to disk")

    def log(self, kind: str, step: int, row: dict) -> None:
        if self.run:
            try:
                self.run.log({f"{kind}/step": step, **{f"{kind}/{k}": v for k, v in row.items() if k not in ("kind", "step")}})
            except Exception as e:
                print(f"W&B log failed ({type(e).__name__})")

    def eval(self, step: int, result: dict) -> None:
        self.log("eval", step, {
            "dev_correct": result["dev_correct"] / result["dev_n"],
            **{k: result[k] for k in ("dev_parts", "dev_wiring")},
            **({"dev_reward": result["dev_reward"]} if "dev_reward" in result else {}),
            **{f"synthetic_{k}": v for k, v in result["synthetic"].items()},
            **{f"notebook_{k}": v for k, v in result.get("synthetic_notebook", {}).items()},
        })

    def finish(self) -> None:
        if self.run:
            self.run.finish()


def saved_eval(name: str) -> dict | None:
    """Latest saved scores of a checkpoint ("sft1-step-0050") or of an untrained model."""
    rows = [json.loads(line) for line in EVALS.read_text().splitlines()] if EVALS.exists() else []
    return next((r for r in reversed(rows) if r["name"] == name), None)


def upload(run: str, start: str, config: dict | None = None) -> None:
    """Send a run that was trained without W&B. `start` names what it was trained from."""
    t = Tracker(run, config)
    if not t.run:
        return
    sent = lambda kind: t.run.summary.get(f"{kind}/step", -1)  # so uploading twice adds nothing twice
    done = {kind: sent(kind) for kind in ("sft", "grpo", "dpo", "eval")}
    if done["eval"] < 0 and (first := saved_eval(start)):
        t.eval(0, first)
    for line in (ROOT / "runs" / run / "log.jsonl").read_text().splitlines():
        row = json.loads(line)
        if row["step"] > done[row["kind"]]:
            t.log(row["kind"], row["step"], row)
    t.finish()
