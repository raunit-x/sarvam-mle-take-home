"""LoRA training: supervised first, then reinforcement learning on our reward.

Written as one plain loop instead of using a trainer library, so that it runs on a Mac as
well as on CUDA, and so that the RL step can be read in one screen.

Supervised (sft): show the model the right netlist and raise its probability.

Reinforcement learning (grpo): sample K answers to the same photo, score each with the
environment, and push up the ones that beat the group's average. Each batch is used for one
update only, so the usual old/new probability ratio is 1 and the objective reduces to
    - advantage * log p(answer),   advantage = reward - group mean
GRPO usually also divides by the group's spread. We do not: it would push as hard on a group scoring
0.48 and 0.50 as on one scoring 0 and 1.

Preference pairs in rounds (dpo): the model answers new drawings, and each drawing gives one pair: a
fully right answer against the wrong answer it gives most often. Train on those pairs, then make new
ones with the updated model. Pairs are exact against wrong, so partial credit plays no part.
"""

from __future__ import annotations

import json
import random
import time
from collections import Counter
from math import isfinite
from pathlib import Path

import torch

from .env import VALIDATION, CircuitEnv
from .hub import push_run, push_state
from .photos import PhotoEnv
from .track import Tracker, saved_eval
from .vlm import DIRECT, FLOAT16_OK, MODELS, Reader, Setup

SAVE_EVERY = 10  # steps between saves of the state, so that a power cut loses minutes and not an hour
# Attention and MLP layers of the language part only. The vision part stays frozen.
LORA_TARGETS = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|in_proj|out_proj|up_proj|down_proj|gate_proj)"


def advantages(rewards: list[float]) -> list[float] | None:
    """How much better each answer is than its group's average. None if all are equally good: no signal."""
    if max(rewards) - min(rewards) < 1e-6:
        return None
    mean = sum(rewards) / len(rewards)
    return [r - mean for r in rewards]


def pick_pair(answers: list[str], grades: list[dict], finished: list[bool]) -> tuple[int | None, int] | None:
    """Which sampled answers to compare, as (good, bad). None if the model got every one right.

    `bad` is its most common wrong answer, so the pair targets a mistake it really makes.
    `good` is one of its own right answers, or None if it has none: then use the label.
    """
    wrong = [i for i, g in enumerate(grades) if not g["exact"]]
    if not wrong:
        return None
    often = Counter(answers[i] for i in wrong)
    bad = max(wrong, key=lambda i: often[answers[i]])  # ties: the first one sampled
    good = next((i for i, g in enumerate(grades) if g["exact"] and finished[i]), None)
    return good, bad


def dpo_loss(good, bad, ref_good: float, ref_bad: float, beta: float = 0.1, sft: float = 1.0):
    """`good` and `bad` are log-probabilities per token; the refs are sums, from before this round.

    The second term keeps the good answer likely. Without it, DPO can lower both answers as long as the
    bad one falls faster, and ours are often one node apart. It is a mean: a sum over about 60 tokens
    would drown out the first term.
    """
    margin = (good.sum() - ref_good) - (bad.sum() - ref_bad)
    return -torch.nn.functional.logsigmoid(beta * margin) - sft * good.mean(), margin


class Trainer:
    def __init__(self, model: str, run: Path, adapter: Path | None = None, lr: float = 1e-4, rank: int = 16,
                 resume: bool = False, look: str = "classic", fold: int | None = None):
        from peft import LoraConfig, PeftModel, get_peft_model

        self.start = f"{adapter.parent.name}-{adapter.name}" if adapter else model
        saved = None
        if resume and (run / "state.pt").exists():
            saved = torch.load(run / "state.pt", map_location="cpu", weights_only=True)
            if "lora" not in saved:  # written by an older version
                adapter = run / f"step-{saved['step']:04d}"
            print(f"resuming {run.name} after step {saved['step']}")
        elif resume:
            (run / "log.jsonl").unlink(missing_ok=True)  # stopped before its first checkpoint: start over
            for old in run.glob("pairs-*.json"):
                old.unlink()
        elif (run / "log.jsonl").exists():
            raise SystemExit(f"{run} already has a log: pass --resume, or choose another --run name")
        self.reader = Reader(*MODELS[model])
        self.reader.precise = MODELS[model][0] not in FLOAT16_OK
        self.reader._load()  # float16 only on GPUs that would have to emulate bfloat16 (T4)
        # Small gradients vanish in float16, so there the loss is scaled up and the gradients back down.
        self.scale = 1024.0 if self.reader._model.dtype == torch.float16 else 1.0
        base = self.reader._model
        if adapter:
            self.model = PeftModel.from_pretrained(base, adapter, is_trainable=True)
        else:
            self.model = get_peft_model(base, LoraConfig(r=rank, lora_alpha=2 * rank, target_modules=LORA_TARGETS))
        self.reader._model = self.model
        self.model.enable_input_require_grads()
        self.model.print_trainable_parameters()
        self.params = [p for p in self.model.parameters() if p.requires_grad]
        for p in self.params:
            p.data = p.data.float()  # small updates vanish in 16 bits
        if saved and "lora" in saved:
            own = {n: p for n, p in self.model.named_parameters() if p.requires_grad}
            assert own.keys() == saved["lora"].keys(), "state.pt belongs to a different kind of run"
            for n, p in own.items():
                p.data.copy_(saved["lora"][n])
        self.lr, self.opt = lr, torch.optim.AdamW(self.params, lr=lr, weight_decay=0.0)
        self.done, self.seed = 0, None
        if saved:
            self.opt.load_state_dict(saved["opt"])
            self.done, self.seed = saved["step"], saved["seed"]
            rows = [r for r in (run / "log.jsonl").read_text().splitlines() if json.loads(r)["step"] <= self.done]
            (run / "log.jsonl").write_text("".join(r + "\n" for r in rows))  # later steps are run again
            seed_everything(self.done)
        self.env, self.run = CircuitEnv(look=look) if fold is None else PhotoEnv(fold), run
        self.tok = self.reader._processor.tokenizer
        self.end = self._end_token()
        run.mkdir(parents=True, exist_ok=True)
        self.config = {"model": model, "start": self.start, "lr": lr, "lora_rank": rank,
                       "data": look if fold is None else f"real photos, fold {fold} held out"}
        self.tracker = None

    def _track(self, **settings) -> None:
        self.tracker = Tracker(self.run.name, {**self.config, **settings})
        if not self.done and (first := saved_eval(self.start)):
            self.tracker.eval(0, first)  # so the eval chart begins at the starting point

    def _end_token(self) -> int:
        eos = self.model.generation_config.eos_token_id
        eos = [eos] if isinstance(eos, int) else list(eos)
        return self.tok.eos_token_id if self.tok.eos_token_id in eos else eos[0]

    def _checkpointing(self, on: bool) -> None:
        """Saves memory in training, but must be off for fast generation."""
        if on:
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            self.model.train()
        else:
            self.model.gradient_checkpointing_disable()
            self.model.eval()

    def answer_logp(self, inputs, answer: torch.Tensor) -> torch.Tensor:
        """Log-probability of each answer token. `answer` is 1 x n token ids."""
        n = inputs["input_ids"].shape[1]
        batch = dict(inputs)
        for k, v in inputs.items():
            if torch.is_tensor(v) and v.ndim == 2 and v.shape == (1, n):
                fill = {"input_ids": answer, "attention_mask": torch.ones_like(answer)}.get(k, torch.zeros_like(answer))
                batch[k] = torch.cat([v, fill.to(v.dtype)], dim=1)
        with torch.autocast(self.model.device.type, dtype=self.reader._model.dtype, enabled=False):
            logits = self.model(**batch, logits_to_keep=answer.shape[1] + 1).logits[:, -answer.shape[1] - 1 : -1]
        return torch.log_softmax(logits.float(), -1).gather(-1, answer[..., None])[..., 0]

    def step(self, lr_scale: float) -> float:
        for p in self.params:
            if p.grad is not None:
                p.grad.div_(self.scale)
        norm = float(torch.nn.utils.clip_grad_norm_(self.params, 1.0))
        if not isfinite(norm):  # skip a broken update instead of ruining the weights
            self.opt.zero_grad(set_to_none=True)
            self.scale = max(1.0, self.scale / 2)  # in float16 the likely cause is a too large scale
            return -1.0
        for g in self.opt.param_groups:
            g["lr"] = self.lr * lr_scale
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        return norm

    def log(self, **row) -> None:
        with open(self.run / "log.jsonl", "a") as f:
            f.write(json.dumps(row) + "\n")
        if self.tracker:
            self.tracker.log(row["kind"], row["step"], row)
        print(" ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()), flush=True)

    def save(self, step: int, seed: int, last: bool = False) -> Path:
        path = self.run / f"step-{step:04d}"
        self.model.save_pretrained(path)
        if last:
            (self.run / "state.pt").unlink(missing_ok=True)  # only needed to resume, and it is large
        else:
            self.save_state(step, seed)
        push_run(self.run, step)
        return path

    def save_state(self, step: int, seed: int) -> None:
        """Everything needed to continue from here, in one file that is never left half-written."""
        lora = {n: p.detach().cpu() for n, p in self.model.named_parameters() if p.requires_grad}
        torch.save({"step": step, "seed": seed, "opt": self.opt.state_dict(), "lora": lora}, self.run / "state.tmp")
        (self.run / "state.tmp").replace(self.run / "state.pt")
        push_state(self.run, step)

    # ---- supervised -----------------------------------------------------------

    def sft(self, steps: int, accumulate: int = 4, first_seed: int = 0, every: int = 100, warmup: int = 10) -> None:
        self._track(method="sft", steps=steps, accumulate=accumulate, first_seed=first_seed)
        self._checkpointing(True)
        seed = first_seed if self.seed is None else self.seed
        for step in range(self.done + 1, steps + 1):
            start, losses = time.time(), []
            for _ in range(accumulate):
                task = self.env.task(seed)
                inputs = self.reader.encode(task.image, task.prompt)
                ids = self.tok(self.env.target(seed), add_special_tokens=False).input_ids + [self.end]
                loss = -self.answer_logp(inputs, torch.tensor([ids], device=self.model.device)).mean()
                (loss * self.scale / accumulate).backward()
                losses.append(loss.item())
                seed += 1
            frac = step / steps
            norm = self.step(min(1, step / warmup) * max(0.1, 1 - frac))
            self.log(kind="sft", step=step, seen=seed - first_seed, loss=sum(losses) / len(losses), norm=norm,
                     seconds=round(time.time() - start, 1))
            if step % every == 0 or step == steps:
                self.save(step, seed, last=step == steps)
            elif step % SAVE_EVERY == 0:
                self.save_state(step, seed)

    # ---- reinforcement learning ---------------------------------------------------

    @torch.no_grad()
    def sample(self, inputs, k: int, temperature: float, max_new: int = 320) -> list[torch.Tensor]:
        self._checkpointing(False)
        out = self.model.generate(
            **inputs, do_sample=True, temperature=temperature, top_p=1.0, top_k=0,
            num_return_sequences=k, max_new_tokens=max_new,
        )[:, inputs["input_ids"].shape[1]:]
        answers = []
        for row in out:
            stop = (row == self.end).nonzero()
            answers.append(row[: int(stop[0]) + 1] if len(stop) else row)  # keep the end token
        return answers

    def grpo(self, steps: int, k: int = 4, accumulate: int = 2, temperature: float = 1.0, first_seed: int = 100_000_000,
             every: int = 25) -> None:
        self._track(method="grpo", steps=steps, k=k, accumulate=accumulate, temperature=temperature, first_seed=first_seed)
        seed = first_seed if self.seed is None else self.seed
        for step in range(self.done + 1, steps + 1):
            start, grades, groups = time.time(), [], 0
            while groups < accumulate:
                task = self.env.task(seed)
                inputs = self.reader.encode(task.image, task.prompt)
                answers = self.sample(inputs, k, temperature)
                graded = [self.env.grade(seed, self.tok.decode(a, skip_special_tokens=True)) for a in answers]
                grades += graded
                seed += 1
                advantage = advantages([g["reward"] for g in graded])
                if advantage is None:
                    if len(grades) >= 8 * accumulate * k:
                        break  # nothing to learn from here; do not search forever
                    continue  # all equally good: no signal, try another photo
                self._checkpointing(True)
                if self.model.device.type == "cuda":
                    torch.cuda.empty_cache()  # a T4 needs the memory that generating left behind
                for a, adv in zip(answers, advantage):
                    if abs(adv) > 1e-3:
                        logp = self.answer_logp(inputs, a[None].to(self.model.device))
                        (-adv * self.scale * logp.mean() / (k * accumulate)).backward()
                groups += 1
            norm = self.step(min(1, step / 5)) if groups else 0.0
            mean = {key: sum(g[key] for g in grades) / len(grades) for key in grades[0]}
            self.log(kind="grpo", step=step, photos=seed - first_seed, norm=norm,
                     seconds=round(time.time() - start, 1), **{k_: float(v) for k_, v in mean.items()})
            if step % every == 0 or step == steps:
                self.save(step, seed, last=step == steps)
            elif step % SAVE_EVERY == 0:
                self.save_state(step, seed)


    # ---- preference pairs ----------------------------------------------------------

    def make_pairs(self, path: Path, n: int, seed: int, k: int, temperature: float) -> dict:
        """Answer new drawings until `n` of them gave a pair. Saved, so a resumed run uses the same pairs.

        The reference log-probabilities are stored here too. Switching the adapter off would not give
        them: the supervised model is itself an adapter, so that would be the untrained model.
        """
        if path.exists():
            return json.loads(path.read_text())
        pairs, first, grades, start = [], seed, [], time.time()
        while len(pairs) < n and seed - first < 20 * n:
            task = self.env.task(seed)
            inputs = self.reader.encode(task.image, task.prompt)
            answers = [a.tolist() for a in self.sample(inputs, k, temperature)]
            texts = [self.tok.decode(a, skip_special_tokens=True) for a in answers]
            graded = [self.env.grade(seed, t) for t in texts]
            grades += graded
            if picked := pick_pair(texts, graded, [a[-1] == self.end for a in answers]):
                good, bad = picked
                label = self.tok(self.env.target(seed), add_special_tokens=False).input_ids + [self.end]
                pair = {"seed": seed, "own": good is not None, "good": label if good is None else answers[good], "bad": answers[bad]}
                self._checkpointing(True)  # the same mode as in training, so that the margin starts at 0
                with torch.no_grad():
                    for side in ("good", "bad"):
                        ids = torch.tensor([pair[side]], device=self.model.device)
                        pair[f"ref_{side}"] = float(self.answer_logp(inputs, ids).sum())
                pairs.append(pair)
            seed += 1
        if not pairs:
            raise RuntimeError("the model got every drawing right: there is nothing to compare")
        made = {"next_seed": seed, "pairs": pairs}
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(made))
        tmp.replace(path)
        print(f"{path.stem}: {len(pairs)} pairs from {seed - first} drawings, {sum(p['own'] for p in pairs)} with the model's own "
              f"right answer, {sum(g['exact'] for g in grades) / len(grades):.0%} of samples right, {time.time() - start:.0f}s", flush=True)
        return made

    def dpo(self, steps: int, k: int = 8, accumulate: int = 4, rounds: int = 2, beta: float = 0.1, sft: float = 1.0,
            temperature: float = 1.0, first_seed: int = 100_000_000, every: int = 50) -> None:
        length = steps // rounds
        if steps % rounds or length % SAVE_EVERY:
            raise ValueError(f"each round must be a multiple of {SAVE_EVERY} steps, so that a stopped run resumes with the right model")
        self._track(method="dpo", steps=steps, k=k, accumulate=accumulate, rounds=rounds, beta=beta, sft=sft,
                    temperature=temperature, first_seed=first_seed)
        seed, made, current = first_seed if self.seed is None else self.seed, None, None
        for step in range(self.done + 1, steps + 1):
            number, place = divmod(step - 1, length)
            if number != current:
                # `seed` is where this round's drawings start. It moves on only when the round is over.
                made, current = self.make_pairs(self.run / f"pairs-{number + 1}.json", length * accumulate, seed, k, temperature), number
            start, losses, margins, drift = time.time(), [], [], []
            self._checkpointing(True)
            for i in range(accumulate):
                p = made["pairs"][(place * accumulate + i) % len(made["pairs"])]
                task = self.env.task(p["seed"])
                inputs = self.reader.encode(task.image, task.prompt)
                good, bad = (self.answer_logp(inputs, torch.tensor([p[side]], device=self.model.device)) for side in ("good", "bad"))
                loss, margin = dpo_loss(good, bad, p["ref_good"], p["ref_bad"], beta, sft)
                (loss * self.scale / accumulate).backward()
                losses.append(loss.item())
                margins.append(margin.item())
                drift.append(good.sum().item() - p["ref_good"])
            norm = self.step(min(1, step / 5))
            mean = lambda x: sum(x) / len(x)
            # good_drift falling below zero means that right answers are getting less likely.
            self.log(kind="dpo", step=step, round=number + 1, loss=mean(losses), margin=mean(margins), good_drift=mean(drift),
                     norm=norm, seconds=round(time.time() - start, 1))
            if place == length - 1:
                seed = made["next_seed"]
            if step % every == 0 or step == steps:
                self.save(step, seed, last=step == steps)
            elif step % SAVE_EVERY == 0:
                self.save_state(step, seed)


def validate(reader: Reader, n: int = 40, look: str = "classic", first: int = 0) -> dict:
    """Greedy answers to synthetic circuits that are never trained on."""
    env = CircuitEnv(look=look)
    setup = Setup("direct", DIRECT, thinking=False, max_new_tokens=512)
    grades = []
    for seed in range(VALIDATION + first, VALIDATION + first + n):
        grades.append(env.grade(seed, reader.generate(env.task(seed).image, setup)["output"]))
    return {k: round(sum(g[k] for g in grades) / n, 3) for k in grades[0]}


def seed_everything(seed: int = 0) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
