"""The RL environment: one photo in, one netlist out, one reward.

    env = CircuitEnv()
    task = env.task(seed)                 # image and prompt; the label stays inside
    result = env.grade(seed, output)      # reward, plus numbers to watch for cheating

Single step on purpose: reading a photo has no intermediate state to act on. Tasks come
from synth.py, so there is no end to them, and none of them is a benchmark circuit.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

from PIL import Image

from .erc import check
from .netlist import extract_netlist_text, load_item, parse_netlist
from .reward import reward
from .score import score
from .synth import Sample, is_benchmark_copy, make
from .vlm import DIRECT, ROOT

VALIDATION = 1_000_000_000  # seeds from here up are never trained on


@dataclass
class Task:
    prompt: str
    image: Image.Image


class CircuitEnv:
    def __init__(self, prompt: str = DIRECT, mistake_rate: float = 0.2, long_side: int = 1024,
                 look: str = "classic"):
        self.prompt, self.mistake_rate, self.long_side, self.look = prompt, mistake_rate, long_side, look
        self.benchmark = [load_item(p).netlist for p in sorted((ROOT / "benchmark/netlists").glob("*.cir"))]
        self.sample = lru_cache(maxsize=256)(self._sample)

    def _sample(self, seed: int) -> Sample:
        s = make(seed, self.mistake_rate, long_side=self.long_side, look=self.look)
        while is_benchmark_copy(s.netlist, self.benchmark):
            seed += 500_000_000  # far from any seed in use, and still reproducible
            s = make(seed, self.mistake_rate, long_side=self.long_side, look=self.look)
        return s

    def task(self, seed: int) -> Task:
        return Task(self.prompt, self.sample(seed).image)

    def target(self, seed: int) -> str:
        """The ideal answer, for supervised training."""
        return f"```\n{self.sample(seed).netlist}\n```"

    def grade(self, seed: int, output: str) -> dict:
        gt = parse_netlist(self.sample(seed).netlist)
        pred = parse_netlist(extract_netlist_text(output))
        s = score(pred, gt)
        unknown = lambda nl: sum(c.unknown_value for c in nl.components)
        broken = lambda nl: any(v.severity == "error" for v in check(nl))
        return {
            "reward": reward(output, gt),
            "exact": float(s.format_ok and s.exact),
            "format_ok": float(s.format_ok),
            "parts": s.component_f1,
            "wiring": s.net_f1,
            # Cheating shows up here first: reward rising while these drift from zero.
            "extra_unknowns": max(0, unknown(pred) - unknown(gt)),
            "extra_parts": len(pred.components) - len(gt.components),
            "repaired": float(broken(gt) and s.format_ok and not broken(pred)),
        }
