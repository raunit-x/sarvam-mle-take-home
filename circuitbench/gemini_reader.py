"""Gemini behind the same interface as vlm.Reader: the strong baseline.

Same prompts, same resized image, same cache layout, so it is scored exactly like the
open model. Differences that cannot be removed: the API model always reasons internally,
its weights are not pinned, and it is not guaranteed to repeat an answer.
"""

from __future__ import annotations

import hashlib
import io
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from PIL import Image

from .netlist import BenchmarkItem
from .vlm import ROOT, Reader, Setup

MODEL_ID = "gemini-4-neon"
MAX_OUTPUT_TOKENS = 32_000  # includes hidden reasoning, so far above Setup.max_new_tokens
RETRY = {429, 500, 502, 503, 504}


def _api_key() -> str:
    if key := os.environ.get("GEMINI_API_KEY"):
        return key
    env = ROOT / ".env"
    for line in env.read_text().splitlines() if env.exists() else []:
        name, _, value = line.partition("=")
        if name.strip() == "GEMINI_API_KEY":
            return value.strip().strip("\"'")
    raise RuntimeError("set GEMINI_API_KEY, or put it in .env")


class GeminiReader(Reader):
    """Sampling and thinking level are left at the model's defaults."""

    def __init__(self, model_id: str = MODEL_ID, workers: int = 4):
        super().__init__(model_id, revision="api")
        self.workers = workers
        self._lock = threading.Lock()

    def _load(self) -> None:
        from google import genai

        self._model = genai.Client(api_key=_api_key(), http_options={"timeout": 600_000})

    def generate(self, image: Image.Image, setup: Setup) -> dict:
        from google.genai import errors, types

        with self._lock:  # first use only, so cached results need no API key
            if self._model is None:
                self._load()
        buf = io.BytesIO()
        image.save(buf, "PNG")  # lossless: the API sees the same pixels as the local model
        contents = [types.Part.from_bytes(data=buf.getvalue(), mime_type="image/png"), setup.prompt]
        config = types.GenerateContentConfig(max_output_tokens=MAX_OUTPUT_TOKENS)
        for attempt in range(6):
            start = time.time()
            try:
                r = self._model.models.generate_content(model=self.model_id, contents=contents, config=config)
                break
            except errors.APIError as e:
                if e.code not in RETRY or attempt == 5:
                    raise
                time.sleep(5 * 2**attempt)
        reason = r.candidates[0].finish_reason.name if r.candidates else "NO_CANDIDATE"
        if reason not in ("STOP", "MAX_TOKENS"):
            raise RuntimeError(f"no answer from the API: {reason}")
        u = r.usage_metadata
        return {
            "output": r.text or "",
            "tokens": (u.candidates_token_count or 0) + (u.thoughts_token_count or 0),
            "input_tokens": u.prompt_token_count,
            "reasoning_tokens": u.thoughts_token_count or 0,
            "truncated": reason == "MAX_TOKENS",
            "seconds": round(time.time() - start, 1),
            "served_model": r.model_version,
        }

    def _fingerprint(self, image: Image.Image, setup: Setup) -> str:
        base = super()._fingerprint(image, setup)
        return hashlib.sha256(f"{base}/{MAX_OUTPUT_TOKENS}".encode()).hexdigest()[:16]

    def run(self, items: list[BenchmarkItem], setup: Setup, condition: str = "clean") -> dict[str, dict]:
        one = super().run
        with ThreadPoolExecutor(self.workers) as pool:
            parts = list(pool.map(lambda i: one([i], setup, condition), items))
        return {k: v for p in parts for k, v in p.items()}
