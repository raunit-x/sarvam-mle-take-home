"""Run a vision-language model on the photos, and cache what it said.

A `Setup` is everything that can change an answer: prompt, thinking mode, token limit,
image size. Predictions are stored in results/predictions/ with a fingerprint of the
setup, the model and the image. Same fingerprint: read from disk. Anything changed: run
again. So the notebook can be re-run without a GPU once predictions exist.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from .augment import distort
from .netlist import BenchmarkItem

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "benchmark" / "images"
PREDICTIONS = ROOT / "results" / "predictions"

MODEL_ID = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"  # pinned: same weights every time

# Open models with 4 to 5 billion weights, all Apache 2.0 and run unquantized:
# short name -> (model, pinned revision, image settings)
MODELS: dict[str, tuple[str, str, dict]] = {
    "Qwen3.5-4B": (MODEL_ID, REVISION, {}),
    # 280 image tokens by default; its model card advises more for reading text.
    "Gemma 4 E2B": ("google/gemma-4-E2B-it", "4adf15748de9e1a0097b6274cee9c15836c41c37", {"max_soft_tokens": 1120}),
    "Molmo3-4B": ("allenai/Molmo3-4B", "820a65da1a4174c20f04a7dbbea1c6ccccd8451a", {}),
    "Granite Vision 5.0 4B": ("ibm-granite/granite-vision-5.0-4b", "3f336654d2c97e104c69039dbaa86aad50754069", {}),
}

# Models that can reason before answering, with the sampling settings from their model cards (for
# Qwen, the ones for precise coding tasks). Without sampling, long reasoning tends to repeat itself.
# `end` closes the reasoning. Molmo and Granite have no such mode: "steps" is the most they can do.
THINKING: dict[str, dict] = {
    MODEL_ID: {"end": "</think>", "sampling": {"temperature": 0.6, "top_p": 0.95, "top_k": 20}},
    "google/gemma-4-E2B-it": {"end": "<channel|>", "sampling": {"temperature": 1.0, "top_p": 0.95, "top_k": 64}},
}
# Checked to run in float16, the only 16-bit format a T4 computes natively. The others stay in bfloat16.
FLOAT16_OK = {MODEL_ID}
# Uses about 10,000 image patches. Without native bfloat16, PyTorch then builds the full patch-by-patch
# attention table (4.5 GB per photo) and a T4 runs out of memory. See `_light_vision_attention`.
MANY_PATCHES = {"google/gemma-4-E2B-it"}
REASONING_LIMIT = 32_000  # the same for every model, Gemini included

RULES = """Convert this photo of a hand-drawn circuit into a SPICE netlist.

Copy exactly what is drawn. If the circuit looks wrong or incomplete, do not repair it.

Format: one component per line, as NAME NODE1 NODE2 VALUE
- Components: R resistor, C capacitor, L inductor, V voltage source, I current source, D diode.
- Points joined by wire are the same node. Wires that cross without a dot are not joined.
- Node 0 is the ground symbol. If no ground symbol is drawn, do not use node 0.
- V: the + terminal comes first. I: the arrow points from NODE1 to NODE2. D: the anode comes first, and the line ends after NODE2.
- VALUE is a number with an optional suffix p n u m k Meg. Leave out the unit, even if it is drawn: 7V is written 7, 3mH is 3m, 6uF is 6u, 8kohm is 8k. Write ? if a component has no value.
- No comments, no title and no commands that start with a dot."""

DIRECT = RULES + "\n\nReply with only the netlist, in one fenced code block."

STEPS = RULES + """

Work in two short steps.
1. List every component you can see: its value, and what each of its two ends is wired to.
2. Write the final netlist in one fenced code block."""

THINK = RULES + "\n\nFinish with the netlist in one fenced code block."


@dataclass(frozen=True)
class Setup:
    name: str
    prompt: str
    thinking: bool
    max_new_tokens: int
    max_side: int = 1024  # pixels on the long side, about 800 image tokens


SETUPS = {
    s.name: s
    for s in (
        Setup("direct", DIRECT, thinking=False, max_new_tokens=512),
        Setup("steps", STEPS, thinking=False, max_new_tokens=REASONING_LIMIT),
        Setup("thinking", THINK, thinking=True, max_new_tokens=REASONING_LIMIT),
    )
}


def load_photo(item_id: str) -> Image.Image:
    found = list(IMAGES.glob(f"{item_id}.*"))
    if len(found) != 1:
        raise FileNotFoundError(f"{item_id}: expected one photo in {IMAGES}, found {len(found)}")
    with Image.open(found[0]) as im:
        im.load()
        return im.copy()


def model_input(item_id: str, condition: str, max_side: int) -> Image.Image:
    im = distort(load_photo(item_id), item_id, condition)
    im.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return im


def split_answer(output: str, thinking: bool) -> str:
    """Drop the reasoning. If it never finished thinking there is no answer."""
    if not thinking:
        return output
    return output.rpartition("</think>")[2] if "</think>" in output else ""


def is_looping(tokens: list[int], longest: int = 200, window: int = 1600) -> bool:
    """True if the last `window` tokens are one short passage repeated over and over."""
    tail = tokens[-window:]
    return len(tail) == window and any(tail[p:] == tail[:-p] for p in range(1, longest + 1))


def _light_vision_attention(model) -> None:
    """Compute the image encoder's attention in float32, which has a memory-saving version on every GPU."""
    import torch
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    sdpa = ALL_ATTENTION_FUNCTIONS["sdpa"]

    def in_float32(module, query, key, value, attention_mask, **kwargs):
        if attention_mask is not None and attention_mask.is_floating_point():
            attention_mask = attention_mask.float()
        out, weights = sdpa(module, query.float(), key.float(), value.float(), attention_mask, **kwargs)
        return out.to(query.dtype), weights

    ALL_ATTENTION_FUNCTIONS.register("sdpa_float32", in_float32)
    ALL_MASK_ATTENTION_FUNCTIONS.register("sdpa_float32", ALL_MASK_ATTENTION_FUNCTIONS["sdpa"])
    model.set_attn_implementation({"vision_config": "sdpa_float32"})


class Reader:
    """Loads the model on first use only, so cached results need no GPU."""

    def __init__(self, model_id: str = MODEL_ID, revision: str = REVISION, image_kwargs: dict | None = None,
                 adapter: str | Path | None = None):
        """`adapter` is a folder with trained LoRA weights, e.g. runs/sft/step-0400."""
        self.model_id, self.revision, self.image_kwargs = model_id, revision, image_kwargs or {}
        self.adapter = Path(adapter) if adapter else None
        self.name = f"{self.adapter.parent.name}-{self.adapter.name}" if self.adapter else model_id.split("/")[-1]
        self.precise = False  # True: always bfloat16. Training sets it
        self._model = self._processor = None

    def _load(self) -> None:
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        if torch.cuda.is_available():
            # Older GPUs (T4) only emulate bfloat16, which is slow. float16 is native there.
            device, native = "cuda", torch.cuda.is_bf16_supported(including_emulation=False)
            fast = not native and not self.precise and self.model_id in FLOAT16_OK
            dtype = torch.float16 if fast else torch.bfloat16
        elif torch.backends.mps.is_available():
            device, dtype = "mps", torch.bfloat16
        else:
            device, dtype = "cpu", torch.float32
        print(f"loading {self.model_id} on {device} ({dtype})")
        self._processor = AutoProcessor.from_pretrained(self.model_id, revision=self.revision)
        # On a Mac, convert to 16 bits on the CPU first: some checkpoints are stored in 32 bits. A CUDA
        # machine may have little normal memory (Colab), so there the weights go straight to the GPU.
        self._model = AutoModelForImageTextToText.from_pretrained(
            self.model_id, revision=self.revision, dtype=dtype, device_map={"": 0} if device == "cuda" else None
        ).to(device).eval()
        if device == "cuda" and not native and dtype == torch.bfloat16 and self.model_id in MANY_PATCHES:
            _light_vision_attention(self._model)
        if self.adapter:
            from peft import PeftModel

            self._model = PeftModel.from_pretrained(self._model, self.adapter).merge_and_unload()

    def encode(self, images: Image.Image | list[Image.Image], prompt: str, thinking: bool = False):
        """Model inputs for one or more photos, up to where the answer starts."""
        if self._model is None:
            self._load()
        images = images if isinstance(images, list) else [images]
        chats = [[{"role": "user", "content": [{"type": "image", "image": i}, {"type": "text", "text": prompt}]}] for i in images]
        batch = {"padding": True} if len(images) > 1 else {}
        self._processor.tokenizer.padding_side = "left"  # so that every answer starts at the same place
        return self._processor.apply_chat_template(
            chats,
            add_generation_prompt=True, enable_thinking=thinking,
            tokenize=True, return_dict=True, return_tensors="pt",
            **({"processor_kwargs": {**batch, **({"images_kwargs": self.image_kwargs} if self.image_kwargs else {})}}
               if batch or self.image_kwargs else {}),
        ).to(self._model.device, dtype=self._model.dtype)  # dtype applies to the image only, not token ids

    def generate(self, image: Image.Image, setup: Setup) -> dict:
        return self.generate_batch([image], setup)[0]

    def generate_batch(self, images: list[Image.Image], setup: Setup, on_done=None) -> list[dict]:
        """Answer several photos at once: a GPU is mostly idle capacity when it writes one answer.

        `on_done(i, record)` is called soon after each answer ends, so that finished work can be saved
        while longer answers continue.
        """
        import torch

        inputs = self.encode(images, setup.prompt, setup.thinking)
        width, rows = int(inputs["input_ids"].shape[1]), len(images)
        prompts = inputs["attention_mask"].sum(1).tolist()  # without the padding
        config = self._model.config.get_text_config()
        limit = min(setup.max_new_tokens, config.max_position_embeddings - width)  # Molmo: 16k context in all
        eos = self._model.generation_config.eos_token_id
        eos = set([eos] if isinstance(eos, int) else eos or [self._processor.tokenizer.eos_token_id])
        options: dict = {"do_sample": False}  # greedy: the same photo always gives the same answer
        if setup.thinking:
            torch.manual_seed(0)
            options = {"do_sample": True, **THINKING[self.model_id]["sampling"]}
        looped, records, start = [False] * rows, [None] * rows, time.time()

        def collect(ids, final: bool) -> None:
            for i in range(rows):
                if records[i]:
                    continue
                new = ids[i, width:].tolist()
                end = next((n for n, token in enumerate(new, 1) if token in eos), None)
                looped[i] = end is None and is_looping(new)  # an endless loop only burns time
                if end or looped[i] or final:
                    new = new[:end]
                    records[i] = {
                        "input_tokens": prompts[i],
                        "output": self._decode(new, setup.thinking),
                        "tokens": len(new),
                        "truncated": not end and not looped[i],
                        "seconds": round(time.time() - start, 1),
                        "dtype": str(self._model.dtype).removeprefix("torch."),
                        **({"looped": True} if looped[i] else {}),
                        **({"batch": rows} if rows > 1 else {}),
                    }
                    if on_done:
                        on_done(i, records[i])

        def stop(ids, scores, **kwargs):
            if (ids.shape[1] - width) % 100 == 0:
                collect(ids, final=False)
            return torch.tensor(looped, device=ids.device)

        with torch.inference_mode():
            out = self._model.generate(**inputs, max_new_tokens=limit, stopping_criteria=[stop], **options)
        collect(out, final=True)
        return records

    def _decode(self, new: list[int], thinking: bool) -> str:
        """Text of an answer, with the end of any reasoning always marked as </think>."""
        text = lambda ids: self._processor.decode(ids, skip_special_tokens=True)
        if not thinking:
            return text(new)
        end = self._processor.tokenizer.convert_tokens_to_ids(THINKING[self.model_id]["end"])
        if end not in new:
            return text(new)
        cut = len(new) - 1 - new[::-1].index(end)
        return f"{text(new[:cut])}</think>{text(new[cut + 1:])}"

    def _fingerprint(self, image: Image.Image, setup: Setup) -> str:
        h = hashlib.sha256()
        for part in (self.model_id, self.revision, setup.prompt, setup.thinking, setup.max_new_tokens, image.size):
            h.update(repr(part).encode())
        if self.image_kwargs:
            h.update(repr(sorted(self.image_kwargs.items())).encode())
        if setup.thinking:
            h.update(repr(THINKING.get(self.model_id)).encode())
        if self.adapter:
            h.update((self.adapter / "adapter_model.safetensors").read_bytes())
        h.update(image.tobytes())
        return h.hexdigest()[:16]

    def saved(self, item: BenchmarkItem, setup: Setup, condition: str = "clean") -> dict | None:
        """The stored answer, unless something that could change it has changed since."""
        path = PREDICTIONS / self.name / setup.name / condition / f"{item.id}.json"
        rec = json.loads(path.read_text()) if path.exists() else {}
        key = self._fingerprint(model_input(item.id, condition, setup.max_side), setup)
        return rec if rec.get("key") == key else None

    def run(self, items: list[BenchmarkItem], setup: Setup, condition: str = "clean", batch: int = 1) -> dict[str, dict]:
        """Predictions by circuit id. Each is saved as soon as it ends, so this can be interrupted."""
        folder = PREDICTIONS / self.name / setup.name / condition
        folder.mkdir(parents=True, exist_ok=True)
        out = {i.id: rec for i in items if (rec := self.saved(i, setup, condition))}
        todo = [i for i in items if i.id not in out]

        def save(item: BenchmarkItem, image: Image.Image, rec: dict) -> None:
            rec = {"id": item.id, "key": self._fingerprint(image, setup), **rec}
            (folder / f"{item.id}.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False))
            out[item.id] = rec
            print(f"{setup.name}/{condition} {len(out)}/{len(items)} {item.id}: {rec['seconds']}s, {rec['tokens']} tokens", flush=True)
            if setup.max_new_tokens > 1000 and os.environ.get("HF_REPO"):  # long reasoning runs: do not lose finished photos
                from .hub import push

                push(folder, message=f"{self.name} {setup.name} {item.id}")

        while todo:
            now = todo[:batch]
            images = [model_input(i.id, condition, setup.max_side) for i in now]
            if len(now) == 1:
                save(now[0], images[0], self.generate(images[0], setup))
            else:
                try:
                    self.generate_batch(images, setup, on_done=lambda n, rec: save(now[n], images[n], rec))
                except RuntimeError as e:
                    if "out of memory" in str(e).lower():
                        batch = max(1, batch // 2)
                        print(f"out of GPU memory: going on with {batch} photos at a time", flush=True)
                    elif "probability tensor" in str(e) and not self.precise:
                        self.precise, self._model = True, None  # a number overflowed float16
                        print("float16 failed: going on in bfloat16", flush=True)
                    else:
                        raise
            todo = [i for i in todo if i.id not in out]
            if getattr(getattr(self, "_model", None), "device", None) is not None and self._model.device.type == "cuda":
                import torch

                torch.cuda.empty_cache()
        return {i.id: out[i.id] for i in items}
