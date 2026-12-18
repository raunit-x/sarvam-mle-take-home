# Gemini baseline (appendix)

**Gemini 4 Neon reads all 40 benchmark photos correctly: 10/10 on dev and 30/30 on test.**
The smaller, half-price Gemini 4 Hydrogen gets 39 of 40. They are reference points, not models we train. They show that the task can be solved from the photos
alone, and that this benchmark is too easy to rank models this strong.

Unless a section says otherwise, the details below are for Neon, the main baseline.

## Results

Run on 15 December 2026, one answer per photo, `direct` prompt.

| | Dev | Test |
|---|---|---|
| Fully correct | 10/10 | 30/30 |
| Format valid | 10/10 | 30/30 |
| Parts, wiring (F1) | 1.00, 1.00 | 1.00, 1.00 |
| By tier: easy, medium, hard | 3/3, 4/4, 3/3 | 12/12, 12/12, 6/6 |
| Drawn mistake kept, where a rule can check it | 3/3 | 9/9 |

"Fully correct" means the same parts, values, wiring and polarity, in valid format. One more drawing has
a mistake that no rule can check (c40, a misdrawn diode bridge). Gemini copied that one as drawn too.

## Compared with the small open models

All untrained, on the 10 dev photos, with the same image size and scoring code. Each was then run once on the 30 test photos: Qwen `thinking` 11/30, Qwen `direct` 6/30, Gemma 2/30, Granite 3/30, Molmo 3/30. The fine-tuned model (17/30) is in [training.md](training.md).

| Model | Setup | Fully correct | Format valid | Parts | Wiring | Typical tokens |
|---|---|---|---|---|---|---|
| Gemini 4 Neon | built-in reasoning | 10/10 | 10/10 | 1.00 | 1.00 | 1,067 |
| **Qwen3.5-4B** | **thinking** | **6/10** | 8/10 | 0.86 | 0.75 | 6,772 |
| Qwen3.5-4B | direct | 4/10 | 8/10 | 0.93 | 0.73 | 57 |
| Qwen3.5-4B | steps | 2/10 | 8/10 | 0.92 | 0.62 | 231 |
| Gemma 4 E2B | direct | 0/10 | 0/10 | 0.71 | 0.22 | 61 |
| Granite Vision 5.0 4B | direct | 0/10 | 3/10 | 0.77 | 0.15 | 51 |
| Molmo3-4B | direct | 0/10 | 5/10 | 0.50 | 0.08 | 56 |

- **Thinking is Qwen's best setup, by a narrow margin.** Two photos of ten, in one sampled run, is within chance. It
  costs about 120 times more tokens than answering directly.
- **Wiring is the weak point.** Every small model reads parts better than it connects them.
- **Thinking helps on harder circuits and breaks an easy one.** It gains c24, c28 and c32 over `direct`. It loses c08, a
  battery and a resistor: after 10,737 tokens it wrote `V source node1 node0 9`, which is not a valid line.
- **The limit did not decide the Qwen rows.** `steps` and `thinking` could write 32,000 tokens, like Gemini, and none was cut off.
- **Not run with that limit:** `steps` and `thinking` for Gemma, `steps` for Granite and Molmo. Their `direct` rows above are complete.

[training.md](training.md) explains which model we train and why. The Qwen reasoning run, with its output, is in
[baselines_colab_run.ipynb](../results/baselines_colab_run.ipynb).

## Gemini 4 Hydrogen

Run on 15 and 16 December 2026 with the same prompt, images, settings and scoring. Dev first, then test once.

| | Neon | Hydrogen |
|---|---|---|
| Dev, fully correct | 10/10 | 9/10 |
| Test, fully correct | 30/30 | 30/30 |
| Drawn mistake kept, where a rule can check it | 12/12 | 12/12 |
| Output tokens, all 40 photos | 84,126 | 51,799 |
| Median time per photo | 12 s | 6 s |
| Estimated cost, all 40 photos | $1.42 | $0.47 |

**The one miss is c40**, the misdrawn diode bridge. Hydrogen read every part and value correctly and copied the
deliberately reversed diode (D2), but wrote two of the others (D1 and D4) the wrong way round. It is also the circuit
both models spent the most tokens on. One circuit is too little to say that Neon is the better reader.

**A second run of c40 failed differently.** This time only D2 was wrong: it was written the way round that makes
a working rectifier, so the drawn mistake was repaired. The scores above keep the first answer. The second is in
`results/repeats/`. Two tries show that the answer varies, not how often it would be right.

Hydrogen's cost uses $1.50 per million input tokens and $7.50 per million output tokens, also from
[a third-party price list](https://www.getmaxim.ai/bifrost/llm-cost-calculator/model/gemini-4-hydrogen).

## Setup

| Setting | Value |
|---|---|
| Model | `gemini-4-neon` through the Gemini API, `google-genai` 3.9.0 |
| Prompt | `direct` in `circuitbench/vlm.py`, word for word what the local models get |
| Image | Long side resized to 1024 px, sent as PNG, so the same pixels the local models get |
| Sampling and thinking level | The API's defaults |
| Output limit | 32,000 tokens, including hidden reasoning. No answer reached it |
| Scoring | `circuitbench/evaluate.py`, the same code for every model |

**Order of the run.** Dev first, then test once. Only the `direct` prompt was run: it scored 10/10 on dev,
so no other prompt could do better. Nothing changed between dev and test, and no label or photo has changed since.

**Checking a perfect score.** We compared the raw answers with the labels by eye for 16 circuits: all 13 with
a drawn mistake, plus c21, c26 and c29. All were real matches.

## Cost of the Neon run

| | Dev | Test | Total |
|---|---|---|---|
| Input tokens | 13,590 | 40,770 | 54,360 |
| Output tokens | 33,192 | 50,934 | 84,126 |
| of which hidden reasoning | 32,578 | 49,178 | 81,756 |
| Cost | $0.54 | $0.89 | **$1.42** |
| Median time per photo | 12 s | 12 s | |

The estimate uses $3 per million input tokens and $15 per million output tokens, from
[a third-party price list](https://models.litellm.ai/models/gemini-4-neon), not from the bill.

Reasoning is 97% of the output. One circuit, c40, used 23,133 tokens and 170 seconds, about a quarter of the
total cost. The next largest, c11, used 5,793.

## What it does and does not show

- **The photos are readable and the labels hold up.** A model that never saw the labels agrees with all 40.
- **It barely shows where Gemini fails.** One miss in 80 answers, on a diode bridge. More would need harder drawings. The failure analysis has to
  come from the small models.
- **Compare Gemini with Qwen's `thinking` row, not `direct`.** Gemini reasons before it answers, even with the `direct`
  prompt. With the same 32,000-token limit, the gap is 10/10 to 6/10 on dev and 30/30 to 11/30 on test.
- **It is one run per model.** The API does not promise the same answer twice, and Google can change the model behind
  the name. The saved answers are the record.
- **Bad photos were not tested.** The robustness conditions were not run on either model.

## Reproduce

    python scripts/run_gemini.py dev direct
    python scripts/run_gemini.py test direct
    python scripts/run_gemini.py dev direct --model gemini-4-hydrogen
    python scripts/run_gemini.py test direct --model gemini-4-hydrogen

Answers are saved in `results/predictions/<model>/`, one file per photo with the raw text, token counts and
time. While the prompt and images are unchanged, these commands only re-score the saved answers: no API key, no
cost. If either changes, the affected photos are sent again, which needs `GEMINI_API_KEY` in the environment or
in `.env`, and costs about 4 cents a photo for Neon and 1 cent for Hydrogen.
