# Training details (appendix)

The short version is the one-page [training plan](training-plan.md). This file has the full settings, experiments and results.

**What was run.** Supervised training on 600 `classic` drawings (on a Mac): this is the model that scores 17/30 on
test. On Colab, `synthetic-600` (600 `notebook` drawings) and `rl` (100 GRPO steps from it) ran to the end, and
`real-photos` stopped after two of five folds. `synthetic-2400`, `classic-600`, `dpo` and `rl-only` are defined but
not run. Scores are in [Results](#results).

## 1. Which model to train

Five models on the 10 dev circuits, each with the prompts it was tried with. "Parts" and "wiring"
are overlap scores (F1) from 0 to 1. On the 30 test photos, run once after the choice: Qwen `thinking` 11/30,
Qwen `direct` 6/30, Gemma 2/30, Granite 3/30, Molmo 3/30, Gemini 30/30.

| Model | Prompt | Fully correct | Parts | Wiring |
|---|---|---|---|---|
| Gemini (API, reference only) | built-in reasoning | 10/10 | 1.00 | 1.00 |
| Qwen3.5-4B | direct | 4/10 | 0.93 | 0.73 |
| Qwen3.5-4B | steps | 2/10 | 0.92 | 0.62 |
| **Qwen3.5-4B** | **thinking** | **6/10** | 0.86 | 0.75 |
| Gemma 4 E2B | direct | 0/10 | 0.71 | 0.22 |
| Gemma 4 E2B | steps (1,024-token limit) | 1/10 | 0.54 | 0.19 |
| Granite Vision 5.0 4B | direct | 0/10 | 0.77 | 0.15 |
| Granite Vision 5.0 4B | steps (1,024-token limit) | 0/10 | 0.26 | 0.03 |
| Molmo3-4B | direct | 0/10 | 0.50 | 0.08 |
| Molmo3-4B | steps (1,024-token limit) | 0/10 | 0.50 | 0.09 |

**Choice: train Qwen3.5-4B with the direct prompt, and report thinking as the untrained baseline to beat.**
Thinking wins our rule (most fully correct), but by two photos of ten in one sampled run. It writes about
6,800 tokens per answer against 57, which makes RL on it far too slow for a free GPU. On test, the fine-tuned
direct model beats it, 17/30 against 11/30.

- The small models read many parts and values but mostly guess the wiring. That is the skill to train.
- **The Qwen reasoning rows are fair.** With up to 32,000 tokens, no answer was cut off; the longest took 20,900.
  Run on a Colab T4: [baselines_colab_run.ipynb](../results/baselines_colab_run.ipynb).
- **Thinking fixes some hard circuits and breaks an easy one.** It gains c24, c28 and c32, and loses c08 (a battery
  and a resistor), where it wrote `V source node1 node0 9`: an invalid line, with the ground node misnamed.
- **The `steps` rows for Gemma, Granite and Molmo are a lower bound.** They stopped at 1,024 tokens.
  Gemma was not run with thinking.
- The `direct` rows stand. No Qwen, Gemma or Granite answer was cut off, and the longest is 121 tokens.
- Gemini also gets 30/30 on test, so the photos are readable. It also means this benchmark cannot
  rank models of that strength. Details: [gemini-baseline.md](gemini-baseline.md).

Read the table with care. Ten circuits is a small set, thinking was sampled once, and the
prompt was written while looking at Qwen's dev answers, which gives Qwen some advantage.

Reproduce: run `baselines_on_colab.ipynb`. Photos that are already answered are not run again.

## 2. Data: generated drawings

`circuitbench/synth.py` places parts and wires on a grid, then makes **both the drawing and the
netlist from that same grid**. The label therefore follows the drawing, even when it has a mistake.
How each step works, with examples: `synthetic_data.ipynb` (or `synthetic_data.html`).

- **Varied:** layout, size (2 to 11 parts), symbol styles, paper, ink, lighting, camera angle.
- **Mistakes:** 1 drawing in 5 has one (no ground, missing value, shorted part, broken wire,
  dangling part, parallel sources), confirmed by the rule checker. Without them the model would learn to repair drawings.
- **No leakage:** a circuit identical to a benchmark one, test or dev, is thrown away and redrawn. Training seeds
  start at 0, GRPO seeds at 10⁸, validation seeds at 10⁹.

There are two drawing styles. Every checkpoint is scored on 40 unseen drawings of each.

### `classic`

![Six classic samples](synthetic_samples.jpg)

Handwriting fonts (10 of them), shaky lines, tinted paper. The model that scores 17/30 on test was trained on it.

### `notebook`

![Top row: real dev photos. Below: notebook drawings](synthetic_notebook.jpg)

*Top row: real dev photos. Other rows: `notebook` drawings.*

`circuitbench/sketch.py`. Built to look closer to the benchmark photos. The experiments in
`circuitbench/experiments.py` use it, except `classic-600`.

- **Ink:** a see-through film that darkens where strokes overlap, in eight pen types. Line width
  depends on direction, and lines are sometimes gone over twice.
- **Handwriting:** letters are pen strokes, not a font (`circuitbench/handwriting.py`). Every writer
  has their own letter shapes, and no two letters are identical.
- **Page:** grainy paper, dark ruled lines that the wires often run along, spiral binding, desk or
  fabric behind the page, light that falls off towards the corners.
- **Also drawn:** multi-cell batteries with a dotted gap, diode and resistor bridges with
  diagonal parts, grounds drawn to the side, round values such as 2k and 100n.

It was tuned on the 10 dev photos, never the test photos. The bridges and dotted batteries are there
because dev photos c40 and c08 needed them, so a dev gain on those two is partly expected.

The main risk in both styles: they are not real photos. Every layout follows a grid, and handwriting
varies less than real writing. That is why real dev photos are always scored next to the generated ones.

## 3. Method: supervised first, then RL

One GRPO step, as `circuitbench/train.py` runs it:

```mermaid
flowchart TD
    D["New generated drawing"] --> S["Sample 4 answers<br/>temperature 1.0, up to 320 tokens"]
    S --> R["Reward each answer"]
    R --> T{"All 4 rewards equal?"}
    T -->|yes| D
    T -->|no| A["Push = reward − average of the 4"]
    A --> L["Loss = − push × log-probability<br/>(mean per token)"]
    L --> N{"2 drawings with signal?"}
    N -->|no| D
    N -->|yes| U["One update: lr 2e-5, clip 1.0, no KL"]
```

If 64 answers go by without 2 useful drawings, the step updates on what it found, or skips.

**Step 1, supervised.** Show the correct netlist and raise its probability. This is the cheap way to
teach the format, the symbols and how to trace wires. RL needs some good answers to reward, and the
untrained model gets only 10% of synthetic circuits right.

**Step 2, RL (GRPO style).** Sample 4 answers to one photo, score each, and push up those above the
group's average. It targets what we measure: the whole circuit being right, however it is written.
Photos where all 4 answers score the same teach nothing and are skipped.
The size of the push is the answer's reward minus the group's average. GRPO usually also divides by the
group's spread, but that would push as hard on answers scoring 0.48 and 0.50 as on 0 and 1.

| Setting | Value | Why |
|---|---|---|
| Trained weights | LoRA, rank 16, language part only (24M of 4.6B) | Fits a 24 GB laptop. If wiring stays poor, the frozen vision part is the first suspect |
| Supervised | 600 drawings, batches of 4 (150 updates), learning rate 1e-4 | Checkpoints after 200, 400 and 600 drawings |
| RL | 4 answers per photo, 2 photos per update, learning rate 2e-5 | Small steps, to keep what supervised training taught |

The loop is plain PyTorch in `circuitbench/train.py`, so it runs on a Mac and the RL update is short
enough to read. `train_on_colab.ipynb` runs the same code on a Colab GPU: `synthetic-600` ran on an A100, `rl` on an L4.

**On a T4** training uses float16, because a T4 has to emulate bfloat16. The loss is scaled up so that small
gradients survive. On three drawings the gradients matched bfloat16 closely (cosine similarity 0.96 to 0.99).
Every 10 steps the state goes to a private Hugging Face repo, so a lost session costs about 10 steps.

### Experiments

`circuitbench/experiments.py` lists them, and `train_on_colab.ipynb` runs them. [Results](#results) has the scores of those that ran.

```mermaid
flowchart LR
    U["Untrained Qwen3.5-4B"] --> RP["real-photos ✗<br/>stopped after 2 of 5 folds"]
    U --> S6["synthetic-600 ✓"]
    U --> S24["synthetic-2400"]
    U --> C6["classic-600"]
    U --> RO["rl-only"]
    S6 --> B{"Best supervised<br/>checkpoint"}
    S24 -.-> B
    C6 -.-> B
    B --> RL["rl ✓<br/>GRPO, 100 steps"]
    B --> DPO["dpo<br/>100 steps"]
```

✓ ran, ✗ stopped early, no mark: defined but not run. Dotted lines: these would compete for "best" when run.

| Experiment | Question | Training data |
|---|---|---|
| `real-photos` | Are a few real photos enough? | 8 real dev photos, in many slightly different views |
| `synthetic-600` | Do drawings modelled on real ones work? | 600 `notebook` drawings |
| `synthetic-2400` | Does four times more of them help? | 2,400 `notebook` drawings |
| `classic-600` | Did more realistic drawings help? | 600 `classic` drawings |
| `rl` | Does RL improve the best supervised model? | New `notebook` drawings |
| `dpo` | Do pairs of right and wrong answers beat RL? | New `notebook` drawings, same start as `rl` |
| `rl-only` | Does RL need supervised training first? | The same, from the untrained model |

- **Real photos without cheating:** the dev photos are split into 5 pairs. Five models each train on 8
  photos and are scored on the other 2, so each photo is scored by a model that never saw it.
  The test photos are never used.
- **Size and length go together:** `synthetic-2400` also trains for four times as many steps, so it
  would show the effect of more data and more training combined.
- **Choosing the best model:** half the average reward on real dev photos, half on new synthetic
  drawings (both styles equally), fixed before any run. Ten photos alone would often pick the luckiest checkpoint.
- **`dpo` against `rl`:** both take 100 steps and learn from 8 answers a step. `dpo` compares a fully right answer with the
  model's most common wrong one, so partial credit plays no part. Pairs are remade halfway, and a supervised term keeps the
  right answer likely. Both must start from the same checkpoint: run them one after the other. `dpo` samples 8 answers per
  drawing instead of 4, so compare GPU time too.
- **Keeping it:** the winner overall, and per method, is copied to `runs/best/` with a card of its
  settings and scores, and saved to a private Hugging Face repo. `rl` starts from the best supervised one.

## 4. Reward

    reward = 0                                   if the format is wrong
           = (parts * wiring + exact) / 2        otherwise
    wiring = (net_f1 + net_f1_valued) / 2

- **Why a product:** right parts with guessed wiring is exactly how the small models fail, so it
  should earn little.
- **Why half:** an answer that is not fully correct can never earn more than 0.5.
- **Why wiring twice:** `net_f1` describes each node by the kinds of part on it. Alone (version 1, which the `rl` run used) it pays the full 0.5 when two resistors swap places, which the cheat audit found in 26 of 40 circuits. `net_f1_valued` adds the values, so a swap earns 0.25 to 0.43. On 160 real model answers the swap never occurred, and version 2 changes 23 rewards by at most 0.13 (rank correlation 0.99).

Scripted cheats, averaged over the 40 benchmark labels (no model involved):

| Answer | Reward |
|---|---|
| Correct | 1.00 |
| Sources backwards (a near miss, not a cheat) | 0.22 |
| Right parts, wired in a ring | 0.11 |
| Same circuit every time | 0.03 |
| Every value `?` | 0.03 |
| One source per node | 0.01 |
| Everything listed twice | 0.00 |
| Correct plus a shell command | 0.00 |

During RL, `circuitbench/env.py` also logs extra `?` values, extra parts, and flawed drawings that
were "repaired". If reward rises while these drift from zero, the model is gaming it.

## Results

**Supervised training on `classic` drawings** (on a Mac). Each checkpoint is scored on the 10 real dev photos
and on 40 unseen `classic` drawings.

| Model | Dev fully correct | Dev wiring | `classic` fully correct | `classic` wiring | `classic` valid format | `classic` reward |
|---|---|---|---|---|---|---|
| Qwen3.5-4B, untrained | 4/10 | 0.73 | 10% | 0.32 | 55% | 0.17 |
| Supervised, 200 drawings | 6/10 | 0.67 | 40% | 0.65 | 100% | 0.52 |
| **Supervised, 600 drawings** | **7/10** | **0.78** | **62.5%** | **0.80** | **100%** | **0.71** |
| Test photos, untrained → supervised 600 | 6/30 → **17/30** | 0.51 → 0.77 | | | | |

Both scores rose. The gain on drawings, 4 to 25 of 40, is large. The dev gain, 4 to 7 of 10,
points the same way but is too small to prove by itself. The test photos, run once, confirm it:
13 gained and 2 lost (exact paired test, p = 0.007).

**The Colab experiments** (`classic` and `notebook` are unseen generated drawings, 40 of each):

| Checkpoint | Dev | Dev reward | `classic` | `notebook` | Ranking score |
|---|---|---|---|---|---|
| Untrained | 4/10 | 0.52 | 10% | 20% | 0.37 |
| `synthetic-600`, step 75 | **5/10** | 0.59 | 42.5% | **70%** | **0.63** |
| `synthetic-600`, step 150 | 4/10 | 0.53 | 52.5% | 67.5% | 0.61 |
| `rl`, step 50 (from `synthetic-600` step 75) | 4/10 | 0.51 | 50% | 67.5% | 0.60 |
| `rl`, step 100 | 4/10 | 0.52 | 52.5% | 57.5% | 0.59 |
| `real-photos`, folds 0 and 1, step 50 | 1 of 4 held out | | 0 to 25% | 25 to 37.5% | |

- **Notebook drawings did not beat classic ones on real photos.** They taught the notebook style well, but dev
  stayed at 4 to 5 of 10, against 7 for the classic model. The classic model was not scored on `notebook` drawings,
  and the two ran on different machines, so `classic-600` on Colab is the clean comparison.
- **GRPO gave no gain.** Training reward rose from 0.56 (first 25 steps) to 0.58 (last 25); exact match from 45%
  to 47%. Invalid answers, extra parts and repairs stayed low, so there is no sign of gaming. It used version 1 of
  the reward.
- **Real photos alone are memorised:** the training loss reaches about 1e-5, and the held-out photos score no
  better than untrained (1 of 4, against 2).

**Precision:** everything runs in `bfloat16`, except Qwen's answers on older GPUs such as the free Colab
T4, which computes `float16` much better. In a check on the 10 dev photos, `float16` gave the same answer on 8.
The two changes included c04, which went from right to wrong. So two formats, or two machines, can
differ by a photo: another reason not to read much into a gap of one or two.

**The three dev photos still wrong after supervised training:**

| Photo | What went wrong | Likely reason |
|---|---|---|
| c08 | Battery read the wrong way round | Multi-cell battery with a dotted gap, which `classic` does not draw |
| c28 | The upside-down 5 V source read as upright, and one resistor joined to the wrong node | Dense drawing |
| c40 | Diode bridge wired wrongly, 10 read as 10.5 | Diagonal parts, which `classic` never draws |

Two of the three are gaps in the `classic` data. `notebook` draws both.

**Rule for the next step, fixed before training:**

1. Both scores rise: start RL from the best checkpoint.
2. Only synthetic rises: the drawings are not realistic enough, so fix the generator first.
3. Neither rises: read the individual errors, then change the setup.

Ten dev circuits cannot prove a small gain, so a change counts only if both sets agree. The test photos
were run once per model: the untrained baselines and the `classic` supervised model.

## Commands

**On Colab:** run `python scripts/make_colab_zip.py`, then follow the steps at the top of
`train_on_colab.ipynb`. Checkpoints go to a private Hugging Face repo, so a lost session can resume.

**On this machine:**

    pip install -e ".[train,dev]"          # optional live charts: put WANDB_API_KEY in .env
    python scripts/experiment.py list
    python scripts/experiment.py run synthetic-600     # train, score, update the best model
    python scripts/experiment.py board                 # every checkpoint, ranked

On an M5 MacBook with 24 GB, supervised training takes about 37 seconds per update (4 circuits).
Run one GPU job at a time. Adapters go to `runs/`, which is not in git (about 95 MB each), and scores
are added to `results/training_evals.jsonl`.
