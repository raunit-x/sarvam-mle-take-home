# Sarvam MLE Take home

![Photo c20 with three netlists: the label, the untrained answer and the fine-tuned answer](docs/figures/example.jpg)

<sub>A plain wire shorts the capacitor to ground. The untrained model removes the short, so its answer looks like a healthy circuit. The fine-tuned model keeps the short. Both answers are saved outputs, not retyped.</sub>

## Overview

![Overview: benchmark photos and generated drawings go into Qwen3.5-4B; its netlist goes to the scorer, which gives evaluation metrics on photos and a reward on drawings that drives GRPO](docs/figures/overview.svg)

- **Benchmark:** 40 phone photos with hand-checked netlists, 13 with a deliberate drawn mistake. 10 dev photos guide every choice; 30 test photos are run once per model.
- **Scoring:** Each netlist becomes a graph, so node names and line order don't matter, while values and source polarity do.
- **Fine-tuning:** Qwen3.5-4B trained on 600 [generated drawings](#training-data-generated-drawings) goes from **6/30 to 17/30** fully correct on test (paired test, p = 0.007). Gemini gets 30/30, so the photos are readable.
- **Repair of deliberate mistakes:** Models "fix" drawn mistakes, which hides exactly the faults the netlist exists to expose. Training halves this, but 4 of 9 test mistakes are still repaired.
- **The reward** resists the scripted cheats we tried (each earns 0.11 or less). **RL gave no real gain** in a short run. Better data looks like the lever.


## Results

On the 30 test photos, fine-tuning lifts Qwen3.5-4B from **6/30 to 17/30** fully correct (95% interval 39–73%), against 30/30 for Gemini. The full comparison and every remaining error are in [Baselines and the fine-tuned model](#baselines-and-the-fine-tuned-model).

---

## 1 · Benchmark

![Six benchmark photos: red pen, a Wheatstone bridge, a diode bridge, an inductor circuit, a broken wire and a shorted source](docs/figures/benchmark.jpg)

- **40 photos** of circuits drawn on ruled paper, 2 to 13 parts each: resistors, capacitors, inductors, diodes, voltage and current sources. They vary pen, pencil, lighting, rotation, symbol style (IEC and US, batteries and round sources), crossings with and without dots, and net labels.
- **13 contain a deliberate mistake,** such as shorted parts and sources, a broken wire, a floating node, a dangling part, missing values, conflicting sources in parallel or series, no ground.
- **Split:** 10 dev photos for every choice, 30 test photos run once per final model.

**The labelling rule: write what is drawn, not what was meant.** The brief's motivation is that a circuit in code can be checked for mistakes. If the model fixes the drawing, the check has nothing to find, and the error is silent. That is our reading of the task, not something the brief states. In c20 above, the right answer is `C1 0 0 12u`, a capacitor with both ends on ground.

Labels, tags and the reasoning behind each drawing: [benchmark/DRAWING_GUIDE.md](benchmark/DRAWING_GUIDE.md).

## 2 · Evaluation

### Scoring

![Two netlists with different node names and line order become the same graph of parts and nodes](docs/figures/scoring.svg)

| Score | What it measures | Used for |
|---|---|---|
| **Fully correct** | The two graphs are isomorphic with the same values. Source edges carry + and −, so a flipped source fails. Ground is its own kind of node. | The headline number |
| **Parts** | F1 over parts, matched by type and value | Diagnosis |
| **Wiring** | F1 over nodes, each described by what touches it | Diagnosis |

**Simulation pitfalls:** Different circuits can give the same voltages, and ngspice prints numbers even for some broken circuits. A simulator is a **weaker judge** of "same circuit" than the graph itself.

### Baselines and the fine-tuned model

Every setup was compared on the 10 dev photos to choose what to train, then run once on the 30 test photos.

| Model | Dev (of 10) | Test (of 30) | Test mistakes kept (of 9) | Typical tokens per answer |
|---|:-:|:-:|:-:|:-:|
| Gemini 4 Neon / Hydrogen | 10 / 9 | 30 / 30 | 9 / 9 | 1,067 / 644 |
| Gemma 4 E2B / Granite Vision 5.0 4B / Molmo3-4B | 1 / 0 / 0 | 2 / 3 / 3 | 0 / 0 / 0 | 51–61 |
| Qwen3.5-4B, thinking first | 6 | 11 | 2 | 6,772 |
| Qwen3.5-4B, answering directly | 4 | 6 | 1 | 57 |
| **Qwen3.5-4B, fine-tuned** | **7** | **17** | **5** | **58** |

Tokens are the median over the dev photos; Gemini's include the reasoning it always does before answering.

- **Gemini shows the photos are readable,** so a failure belongs to the model, not the benchmark.
- **We fine-tune Qwen answering directly.** Thinking scores higher, but costs about 120 times the tokens, and RL samples many answers per photo.
- **The fine-tuned model beats untrained thinking,** 17 against 11 on test, at about 1/120 of the tokens.
- **Fine-tuning gained 13 test photos and lost 2** (exact paired test, p = 0.007), at the same answer length.
- **The gap is wiring, not parts.** Untrained Qwen scores 0.90 on parts but 0.51 on wiring on test. No answer from either Qwen model failed on format alone.
- **Its 13 remaining test errors:**
  - **Dense wiring (5):** bridges, crossings and net labels (c21 c23 c25 c26 c29). In c26, two wires that only cross become one node.
  - **Drawn mistake repaired (4):** two shorts removed, a broken wire closed, a missing value invented as `10Meg` (c02 c30 c31 c38).
  - **Source flipped (3):** + and − swapped (c10 c19 c22). The 2 photos training lost are both of this kind.
  - **Misread value (1):** 1200 read as 12.00 (c17).
- **Repairs and flipped sources are the dangerous ones:** the answer is a valid, plausible circuit, so nothing downstream flags it. Every wrong answer is shown next to its label in [the notebook](circuit_to_spice.ipynb), section 6.

## 3 · RL environment: reward and reward hacking

```
reward = 0                                  if the answer is not a valid netlist (or has > 40 parts)
       = ½ · parts × wiring  +  ½ · exact   otherwise
```

- **Exact carries half,** so no wrong answer earns more than 0.5. The ranking that matters can't be bought with partial credit.
- **Parts × wiring gives a signal early,** before the model is ever fully right. It is a product, so the right parts wired anyhow earn little.
- **Wiring is checked twice:** half by the kinds of part on each node, half with values too.

**Scripted cheats,** averaged over the 40 labels. Each column is a reward someone might try first:

| Answer | "It simulates" | "Voltages match" | "Right parts" | **Ours** |
|---|:-:|:-:|:-:|:-:|
| Correct | 0.90 | 0.90 | 1.00 | **1.00** |
| Same circuit every time | 1.00 | 0.00 | 0.21 | **0.02** |
| One voltage source per node | 1.00 | 0.90 | 0.28 | **0.01** |
| Right parts, wired in a ring | 0.95 | 0.05 | 1.00 | **0.11** |
| Correct, plus a shell command | 0.90 | 0.90 | 1.00 | **0.00** |


Scripts only cover the cheats we thought of. So training also logs extra `?` values, extra parts and repaired mistakes, and **we judge by the exact-match rate, not the reward.**

## 4 · Training plan

**[The one-page plan](docs/training-plan.md)** covers data, model and method. In brief:

- **Model:** Qwen3.5-4B, best of four open models of this size, answering directly. LoRA rank 16 on the language part; vision frozen.
- **Data:** generated drawings only, described [below](#training-data-generated-drawings). Real photos come next, once there are a few hundred from many people.
- **Method:** supervised first, because the untrained model gets only 10% of drawings right and RL would rarely see a good answer. Then GRPO on the reward. Checkpoints are chosen by a rule fixed in advance: half dev reward, half reward on unseen drawings.

### Training data: generated drawings

No photo is ever trained on. Every training example is generated by code from a random seed ([circuitbench/synth.py](circuitbench/synth.py)):

![Data pipeline: random circuit on a grid, optional drawn mistake, drawing, simulated phone photo; the netlist is written from the same layout](docs/figures/data.svg)

- **Labels are exact by construction.** The picture and the netlist come from one layout, so there is no labelling noise, even when the drawing has a mistake.
- **Mistakes on purpose.** 1 in 5 drawings has one of six: no ground, missing value, shorted part, broken wire, dangling part, parallel sources. The rule checker must agree the mistake is there, or the circuit is drawn again. Without these, the model would learn that circuits are always sound, and repair them.
- **"600 drawings" means seeds 0 to 599:** 150 steps in batches of 4, each drawing seen once. They are made on the fly, so nothing is stored. GRPO draws fresh seeds from 10⁸; validation uses 40 drawings of each style from 10⁹.
- **No leaks.** A generated circuit identical to any benchmark circuit, dev or test, is thrown away and redrawn.
- **Two styles.** `classic` uses 10 handwriting fonts on tinted paper; the 17/30 model was trained on it. `notebook` draws pen strokes, letters included, and was tuned by eye against the 10 dev photos, never the test photos.

<table>
<tr>
<td width="50%"><img src="docs/synthetic_samples.jpg" alt="Six classic generated drawings"></td>
<td width="50%"><img src="docs/synthetic_notebook.jpg" alt="Top row real dev photos, other rows notebook drawings"></td>
</tr>
<tr>
<td align="center"><sub><code>classic</code> drawings</sub></td>
<td align="center"><sub>Top row: real dev photos. Below: <code>notebook</code> drawings</sub></td>
</tr>
</table>

Step-by-step walk-through: [synthetic_data.ipynb](synthetic_data.ipynb) ([HTML](synthetic_data.html)).

### First results

| Model | Dev | Unseen drawings: classic / notebook | Test |
|---|:-:|:-:|:-:|
| Untrained | 4/10 | 10% / 20% | 6/30 |
| **Supervised, 600 classic drawings** | **7/10** | 62.5% / — | **17/30** |
| Supervised, 600 notebook drawings | 5/10 | 42.5% / 70% | not run |
| Then GRPO, 100 steps | 4/10 | 52.5% / 57.5% | not run |

- **More realistic drawings did not help on real photos.** The gap is reading wiring, not how the drawings look.
- **GRPO barely moved:** training reward 0.56 → 0.58. With 2 drawings a step there is little signal, and a group of four equal scores teaches nothing.

### Next experiments

| Run | Question it settles |
|---|---|
| Classic drawings again, on the same GPU | Was it the style or the machine that made the first model better? |
| GRPO from the best model, 300 steps | Does RL help with enough steps? |
| DPO in rounds, same start and cost | Do right-against-wrong pairs beat GRPO? (written and tested, not run) |
| Drawings aimed at the 13 failures | Shorts, broken wires, flipped sources, crossings |
| Each winner 3 times, then test once | Are the gains bigger than run-to-run noise? |

## Limits

- **Small sets.** On 10 or 30 photos a gap of one or two can be chance. Dev was optimistic: 4 and 7 of 10, against 20% and 57% on test.
- **Test is not fully independent.** 10 of 30 test circuits share their wiring shape, though not their values, with a training drawing.
- **Too easy for the strongest models** (Gemini 40/40), and narrow: two-terminal parts only, all on ruled paper.

## Repository

| Read | For |
|---|---|
| [circuit_to_spice.ipynb](circuit_to_spice.ipynb) · [HTML with charts](circuit_to_spice.html) | All the evidence: benchmark, scoring, baselines, every failure, the reward audit |
| [docs/training-plan.md](docs/training-plan.md) | The one-page training plan |
| [synthetic_data.ipynb](synthetic_data.ipynb) · [HTML](synthetic_data.html) | The drawing generator, with samples |
| [docs/training.md](docs/training.md) · [docs/gemini-baseline.md](docs/gemini-baseline.md) | Appendices: every setting and result, the Gemini runs |
| [benchmark/](benchmark/) | Photos, netlists and [the drawing guide](benchmark/DRAWING_GUIDE.md) |
| [circuitbench/](circuitbench/) | The package: parsing, scoring, reward, generator, training |

```bash
pip install -e ".[notebook,dev]"      # and install ngspice
pytest
python scripts/validate_benchmark.py
```

The notebook reads saved answers, so it needs no GPU. Models run on Colab: `baselines_on_colab.ipynb`, `train_on_colab.ipynb`, `test_on_colab.ipynb`.
