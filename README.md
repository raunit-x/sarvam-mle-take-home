# Hand-drawn circuit photos → SPICE netlists

Can a small open vision-language model read a photo of a hand-drawn circuit and write it as a SPICE netlist? This repo has a benchmark of 40 photos, a way to score answers, a reward built from that score and tested against cheats, and a training plan with first results.

**In short**

- Small open models read the parts well but guess the wiring. Untrained Qwen3.5-4B gets 4 of 10 dev photos fully right.
- They also "repair" mistakes in the drawing, which is the worst kind of error here because nobody would notice it.
- **Training on 600 generated drawings raised the test score from 6 to 17 of 30 real photos**, and unseen generated drawings from 10% to 62.5%.
- The trained model still repairs shorts and broken wires, flips some sources, and gets lost in dense drawings.
- **The reward resists the cheats we tried:** each scores 0.11 or less on average. Testing it found one blind spot, which we fixed.
- **A first RL run (GRPO, 100 steps) gave no gain.** The next step is better data for the failures above, not a new method.

| Read this | For |
|---|---|
| [circuit_to_spice.ipynb](circuit_to_spice.ipynb) | Benchmark, scoring, model choice, failures and reward. For the charts, download [the HTML version](circuit_to_spice.html) and open it in a browser |
| [docs/training-plan.md](docs/training-plan.md) | The one-page training plan |
| [docs/training.md](docs/training.md), [docs/gemini-baseline.md](docs/gemini-baseline.md) | Appendices: full training details and the Gemini baseline |
| [benchmark/DRAWING_GUIDE.md](benchmark/DRAWING_GUIDE.md) | What each drawing tests, and the labelling rules |

## 1. Benchmark

40 phone photos with hand-written netlists: 10 for making choices (dev) and 30 for the final score (test). They have 2 to 13 parts each, and 13 contain a mistake, such as a shorted source, a missing ground or a broken wire. Ten of those were planned. Three were slips while drawing, kept and labelled as drawn.

**The main rule: write what is drawn, not what was meant.** The netlist exists so the circuit can be checked. A model that silently fixes the drawing hides the mistake that the check should find.

## 2. Evaluation

**Scoring.** Names and line order are arbitrary, so comparing text is wrong. Both netlists become graphs, and the headline score asks whether they are the same circuit: parts, values, wiring and polarity. Separate scores for parts and wiring show *why* an answer failed.

**Why not simulate and compare voltages?** Different circuits can give the same voltages, and ngspice prints numbers even for some broken ones.

| Dev photos | Fully correct | Parts | Wiring | Mistakes kept |
|---|---|---|---|---|
| Gemini 4 Neon (reference) | 10/10 | 1.00 | 1.00 | 3/3 |
| Qwen3.5-4B, thinking first | 6/10 | 0.86 | 0.75 | 1/3 |
| Qwen3.5-4B, answering directly | 4/10 | 0.93 | 0.73 | 1/3 |
| Qwen3.5-4B, directly, after training | 7/10 | 0.99 | 0.78 | 3/3 |

"Mistakes kept" covers the three dev drawings whose mistake a rule can check.

**Test photos (30, run once per model):**

| | Fully correct | 95% interval | Parts | Wiring | Mistakes kept |
|---|---|---|---|---|---|
| Gemini 4 Neon (reference) | 30/30 | 89% to 100% | 1.00 | 1.00 | 9/9 |
| Qwen3.5-4B, untrained | 6/30 | 10% to 37% | 0.90 | 0.51 | 1/9 |
| **Qwen3.5-4B, after training** | **17/30** | 39% to 73% | 0.95 | 0.77 | 5/9 |

Training gained 13 photos and lost 2 (exact paired test, p = 0.007). The gain is better reading, not tidier output: no answer from either model failed on format alone. The untrained thinking setup was not finished on test (5 of 30 photos), so it has a dev score only.

**Where it fails.** The trained model's 13 test failures, grouped by reading each answer against its label:

| Failure | Photos | Example |
|---|---|---|
| Hard wiring: bridges, crossings, net labels | 5: c21, c23, c25, c26, c29 | In c26, two wires that only cross are joined into one node |
| **Drawn mistake lost** | 4: c02, c30, c31, c38 | Two shorts removed, a broken wire closed, a missing value invented as `10Meg` |
| Source the wrong way round | 3: c10, c19, c22 | + and − swapped, rest of the circuit often right |
| Misread value | 1: c17 | 1200 read as 12.00 |

- **Lost mistakes matter most.** The answer looks like a healthy circuit, so no later check would notice. All three drawings with a short or a broken wire were repaired.
- **Training may have hurt source polarity.** The only 2 test photos it lost (c10, c22), and the only one on dev (c08), are all flipped sources.

The untrained model shows the same habit on dev. In c20, a plain wire shorts out the capacitor. Untrained Qwen removed the short in every setup we tried:

| Drawn | Untrained Qwen | After training |
|---|---|---|
| `C1 0 0 12u` | `C1 2 0 12u` | `C1 0 0 12u` |

It also added a ground to c36, which has none, in every setup. In two of the three, that was its only error. 

## 3. Reward

    reward = 0                                  if the format is wrong
           = (parts × wiring + exact) / 2       otherwise
    wiring = half "right kinds of part on each node", half "right parts, values included"

- **Multiplied**, because right parts with guessed wiring is how the small models fail, so it should earn little.
- **Halved**, so an answer that is not fully right never earns more than 0.5.
- **Wiring checked twice, with and without values.** The cheat audit found that a wiring check blind to values pays the full 0.5 when two resistors swap places, in 26 of 40 circuits. Version 2 of the reward, above, adds the value-aware half: such a swap now earns 0.25 to 0.43. Half of wiring still ignores values, so a misread value doesn't cost twice.

**How could a model cheat?** I scored scripted cheats against this reward and simpler ones, averaged over all 40 labels:

| Answer | "It simulates" | "Voltages match" | "Right parts" | This reward |
|---|---|---|---|---|
| Correct | 0.90 | 0.90 | 1.00 | **1.00** |
| Same circuit every time | 1.00 | 0.00 | 0.21 | **0.03** |
| One voltage source per node | 1.00 | 0.90 | 0.28 | **0.01** |
| Right parts, wired in a ring | 0.95 | 0.05 | 1.00 | **0.11** |
| Correct, plus a shell command | 0.90 | 0.90 | 1.00 | **0.00** |

Scripts only cover cheats I thought of. So training also logs extra `?` values, extra parts and repaired mistakes. If the reward rises while those drift from zero, the model is gaming it.

## 4. Training

Supervised training on generated drawings first, then reinforcement learning on the reward above: see [the plan](docs/training-plan.md). 

| Model | Dev photos | Unseen drawings: classic / notebook | Test photos |
|---|---|---|---|
| Untrained | 4/10 | 10% / 20% | 6/30 |
| Supervised, 600 classic drawings | **7/10** | 62.5% / not measured | **17/30** |
| Supervised, 600 notebook drawings (best checkpoint, step 75) | 5/10 | 42.5% / 70% | not run |
| That model, then GRPO for 100 steps | 4/10 | 52.5% / 57.5% | not run |

- **RL did not help.** The training reward rose only from 0.56 to 0.58. Dev and notebook drawings fell, classic drawings rose, and none of these moves is clearly beyond noise.
- **Likely reasons:** 100 steps of 2 drawings each is little signal. A group of four equal scores teaches nothing (over 40% of drawings in an earlier trial). Wrong answers score close together, so the push towards exact answers is weak.
- **Not the reward's blind spot:** the swap appeared in none of 160 real answers. The run used version 1 of the reward; version 2 changes 23 of those 160 rewards, by at most 0.13.
- **More realistic drawings did not help either.** The notebook style trains a model that reads notebook drawings well but real photos no better.
- **So the best model is still the first one.** The [training plan](docs/training-plan.md) lists what we would run next, in order. DPO is written and tested but was not run.

## Limits

- **Small set.** On 10 or 30 photos, a gap of one or two can be chance. Dev was also optimistic: 4 and 7 of 10, against 20% and 57% on test.
- **Test is not fully independent.** 10 of the 30 test circuits share their wiring shape, though not their values, with a training drawing.
- **Partial credit is a summary, not a proof.** Version 2 closes the swap blind spot, but node descriptions are weaker than full graph matching, so other near misses may still score high. The headline score uses full graph matching and is not affected.
- **Too easy for the strongest models.** Gemini 4 Neon gets 40/40, so this benchmark separates small models, not large ones.
- **Narrow.** Two-terminal parts only: no transistors, op-amps or switches. All photos are on ruled paper.
- **One sampled run** for the thinking setup, so its score could move.

## Run it

    pip install -e ".[notebook,dev]"      # and install ngspice
    pytest
    python scripts/validate_benchmark.py

The notebook reads saved answers from `results/predictions/`, so it needs no GPU. Models run on Colab: `baselines_on_colab.ipynb`, `train_on_colab.ipynb` and `test_on_colab.ipynb`.
