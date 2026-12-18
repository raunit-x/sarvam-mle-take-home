# Hand-drawn circuit photos → SPICE netlists

Can a small open vision-language model read a photo of a hand-drawn circuit and write it as a SPICE netlist?

```mermaid
flowchart LR
    P["Phone photo of<br/>a hand-drawn circuit"] --> M["Qwen3.5-4B<br/>+ LoRA adapter"]
    M --> N["SPICE netlist<br/>V1 n1 0 12<br/>R1 n1 n2 10k"]
    N --> G["Graph of parts<br/>and nodes"]
    G --> Q{"Same circuit<br/>as the label?"}
    Q -->|yes| C["Fully correct"]
    Q -->|no| D["Parts and wiring scores<br/>say what went wrong"]
```

## Results

**30 test photos, each model run once:**

| Model | Fully correct | 95% interval | Drawn mistakes kept |
|---|---|---|---|
| Gemini 4 Neon (reference) | 30/30 | 89% to 100% | 9/9 |
| Qwen3.5-4B, untrained | 6/30 | 10% to 37% | 1/9 |
| **Qwen3.5-4B, trained on 600 generated drawings** | **17/30** | 39% to 73% | 5/9 |

- **Training works.** On the same 30 photos it gained 13 and lost 2 (exact paired test, p = 0.007). No answer from either model failed on format alone, so this is better reading, not tidier output.
- **It still repairs drawn mistakes.** It removed every short and closed the broken wire. A repaired answer looks like a healthy circuit, so nothing downstream would notice.
- **RL gave no gain.** 100 steps of GRPO did not improve on its starting point. Better data is the lever, not a new method.
- **The reward resists the cheats we tried:** each scores 0.11 or less on average. The audit found one blind spot, which is now fixed.

## Failure modes

The trained model's 13 wrong test answers, each read against its label:

```mermaid
pie showData title 13 wrong answers on test, trained model
    "Dense wiring: bridges, crossings, net labels" : 5
    "Drawn mistake repaired" : 4
    "Source the wrong way round" : 3
    "Misread value" : 1
```

| Failure | Photos | Example |
|---|---|---|
| Dense wiring | c21, c23, c25, c26, c29 | In c26, two wires that only cross become one node |
| **Drawn mistake repaired** | c02, c30, c31, c38 | Two shorts removed, a broken wire closed, a missing value invented as `10Meg` |
| Source flipped | c10, c19, c22 | + and − swapped. The only 2 test photos training lost are both flipped sources |
| Misread value | c17 | 1200 read as 12.00 |

## 1. Benchmark and baselines

```mermaid
flowchart LR
    A["40 phone photos<br/>2 to 13 parts each<br/>13 with a drawn mistake"] --> D["10 dev<br/>for every choice"]
    A --> T["30 test<br/>run once per model"]
```

**The rule: write what is drawn, not what was meant.** The netlist exists so the circuit can be checked, so a model that fixes the drawing hides the fault. In c20 a plain wire shorts the capacitor:

| Drawn | Untrained Qwen | Trained |
|---|---|---|
| `C1 0 0 12u` | `C1 2 0 12u` (short removed) | `C1 0 0 12u` |

**Baselines on the dev photos** (fully correct means the same circuit as the label; see [Scoring](#2-scoring)):

| Model | Dev photos fully correct (of 10) | Typical tokens per answer |
|---|---|---|
| Gemini 4 Neon / Hydrogen | 10 / 9 (both 30/30 on test) | 1,000 to 3,300 |
| **Qwen3.5-4B, thinking first** | **6** | ~7,200 |
| **Qwen3.5-4B, answering directly** | **4** | ~65 |
| Gemma 4 E2B, Granite Vision 5.0 4B, Molmo3-4B | 1 at best | 55 to 620 |

- **Gemini shows the photos are readable,** so failures are the model's, not the benchmark's.
- **Small models read the parts but guess the wiring:** untrained Qwen scores 0.90 on parts and 0.51 on wiring on test.
- **We train Qwen answering directly.** Thinking scores higher but costs about 100 times the tokens, and RL samples many answers.

## 2. Scoring

Node names and line order are arbitrary, so comparing text is wrong. Each netlist becomes a graph, with one vertex per part and per node, and an edge for each connection:

```mermaid
flowchart LR
    g(("ground")) -- "−" --- V1["V1 · 12"]
    V1 -- "+" --- n1(("n1"))
    n1 --- R1["R1 · 10k"]
    R1 --- n2(("n2"))
    n2 --- R2["R2 · 4.7k"]
    R2 --- g
```

- **Fully correct:** the two graphs are isomorphic, with the same values. Edges carry + and −, so a flipped source fails. Ground is its own kind of node.
- **Parts and wiring:** overlap scores (F1), for diagnosis. Parts compares type and value. Wiring compares what touches each node.
- **Why not simulate and compare voltages?** Different circuits give the same voltages, and ngspice prints numbers even for some broken circuits.

## 3. Training

```mermaid
flowchart TD
    GEN["Generator: parts on a grid"] --> IMG["Drawing"] & LBL["Netlist label"]
    IMG & LBL --> SFT["Supervised<br/>LoRA rank 16, language part only"]
    SFT --> PICK["Pick checkpoint<br/>½ dev reward + ½ unseen drawings"]
    PICK --> RL["GRPO: 4 answers per drawing"]
    RL --> REW["Reward each answer"]
    REW --> ADV["Push = reward − group average"]
    ADV --> RL
```

- **Generated drawings** make the picture and the label from the same grid, so labels are always right. About 1 in 5 has a drawn mistake, so repairing doesn't pay. Two styles: `classic` (handwriting fonts) and `notebook` (strokes modelled on the dev photos).
- **Supervised first,** because the untrained model gets only 10% of drawings right, so RL would rarely see a good answer.

| Model | Dev | Unseen drawings: classic / notebook | Test |
|---|---|---|---|
| Untrained | 4/10 | 10% / 20% | 6/30 |
| **Supervised, 600 classic drawings** | **7/10** | 62.5% / not measured | **17/30** |
| Supervised, 600 notebook drawings | 5/10 | 42.5% / 70% | not run |
| Then GRPO, 100 steps | 4/10 | 52.5% / 57.5% | not run |

- **More realistic drawings did not help on real photos.** The gap is reading wiring, not how drawings look.
- **GRPO barely moved:** training reward 0.56 → 0.58. With 2 drawings a step, little signal, and a group of four equal scores teaches nothing.

## 4. Reward and reward hacking

```mermaid
flowchart LR
    A["Answer"] --> F{"Valid<br/>netlist?"}
    F -->|no| Z["0"]
    F -->|yes| R["(parts × wiring + exact) / 2"]
```

- **Exact is 1 or 0**, and it carries half the reward, so no wrong answer earns more than 0.5.
- **Parts × wiring** gives partial credit, so RL has a signal before the model is ever fully right. A product, so right parts wired anyhow earn little.
- **Wiring is checked twice,** half by the kinds of part on each node and half with values too.

Scripted cheats, averaged over the 40 labels (no model involved):

| Answer | "It simulates" | "Voltages match" | "Right parts" | **Ours** |
|---|---|---|---|---|
| Correct | 0.90 | 0.90 | 1.00 | **1.00** |
| Same circuit every time | 1.00 | 0.00 | 0.21 | **0.02** |
| One voltage source per node | 1.00 | 0.90 | 0.28 | **0.01** |
| Right parts, wired in a ring | 0.95 | 0.05 | 1.00 | **0.11** |
| Correct, plus a shell command | 0.90 | 0.90 | 1.00 | **0.00** |

**The audit found a blind spot.** With values ignored in wiring, two resistors trading places earned the full 0.5 in 26 of 40 circuits. Adding the value-aware half cut that to 0.25 to 0.43. It never occurred in 160 real answers, and the GRPO run above used the first version. Scripts only cover cheats we thought of, so training also logs extra `?` values, extra parts and repairs. **Judge by the exact-match rate, not the reward.**

## 5. Further work

| Next run | Settles |
|---|---|
| Classic drawings again, on the same GPU | Was it the style or the machine that made the first model better? |
| GRPO from the best model, 300 steps | Does RL help with enough steps? |
| DPO in rounds, same start and cost | Do right-against-wrong pairs beat GRPO? (written and tested, not run) |
| Drawings aimed at the 13 failures | Shorts, broken wires, flipped sources, crossings |
| Each winner 3 times, then test once | Are the gains bigger than run-to-run noise? |

Details and time estimates: [the one-page training plan](docs/training-plan.md).

## Limits

- **Small sets.** On 10 or 30 photos a gap of one or two can be chance. Dev was optimistic: 4 and 7 of 10, against 20% and 57% on test.
- **Test is not fully independent.** 10 of 30 test circuits share their wiring shape, though not their values, with a training drawing.
- **Too easy for the strongest models** (Gemini 40/40), and narrow: two-terminal parts only, all on ruled paper.

## The repo

| Read | For |
|---|---|
| [circuit_to_spice.ipynb](circuit_to_spice.ipynb) ([HTML with charts](circuit_to_spice.html)) | All evidence: benchmark, scoring, baselines, every failure, reward |
| [docs/training-plan.md](docs/training-plan.md) | The one-page training plan |
| [docs/training.md](docs/training.md), [docs/gemini-baseline.md](docs/gemini-baseline.md) | Appendices: every setting and result, the Gemini runs |
| [benchmark/DRAWING_GUIDE.md](benchmark/DRAWING_GUIDE.md) | What each drawing tests, and the labelling rules |

    pip install -e ".[notebook,dev]"      # and install ngspice
    pytest
    python scripts/validate_benchmark.py

The notebook reads saved answers, so it needs no GPU. Models run on Colab: `baselines_on_colab.ipynb`, `train_on_colab.ipynb`, `test_on_colab.ipynb`.
