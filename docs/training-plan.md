# Training plan

**Goal:** a small open model that copies a hand-drawn circuit exactly, mistakes included. The gap is wiring: untrained Qwen scores 0.90 on parts but 0.51 on wiring on the test photos, and gets 6 of 30 fully right (11 when it reasons first).

## Model

**Qwen3.5-4B, answering directly.** It was the best of four open models of this size, and it fits on one GPU. Reasoning first scores higher untrained (6 against 4 of 10 dev photos, 11 against 6 of 30 test photos), but takes about 6,800 tokens per answer against 57. RL samples many answers, so that cost decides it. The reasoning score is the bar to beat, and the fine-tuned model clears it: 17 of 30 on test.

We train a LoRA adapter (rank 16) on the language part and keep the vision part frozen. If wiring stops improving, unfreezing vision is the first thing to try.

## Data

- **Generated drawings.** Code places parts on a grid, then makes both the picture and the netlist from it, so the label always matches. It varies layout, symbols, handwriting, paper, light and camera angle.
- **About 1 in 5 has a mistake.** Otherwise the model learns that circuits are always sound, and repairs them.
- **No leaks.** Any circuit identical to a benchmark one is thrown away. Test photos are never used for training or choices.
- **Aimed at the failures.** The trained model's test failures were dense wiring (5), lost mistakes (4), flipped sources (3) and a misread value (1). So: more crossings and bridges, more shorts and broken wires (the generator never shorts the main source), and more ways of drawing sources and batteries.
- **Then real photos.** A few hundred, from many people. Handwriting and layout are where generated drawings are least realistic.

## Method

1. **Supervised training on generated drawings.** A cheap way to teach format, symbols and wire tracing. RL needs some good answers to reward, and the untrained model gets only 10% of generated drawings right.
2. **Then RL on the reward (GRPO style).** Sample 4 answers per drawing, score each, and push towards those above the group's average. This trains what we measure: the whole circuit being right, however it is written.

**Against cheating:** only an exact match earns more than 0.5, and wiring is checked with values too. Training also logs extra `?` values, extra parts and repaired mistakes. If the reward rises while these get worse, we stop. We judge by the exact-match rate, not the reward.

**Choosing checkpoints:** half the average reward on dev photos, half on generated drawings, fixed before the runs. Test photos are used once per final model.

## What the first runs showed

| | Dev photos | Unseen drawings: classic / notebook | Test photos |
|---|---|---|---|
| Untrained | 4/10 | 10% / 20% | 6/30 |
| **Supervised, 600 classic drawings** | **7/10** | 62.5% / not measured | **17/30** |
| Supervised, 600 notebook drawings | 5/10 | 42.5% / 70% | not run |
| Then GRPO, 100 steps | 4/10 | 52.5% / 57.5% | not run |

- **Supervised training works:** 13 test photos gained and 2 lost (p = 0.007).
- **More realistic drawings did not help on real photos.** The gap is in reading wiring, not in how the drawings look.
- **GRPO gave no gain.** The reward rose only from 0.56 to 0.58 in 100 steps of 2 drawings, and groups where all four answers score the same teach nothing.

## Next, in order

Times are estimates from our measured step times.

```mermaid
flowchart TD
    A["Classic drawings again, on the same GPU<br/>30 min"] --> B{"Still beats<br/>notebook drawings?"}
    B -->|yes| C["Build on classic"]
    B -->|no| D["Build on notebook"]
    C & D --> E["GRPO from the best model, 300 steps<br/>4 to 5 h"]
    E --> F["Same, push divided by the group's spread<br/>4 to 5 h"]
    E --> G["DPO in rounds, same start and cost<br/>3 h"]
    F & G --> H["2,400 drawings aimed at the 13 failures<br/>1.5 h"]
    H --> I["Each winner 3 times, then test once"]
```

One change at a time, so each gain has a known cause. With much more compute: real photos, then unfreezing vision, then short reasoning before the answer.

Full settings, experiments and commands: [training.md](training.md).
