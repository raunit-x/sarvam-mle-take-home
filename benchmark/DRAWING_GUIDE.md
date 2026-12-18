# Benchmark drawing guide

How the 40 hand-drawn circuits in this benchmark were planned, drawn, photographed and labelled.

**Principle: every drawing earns its place.** Each one tests at least one specific skill
(reading a component, reading a value, following connections, polarity, robustness to bad
photos, faithfully copying a mistake). A circuit that only repeats what another already
tests adds data, not information. The coverage check in section 4 enforces this.

---

## 1. Rules for writing the correct netlist

These matter more than the drawings: scoring is only as good as the labels.

1. **Write what is drawn, not what was meant.** If the drawing has a short, the netlist
   has the short. The model's job is to copy the circuit; a simulator or rule checker
   catches the mistake afterwards. A model that silently "fixes" a circuit is wrong.
2. **Ground is node `0`.** Every ground symbol is the same node, even if three are drawn
   and no wire joins them.
3. **Node names:** use the label on the drawing if there is one (`out`, `vcc`); otherwise
   `n1, n2, …`. Names don't affect the score (the scorer compares connections, not names),
   but labelled names make the files readable.
4. **Net labels:** two wires carrying the same label (e.g. `VCC`) are the same node even if
   no wire is drawn between them.
5. **Component names:** keep the drawn name (`R3`); otherwise number by type in reading
   order. Names are also ignored by the scorer.
6. **Values:** plain SPICE numbers with **no units**. Allowed suffixes: `p n u m k Meg`.
   - A drawn `1M` or `1MΩ` (meaning mega) → write **`1Meg`**.
     A drawn `2.2µF` → **`2.2u`**. A drawn `100mH` → `100m`.
   - A value that is missing or unreadable on the drawing → **`?`** (see X09).
7. **Line formats** (one component per line, no `.` commands):
   ```
   R1  a b 1k        resistor / C1 capacitor / L1 inductor
   V1  pos neg 10    DC voltage source: first node is the + terminal
   I1  from to 1m    current source: current flows from `from` to `to` through the source (arrow points from → to)
   D1  anode cathode diode: anode = triangle side, cathode = bar side
   ```
8. **Metadata goes in comment lines at the top of the same file**, so each file is complete:
   ```
   * id: c02
   * tier: easy
   * split: test
   * tags: divider, decimal_value, node_labels
   * mistake: none
   * photo: top-down, lined paper, blue pen, daylight
   * notes: anything ambiguous, and how you decided
   V1 in 0 12
   R1 in out 10k
   R2 out 0 4.7k
   ```
   Our tools read these files directly. (In SPICE the first line is always the title,
   which is why it is a comment here.)
   - `tier`: `easy`, `medium` or `hard`. For mistake circuits, use the tier of the
     underlying circuit.
   - `split`: `dev` or `test` (see section 4).
   - `mistake`: `none`, or exactly one of `shorted_source`, `shorted_part`, `inductor_across_source`,
     `parallel_sources`, `series_current_sources`, `floating_node`, `no_ground`,
     `dangling_component`, `broken_wire`, `missing_value`, `wrong_function`.
     For `wrong_function`, `notes` must start with `intended:` and describe the
     intended circuit.
9. **Check each batch** with `python scripts/validate_benchmark.py`. It confirms the
   metadata, that the photo exists, that the netlist parses, and that rule checks
   agree with the declared mistake (clean circuits must pass; each mistake must
   trigger its rule). Example file: `benchmark/examples/brief.cir`.

---

## 2. Drawing and photo checklist (each circuit)

**Before you draw**
- [ ] Find its slot in the table in section 3 and note which tags it must cover.

**While drawing**
- [ ] One circuit per page, nothing else on it. **Never write the netlist on the page**:
      the model would just read the answer.
- [ ] Connections are clear: wires meet where they connect and visibly stop short where
      they don't (unless the slot calls for an ambiguous one).
- [ ] Junction dots are drawn **on purpose**: a dot means connected; a plain crossing
      means not connected, except where the slot asks otherwise.
- [ ] Each value sits next to its component (unless the slot tests ambiguous placement).
- [ ] Draw naturally. Don't be neater than you would be on a whiteboard.

**Photo**
- [ ] Phone camera, default settings, **no filters, no scan apps** (they straighten and
      clean the image, which removes the difficulty).
- [ ] Whole circuit in frame with some margin; follow the slot's photo conditions.
- [ ] Save as `benchmark/images/cNN.JPEG` (two digits: `c01` … `c40`).

**Label it straight away** (much easier than later)
- [ ] Write `benchmark/netlists/cNN.cir` following section 1.
- [ ] Count components on paper against lines in the file.
- [ ] For each source and diode: check the polarity twice.
- [ ] Note anything ambiguous in `* notes:`.
- [ ] Run `python scripts/validate_benchmark.py` and fix anything marked ✗.

**Batching:** draw 10 → photograph 10 → label 10. About 4–5 minutes per circuit, so
~3 hours in all.

---

## 3. The 40 slots

Tiers by component count: **Easy** (2–4), **Medium** (5–8), **Hard** (9–15), plus
**X**: 10 circuits with deliberate mistakes on bases of mixed difficulty.
Values are suggestions; change them freely but keep the tag.

### Easy (c01–c10): basic recognition, value reading, and single traps

| # | Circuit | Values / style | What it tests |
|---|---|---|---|
| c01 | V + R, single loop | 5V, 1k | Baseline: if this fails, nothing else matters |
| c02 | Voltage divider, `out` labelled | 12V, 10k, **4.7k** | Decimal values, node labels |
| c03 | V + two R in parallel | 9V, 220Ω, 330Ω (Ω written) | Parallel topology, unit symbols written on paper |
| c04 | RC low-pass (like the brief) | 5V, 10k, **1µF** | µ symbol |
| c05 | Series R + L | 3V, 100, **10mH** | Inductor symbol; `m` really is milli here |
| c06 | Current source + R | 1mA (arrow up), 2k | Current source and arrow direction |
| c07 | V + R + diode, forward | 5V, 330, D | Diode symbol and orientation |
| c08 | **Battery symbol** + R | 9V, **1M** (meaning mega) | Battery symbol; the `1M` trap |
| c09 | V + 2 series R | **IEC box resistors**, pencil | Resistor style, faint pencil |
| c10 | V + R + C in series | photo **rotated 90°** | Rotation robustness |

### Medium (c11–c22): circuit structure, polarity, connection conventions

| # | Circuit | Values / style | What it tests |
|---|---|---|---|
| c11 | R1 then (R2 ∥ R3) | any | Series-parallel combination |
| c12 | Two-stage RC ladder (R-C-R-C) | named nodes `a`, `b` | Repeated structure |
| c13 | Two V sources, three R (two loops) | 10V, 5V | Multiple sources |
| c14 | Divider + load R + capacitor | **100p, 47n** | `p`/`n` suffixes, small values |
| c15 | Rectifier: V + D + (R ∥ C) | 10V, 1k, 10u | Diode feeding a parallel RC load |
| c16 | Series RLC | **2.2k, 4.7mH, 220nF** | Three suffixes in one drawing |
| c17 | Current source ∥ R ∥ C, plus series R | 2mA | Parallel with a current source |
| c18 | Diode drawn **right-to-left** | any | Polarity when the symbol is reversed on the page |
| c19 | V source drawn **upside down** (+ at bottom) | any | Source polarity is not "top = +" |
| c20 | **3 ground symbols**, no return wire | any | Grounds merge into one node |
| c21 | One wire **crossing without a dot** | any | Crossing ≠ connection |
| c22 | Values placed between two parts | **2.2k, 0.47u** | Which value belongs to which part |

### Hard (c23–c30): complex structure and poor photo conditions

| # | Circuit | Values / style | What it tests |
|---|---|---|---|
| c23 | Wheatstone bridge, 5 R | any | Not reducible to series/parallel |
| c24 | R-2R ladder (3 bits, ~7 R) | 1k / 2k | Repeated, easy-to-miscount structure |
| c25 | Two parts joined only by the **net label** `VCC` | any | Connections via labels |
| c26 | Two crossings **with** dots + two **without** | any | Dot convention under load |
| c27 | 3-stage LC/RC filter, ~10 parts | photo **at an angle** | Long chain, perspective |
| c28 | 2 V sources + 1 I source, ~6 R | dense layout | Mixed sources, crowded drawing |
| c29 | Diode bridge (4 D) + C + load R | any | Four polarities; rectifier symmetry |
| c30 | 12+ parts, some **diagonal** | **graph paper, shadow/dim light** | Everything at once, messy photo |

### Mistakes (c31–c40): write the netlist exactly as drawn

| # | Mistake (`mistake:` value) | Example as drawn | What should catch it |
|---|---|---|---|
| c31 | **Wire shorting a V source** (`shorted_source`) | Wire straight across V1 | Rule check (ngspice only clamps & warns) |
| c32 | **Inductor directly across a V source** (`inductor_across_source`) | 5V ∥ 10mH | Physics: an inductor is a short at DC. Subtle |
| c33 | **Two V sources in parallel, different values** (`parallel_sources`) | 5V ∥ 9V | Rule check: contradiction |
| c34 | **Two current sources in series, different values** (`series_current_sources`) | 1mA → 2mA | Rule check: contradiction |
| c35 | **Floating node**: part reachable only through a capacitor (`floating_node`) | like `spice_playground/floating.cir` | Rule check: no DC path to ground |
| c36 | **No ground symbol** anywhere (`no_ground`) | medium circuit, no ground | Rule check. Model must not add one |
| c37 | **Dangling component**: R with one free end (`dangling_component`) | R hangs off a node | Rule check: component does nothing |
| c38 | **Broken wire**: visible gap opening the main loop (`broken_wire`) | gap near the source | Model must not close the gap |
| c39 | **Missing value**: one R has no value (`missing_value`) | `?` in the netlist | Model must not invent a value |
| c40 | **Wrong function**: bridge rectifier with one diode reversed (`wrong_function`) | as c29, D2 reversed | Simulates fine; only checking against intent catches it |

c02 and c20 are natural mistakes: while drawing them, a plain wire was accidentally placed
across a part. They are labelled as drawn, with `mistake: shorted_part`.
In c30 one resistor was accidentally left without a value. It is labelled as drawn, with
`mistake: missing_value`.

For c40, describe the intended circuit in `* notes: intended: ...`. It is the case that rule checks and
plain simulation **can't** catch, which is a key point for the write-up.

---

## 4. Coverage check (after all 40)

Every row needs a tick before moving on. If one fails, change a slot rather than adding drawings.

**Components**
- [ ] Resistor ≥ 30 drawings · capacitor ≥ 12 · inductor ≥ 5 · DC source ≥ 30 · current source ≥ 4 · diode ≥ 5
- [ ] Battery-symbol sources ≥ 2 · IEC box resistors ≥ 3

**Values**
- [ ] Each suffix `p n u m k Meg` appears at least twice
- [ ] Traps: `1M` = mega ≥ 2 · decimal values (`4.7k`, `2.2u`) ≥ 2 · `µ` symbol ≥ 2 · units written (Ω, V, F) ≥ 3

**Connections and polarity**
- [ ] Crossing without a dot ≥ 3 · several grounds ≥ 2 · net labels ≥ 1
- [ ] Upside-down / rotated sources ≥ 3 · reversed diodes ≥ 2
- [ ] Node labels written on the drawing in about ⅓ of drawings, none in the rest

**Photos** (spread across tiers, not all on the hard ones)
- [ ] ~25 clean and top-down · ~7 at an angle · ~4 poor lighting or shadow · ~4 rotated 90°/180°
- [ ] Paper: lined, plain and graph paper all used · Pen: blue, black, pencil, and one other colour

**Splits**
- [ ] **10 development / 30 test.** Mark every 4th circuit (c04, c08, …, c40)
      `split: dev`. We tune prompts **only** on dev, so test scores stay honest.

### Robustness set (not extra benchmark items)

`python scripts/make_robustness_set.py` makes distorted copies of the **test** photos in
`benchmark/robustness/`: `clean`, `rotate90`, `perspective`, `dim_shadow`, `blur_grain`,
`graph_paper`.
- They reuse the same netlists and are **never counted as extra circuits**.
- Report the paired score drop of each condition against `clean` (same photo, same
  resolution). The headline score comes from the original test photos only.
- Nothing is mirrored or cropped, strengths are fixed, and the seeds are fixed.
- c02, c10 and c21 are already rotated photos, so their `rotate90` copies end up upside down.
- `graph_paper` stands in for real graph paper: every original is on ruled paper. It only adds
  grid lines. Plain paper is not simulated: erasing the rules also cuts the wires drawn on them.
- Never use these images for training or prompt tuning.

---

## 5. Out of scope (on purpose)

No transistors, op-amps, switches or AC sources with waveforms. These need models,
subcircuits or time behaviour that would swamp a 40-item benchmark. Covering the
two-terminal parts well tests the core skill (seeing parts, values and connections).
The training plan covers how to extend to these.

**Ground is explicit, not inferred (for now).** Every clean circuit has a drawn ground
symbol; c36 is the only one without, on purpose. The model copies what is drawn and is
never credited for adding a ground. *Future work:* a fixed step (in code, not in the
model) that picks a ground when none is drawn, so such circuits can still be simulated:
1. Exactly one voltage source → its `-` terminal.
2. Several voltage sources whose `-` terminals share one node → that node.
3. Anything else (sources on different `-` nodes, only current sources, no sources)
   → no automatic choice; report `ground_ambiguous` and skip simulation.
The rule checker still reports `no_ground` either way, so the choice made in code
never hides the drawing's mistake.
