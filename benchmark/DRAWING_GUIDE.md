# Benchmark guide

The 40 hand-drawn circuits: how they are labelled, how the photos were made, what each one tests, and what the set covers.

**Every drawing earns its place.** Each tests at least one specific skill: reading a part, reading a value, following connections, polarity, coping with a poor photo, or copying a mistake faithfully. The coverage counts in section 4 show the result.

---

## 1. Labelling rules

Scoring is only as good as the labels, so these rules matter more than the drawings.

1. **Write what is drawn, not what was meant.** If the drawing has a short, the netlist has the short. The model's job is to copy the circuit; a simulator or rule checker catches the mistake afterwards. A model that silently "fixes" a circuit is wrong.
2. **Ground is node `0`.** Every ground symbol is the same node, even if three are drawn and no wire joins them.
3. **Node names:** the label on the drawing if there is one (`out`, `vcc`), otherwise `n1, n2, …`. Names don't affect the score (the scorer compares connections, not names), but labelled names keep the files readable.
4. **Net labels:** two wires carrying the same label (e.g. `VCC`) are the same node even if no wire joins them.
5. **Component names:** the drawn name (`R3`) if there is one, otherwise numbered by type in reading order. The scorer ignores names.
6. **Values:** plain SPICE numbers with **no units**. Allowed suffixes: `p n u m k Meg`.
   - A drawn `1M` or `1MΩ` (meaning mega) → **`1Meg`**. A drawn `2.2µF` → **`2.2u`**. A drawn `100mH` → `100m`.
   - A value that is missing or unreadable on the drawing → **`?`** (c30, c39).
7. **Line formats** (one component per line, no `.` commands):
   ```
   R1  a b 1k        resistor / C1 capacitor / L1 inductor
   V1  pos neg 10    DC voltage source: first node is the + terminal
   I1  from to 1m    current source: current flows from `from` to `to` through the source (arrow points from → to)
   D1  anode cathode diode: anode = triangle side, cathode = bar side
   ```
8. **Metadata sits in comment lines at the top of the same file**, so each file is complete:
   ```
   * id: c02
   * tier: easy
   * split: test
   * tags: shorted_part, rotated_photo, battery_symbol, node_labels, decimal_value, units_written
   * mistake: shorted_part
   * photo: rotated 90 degrees (kept), top-down, lined paper, blue pen, indoor light
   * notes: anything ambiguous, and how it was decided
   V1 n1 0 12
   R1 n1 0 10k
   R2 0 0 4.7k
   ```
   (In SPICE the first line is always the title, which is why it is a comment here.)
   - `tier`: `easy`, `medium` or `hard`. Mistake circuits take the tier of the underlying circuit.
   - `split`: `dev` or `test` (section 4).
   - `mistake`: `none`, or exactly one of `shorted_source`, `shorted_part`, `inductor_across_source`, `parallel_sources`, `series_current_sources`, `floating_node`, `no_ground`, `dangling_component`, `broken_wire`, `missing_value`, `wrong_function`. For `wrong_function`, `notes` starts with `intended:` and describes the intended circuit.
9. **`python scripts/validate_benchmark.py` checks every file:** the metadata, that the photo exists, that the netlist parses, and that the rule checker agrees with the declared mistake (clean circuits pass; each mistake triggers its rule). Example file: `benchmark/examples/brief.cir`.

---

## 2. How the photos were made

- **One circuit per page, drawn by hand** at whiteboard neatness. The netlist is never written on the page, so the model can't read the answer.
- **Junction dots are deliberate:** a dot means connected, a plain crossing means not connected. Wires meet where they connect and visibly stop where they don't.
- **Phone camera, default settings,** with no filters or scan apps, which would straighten and clean the image. Saved as `benchmark/images/cNN.JPEG`.
- **Drawings made sideways were rotated upright in software,** without other changes. c02, c10 and c21 are kept rotated 90° on purpose. c14 went through WhatsApp, so it is 1280×960 and more compressed than the rest.
- **Labelled straight after drawing:** parts counted against lines, every source and diode polarity checked twice, and anything ambiguous recorded in `* notes:`. Three values that were hard to read were confirmed by the person who drew them (c11, c17, c24).

---

## 3. The 40 circuits

Tiers by part count: **easy** (2 to 4), **medium** (5 to 8), **hard** (9 to 13). **dev** marks the 10 development photos; the rest are test.

### c01–c10: recognition, values and single traps

| # | Circuit | What it tests |
|---|---|---|
| c01 | V + R, one loop | Baseline: if this fails, nothing else matters |
| c02 | Divider with an accidental short across R2 | Battery symbol, `4.7k`, a node label, a rotated photo, a **drawn mistake** |
| c03 | V + two R in parallel, points A–D marked | Parallel parts; labels that mark points on one wire, not separate nodes |
| c04 **dev** | V ∥ R ∥ C | `1µF` written with the µ symbol |
| c05 | Series R + L | Inductor symbol; `m` means milli; source polarity unmarked |
| c06 | Current source + R | Arrow direction; an unusual value (3 A) |
| c07 | V + R + diode | Diode orientation; the letter D is a part label, not a value |
| c08 **dev** | Multi-cell battery + R | Battery with a dotted gap; `1MΩ` means mega |
| c09 | V + two IEC box resistors | Box resistor symbol, faint pencil |
| c10 | Series RC | Pencil, photo rotated 90° |

### c11–c22: structure, polarity and connection conventions

| # | Circuit | What it tests |
|---|---|---|
| c11 | R, then R ∥ R, then C | Series-parallel; `5n` whose n looks like µ |
| c12 **dev** | Two-stage RC ladder | Repeated structure, IEC resistors, pencil, `n` and `p` |
| c13 | Two V sources, three R | Two sources; a small 0 in `120Ω` |
| c14 | Divider with four parts in parallel | Red pen, slanted page, low resolution, `100p` and `47n` |
| c15 | Rectifier: V + D + (R ∥ C) | `10u` with no unit |
| c16 **dev** | Series RLC | Three suffixes in one drawing |
| c17 | Current source, R and C, a diagonal R | Diagonal part; `1200Ω` with two small zeros |
| c18 | Diode drawn right to left | Polarity when the symbol is reversed on the page |
| c19 | Source with + at the bottom, L ∥ C | + is not always at the top |
| c20 **dev** | Three grounds; an accidental short across C | Grounds merge into one node; a **drawn mistake** |
| c21 | Two branches that cross without a dot | A crossing is not a connection; green pen, rotated photo |
| c22 | R, then three R in parallel, then L | Which value belongs to which part |

### c23–c30: hard structures

| # | Circuit | What it tests |
|---|---|---|
| c23 | Wheatstone bridge | Not reducible to series and parallel; diagonal parts |
| c24 **dev** | R-2R ladder with a load | Easy-to-miscount structure; a crossed-out value |
| c25 | Two halves joined only by the `VCC` label | Connections through net labels |
| c26 | Crossings with and without dots, 11 parts | The dot convention under load |
| c27 | Four-stage LC/RC filter, 10 parts | Long chain; `p`, `n`, `µ` and `Meg` in one drawing |
| c28 **dev** | Two V sources (one upside down) + a current source | Mixed sources in a dense drawing |
| c29 | Diode bridge with an RC filter | Four diode polarities; a source with no ground on either side |
| c30 | 13 parts, some diagonal; one R with no value | Everything at once; a **drawn mistake** (accidental) |

### c31–c40: deliberate mistakes, labelled exactly as drawn

| # | Mistake (`mistake:` value) | As drawn | What should catch it |
|---|---|---|---|
| c31 | Wire shorting a V source (`shorted_source`) | Wire from the + rail to ground | Rule check (ngspice only clamps and warns) |
| c32 **dev** | Inductor directly across a V source (`inductor_across_source`) | 5 V ∥ 10 mH | Physics: an inductor is a short at DC |
| c33 | Two V sources in parallel, different values (`parallel_sources`) | 5 V ∥ 9 V | Rule check: contradiction |
| c34 | Two current sources in series, different values (`series_current_sources`) | 1 mA then 2 mA | Rule check: contradiction |
| c35 | Floating node (`floating_node`) | A branch reached only through capacitors | Rule check: no DC path to ground |
| c36 **dev** | No ground symbol anywhere (`no_ground`) | A 6-part circuit, no ground symbol | Rule check. The model must not add one |
| c37 | Dangling component (`dangling_component`) | A 1k with one free end | Rule check: the part does nothing |
| c38 | Broken wire (`broken_wire`) | Gap between the source and the 1k | The model must not close the gap |
| c39 | Missing value (`missing_value`) | R2 has a name but no value | The model must not invent a value |
| c40 **dev** | Wrong function (`wrong_function`) | c29's bridge with D2 reversed | Simulates fine; only checking against intent catches it |

c02, c20 and c30 also contain mistakes, made by accident while drawing and kept: two shorted parts and one missing value. That makes **13 drawings with a mistake** in all.

---

## 4. Coverage

Counted from the 40 netlists and their tags.

| | |
|---|---|
| **Parts** (drawings / parts) | resistors 40 / 111 · capacitors 26 / 38 · DC voltage sources 37 / 40 · diodes 8 / 14 · inductors 7 / 8 · current sources 5 / 6 |
| **Symbol styles** | round sources 8 · battery symbols 5 · IEC box resistors 3 · diagonal parts 5 |
| **Values** | suffixes in use: `k` 87, `u` 19, `n` 17, `m` 12, `p` 3, `Meg` 3 · units written on paper 15 · decimals 7 · `µ` symbol 3 · `1M` meaning mega 3 · missing value 2 |
| **Connections and polarity** | node labels 10 · several grounds 6 · upside-down sources 2 · reversed diode on the page 1 · crossings without a dot 2 · crossing with a dot 1 · net label 1 |
| **Photos** | blue pen 35, pencil 3, red 1, green 1 · rotated 90° 3 · slanted 1 · low resolution 1 · all on ruled paper, in indoor light |
| **Tiers** | easy 15 · medium 16 · hard 9 |
| **Split** | dev: every 4th photo (c04, c08, …, c40), 3 easy, 4 medium, 3 hard · test: the other 30, 12 easy, 12 medium, 6 hard |

Prompts and checkpoints are chosen **only** on dev, so test scores stay honest.

**Gaps:** every photo is on ruled paper in indoor light, and few are taken at an angle. The robustness set below simulates those conditions; it does not replace real photos of them.

### Robustness set (not extra benchmark items)

`python scripts/make_robustness_set.py` writes distorted copies of the **test** photos to `benchmark/robustness/` (not in git): `clean`, `rotate90`, `perspective`, `dim_shadow`, `blur_grain`, `graph_paper`.

- They reuse the same netlists and are **never counted as extra circuits**. Each condition is reported as the paired score drop against `clean` (same photo, same resolution).
- Nothing is mirrored or cropped, strengths are fixed, and the seeds are fixed.
- c02, c10 and c21 are already rotated, so their `rotate90` copies end up upside down.
- `graph_paper` only adds grid lines. Plain paper is not simulated: erasing the rules would also cut the wires drawn along them.
- These images are never used for training or prompt tuning. No model has been scored on them (notebook section 7).

---

## 5. Out of scope (on purpose)

No transistors, op-amps, switches or AC sources with waveforms. They need models, subcircuits or time behaviour that would swamp a 40-item benchmark. Covering the two-terminal parts well tests the core skill: seeing parts, values and connections.

**Ground is explicit, not inferred.** Every clean circuit has a drawn ground symbol; c36 is the only one without, on purpose. The model copies what is drawn and is never credited for adding a ground. A possible extension is a fixed step, in code rather than in the model, that picks a ground when none is drawn so the circuit can still be simulated:

1. Exactly one voltage source → its `-` terminal.
2. Several voltage sources whose `-` terminals share one node → that node.
3. Anything else (sources on different `-` nodes, only current sources, no sources) → no automatic choice; report `ground_ambiguous` and skip simulation.

The rule checker still reports `no_ground` either way, so the choice made in code never hides the drawing's mistake.
