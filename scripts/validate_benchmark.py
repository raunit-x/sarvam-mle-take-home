"""Check every benchmark netlist and print coverage.

    python scripts/validate_benchmark.py            # benchmark/netlists
    python scripts/validate_benchmark.py path/to/dir

Checks per file: required metadata, id matches file name, photo exists, netlist
parses, and rule-check results agree with the declared mistake (a clean circuit
must have no errors; a mistake circuit must trigger its expected rule).
"""

from __future__ import annotations

import sys
from collections import Counter
from pathlib import Path

from circuitbench import check, load_item
from circuitbench.mistakes import EXPECTED_RULES

ROOT = Path(__file__).resolve().parents[1] / "benchmark"
REQUIRED = ("id", "tier", "split", "tags", "mistake", "photo")
TIERS = {"easy", "medium", "hard"}  # mistake circuits use the tier of their base circuit
SPLITS = {"dev", "test", "example"}
IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".heic")


def validate(path: Path) -> tuple[list[str], dict]:
    problems: list[str] = []
    item = load_item(path)
    for k in REQUIRED:
        if k not in item.meta:
            problems.append(f"missing metadata '{k}'")
    if item.meta.get("id") and item.meta["id"] != path.stem:
        problems.append(f"id {item.meta['id']!r} != file name {path.stem!r}")
    if item.meta.get("tier") and item.meta["tier"] not in TIERS:
        problems.append(f"tier must be one of {sorted(TIERS)}")
    if item.meta.get("split") and item.meta["split"] not in SPLITS:
        problems.append(f"split must be one of {sorted(SPLITS)}")
    if item.meta.get("split") != "example":
        # Case-insensitive on the extension: c01.JPEG must be found on Linux/Colab too.
        img_dir = path.parent.parent / "images"
        photos = [p for p in img_dir.glob("*") if p.stem == path.stem and p.suffix.lower() in IMAGE_EXTS]
        if not photos:
            problems.append("no photo in benchmark/images/")
        for photo in photos:
            # Phones store pixels sideways plus an EXIF "rotate on display" tag. Loaders
            # that ignore the tag would show the model a rotated image, so bake it in.
            try:
                from PIL import Image
                if Image.open(photo).getexif().get(274, 1) != 1:
                    problems.append(f"{photo.name} has an EXIF rotation tag; bake it into the pixels")
            except ImportError:
                pass
    problems += [f"parse: {e}" for e in item.netlist.errors]
    if not item.netlist.components:
        problems.append("no components")

    fired = {v.rule for v in check(item.netlist) if v.severity == "error"}
    mistake = item.mistake
    if mistake not in EXPECTED_RULES:
        problems.append(f"unknown mistake {mistake!r}; use one of {sorted(EXPECTED_RULES)}")
    elif mistake == "none" and fired:
        problems.append(f"marked clean but rule check found: {sorted(fired)}")
    elif EXPECTED_RULES[mistake] and not (fired & EXPECTED_RULES[mistake]):
        problems.append(f"marked {mistake} but expected rule {sorted(EXPECTED_RULES[mistake])} did not fire (got {sorted(fired) or 'none'})")
    elif mistake == "wrong_function" and "intended" not in item.meta.get("notes", "").lower():
        problems.append("wrong_function: describe the intended circuit in '* notes: intended ...'")

    info = {
        "tier": item.meta.get("tier", "?"),
        "split": item.meta.get("split", "?"),
        "mistake": mistake,
        "kinds": Counter(c.kind for c in item.netlist.components),
        "n": len(item.netlist.components),
        "tags": [t.strip() for t in item.meta.get("tags", "").split(",") if t.strip()],
        "fired": sorted(fired),
    }
    return problems, info


def main(folder: Path) -> int:
    files = sorted(folder.glob("*.cir"))
    if not files:
        print(f"no .cir files in {folder}")
        return 1
    total_bad = 0
    kinds, tiers, splits, mistakes, tags = Counter(), Counter(), Counter(), Counter(), Counter()
    print(f"{'file':<10}{'tier':<9}{'split':<8}{'parts':>6}  rule-check errors / problems")
    for f in files:
        problems, info = validate(f)
        status = "; ".join(problems) if problems else ("ok  " + (", ".join(info["fired"]) or "-"))
        mark = "✗" if problems else "✓"
        print(f"{mark} {f.stem:<8}{info['tier']:<9}{info['split']:<8}{info['n']:>6}  {status}")
        total_bad += bool(problems)
        tiers[info["tier"]] += 1
        splits[info["split"]] += 1
        mistakes[info["mistake"]] += 1
        tags.update(info["tags"])
        for k in info["kinds"]:
            kinds[k] += 1  # number of drawings containing this kind

    print(f"\n{len(files)} files, {total_bad} with problems")
    print("tiers:    ", dict(tiers))
    print("splits:   ", dict(splits))
    print("mistakes: ", dict(mistakes))
    print("drawings containing each part:", dict(sorted(kinds.items())))
    print("tags:     ", dict(tags.most_common()))
    return 1 if total_bad else 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "netlists"))
