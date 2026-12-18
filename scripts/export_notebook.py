"""Export a finished notebook to HTML, with interactive charts.

    python scripts/export_notebook.py                         # circuit_to_spice.ipynb
    python scripts/export_notebook.py synthetic_data.ipynb

GitHub does not draw Plotly charts in .ipynb files, so the repo ships these pages too.
Uses the outputs already saved in the notebook: nothing is re-run.
"""

from __future__ import annotations

import sys
from pathlib import Path

import nbformat
from nbconvert import HTMLExporter

NOTEBOOK = Path(__file__).resolve().parents[1] / (sys.argv[1] if len(sys.argv) > 1 else "circuit_to_spice.ipynb")
TITLES = {"circuit_to_spice": "Circuit photo to SPICE", "synthetic_data": "Synthetic circuit drawings"}


def problems(nb) -> list[str]:
    out = []
    for n, cell in enumerate(nb.cells, 1):
        if cell.cell_type != "code" or not cell.source.strip():
            continue
        if cell.execution_count is None:
            out.append(f"cell {n} has not been run")
        for o in cell.outputs:
            if o.output_type == "error":
                out.append(f"cell {n} stopped with {o.ename}")
            data = o.get("data", {})
            if "application/vnd.plotly.v1+json" in data and "text/html" not in data:
                out.append(f"cell {n} has a chart that would be missing: restart the kernel and run it again")
            if "image/png" in data:
                out.append(f"cell {n} has an old static chart: restart the kernel and run it again")
    return out


def main() -> None:
    nb = nbformat.read(NOTEBOOK, as_version=4)
    if found := problems(nb):
        raise SystemExit("not exported:\n  " + "\n  ".join(found))
    page, _ = HTMLExporter().from_notebook_node(nb, resources={"metadata": {"name": TITLES.get(NOTEBOOK.stem, NOTEBOOK.stem)}})
    out = NOTEBOOK.with_suffix(".html")
    out.write_text(page)
    print(f"{out.name}: {len(page) / 1e6:.1f} MB, {page.count('Plotly.newPlot(')} charts")


if __name__ == "__main__":
    main()
