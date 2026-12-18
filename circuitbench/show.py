"""Pictures for the notebook: photo cards and charts. No scoring logic lives here."""

from __future__ import annotations

import base64
import html
import io
import sys

import plotly.graph_objects as go
import plotly.io as pio
from IPython.display import HTML
from PIL import Image
from plotly.subplots import make_subplots

from .evaluate import OUTCOMES, align, wilson
from .netlist import BenchmarkItem, Component, parse_netlist
from .vlm import model_input

if "google.colab" not in sys.modules:
    # Save each chart twice: for the editor, and as HTML so `nbconvert --to html` keeps it.
    pio.renderers.default = "plotly_mimetype+notebook_connected"

INK, GRID, BLUE = "#191919", "#e7e7e7", "#257de0"
BLUES = [[0, "#f4f8fe"], [0.35, "#84b9f3"], [0.7, "#257de0"], [1, "#0e3d7e"]]

_CSS = """<style>
.cb{color:#191919;background:#fff;font:13px/1.45 system-ui,sans-serif;padding:8px}
.cb .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(270px,1fr));gap:12px}
.cb .card{border:1px solid #e7e7e7;border-radius:8px;padding:10px;background:#fff}
.cb img{max-width:100%;max-height:260px;display:block;margin:0 auto 8px;border-radius:4px}
.cb pre{margin:4px 0;font:12px/1.5 ui-monospace,monospace;white-space:pre-wrap;background:none;color:#191919}
.cb .m{color:#666}.cb .bad{color:#b3261e;font-weight:600}.cb .ok{color:#006c10}
.cb .row{display:grid;grid-template-columns:1.3fr 1fr 1.2fr;gap:16px;margin-bottom:12px}
.cb .three{display:grid;grid-template-columns:repeat(5,1fr);gap:8px}
</style>"""


def _img(im: Image.Image, side: int = 560) -> str:
    im = im.convert("RGB")
    im.thumbnail((side, side))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=72)
    return f'<img src="data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}">'


def _line(c: Component) -> str:
    v = "" if c.kind == "D" else "?" if c.unknown_value else f"{c.value:.4g}"
    return html.escape(f"{c.name:<4}{c.nodes[0]:<5}{c.nodes[1]:<5}{v}")


def _page(body: str) -> HTML:
    return HTML(f'{_CSS}<div class="cb">{body}</div>')


def _label_text(item: BenchmarkItem) -> str:
    return "\n".join(x for x in item.path.read_text().splitlines() if x.strip() and not x.startswith("*"))


def gallery(items: list[BenchmarkItem]) -> HTML:
    """Each photo above its label."""
    cards = []
    for i in items:
        wrong = "" if i.mistake == "none" else f'<div class="bad">mistake: {i.mistake}</div>'
        cards.append(
            f'<div class="card">{_img(model_input(i.id, "clean", 1024))}'
            f'<b>{i.id}</b> <span class="m">{i.meta["tier"]} · {i.meta["split"]}</span>{wrong}'
            f"<pre>{html.escape(_label_text(i))}</pre></div>"
        )
    return _page(f'<div class="grid">{"".join(cards)}</div>')


def comparison(items: list[BenchmarkItem], rows: dict[str, dict]) -> HTML:
    """Photo, label, and the model's answer with each line marked right or wrong."""
    out = []
    for i in items:
        r = rows[i.id]
        pred = parse_netlist(r["text"], strict=False)
        ok, missing = align(pred, i.netlist)
        lines = [
            f'<span class="{"ok" if good else "bad"}">{"✓" if good else "✗"} {_line(c)}</span>'
            for c, good in zip(pred.components, ok)
        ] + [f'<span class="m">– not matched: {_line(c)}</span>' for c in missing]
        if not pred.components:
            lines = ['<span class="bad">no usable netlist</span>'] + lines
        out.append(
            f'<div class="card row"><div>{_img(model_input(i.id, "clean", 1024))}</div>'
            f'<div><b>{i.id}: label</b> <span class="m">{i.meta["tier"]}, mistake: {i.mistake}</span>'
            f"<pre>{html.escape(_label_text(i))}</pre></div>"
            f'<div><b>Model: {r["outcome"]}</b> <span class="m">parts {r["parts"]:.2f}, wiring {r["wiring"]:.2f}</span>'
            f'<pre>{chr(10).join(lines)}</pre></div></div>'
        )
    return _page("".join(out))


def conditions(item: BenchmarkItem, names: list[str]) -> HTML:
    cells = "".join(f'<div>{_img(model_input(item.id, n, 1024), 420)}<div class="m">{n}</div></div>' for n in names)
    return _page(f'<div class="three">{cells}</div>')


# Charts: each function shows an interactive Plotly figure. Hover for exact numbers.

def _show(fig: go.Figure, height: int, title: str | None = None, width: int | None = None, top: int = 50, right: int = 20) -> None:
    fig.update_layout(
        template="plotly_white", height=height, width=width, showlegend=False,
        paper_bgcolor="white", plot_bgcolor="white", bargap=0.4,
        font=dict(color=INK, size=12), hoverlabel=dict(bgcolor="white", font_color=INK),
        margin=dict(l=10, r=right, t=top, b=30),
        title=dict(text=f"<b>{title}</b>", x=0, xref="paper", font_size=15) if title else None,
    )
    fig.show(config={"displaylogo": False})


def _bars(labels: list, values: list, text: list, hover: str) -> go.Bar:
    return go.Bar(
        y=labels, x=values, orientation="h", marker=dict(color=BLUE, cornerradius=4),
        text=text, textposition="outside", textfont_color=INK, cliponaxis=False, hovertemplate=hover,
    )


def counts(panels: dict[str, dict[str, int]], title: str | None = None) -> None:
    """One bar panel per entry of {title: {label: count}}."""
    n, width = len(panels), 1080
    longest = max(len(str(k)) for p in panels.values() for k in p)
    gap = (longest * 7 + 20) / width if n > 1 else 0  # room for the next panel's labels
    fig = make_subplots(rows=1, cols=n, subplot_titles=[f"<b>{t}</b>" for t in panels], horizontal_spacing=gap)
    tall = max(len(p) for p in panels.values())
    same_labels = len({tuple(p) for p in panels.values()}) == 1  # comparable, so share one scale
    top = max(max(p.values()) for p in panels.values())
    for col, (name, p) in enumerate(panels.items(), 1):
        total = sum(p.values())
        fig.add_trace(_bars(
            list(p), list(p.values()), [str(v) for v in p.values()],
            f"<b>%{{y}}</b><br>%{{x}} of {total}<extra>{name}</extra>",
        ), 1, col)
        fig.update_xaxes(range=[0, max(top if same_labels else max(p.values()), 1) * 1.18], col=col)
    fig.update_xaxes(visible=False)
    fig.update_yaxes(range=[tall - 0.5, -0.5], automargin=True, showgrid=False)  # same bar thickness everywhere
    _show(fig, 32 * tall + (130 if title else 90), title, width, top=90 if title else 50)


METRICS = {"correct": "Fully correct", "format_ok": "Format valid", "parts": "Parts and values", "wiring": "Wiring"}


def metric_bars(table) -> None:
    """One panel per metric, one bar per row of `table`."""
    fig = make_subplots(
        rows=1, cols=len(METRICS), shared_yaxes=True, horizontal_spacing=0.03,
        subplot_titles=[f"<b>{t}</b>" for t in METRICS.values()],
    )
    for col, (key, name) in enumerate(METRICS.items(), 1):
        values = [float(v) for v in table[key]]
        fig.add_trace(_bars(
            list(table.index), values, [f"{v:.0%}" for v in values],
            f"<b>%{{y}}</b><br>{name}: %{{x:.1%}}<extra></extra>",
        ), 1, col)
    fig.update_xaxes(visible=False, range=[0, 1.22])
    fig.update_yaxes(autorange="reversed", automargin=True, showgrid=False)
    _show(fig, 42 * len(table) + 90, width=1080)


def accuracy(df, by: str, order: list[str]) -> None:
    """Fully correct, with 95% intervals: shows how little a small set can prove."""
    groups = [("all", df)] + [(k, df[df[by] == k]) for k in order]
    names, rate, lo, hi, text = [], [], [], [], []
    for name, g in groups:
        if not len(g):
            continue
        k, n = g.correct.sum(), len(g)
        low, high = wilson(k, n)
        names.append(name)
        rate.append(k / n)
        lo.append(low)
        hi.append(high)
        text.append(f"{int(k)} of {n}")
    fig = go.Figure(go.Scatter(
        x=rate, y=names, mode="markers", marker=dict(size=12, color=BLUE, line=dict(color="white", width=2)),
        error_x=dict(
            type="data", symmetric=False, color="#84b9f3", thickness=2, width=0,
            array=[h - r for h, r in zip(hi, rate)], arrayminus=[r - l for r, l in zip(rate, lo)],
        ),
        customdata=list(zip(text, lo, hi)), cliponaxis=False,
        hovertemplate="<b>%{y}</b><br>%{customdata[0]} correct (%{x:.0%})"
                      "<br>95% interval %{customdata[1]:.0%} to %{customdata[2]:.0%}<extra></extra>",
    ))
    for name, t in zip(names, text):
        fig.add_annotation(x=1.02, xref="paper", xanchor="left", y=name, text=t, showarrow=False)
    fig.update_xaxes(range=[0, 1], tickformat=".0%", dtick=0.25, gridcolor=GRID, zeroline=False)
    fig.update_yaxes(autorange="reversed", automargin=True, showgrid=False, ticks="outside", ticklen=10, tickcolor="white")
    _show(fig, 46 * len(names) + 110, "Fully correct, with 95% interval", 720, top=60, right=80)


def heatmap(table, title: str, fmt: str = ".2f") -> None:
    """Rows x columns of scores in [0, 1], with every number printed."""
    z = [[float(v) for v in row] for row in table.to_numpy()]
    cols, rows = [str(c) for c in table.columns], [str(r) for r in table.index]
    fig = go.Figure(go.Heatmap(
        z=z, x=cols, y=rows, colorscale=BLUES, zmin=0, zmax=1, showscale=False, xgap=2, ygap=2,
        hovertemplate=f"<b>%{{y}}</b><br>%{{x}}: %{{z:{fmt}}}<extra></extra>",
    ))
    for y, row in zip(rows, z):
        for x, v in zip(cols, row):
            color = "white" if v > 0.5 else INK
            fig.add_annotation(x=x, y=y, text=format(v, fmt), showarrow=False, font=dict(color=color, size=12))
    fig.update_xaxes(side="top", showgrid=False)
    fig.update_yaxes(autorange="reversed", automargin=True, showgrid=False)
    _show(fig, 32 * len(rows) + 120, title, 140 * len(cols) + 260, top=90)


def outcome_counts(df) -> dict[str, int]:
    return {o: int((df.outcome == o).sum()) for o in OUTCOMES}
