"""
Shared chart style for the README: one validated palette, a light and a dark
theme, and one save helper. Every chart is drawn once per theme.

Palette: the dataviz skill's reference slots 1-3 (blue, orange, aqua), validated
all-pairs in both modes; aqua is below 3:1 on the light surface, so every series
is labelled directly on the chart.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

THEMES = {
    "light": dict(
        surface="#fcfcfb", ink="#0b0b0b", ink2="#52514e", muted="#898781",
        grid="#e1e0d9", axis="#c3c2b7", band="#b7d3f6",
        series=["#2a78d6", "#eb6834", "#1baf7a"],
    ),
    "dark": dict(
        surface="#1a1a19", ink="#ffffff", ink2="#c3c2b7", muted="#898781",
        grid="#2c2c2a", axis="#383835", band="#184f95",
        series=["#3987e5", "#d95926", "#199e70"],
    ),
}
LINE = 1.5  # points: about 2 px on screen
OUT = Path(__file__).resolve().parents[1] / "static"


def style(t: dict) -> dict:
    """Matplotlib settings for one theme: recessive axes and grid, ink-coloured text."""
    return {
        "figure.facecolor": t["surface"],
        "axes.facecolor": t["surface"],
        "savefig.facecolor": t["surface"],
        "axes.edgecolor": t["axis"],
        "axes.labelcolor": t["ink2"],
        "axes.titlecolor": t["ink"],
        "axes.titlesize": 12,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "axes.labelsize": 9.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "axes.axisbelow": True,
        "grid.color": t["grid"],
        "grid.linewidth": 0.6,
        "xtick.color": t["muted"],
        "ytick.color": t["muted"],
        "xtick.labelcolor": t["ink2"],
        "ytick.labelcolor": t["ink2"],
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "legend.labelcolor": t["ink2"],
        "lines.linewidth": LINE,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "text.color": t["ink"],
        "font.family": "sans-serif",
        "font.sans-serif": ["Inter", "Helvetica Neue", "Helvetica", "Arial", "DejaVu Sans"],
        "svg.fonttype": "none",  # text stays text: crisp and searchable
        "svg.hashsalt": "synthetica",  # stable ids: a rerun rewrites identical files
    }


def save(name: str, draw, size=(8, 3.6)) -> list[Path]:
    """
    Render `draw(fig, t)` once per theme to docs/static/{name}-{light,dark}.svg.
    `t` is the theme
    dict: use t["series"][i] for marks, t["ink"]/t["ink2"]/t["muted"] for text,
    never a series colour for text.
    """
    OUT.mkdir(exist_ok=True)
    paths = []
    for mode, t in THEMES.items():
        with plt.rc_context(style(t)):
            fig = plt.figure(figsize=size, layout="constrained")
            draw(fig, t)
            svg = OUT / f"{name}-{mode}.svg"
            # dpi only affects rasterized marks; no date, so a rerun changes nothing
            fig.savefig(svg, dpi=200, metadata={"Date": None})
            plt.close(fig)
            paths.append(svg)
    return paths


def picture(name: str, alt: str) -> str:
    """The README snippet that shows the right theme on GitHub."""
    return (
        "<picture>\n"
        f'  <source media="(prefers-color-scheme: dark)" srcset="docs/static/{name}-dark.svg">\n'
        f'  <img alt="{alt}" src="docs/static/{name}-light.svg" width="100%">\n'
        "</picture>"
    )
