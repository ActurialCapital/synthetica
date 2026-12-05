"""
Regenerate every README chart into docs/static/, as a light and a dark SVG:

    uv run --group docs python docs/save_charts.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "charts"))

import combined, copula_paths, cycles, guide, pairs, prices, reversion, signals  # noqa: E402
from style import save  # noqa: E402

for module in (guide, copula_paths, pairs, prices, cycles, combined, reversion, signals):
    for name, draw, size in module.CHARTS:
        save(name, draw, size)
