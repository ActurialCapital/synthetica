"""
README charts for Seasonal (a fixed season around a GBM trend) and Cyclical
(random cycles of variable length).
"""
import numpy as np

import synthetica as sth

YEAR = 252
S0 = 100.0
SEASONAL = dict(length=3 * YEAR, num_paths=400, mu=0.05, sigma=0.15, amplitude=0.15, omega=1.0, peak=0.25, seed=3)
CYCLICAL = dict(length=12 * YEAR, num_paths=3, mu=0.05, sigma=0.12, amplitude=0.2, period=4.0, halflife=4.0, seed=8)


def end_labels(ax, x, ys, texts, t, gap=0.06):
    """Labels at the line ends, pushed apart by at least `gap` of the y range."""
    lo, hi = ax.get_ylim()
    step, last = gap * (hi - lo), -np.inf
    for i in np.argsort(ys):
        y = max(ys[i], last + step)
        ax.text(x * 1.008, y, texts[i], color=t["ink2"], fontsize=8.5, va="center")
        last = y


def draw_seasonal(fig, t):
    m = sth.Seasonal(**SEASONAL)
    p = np.vstack([np.full(m.num_paths, S0), m.transform().to_numpy()])
    x = np.arange(m.length + 1) / YEAR
    season = np.cos(2 * np.pi * m.omega * (x - m.peak)) - np.cos(2 * np.pi * m.omega * m.peak)
    mean = S0 * np.exp(m.mu * x + m.amplitude * season)
    trend = S0 * np.exp(m.mu * x)
    ax = fig.subplots()
    lo, hi = np.percentile(p, [5, 95], axis=1)
    ax.fill_between(x, lo, hi, color=t["band"], linewidth=0, alpha=0.8)
    for j in range(3):
        ax.plot(x, p[:, j], color=t["series"][0], linewidth=0.8, alpha=0.45)
    ax.plot(x, trend, color=t["ink2"], linewidth=1.2, linestyle=(0, (4, 3)))
    ax.plot(x, mean, color=t["series"][1])
    ax.set_xlim(0, x[-1] * 1.13)
    ax.set_ylim(lo.min() * 0.97, hi.max() * 1.02)
    end_labels(ax, x[-1], [mean[-1], trend[-1], hi[-1], lo[-1]],
               ["exact mean", "GBM trend", "95th pct", "5th pct"], t, gap=0.055)
    ax.set_xlabel("years")
    ax.set_ylabel("price")
    ax.set_title("A fixed season around a GBM trend: the mean peaks at the same time every year")


def draw_cyclical(fig, t):
    m = sth.Cyclical(**CYCLICAL)
    p = np.vstack([np.full(m.num_paths, S0), m.transform().to_numpy()])
    c = m.cycle.to_numpy()
    x = np.arange(m.length + 1) / YEAR
    top, bottom = fig.subplots(2, 1, sharex=True, height_ratios=[1.6, 1])
    for j in range(m.num_paths):
        top.plot(x, p[:, j], color=t["series"][j], linewidth=1.3)
        bottom.plot(x[1:], c[:, j], color=t["series"][j], linewidth=1.3)
    top.set_xlim(0, x[-1] * 1.1)
    bottom.axhline(0, color=t["axis"], linewidth=0.8, zorder=0)
    end_labels(top, x[-1], p[-1], [f"path {j + 1}" for j in range(m.num_paths)], t)
    end_labels(bottom, x[-1], c[-1], [f"path {j + 1}" for j in range(m.num_paths)], t, gap=0.1)
    top.set_ylabel("price")
    bottom.set_ylabel("cycle (log)")
    bottom.set_xlabel("years")
    top.set_title(f"Random cycles of about {m.period:g} years: each path has its own timing and size")


CHARTS = [
    ("seasonal", draw_seasonal, (8, 3.8)),
    ("cyclical", draw_cyclical, (8, 4.8)),
]
