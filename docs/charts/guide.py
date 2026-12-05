"""
Charts for the cross-cutting README sections: the quick start (five seeded GBM
paths) and the dependence comparison (Gaussian matrix vs Clayton copula at the
same Kendall's tau).
"""

import numpy as np
import pyvinecopulib as pv
from matplotlib.patches import Rectangle

import synthetica as sth


def spread(values, gap):
    """Nudge sorted label positions apart so neighbours are at least `gap` apart."""
    order = np.argsort(values)
    pos = np.asarray(values, dtype=float)[order].copy()
    for _ in range(50):
        moved = False
        for i in range(1, len(pos)):
            if pos[i] - pos[i - 1] < gap:
                mid = (pos[i] + pos[i - 1]) / 2
                pos[i - 1], pos[i] = mid - gap / 2, mid + gap / 2
                moved = True
        if not moved:
            break
    out = np.empty_like(pos)
    out[order] = pos
    return out


# #### Quick start #### #

def draw_quickstart(fig, t):
    prices = sth.GeometricBrownianMotion(length=252, num_paths=5, seed=42).transform()
    # Prices start from 100 by construction; show that start at t = 0
    y = np.vstack([np.full(prices.shape[1], 100.0), prices.to_numpy()])
    x = np.arange(len(y)) / 252
    ax = fig.add_subplot()
    styles = [
        dict(color=t["series"][0]),
        dict(color=t["series"][1]),
        dict(color=t["series"][2]),
        dict(color=t["muted"], lw=0.9, alpha=0.7),
        dict(color=t["muted"], lw=0.9, alpha=0.7),
    ]
    # Muted paths first so the coloured ones sit on top
    for j in (3, 4, 0, 1, 2):
        ax.plot(x, y[:, j], zorder=3 if j < 3 else 2, **styles[j])
    ends = y[-1]
    span = y.max() - y.min()
    for j, pos in enumerate(spread(ends, 0.07 * span)):
        ax.text(1.012, pos, prices.columns[j], color=t["ink2"], fontsize=8.5, va="center")
    ax.set_xlim(0, 1.09)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.spines["bottom"].set_bounds(0, 1)
    ax.set_xlabel("years")
    ax.set_ylabel("price")
    ax.set_title("Five seeded GBM paths fan out from 100")


# #### Dependence: matrix vs copula #### #

TAU = 0.6
RHO = np.sin(np.pi * TAU / 2)    # Gaussian copula with Kendall's tau 0.6
THETA = 2 * TAU / (1 - TAU)      # Clayton with Kendall's tau 0.6 (= 3)
N = 2000
Q = 0.05


def pseudo_obs(prices):
    """Ranks / (n + 1) of each path's daily log returns (the first from 100)."""
    logs = np.log(np.vstack([np.full(prices.shape[1], 100.0), prices.to_numpy()]))
    return pv.to_pseudo_obs(np.diff(logs, axis=0))


def draw_dependence(fig, t):
    model = sth.GeometricBrownianMotion(length=N, num_paths=2, seed=1)
    panels = [
        (pseudo_obs(model.transform(matrix=np.array([[1, RHO], [RHO, 1]]))),
         f"matrix: Gaussian, ρ = {RHO:.2f}"),
        (pseudo_obs(model.transform(
            copula=pv.Bicop(family=pv.families.clayton, parameters=np.array([[THETA]])))),
         f"copula: Clayton, θ = {THETA:.0f}"),
    ]
    axes = fig.subplots(1, 2, sharey=True)
    for k, (ax, (u, label)) in enumerate(zip(axes, panels)):
        low = (u[:, 0] < Q) & (u[:, 1] < Q)
        high = (u[:, 0] > 1 - Q) & (u[:, 1] > 1 - Q)
        worst = int((u[:, 0] < Q).sum())
        # Both corners in light boxes; the points that fall in them stand out
        for x0 in (0, 1 - Q):
            ax.add_patch(Rectangle((x0, x0), Q, Q, facecolor=t["band"], edgecolor="none",
                                   alpha=0.9, zorder=0))
        ax.scatter(u[~(low | high), 0], u[~(low | high), 1], s=3, color=t["series"][0],
                   alpha=0.45, linewidths=0, zorder=2, rasterized=True)
        ax.scatter(u[low | high, 0], u[low | high, 1], s=5, color=t["series"][1],
                   linewidths=0, zorder=3, rasterized=True)
        note = dict(color=t["ink2"], fontsize=8.5, zorder=4)
        ax.text(0.98, 0.03, f"{worst} worst days per path:\n{low.sum()} in common",
                ha="right", va="bottom", **note)
        ax.text(0.02, 0.97, f"{worst} best days per path:\n{high.sum()} in common",
                ha="left", va="top", **note)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_aspect("equal")
        ax.set_xticks([0, 0.5, 1])
        ax.set_yticks([0, 0.5, 1])
        ax.grid(False)
        ax.set_xlabel("path 1, return rank")
        if k == 0:
            ax.set_ylabel("path 2, return rank")
        ax.set_title(label, fontsize=10, fontweight="normal", color=t["ink2"], pad=6)
    fig.suptitle("Same Kendall's τ = 0.6: with Clayton, the worst days come together",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=t["ink"])


CHARTS = [
    ("quickstart", draw_quickstart, (8, 3.6)),
    ("dependence", draw_dependence, (8, 4.6)),
]
