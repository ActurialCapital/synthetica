"""
README charts that show dependence on the paths themselves: a Gaussian matrix
against a Clayton copula with the same Kendall's tau, and a three-leg vine.
"""
import numpy as np
import pyvinecopulib as pv

import synthetica as sth

YEAR = 252
N = 2 * YEAR
TAU = 0.6
Q = 0.05  # a "crash" or "rally" day is in a leg's worst or best 5%


def bicop(family, tau=TAU):
    c = pv.Bicop(family=family)
    c.parameters = c.tau_to_parameters(tau)
    return c


class Draws:
    """Fixed uniforms in copula form, so both panels share leg 1 and leg 2's draw."""

    def __init__(self, u):
        self.u = u

    def sample(self, n, seeds=None):
        return self.u[:n]


def log_returns(prices):
    x = np.log(np.vstack([np.full(prices.shape[1], 100.0), prices.to_numpy()]))
    return np.diff(x, axis=0)


def tails(r, j, k, side):
    """Days when legs j and k are both in their worst (side=-1) or best (+1) Q."""
    if side < 0:
        return (r[:, j] <= np.quantile(r[:, j], Q)) & (r[:, k] <= np.quantile(r[:, k], Q))
    return (r[:, j] >= np.quantile(r[:, j], 1 - Q)) & (r[:, k] >= np.quantile(r[:, k], 1 - Q))


def end_label(ax, x, y, text, t):
    ax.annotate(text, (x, y), xytext=(5, 0), textcoords="offset points",
                color=t["ink2"], fontsize=8.5, va="center")


def end_labels(ax, x, ys, texts, t, gap=0.06):
    """Labels at the line ends, pushed apart by at least `gap` of the y range."""
    lo, hi = ax.get_ylim()
    step, last = gap * (hi - lo), -np.inf
    for i in np.argsort(ys):
        y = max(ys[i], last + step)
        ax.text(x * 1.008, y, texts[i], color=t["ink2"], fontsize=8.5, va="center")
        last = y


def draw_copula_paths(fig, t):
    rng = np.random.default_rng(3)
    u1, w = rng.random(N), rng.random(N)
    panels = [("matrix (Gaussian, ρ = 0.81)", pv.families.gaussian),
              ("copula (Clayton, θ = 3)", pv.families.clayton)]
    axes = fig.subplots(2, 1, sharex=True, sharey=True)
    x = np.arange(N + 1) / YEAR
    ends = []
    for ax, (label, family) in zip(axes, panels):
        # Leg 2 given leg 1 through this dependence, from the same draws in both panels
        u = np.column_stack([u1, bicop(family).hinv1(np.column_stack([u1, w]))])
        prices = sth.GeometricBrownianMotion(N, 2, mu=0.08, sigma=0.25, seed=1).transform(copula=Draws(u))
        p = np.vstack([np.full(2, 100.0), prices.to_numpy()])
        crash = np.r_[False, tails(log_returns(prices), 0, 1, -1)]
        for j in range(2):
            ax.plot(x, p[:, j], color=t["series"][j], zorder=2)
            ax.scatter(x[crash], p[crash, j], s=16, color=t["ink"], zorder=3, linewidths=0)
        ax.set_title(f"{label} · {crash.sum()} days both legs crash", fontsize=10,
                     fontweight="normal", color=t["ink2"], pad=4)
        ends.append((ax, p[-1]))
        ax.set_ylabel("price")
    axes[-1].set_xlabel("years")
    axes[0].set_xlim(0, x[-1] * 1.07)
    for ax, last in ends:  # after both panels share their final y range
        end_labels(ax, x[-1], last, ["leg 1", "leg 2"], t)
    fig.suptitle("Same τ = 0.6, same leg 1: with Clayton the legs crash together more often (dots)",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=t["ink"])


def draw_vine_paths(fig, t):
    vine = pv.Vinecop.from_structure(
        structure=pv.DVineStructure(order=[1, 2, 3]),
        pair_copulas=[[bicop(pv.families.clayton), bicop(pv.families.gumbel)], [pv.Bicop()]],
    )
    prices = sth.GeometricBrownianMotion(N, 3, mu=0.08, sigma=0.25, seed=4).transform(copula=vine)
    r = log_returns(prices)
    p = np.vstack([np.full(3, 100.0), prices.to_numpy()])
    x = np.arange(N + 1) / YEAR
    top, strip = fig.subplots(2, 1, sharex=True, height_ratios=[3, 1.1])
    for j in range(3):
        top.plot(x, p[:, j], color=t["series"][j])
        end_label(top, x[-1], p[-1, j], f"leg {j + 1}", t)
    top.set_ylabel("price")
    top.set_xlim(0, x[-1] * 1.07)
    rows = [("legs 1 & 2 crash together", tails(r, 0, 1, -1)),
            ("legs 2 & 3 rally together", tails(r, 1, 2, +1)),
            ("legs 1 & 3 crash together", tails(r, 0, 2, -1))]
    for i, (label, days) in enumerate(rows):
        y = len(rows) - 1 - i
        strip.vlines(x[1:][days], y - 0.32, y + 0.32, color=t["ink2"], linewidth=1.2)
        strip.text(x[-1] * 1.005, y, f"{days.sum()}", va="center", fontsize=8.5, color=t["ink2"])
    strip.set_yticks(range(len(rows)), [label for label, _ in reversed(rows)])
    strip.set_ylim(-0.6, len(rows) - 0.4)
    strip.grid(False)
    strip.spines["left"].set_visible(False)
    strip.tick_params(axis="y", length=0)
    strip.set_xlabel("years")
    fig.suptitle("A vine: Clayton ties legs 1 and 2, Gumbel ties legs 2 and 3",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=t["ink"])


def draw_matrix_paths(fig, t):
    # Same seed, so the same white noise: leg 1 is identical in every panel and
    # leg 2 mixes it with the same second draw, rho * z1 + sqrt(1 - rho^2) * z2
    axes = fig.subplots(1, 3, sharey=True)
    x = np.arange(N + 1) / YEAR
    for ax, rho in zip(axes, (-0.8, 0.0, 0.8)):
        m = np.array([[1, rho], [rho, 1]])
        prices = sth.GeometricBrownianMotion(N, 2, mu=0.08, sigma=0.25, seed=2).transform(matrix=m)
        p = np.vstack([np.full(2, 100.0), prices.to_numpy()])
        for j in range(2):
            ax.plot(x, p[:, j], color=t["series"][j], linewidth=1.3)
        corr = np.corrcoef(log_returns(prices).T)[0, 1]
        ax.set_title(f"ρ = {rho:+.1f}".replace("+0.0", "0"), fontsize=10.5, color=t["ink"], pad=14)
        ax.text(0, 1.015, f"daily returns: corr {corr:+.2f}", transform=ax.transAxes,
                fontsize=8.5, color=t["ink2"], va="bottom")
        ax.set_xlim(0, x[-1] * 1.22)
        ax.set_xlabel("years")
        ax.set_xticks([0, 1, 2])
        end_labels(ax, x[-1], p[-1], ["leg 1", "leg 2"], t, gap=0.07)
    axes[0].set_ylabel("price")
    fig.suptitle("A correlation matrix: same leg 1, leg 2 mirrors it, ignores it, or follows it",
                 x=0.01, ha="left", fontsize=12, fontweight="bold", color=t["ink"])


CHARTS = [
    ("matrix-paths", draw_matrix_paths, (8, 3.6)),
    ("copula-paths", draw_copula_paths, (8, 5.2)),
    ("vine-paths", draw_vine_paths, (8, 4.8)),
]
