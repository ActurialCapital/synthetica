"""
README charts for LevyStable, MeanReverting and CIR: heavy tails, the pull
back to a level, and a rate that touches zero but never goes below.
"""

import numpy as np
from scipy.stats import norm

import synthetica as sth


DAYS = 252


def draw_levy(fig, t):
    """P(|r| > x) for Levy stable daily log returns against a normal with the same IQR."""
    n, alpha = 20_000, 1.7
    prices = sth.LevyStable(n, alpha=alpha, seed=2).transform().to_numpy()
    r = np.diff(np.log(np.r_[100.0, prices]))  # prices start from 100
    size = np.sort(np.abs(r))
    tail = (n - np.arange(n)) / n  # P(|r| >= size[i])

    # A normal with the same interquartile range, centred on the median
    q1, med, q3 = np.quantile(r, [0.25, 0.5, 0.75])
    s = (q3 - q1) / (2 * norm.ppf(0.75))
    x = np.linspace(0, 0.12, 600)
    normal = norm.sf(x, med, s) + norm.cdf(-x, med, s)

    ax = fig.add_subplot()
    ax.plot(100 * size, tail, color=t["series"][0])
    ax.plot(100 * x, normal, color=t["series"][1])
    ax.set_yscale("log")
    ax.set_xlim(0, 12)
    ax.set_ylim(1e-6, 1.5)
    ax.set_xlabel("x, size of a daily log return (%)")
    ax.set_ylabel("P(|r| > x)")

    # Direct labels on the marks
    i = np.searchsorted(size, 0.075)
    ax.annotate(f"Lévy stable, α = {alpha}", (100 * size[i], tail[i]), xytext=(0, 8),
                textcoords="offset points", ha="left", va="bottom", color=t["ink2"], fontsize=9)
    j = np.searchsorted(-normal, -1e-4)
    ax.annotate("normal, same IQR", (100 * x[j], normal[j]), xytext=(8, 0),
                textcoords="offset points", ha="left", va="center", color=t["ink2"], fontsize=9)

    # One number that says it: how often a move beyond 5% happens
    p_levy = (np.abs(r) > 0.05).mean()
    p_norm = norm.sf(0.05, med, s) + norm.cdf(-0.05, med, s)
    ax.text(0.985, 0.97,
            f"A move beyond 5%:\nLévy, 1 day in {1 / p_levy:,.0f}\n"
            f"normal, 1 day in {1 / p_norm / 1e12:,.0f} trillion\n"
            f"Largest Lévy move: {100 * size[-1]:.0f}%",
            transform=ax.transAxes, ha="right", va="top", color=t["ink2"], fontsize=9,
            linespacing=1.35)

    ax.set_title("Lévy tails fall like a power law; the normal's fall off a cliff", pad=22)
    ax.text(0, 1.02, f"Share of {n:,} daily log returns larger than x in size (log scale)",
            transform=ax.transAxes, color=t["ink2"], fontsize=9)


def draw_ou(fig, t):
    """Two MeanReverting paths that start away from mu, with their expected paths."""
    n, mu, h, sigma = 120, 0.5, 20, 0.2
    kappa = np.log(2) / (h / DAYS)  # half-life of h trading days
    days = np.arange(n + 1)
    years = days / DAYS

    ax = fig.add_subplot()
    ax.axhline(mu, color=t["muted"], linewidth=0.8, zorder=1)
    ax.text(n + 1, mu, "μ = 0.5", color=t["ink2"], fontsize=9, ha="left", va="center")
    ax.axvline(h, color=t["muted"], linewidth=0.8, linestyle=":", zorder=1)

    for k, (x0, seed) in enumerate([(1.0, 1), (0.0, 2)]):
        model = sth.MeanReverting(n, sigma=sigma, start_value=x0, kappa=kappa, mu=mu, seed=seed)
        path = np.r_[x0, model.transform().to_numpy()]  # the output starts one step in
        expected = mu + (x0 - mu) * np.exp(-kappa * years)
        ax.plot(days, path, color=t["series"][k], zorder=3)
        ax.plot(days, expected, color=t["ink2"], linewidth=1, linestyle="--", zorder=4)
        ax.plot([h], [mu + (x0 - mu) / 2], "o", color=t["ink2"], markersize=4, zorder=5)
        ax.annotate(f"from {x0:.1f}", (0, x0), xytext=(6, 4 if x0 > mu else -4),
                    textcoords="offset points", ha="left", va="bottom" if x0 > mu else "top",
                    color=t["ink2"], fontsize=9)

    ax.annotate("expected path", (36, mu + 0.5 * np.exp(-kappa * 36 / DAYS)),
                xytext=(44, 0.78), color=t["ink2"], fontsize=9, ha="left", va="bottom",
                arrowprops=dict(arrowstyle="-", color=t["muted"], linewidth=0.8))
    ax.text(h + 1.5, 0.03, f"half-life: {h} days,\nhalf the gap closed", color=t["ink2"],
            fontsize=9, ha="left", va="bottom")

    ax.set_xlim(0, n)
    ax.set_ylim(-0.08, 1.08)
    ax.set_xlabel("trading days")
    ax.set_ylabel("level")
    ax.set_title("Paths pull back to μ; half the gap closes every 20 days")


def draw_cir(fig, t):
    """CIR rates with Feller violated: thin paths, the exact mean, the 5-95% band, the zero floor."""
    years_n, r0, mu, kappa, sigma = 5, 0.05, 0.03, 0.8, 0.3
    n = years_n * DAYS
    rates = sth.CIR(n, 500, start_value=r0, mu=mu, kappa=kappa, sigma=sigma, seed=1).transform()
    rates = np.vstack([np.full(500, r0), rates.to_numpy()])  # add the start at t = 0
    years = np.arange(n + 1) / DAYS
    mean = mu + (r0 - mu) * np.exp(-kappa * years)
    lo, hi = np.quantile(rates, [0.05, 0.95], axis=1)

    ax = fig.add_subplot()
    ax.fill_between(years, 100 * lo, 100 * hi, color=t["band"], alpha=0.6, linewidth=0, zorder=1)
    ax.axhline(0, color=t["ink2"], linewidth=0.9, zorder=2)
    for j in range(1, 5):
        ax.plot(years, 100 * rates[:, j], color=t["series"][0], alpha=0.25, linewidth=0.8, zorder=3)
    # Highlight the path that sits at zero the longest among the first 20
    zeros = (rates[:, :20] == 0).sum(axis=0)
    k = int(zeros.argmax())
    ax.plot(years, 100 * rates[:, k], color=t["series"][0], linewidth=1.1, zorder=4)
    ax.plot(years, 100 * mean, color=t["series"][1], zorder=5)

    ax.text(years[-1] + 0.05, 100 * mean[-1], "exact mean", color=t["ink2"], fontsize=9,
            ha="left", va="center")
    ax.text(years[-1] + 0.05, 100 * hi[-40:].mean(), "95th pct", color=t["ink2"], fontsize=9,
            ha="left", va="center")
    # Point at the longest run of zeros on the highlighted path
    at_zero = np.flatnonzero(rates[:, k] == 0)
    z = at_zero[len(at_zero) // 2]
    ax.annotate(f"sits at 0 on {zeros[k]} days, never below", (years[z], 0), xytext=(years[z] + 0.4, -1.6),
                color=t["ink2"], fontsize=9, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=t["muted"], linewidth=0.8))

    ax.set_xlim(0, years_n)
    ax.set_ylim(-2.5, None)
    ax.set_xlabel("years")
    ax.set_ylabel("rate (%)")
    ax.set_title("Rates revert to μ = 3% and touch zero, never below", pad=22)
    ax.text(0, 1.02, f"Feller violated: 2κμ = {2 * kappa * mu:.3f} < σ² = {sigma**2:.2f}; "
            "band: 5–95% of 500 paths",
            transform=ax.transAxes, color=t["ink2"], fontsize=9)


CHARTS = [
    ("levy", draw_levy, (8, 3.6)),
    ("ou", draw_ou, (8, 3.6)),
    ("cir", draw_cir, (8, 3.6)),
]
