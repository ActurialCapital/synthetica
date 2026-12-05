"""
README charts for the price models: GeometricBrownianMotion, Heston, Merton.
"""

import numpy as np

import synthetica as sth


YEAR = 252
S0 = 100.0


def end_label(ax, x, y, text, t, dy=0.0):
    """A direct label just right of a line's end, in ink2, nudged by dy points."""
    ax.annotate(
        text, xy=(x, y), xytext=(6, dy), textcoords="offset points",
        ha="left", va="center", fontsize=8.5, color=t["ink2"], annotation_clip=False,
    )


def subtitle(ax, text, t):
    ax.text(0, 1.02, text, transform=ax.transAxes, fontsize=9, color=t["ink2"], va="bottom")


def with_start(prices, start=S0):
    """Prepend the start value: row k is then the price at time k * delta."""
    prices = np.asarray(prices, dtype=float)
    if prices.ndim == 1:
        prices = prices[:, None]
    return np.vstack([np.full(prices.shape[1], start), prices])


# #### GBM #### #

def draw_gbm(fig, t):
    mu, sigma = 0.08, 0.2
    prices = with_start(
        sth.GeometricBrownianMotion(length=YEAR, num_paths=400, mu=mu, sigma=sigma, seed=7).transform()
    )
    x = np.arange(len(prices)) / YEAR
    lo, med, hi = np.percentile(prices, [5, 50, 95], axis=1)
    mean = S0 * np.exp(mu * x)

    ax = fig.subplots()
    ax.fill_between(x, lo, hi, color=t["band"], linewidth=0, alpha=0.7)
    ax.plot(x, prices[:, :6], color=t["series"][0], alpha=0.22, linewidth=0.8)
    ax.plot(x, med, color=t["series"][0])
    ax.plot(x, mean, color=t["series"][1])

    end = x[-1]
    end_label(ax, end, hi[-1], "95th percentile", t)
    end_label(ax, end, mean[-1], "mean S₀·exp(μt)", t, dy=6)
    end_label(ax, end, med[-1], "median", t, dy=-6)
    end_label(ax, end, lo[-1], "5th percentile", t)

    ax.set_xlim(0, 1)
    ax.set_xlabel("years")
    ax.set_ylabel("price")
    ax.set_title("Paths fan out; the mean grows at μ", pad=22)
    subtitle(ax, "400 paths, μ = 8%, σ = 20%, daily steps; six of them drawn thin", t)


# #### Heston #### #

def draw_heston(fig, t):
    h = sth.Heston(length=2 * YEAR, num_paths=5, seed=4)  # default parameters
    prices = with_start(h.transform(), h.start_value)
    variance = h.variance.to_numpy()  # row k: the variance at time k * delta
    xp = np.arange(len(prices)) / YEAR
    xv = np.arange(len(variance)) / YEAR
    hl = 0  # the highlighted path

    top, bottom = fig.subplots(2, 1, sharex=True, height_ratios=[1.25, 1])
    others = [i for i in range(prices.shape[1]) if i != hl]
    for ax, x, y in ((top, xp, prices), (bottom, xv, variance)):
        ax.plot(x, y[:, others], color=t["series"][0], alpha=0.25, linewidth=0.8)
        ax.plot(x, y[:, hl], color=t["series"][0])

    bottom.axhline(h.theta, color=t["ink2"], linewidth=1, linestyle=(0, (4, 3)))
    end_label(bottom, xv[-1], h.theta, "θ, long run", t)
    bottom.set_ylim(-0.012, None)

    top.set_ylabel("price")
    bottom.set_ylabel("variance")
    bottom.set_xlabel("years")
    bottom.set_xlim(0, xp[-1])
    top.set_title("Volatility is random: the variance reverts to θ and can hit zero", pad=22)
    subtitle(top, "Five paths at the default parameters (the Feller condition fails), one highlighted", t)


# #### Merton #### #

def draw_merton(fig, t):
    kw = dict(length=3 * YEAR, mu=0.08, sigma=0.15, seed=1)
    m = sth.Merton(lmbda=4, jump_mu=-0.06, var=0.03**2, **kw)
    merton = with_start(m.transform())[:, 0]
    gbm = with_start(sth.GeometricBrownianMotion(**kw).transform())[:, 0]
    x = np.arange(len(merton)) / YEAR

    # Same seed, same diffusion shocks: the log returns differ only by the
    # jumps and the drift's jump compensator
    compensator = m.lmbda * (np.exp(m.jump_mu + 0.5 * m.var) - 1)
    jump = np.diff(np.log(merton)) - np.diff(np.log(gbm)) + compensator * m.delta
    days = np.flatnonzero(np.abs(jump) > 1e-10) + 1

    ax = fig.subplots()
    ax.plot(x, gbm, color=t["series"][2], linewidth=1)
    ax.plot(x, merton, color=t["series"][0])
    ax.plot(x[days], merton[days], "o", color=t["series"][1], markersize=5, zorder=3)

    end_label(ax, x[-1], merton[-1], "Merton", t)
    end_label(ax, x[-1], gbm[-1], "GBM, same shocks", t)
    first = days[0]
    ax.annotate(
        "jumps", xy=(x[first], merton[first]), xytext=(0, -26), textcoords="offset points",
        ha="center", va="top", fontsize=8.5, color=t["ink2"],
        arrowprops=dict(arrowstyle="-", color=t["muted"], linewidth=0.8, shrinkB=4),
    )

    ax.set_xlim(0, x[-1])
    ax.set_xlabel("years")
    ax.set_ylabel("price")
    ax.set_title("Jumps pull the price down; between them it climbs faster", pad=22)
    subtitle(ax, "λ = 4 jumps a year, mean jump −6% in log; μ = 8%, σ = 15% for both", t)


CHARTS = [
    ("gbm", draw_gbm, (8, 3.6)),
    ("heston", draw_heston, (8, 5)),
    ("merton", draw_merton, (8, 3.6)),
]
