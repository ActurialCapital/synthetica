"""
README charts for the price models' `cointegrate` and `ohlc` arguments: a pair
with no edge, a planted edge and an edge that stops; five legs that share one
trend; and OHLC bars around a cointegrated pair.
"""
import numpy as np

import synthetica as sth
from cycles import end_labels
from prices import subtitle

YEAR = 252
PAIR = dict(length=2 * YEAR, num_paths=2, mu=0.08, sigma=0.25, seed=5)
FIVE = dict(length=3 * YEAR, num_paths=5, mu=0.08, sigma=0.25, seed=11)


def log_spread(prices):
    return np.log(prices.iloc[:, 0].to_numpy()) - np.log(prices.iloc[:, 1].to_numpy())


def draw_cointegrated(fig, t):
    model = sth.GeometricBrownianMotion(**PAIR)
    legs, prices = model.transform(), model.transform(cointegrate=20)
    broken = model.transform(cointegrate=np.r_[np.full(YEAR, 20.0), np.full(YEAR, np.inf)])
    x = np.arange(1, len(prices) + 1) / YEAR

    top, bottom = fig.subplots(2, 1, sharex=True, height_ratios=[1.2, 1])
    for j in range(2):
        top.plot(x, prices.iloc[:, j], color=t["series"][j])
    top.set_xlim(0, x[-1] * 1.16)
    end_labels(top, x[-1], prices.iloc[-1].to_numpy(), ["leg 1", "leg 2"], t, gap=0.08)

    spreads = [log_spread(legs), log_spread(broken), log_spread(prices)]
    colors = [t["muted"], t["series"][2], t["series"][0]]
    for s, color in zip(spreads, colors):
        bottom.plot(x, s, color=color, linewidth=1.2)
    bottom.axvline(1, color=t["axis"], linewidth=0.8, linestyle=(0, (4, 3)), zorder=0)
    bottom.text(1.01, 0.97, "the edge stops", transform=bottom.get_xaxis_transform(),
                color=t["ink2"], fontsize=8.5, va="top")
    end_labels(bottom, x[-1], [s[-1] for s in spreads], ["inf: the legs", "20, then inf", "20 days"], t, gap=0.1)

    top.set_ylabel("price")
    bottom.set_ylabel("log spread")
    bottom.set_xlabel("years")
    top.set_title("cointegrate: the same two legs, with and without a planted edge", pad=22)
    subtitle(top, "Two GBM legs (μ = 8%, σ = 25%) with a 20-day half-life; below, their spread at three half-lives", t)


def draw_cointegrated_legs(fig, t):
    model = sth.GeometricBrownianMotion(**FIVE)
    legs, prices = model.transform(), model.transform(cointegrate=20)
    x = np.arange(1, len(prices) + 1) / YEAR

    top, bottom = fig.subplots(2, 1, sharex=True, sharey=True)
    for ax, p, text in ((top, legs, "the model's five legs: no edge"),
                        (bottom, prices, "cointegrate = 20 days: every pair reverts")):
        ax.plot(x, p.to_numpy(), color=t["series"][0], linewidth=1, alpha=0.85)
        ax.text(0.01, 0.95, text, transform=ax.transAxes, color=t["ink2"], fontsize=9, va="top")
        ax.set_ylabel("price")
    bottom.set_xlim(0, x[-1])
    bottom.set_xlabel("years")
    top.set_title("Five legs that share one trend: the default weights tie every leg to the first", pad=22)
    subtitle(top, "Five GBM legs (μ = 8%, σ = 25%) from one model, before and after cointegrate", t)


def draw_ohlc(fig, t):
    bates = sth.Bates(63, 2, rho=-0.7, lmbda=4, jump_mu=-0.06, var=0.03**2, seed=2)
    bars = bates.transform(cointegrate=20, ohlc=0.3)
    o, h, lo, c = (bars[f].to_numpy() for f in ("Open", "High", "Low", "Close"))
    days = np.arange(1, len(c) + 1)

    ax = fig.subplots()
    for j in range(2):
        x = days + (j - 0.5) * 0.36
        color = t["series"][j]
        ax.vlines(x, lo[:, j], h[:, j], color=color, linewidth=1.1)
        ax.hlines(o[:, j], x - 0.17, x, color=color, linewidth=1.1)
        ax.hlines(c[:, j], x, x + 0.17, color=color, linewidth=1.1)
    # The largest overnight gap: a jump that landed before the open
    gap = np.abs(np.log(o[1:] / c[:-1]))
    d, j = np.unravel_index(gap.argmax(), gap.shape)
    ax.annotate("a jump overnight:\nthe open gaps", xy=(days[d + 1] + (j - 0.5) * 0.36, o[d + 1, j]),
                xytext=(60, 55), textcoords="offset points", fontsize=8.5, color=t["ink2"],
                arrowprops=dict(arrowstyle="-", color=t["muted"], linewidth=0.8))
    ax.set_xlim(0, days[-1] + 7)
    end_labels(ax, days[-1] + 0.8, c[-1], ["leg 1", "leg 2"], t, gap=0.06)
    ax.set_xlabel("trading days")
    ax.set_ylabel("price")
    ax.set_title("OHLC bars around a cointegrated Bates pair", pad=22)
    subtitle(ax, "Each bar: low to high, the open on the left, the close on the right; 30% of each day's variance overnight", t)


CHARTS = [
    ("cointegrated", draw_cointegrated, (8, 4.8)),
    ("cointegrated-legs", draw_cointegrated_legs, (8, 4.8)),
    ("ohlc", draw_ohlc, (8, 3.8)),
]
