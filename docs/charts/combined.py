"""
README charts for the combined models: Bates, SeasonalHeston, CyclicalHeston,
SeasonalMerton, CyclicalMerton. Each shows what its ingredient adds to its engine.
"""
import numpy as np

import synthetica as sth
from cycles import end_labels
from prices import end_label, subtitle, with_start

YEAR = 252
JUMPS = dict(lmbda=4, jump_mu=-0.06, var=0.03**2)
SEASON = dict(amplitude=0.15, omega=1.0, peak=0.25)
CYCLE = dict(amplitude=0.2, period=4.0, halflife=4.0)


def jump_rows(with_jumps, without, m):
    """
    Rows where a path jumps: one seed gives both models the same shocks, so their
    log steps differ only by the jumps and the compensator.
    """
    compensator = m.lmbda * (np.exp(m.jump_mu + 0.5 * m.var) - 1) * m.delta
    step = np.diff(np.log(with_jumps), axis=0) - np.diff(np.log(without), axis=0) + compensator
    return np.abs(step) > 1e-10  # row k - 1 is the step into row k


def season_mean(x, m, drift, start):
    """The exact mean: the engine's trend times the seasonal factor."""
    season = np.cos(2 * np.pi * m.omega * (x - m.peak)) - np.cos(2 * np.pi * m.omega * m.peak)
    return start * np.exp(drift * x + m.amplitude * season)


def band(ax, x, p, mean, trend, t):
    """The middle 90% of the paths, the engine's trend and the exact mean."""
    lo, hi = np.percentile(p, [5, 95], axis=1)
    ax.fill_between(x, lo, hi, color=t["band"], linewidth=0, alpha=0.8)
    ax.plot(x, trend, color=t["ink2"], linewidth=1.2, linestyle=(0, (4, 3)))
    ax.plot(x, mean, color=t["series"][1])
    ax.set_xlim(0, x[-1] * 1.13)
    ax.set_ylim(lo.min() * 0.97, hi.max() * 1.02)
    return lo, hi


def draw_bates(fig, t):
    kw = dict(length=3 * YEAR, rho=-0.7, seed=2)
    m = sth.Bates(**kw, **JUMPS)
    bates = with_start(m.transform(), m.start_value)[:, 0]
    heston = with_start(sth.Heston(**kw).transform(), m.start_value)[:, 0]
    variance = m.variance.to_numpy().ravel()  # one path: a Series
    days = np.flatnonzero(jump_rows(bates[:, None], heston[:, None], m)[:, 0]) + 1
    x = np.arange(len(bates)) / YEAR

    top, bottom = fig.subplots(2, 1, sharex=True, height_ratios=[1.4, 1])
    top.plot(x, heston, color=t["series"][2], linewidth=1)
    top.plot(x, bates, color=t["series"][0])
    top.plot(x[days], bates[days], "o", color=t["series"][1], markersize=5, zorder=3)
    end_label(top, x[-1], bates[-1], "Bates", t)
    end_label(top, x[-1], heston[-1], "Heston, same seed", t)
    bottom.plot(x[:-1], variance, color=t["series"][0])
    bottom.axhline(m.theta, color=t["ink2"], linewidth=1, linestyle=(0, (4, 3)))
    end_label(bottom, x[-2], m.theta, "θ, long run", t)
    bottom.set_ylim(-0.012, None)

    top.set_ylabel("price")
    bottom.set_ylabel("variance")
    bottom.set_xlabel("years")
    bottom.set_xlim(0, x[-1])
    top.set_title("Bates: Heston's random volatility, plus jumps", pad=22)
    subtitle(top, f"λ = {m.lmbda:g} jumps a year, mean jump −6% in log, ρ = −0.7; "
                  "the variance below is the one both paths share", t)


def draw_seasonal_heston(fig, t):
    m = sth.SeasonalHeston(3 * YEAR, 400, rho=-0.7, seed=3, **SEASON)
    p = with_start(m.transform(), m.start_value)
    variance = m.variance.to_numpy()[:, 0]
    x = np.arange(len(p)) / YEAR
    mean = season_mean(x, m, m.rf, m.start_value)

    top, bottom = fig.subplots(2, 1, sharex=True, height_ratios=[1.6, 1])
    lo, hi = band(top, x, p, mean, m.start_value * np.exp(m.rf * x), t)
    top.plot(x, p[:, 0], color=t["series"][0], linewidth=1)
    end_labels(top, x[-1], [mean[-1], m.start_value * np.exp(m.rf * x[-1]), hi[-1], lo[-1], p[-1, 0]],
               ["exact mean", "Heston trend", "95th pct", "5th pct", "one path"], t, gap=0.055)
    bottom.plot(x[:-1], variance, color=t["series"][0])
    bottom.hlines(m.theta, 0, x[-1], color=t["ink2"], linewidth=1, linestyle=(0, (4, 3)))
    bottom.text(x[-1] * 1.008, m.theta, "θ", color=t["ink2"], fontsize=8.5, va="center")
    bottom.set_ylim(-0.012, None)

    top.set_ylabel("price")
    bottom.set_ylabel("variance")
    bottom.set_xlabel("years")
    top.set_title("A season on Heston: the mean peaks every year, the volatility comes in bursts")


def draw_cyclical_heston(fig, t):
    m = sth.CyclicalHeston(12 * YEAR, 3, rho=-0.7, seed=8, **CYCLE)
    p = with_start(m.transform(), m.start_value)
    c = m.cycle.to_numpy()
    v = m.variance.to_numpy()
    x = np.arange(len(p)) / YEAR

    top, middle, bottom = fig.subplots(3, 1, sharex=True, height_ratios=[1.6, 1, 0.8])
    for j in range(m.num_paths):
        top.plot(x, p[:, j], color=t["series"][j], linewidth=1.2)
        middle.plot(x[1:], c[:, j], color=t["series"][j], linewidth=1.2)
        bottom.plot(x[:-1], v[:, j], color=t["series"][j], linewidth=0.8, alpha=0.8)
    top.set_xlim(0, x[-1] * 1.1)
    middle.axhline(0, color=t["axis"], linewidth=0.8, zorder=0)
    labels = [f"path {j + 1}" for j in range(m.num_paths)]
    end_labels(top, x[-1], p[-1], labels, t)
    end_labels(middle, x[-1], c[-1], labels, t, gap=0.12)
    bottom.set_ylim(-0.012, None)

    top.set_ylabel("price")
    middle.set_ylabel("cycle (log)")
    bottom.set_ylabel("variance")
    bottom.set_xlabel("years")
    top.set_title(f"Cycles of about {m.period:g} years on Heston: each path its own cycle and its own volatility")


def draw_seasonal_merton(fig, t):
    kw = dict(length=3 * YEAR, num_paths=400, mu=0.05, sigma=0.15, seed=3, **SEASON)
    m = sth.SeasonalMerton(**kw, **JUMPS)
    p = with_start(m.transform())
    days = np.flatnonzero(jump_rows(p[:, :1], with_start(sth.Seasonal(**kw).transform())[:, :1], m)[:, 0]) + 1
    x = np.arange(len(p)) / YEAR
    mean = season_mean(x, m, m.mu, 100.0)

    ax = fig.subplots()
    lo, hi = band(ax, x, p, mean, 100.0 * np.exp(m.mu * x), t)
    ax.plot(x, p[:, 0], color=t["series"][0], linewidth=1)
    ax.plot(x[days], p[days, 0], "o", color=t["series"][1], markersize=4.5, zorder=3)
    end_labels(ax, x[-1], [mean[-1], 100.0 * np.exp(m.mu * x[-1]), hi[-1], lo[-1], p[-1, 0]],
               ["exact mean", "Merton trend", "95th pct", "5th pct", "one path"], t, gap=0.055)
    ax.set_xlabel("years")
    ax.set_ylabel("price")
    ax.set_title("A season on Merton: the mean keeps its season, a path gaps down at each jump", pad=22)
    subtitle(ax, f"400 paths, one shown with its jumps (dots); λ = {m.lmbda:g} jumps a year, mean jump −6% in log", t)


def draw_cyclical_merton(fig, t):
    kw = dict(length=12 * YEAR, num_paths=3, mu=0.05, sigma=0.12, seed=8, **CYCLE)
    jumps = dict(lmbda=1, jump_mu=-0.1, var=0.03**2)
    m = sth.CyclicalMerton(**kw, **jumps)
    p = with_start(m.transform())
    c = m.cycle.to_numpy()
    rows = jump_rows(p, with_start(sth.Cyclical(**kw).transform()), m)
    x = np.arange(len(p)) / YEAR

    top, bottom = fig.subplots(2, 1, sharex=True, height_ratios=[1.6, 1])
    for j in range(m.num_paths):
        days = np.flatnonzero(rows[:, j]) + 1
        top.plot(x, p[:, j], color=t["series"][j], linewidth=1.2)
        top.plot(x[days], p[days, j], "o", color=t["series"][j], markersize=4,
                 markeredgecolor=t["surface"], markeredgewidth=0.6, zorder=3)
        bottom.plot(x[1:], c[:, j], color=t["series"][j], linewidth=1.2)
    top.set_xlim(0, x[-1] * 1.1)
    bottom.axhline(0, color=t["axis"], linewidth=0.8, zorder=0)
    labels = [f"path {j + 1}" for j in range(m.num_paths)]
    end_labels(top, x[-1], p[-1], labels, t)
    end_labels(bottom, x[-1], c[-1], labels, t, gap=0.1)

    top.set_ylabel("price")
    bottom.set_ylabel("cycle (log)")
    bottom.set_xlabel("years")
    top.set_title(f"Cycles of about {m.period:g} years with crashes: each dot is a jump", pad=22)
    subtitle(top, f"λ = {m.lmbda:g} jump a year, mean jump −10% in log; the cycles below are the paths' own", t)


CHARTS = [
    ("bates", draw_bates, (8, 5)),
    ("seasonal-heston", draw_seasonal_heston, (8, 5)),
    ("cyclical-heston", draw_cyclical_heston, (8, 6)),
    ("seasonal-merton", draw_seasonal_merton, (8, 3.9)),
    ("cyclical-merton", draw_cyclical_merton, (8, 4.9)),
]
