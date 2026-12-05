"""
README charts for the signal models: AutoRegressive, NARMA.
"""

import numpy as np
from scipy.special import ndtr

import synthetica as sth


def subtitle(ax, text, t):
    ax.text(0, 1.02, text, transform=ax.transAxes, fontsize=9, color=t["ink2"], va="bottom")


# #### AutoRegressive #### #

AR = [1.2, -0.7]
AR_LAGS = 15


def draw_ar(fig, t):
    x = sth.AutoRegressive(5000, ar=AR, seed=1).transform()
    lags = np.arange(1, AR_LAGS + 1)
    sample = np.array([x.autocorr(k) for k in lags])  # as in the README example

    # Yule-Walker: rho_0 = 1, rho_1 = a1 / (1 - a2), rho_k = a1 rho_{k-1} + a2 rho_{k-2}
    rho = [1.0, AR[0] / (1 - AR[1])]
    for _ in range(2, AR_LAGS + 1):
        rho.append(AR[0] * rho[-1] + AR[1] * rho[-2])
    theory = np.array(rho[1:])

    ax = fig.add_subplot()
    ax.axhline(0, color=t["axis"], linewidth=0.8, zorder=1)
    ax.bar(lags, sample, width=0.45, color=t["series"][0], zorder=2)
    ax.plot(lags, theory, color=t["series"][1], linewidth=1, zorder=3)
    ax.plot(lags, theory, "o", color=t["series"][1], markersize=5.5, zorder=4)

    ax.set_xticks(lags)
    ax.set_xlim(0.3, AR_LAGS + 0.7)
    ax.set_ylim(-0.75, 0.95)
    ax.set_xlabel("lag (steps)")
    ax.set_ylabel("autocorrelation")
    ax.set_title("The sample ACF follows the Yule–Walker recursion", pad=22)
    subtitle(ax, "AR(2), ar = [1.2, −0.7], one 5,000-step path: a damped wave with a period of about 8 steps", t)

    ax.annotate("sample ACF", xy=(1.22, sample[0]), xytext=(1.9, 0.82),
                color=t["ink2"], fontsize=9, va="center",
                arrowprops=dict(arrowstyle="-", color=t["muted"], linewidth=0.7))
    k = 3  # lag 4, the first trough
    ax.annotate("Yule–Walker", xy=(lags[k] + 0.15, theory[k]), xytext=(lags[k] + 0.9, -0.62),
                color=t["ink2"], fontsize=9, va="center",
                arrowprops=dict(arrowstyle="-", color=t["muted"], linewidth=0.7))


# #### NARMA #### #

NARMA_LEN = 300


def narma_inputs(m):
    """The inputs transform draws for one path without a matrix or copula."""
    return 0.5 * ndtr(m._rng(1).standard_normal((m.length + m.n, m.num_paths)))


def draw_narma(fig, t):
    m = sth.NARMA(NARMA_LEN, seed=7)
    y = m.transform().to_numpy()
    u = narma_inputs(m)
    # The same draw rebuilds the same output (no redraw happened)
    assert np.array_equal(m._recursion(u)[:, 0], y)
    steps = np.arange(NARMA_LEN)
    # y[j] = y(k+1) with k = n - 1 + j: plot the input u(k) that enters that step
    u_now = u[m.n - 1:m.n - 1 + NARMA_LEN, 0]

    top, bottom = fig.subplots(2, 1, sharex=True, height_ratios=[3, 2])
    top.plot(steps, y, color=t["series"][0])
    top.set_ylabel("output y")
    top.set_title("NARMA-10: runs of large inputs lift the output", pad=22)
    subtitle(top, "seed 7, default coefficients [0.3, 0.05, 1.5, 0.1]; "
                  "each step multiplies u(k) by u(k − 9)", t)

    bottom.vlines(steps, 0, u_now, color=t["series"][0], linewidth=0.9, alpha=0.6)
    bottom.set_ylim(0, 0.5)
    bottom.set_yticks([0, 0.25, 0.5])
    bottom.set_ylabel("input u")
    bottom.set_xlabel("step")
    bottom.set_xlim(-2, NARMA_LEN + 1)


CHARTS = [
    ("ar", draw_ar, (8, 3.6)),
    ("narma", draw_narma, (8, 4.6)),
]
