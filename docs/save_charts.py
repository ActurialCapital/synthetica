"""
Regenerate every README chart into docs/static/, as a light and a dark SVG.
Each chart is one call of synthetica's plotly charts (`.sth` or synthetica.plot):

    uv run --group docs python docs/save_charts.py [name ...]

Exporting needs kaleido and Chrome (kaleido.get_chrome_sync() installs one).
Dates are fixed business days, so a rerun writes the same files.
"""
import re
from pathlib import Path

import kaleido
import numpy as np
import pandas as pd
import pyvinecopulib as pv

import synthetica as sth
from synthetica import plot

OUT = Path(__file__).resolve().parent / "static"
YEAR = 252


def days(n):
    return pd.bdate_range("2021-01-01", periods=n)


def bicop(family, tau=0.6):
    c = pv.Bicop(family=family)
    c.parameters = c.tau_to_parameters(tau)
    return c


class Draws:
    """Fixed uniforms in copula form, so two panels share leg 1's draws exactly."""

    def __init__(self, u):
        self.u = u

    def sample(self, n, seeds=None):
        return self.u[:n]


def title(text, sub=None):
    return dict(title=dict(text=text, subtitle_text=sub))


# #### The charts: each a draw(theme) that ends in one chart call #### #

def quickstart(theme):
    prices = sth.GeometricBrownianMotion(length=days(252), num_paths=5, seed=42).transform()
    return prices.sth.paths(labels=True, theme=theme, yaxis_title="price",
                            **title("Five seeded GBM paths fan out from 100"))


def dependence(theme):
    rho, theta = np.sin(np.pi * 0.6 / 2), 3.0  # both have Kendall's tau 0.6
    model = sth.GeometricBrownianMotion(length=days(2000), num_paths=2, seed=1)
    clayton = pv.Bicop(family=pv.families.clayton, parameters=np.array([[theta]]))
    return plot.ranks({
        f"matrix: Gaussian, ρ = {rho:.2f}": model.transform(matrix=np.array([[1, rho], [rho, 1]])),
        f"copula: Clayton, θ = {theta:g}": model.transform(copula=clayton),
    }, theme=theme, **title("Same Kendall's τ = 0.6: with Clayton, the worst days come together"))


def matrix_paths(theme):
    model = sth.GeometricBrownianMotion(days(2 * YEAR), 2, mu=0.08, sigma=0.25, seed=2)
    return plot.paths({f"ρ = {rho:+.1f}".replace("+0.0", "0"): model.transform(matrix=np.array([[1, rho], [rho, 1]]))
                       for rho in (-0.8, 0.0, 0.8)}, theme=theme,
                      **title("A correlation matrix: leg 2 mirrors leg 1, ignores it, or follows it"))


def copula_paths(theme):
    rng = np.random.default_rng(3)
    u1, w = rng.random(2 * YEAR), rng.random(2 * YEAR)
    legs = {}
    for label, family in (("Gaussian copula (a matrix), ρ = 0.81", pv.families.gaussian),
                          ("Clayton copula, θ = 3", pv.families.clayton)):
        u = np.column_stack([u1, bicop(family).hinv1(np.column_stack([u1, w]))])  # leg 2 given leg 1
        model = sth.GeometricBrownianMotion(days(2 * YEAR), 2, mu=0.08, sigma=0.25, seed=1)
        legs[label] = model.transform(copula=Draws(u))
    return plot.crashes(legs, theme=theme,
                        **title("Same τ = 0.6, same leg 1: with Clayton the legs crash together more often"))


def vine_paths(theme):
    vine = pv.Vinecop.from_structure(
        structure=pv.DVineStructure(order=[1, 2, 3]),
        pair_copulas=[[bicop(pv.families.clayton), bicop(pv.families.gumbel)], [pv.Bicop()]],
    )
    p = sth.GeometricBrownianMotion(days(2000), 3, mu=0.08, sigma=0.25, seed=4).transform(copula=vine)
    return plot.ranks({"legs 1 & 2: Clayton": p.iloc[:, [0, 1]], "legs 2 & 3: Gumbel": p.iloc[:, [1, 2]],
                       "legs 1 & 3: through leg 2": p.iloc[:, [0, 2]]}, theme=theme,
                      **title("A vine: Clayton ties legs 1 and 2 in crashes, Gumbel ties legs 2 and 3 in rallies"))


def gbm(theme):
    mu = 0.08
    prices = sth.GeometricBrownianMotion(days(YEAR), 400, mu=mu, sigma=0.2, seed=7).transform()
    t = np.arange(1, YEAR + 1) / YEAR
    return prices.sth.fan(mean=100 * np.exp(mu * t), theme=theme, yaxis_title="price",
                          **title("Paths fan out; the mean grows at μ", "400 paths, μ = 8%, σ = 20%, daily steps"))


def heston(theme):
    m = sth.Heston(days(2 * YEAR), 5, seed=4)
    return m.transform().sth.paths(model=m, theme=theme, yaxis_title="price",
                                   **title("Volatility is random: the variance reverts to θ and can hit zero",
                                           "Five paths at the default parameters (the Feller condition fails)"))


def merton(theme):
    m = sth.Merton(days(3 * YEAR), mu=0.08, sigma=0.15, lmbda=4, jump_mu=-0.06, var=0.03**2, seed=1)
    return m.transform().sth.paths(model=m, theme=theme, yaxis_title="price",
                                   **title("Jumps pull the price down; between them it climbs faster",
                                           "λ = 4 jumps a year, mean jump −6% in log; μ = 8%, σ = 15%"))


def levy(theme):
    prices = sth.LevyStable(20_000, alpha=1.7, seed=2).transform()
    return prices.sth.tails(theme=theme, **title("Lévy tails fall like a power law; the normal's fall off a cliff",
                                                 "20,000 daily log returns, α = 1.7 (log scale)"))


def seasonal_mean(m, start, drift):
    """start exp(drift t) times the seasonal factor, at each row's time."""
    t = np.arange(1, m.length + 1) * m.delta
    return start * np.exp(drift * t + m.amplitude * (np.cos(2 * np.pi * m.omega * (t - m.peak))
                                                     - np.cos(2 * np.pi * m.omega * m.peak)))


def seasonal(theme):
    m = sth.Seasonal(days(3 * YEAR), 400, mu=0.05, sigma=0.15, amplitude=0.15, omega=1.0, peak=0.25, seed=3)
    return m.transform().sth.fan(mean=seasonal_mean(m, 100, m.mu), theme=theme, yaxis_title="price",
                                 **title("A fixed season around a GBM trend: the mean peaks at the same time every year"))


def cyclical(theme):
    m = sth.Cyclical(days(12 * YEAR), 3, mu=0.05, sigma=0.12, amplitude=0.2, period=4.0, halflife=4.0, seed=8)
    return m.transform().sth.paths(model=m, theme=theme, yaxis_title="price",
                                   **title("Random cycles of about 4 years: each path has its own timing and size"))


JUMPS = dict(lmbda=4, jump_mu=-0.06, var=0.03**2)
SEASON = dict(amplitude=0.15, omega=1.0, peak=0.25)
CYCLE = dict(amplitude=0.2, period=4.0, halflife=4.0)


def bates(theme):
    m = sth.Bates(days(3 * YEAR), 2, rho=-0.7, seed=2, **JUMPS)
    return m.transform().sth.paths(model=m, theme=theme, yaxis_title="price",
                                   **title("Bates: Heston's random volatility, plus jumps",
                                           "λ = 4 jumps a year, mean jump −6% in log; ρ = −0.7"))


def seasonal_heston(theme):
    m = sth.SeasonalHeston(days(3 * YEAR), 400, rho=-0.7, seed=3, **SEASON)
    return m.transform().sth.fan(mean=seasonal_mean(m, m.start_value, m.rf), theme=theme, yaxis_title="price",
                                 **title("A season on Heston: the mean peaks every year",
                                         "400 paths; Heston's defaults with ρ = −0.7"))


def cyclical_heston(theme):
    m = sth.CyclicalHeston(days(12 * YEAR), 3, rho=-0.7, seed=8, **CYCLE)
    return m.transform().sth.paths(model=m, theme=theme, yaxis_title="price",
                                   **title("Cycles of about 4 years on Heston: each path its own cycle and volatility"))


def seasonal_merton(theme):
    m = sth.SeasonalMerton(days(3 * YEAR), 2, mu=0.05, sigma=0.15, seed=3, **SEASON, **JUMPS)
    return m.transform().sth.paths(model=m, theme=theme, yaxis_title="price",
                                   **title("A season on Merton: the price peaks every year and gaps down at each jump"))


def cyclical_merton(theme):
    m = sth.CyclicalMerton(days(12 * YEAR), 3, mu=0.05, sigma=0.12, seed=8, lmbda=1, jump_mu=-0.1, var=0.03**2, **CYCLE)
    return m.transform().sth.paths(model=m, theme=theme, yaxis_title="price",
                                   **title("Cycles of about 4 years with crashes: each dot is a jump"))


def ou(theme):
    mu, x0, kappa = 0.5, 1.0, np.log(2) / (20 / YEAR)  # a 20-day half-life
    m = sth.MeanReverting(days(120), 300, sigma=0.2, start_value=x0, kappa=kappa, mu=mu, seed=1)
    t = np.arange(1, 121) / YEAR
    return m.transform().sth.fan(mean=mu + (x0 - mu) * np.exp(-kappa * t), theme=theme, yaxis_title="level",
                                 **title("Paths pull back to μ = 0.5; half the gap closes every 20 days",
                                         "300 paths from 1.0; the mean is the expected path"))


def cir(theme):
    r0, mu, kappa, sigma = 0.05, 0.03, 0.8, 0.3
    m = sth.CIR(days(5 * YEAR), 500, start_value=r0, mu=mu, kappa=kappa, sigma=sigma, seed=1)
    t = np.arange(1, m.length + 1) / YEAR
    return m.transform().sth.fan(mean=mu + (r0 - mu) * np.exp(-kappa * t), theme=theme, yaxis_title="rate",
                                 **title("Rates revert to μ = 3% and touch zero, never below",
                                         f"500 paths; Feller violated: 2κμ = {2 * kappa * mu:.3f} < σ² = {sigma**2:.2f}"))


def ar(theme):
    x = sth.AutoRegressive(days(300), ar=[1.2, -0.7], seed=1).transform()
    return x.sth.paths(theme=theme, yaxis_title="level",
                       **title("AR(2) with a₁ = 1.2, a₂ = −0.7: the signal swings in irregular cycles"))


def narma(theme):
    y = sth.NARMA(days(300), seed=7).transform()
    return y.sth.paths(theme=theme, yaxis_title="output", **title("NARMA-10: runs of large inputs lift the output"))


def cointegrated(theme):
    model = sth.GeometricBrownianMotion(days(2 * YEAR), 2, mu=0.08, sigma=0.25, seed=5)
    return model.transform(cointegrate=20).sth.paths(
        model=model, theme=theme, yaxis_title="price",
        **title("cointegrate: two GBM legs with a planted edge",
                "μ = 8%, σ = 25%; below, their log spread, with a 20-day half-life"))


def cointegrated_legs(theme):
    model = sth.GeometricBrownianMotion(days(3 * YEAR), 5, mu=0.08, sigma=0.25, seed=11)
    return plot.paths({"the model's five legs: no edge": model.transform(),
                       "cointegrate = 20 days: every pair reverts": model.transform(cointegrate=20)}, theme=theme,
                      **title("Five legs that share one trend: the default weights tie every leg to the first"))


def ohlc(theme):
    bates = sth.Bates(days(63), 2, rho=-0.7, lmbda=4, jump_mu=-0.06, var=0.03**2, seed=2)
    return bates.transform(cointegrate=20, ohlc=0.3).sth.ohlc(
        theme=theme, yaxis_title="price",
        **title("OHLC bars around a cointegrated Bates pair", "30% of each day's variance overnight"))


def regimes(theme):
    gauss = pv.Bicop(family=pv.families.gaussian, parameters=np.array([[0.7]]))
    clayton = pv.Bicop(family=pv.families.clayton, parameters=np.array([[3.0]]))
    market = sth.Regimes(
        {'calm': sth.GeometricBrownianMotion(sigma=0.10, mu=0.08), 'volatile': sth.Heston(rho=-0.7),
         'crash': sth.Merton(sigma=0.25, lmbda=25, jump_mu=-0.03, var=0.02**2, mu=-0.2)},
        durations={'calm': 250, 'volatile': 40, 'crash': 10}, switch=[[0, 1, 0], [0.8, 0, 0.2], [0, 1, 0]],
        length=days(2520), num_paths=2, seed=1,
    )
    prices = market.transform(copula={'calm': gauss, 'volatile': gauss, 'crash': clayton})
    return prices.sth.paths(model=market, theme=theme, yaxis_title="price",
                            **title("Regimes: calm, volatile and crash spells, each with its own model and copula",
                                    "Shaded: volatile (light) and crash (dark) spells"))


# name: (draw, height in px)
CHARTS = {
    "quickstart": (quickstart, 380), "dependence": (dependence, 420), "matrix-paths": (matrix_paths, 380),
    "copula-paths": (copula_paths, 400), "vine-paths": (vine_paths, 360), "gbm": (gbm, 400),
    "heston": (heston, 520), "merton": (merton, 400), "levy": (levy, 400), "seasonal": (seasonal, 400),
    "cyclical": (cyclical, 500), "bates": (bates, 520), "seasonal-heston": (seasonal_heston, 400),
    "cyclical-heston": (cyclical_heston, 600), "seasonal-merton": (seasonal_merton, 400),
    "cyclical-merton": (cyclical_merton, 500), "ou": (ou, 380), "cir": (cir, 400), "ar": (ar, 360),
    "narma": (narma, 360), "cointegrated": (cointegrated, 500), "cointegrated-legs": (cointegrated_legs, 400),
    "ohlc": (ohlc, 400), "regimes": (regimes, 420),
}


def save(name, draw, height, width=800):
    """docs/static/{name}-{light,dark}.svg, with plotly's random ids pinned so a rerun changes nothing."""
    for theme in ("light", "dark"):
        fig = draw(theme)
        # Room for the title (and subtitle) above what the chart keeps for its legend
        fig.update_layout(margin_t=(fig.layout.margin.t or 50) + (70 if fig.layout.title.subtitle.text else 50))
        for i, trace in enumerate(fig.data):
            trace.uid = f"t{i}"  # else plotly.js draws a random one into each trace's class
        svg = fig.to_image(format="svg", width=width, height=height)
        uid = re.search(rb"clip([0-9a-f]{6})", svg).group(1)
        (OUT / f"{name}-{theme}.svg").write_bytes(re.sub(rb"(clip|legend|defs-)" + uid, rb"\1sth", svg))


if __name__ == "__main__":
    import sys

    import warnings

    warnings.filterwarnings("ignore", message="The kopts argument")  # plotly's, harmless with a server
    kaleido.start_sync_server(silence_warnings=True)  # one browser for every chart
    try:
        for name in sys.argv[1:] or CHARTS:
            save(name, *CHARTS[name])
            print(name)
    finally:
        kaleido.stop_sync_server(silence_warnings=True)
