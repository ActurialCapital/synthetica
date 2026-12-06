import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm, rankdata

pytest.importorskip("plotly")
from plotly.subplots import make_subplots  # noqa: E402

import synthetica as sth  # noqa: E402
from synthetica import plot  # noqa: E402

LIGHT, DARK = plot.THEMES["light"], plot.THEMES["dark"]
PRICES = sth.GeometricBrownianMotion(300, 4, seed=1).transform()
TIED = np.array([[1, 0.8], [0.8, 1]])


def test_paths():
    # One line per path with its values: the palette's three colours, then muted;
    # each path labelled at its end; one legend entry per path across panels
    fig = PRICES.sth.paths()
    assert [tr.name for tr in fig.data] == list(PRICES.columns)
    assert all(np.array_equal(tr.y, PRICES[c]) for tr, c in zip(fig.data, PRICES.columns))
    assert [tr.line.color for tr in fig.data] == LIGHT["series"] + [LIGHT["muted"]]
    assert sorted(a.text for a in fig.layout.annotations) == sorted(PRICES.columns)
    sub = make_subplots(2, 1)
    plot.paths(PRICES, fig=sub, row=1, col=1)
    plot.paths(PRICES, fig=sub, row=2, col=1)
    assert sum(tr.showlegend is not False for tr in sub.data) == 4
    assert PRICES["path_1"].sth.paths(theme="dark", title="one").data[0].line.color == DARK["series"][0]
    with pytest.raises(ValueError):
        PRICES.sth.paths(theme="blue")


def test_paths_model():
    # model= adds a panel under the prices for each state the model kept, with
    # its values, and a dot on the prices on each day of a jump
    m = sth.CyclicalHeston(300, 2, seed=2)
    fig = m.transform().sth.paths(model=m)
    panels = {tr.yaxis: [] for tr in fig.data}
    for tr in fig.data:
        panels[tr.yaxis].append(tr)
    assert [len(v) for v in panels.values()] == [2, 2, 2]  # prices, variance, cycle
    prices, variance, cycle = panels.values()
    assert np.array_equal(variance[1].y, m.variance["path_2"]) and np.array_equal(cycle[0].y, m.cycle["path_1"])
    assert prices[0].yaxis == "y"

    b = sth.Bates(300, 2, seed=3, lmbda=25)
    fig = b.transform().sth.paths(model=b)
    dots = [tr for tr in fig.data if tr.name == "jumps"]
    for tr, c in zip(dots, ("path_1", "path_2")):
        assert list(tr.x) == list(b.jumps.index[b.jumps[c] != 0]) and len(tr.x) > 5

    g = sth.GeometricBrownianMotion(300, 2, seed=4)
    fig = g.transform(cointegrate=20).sth.paths(model=g)
    assert np.array_equal(fig.data[-1].y, g.spreads.iloc[:, 0]) and fig.data[-1].yaxis == "y2"
    assert len(g.transform().sth.paths(model=g).data) == 2  # no spreads without cointegrate: one panel
    with pytest.raises(ValueError):
        plot.paths(PRICES, model=g, fig=make_subplots(1, 1))
    # The model's states belong to its last transform: other prices raise
    before = g.transform()
    g.transform(cointegrate=20)
    with pytest.raises(ValueError):
        before.sth.paths(model=g)
    bars = b.transform(ohlc=0.3)
    assert len(bars["Close"].sth.paths(model=b).data) == 2 + 2 + 2  # prices, variance, jumps


def test_paths_regimes():
    # A Regimes model: one shaded band per spell of every regime but the first,
    # from the spell's first row to the next spell's, named once in the legend
    schedule = ["calm"] * 5 + ["crash"] * 3 + ["calm"] * 4 + ["volatile"] * 2 + ["crash"] * 6
    models = {name: sth.GeometricBrownianMotion() for name in ("calm", "volatile", "crash")}
    r = sth.Regimes(models, schedule=schedule, length=20, num_paths=2, seed=5)
    fig = r.transform().sth.paths(model=r)
    i = r.index
    assert [(s.x0, s.x1, s.name) for s in fig.layout.shapes] == [
        (i[5], i[8], "crash"), (i[12], i[14], "volatile"), (i[14], i[19], "crash")]
    assert [s.showlegend for s in fig.layout.shapes] == [True, True, False]
    # One chain per path cannot be shaded on one chart: an error, not a chart without regimes
    apart = sth.Regimes(models, durations={"calm": 5, "volatile": 3, "crash": 2}, shared=False,
                        length=20, num_paths=2, seed=5)
    with pytest.raises(ValueError):
        apart.transform().sth.paths(model=apart)


def test_fan():
    # The band is the paths' 5% and 95% quantiles at each row, the median line
    # their median, the mean line the mean given
    many = sth.GeometricBrownianMotion(100, 300, seed=2).transform()
    mean = 100 * np.exp(0.058 * np.arange(1, 101) / 252)
    lines = {}
    for tr in many.sth.fan(mean=mean).data:
        lines.setdefault(tr.name, []).append(np.asarray(tr.y, float))
    top, bottom = lines["5–95% of paths"]
    assert np.allclose(top, many.quantile(0.95, axis=1)) and np.allclose(bottom, many.quantile(0.05, axis=1))
    assert np.allclose(lines["median"][0], many.median(axis=1))
    assert np.allclose(lines["mean"][0], mean)
    # A Series mean sits on its own dates; an array of the wrong length raises
    shuffled = pd.Series(mean, index=many.index)[::-1]
    on_dates = [tr for tr in many.sth.fan(mean=shuffled).data if tr.name == "mean"][0]
    assert np.allclose(on_dates.y, mean)
    with pytest.raises(ValueError):
        many.sth.fan(mean=mean[:-2])


def test_ranks():
    # Each day's two return ranks over n + 1; the days both legs are in their
    # worst or best 5% are the corner points
    legs = sth.GeometricBrownianMotion(1000, 2, seed=3).transform(matrix=TIED)
    r = np.diff(np.log(legs.to_numpy()), axis=0)
    u = rankdata(r, axis=0) / (len(r) + 1)
    corner = (u < 0.05).all(axis=1) | (u > 0.95).all(axis=1)
    other, tails = legs.sth.ranks().data
    assert np.allclose(np.sort(np.r_[other.x, tails.x]), np.sort(u[:, 0]))
    assert len(tails.x) == corner.sum() > 10
    with pytest.raises(ValueError):
        PRICES.sth.ranks()


def test_crashes():
    # A dot on each leg on the days all legs are in their worst 5% of returns
    legs = sth.GeometricBrownianMotion(1000, 2, seed=4).transform(matrix=TIED)
    r = np.diff(np.log(legs.to_numpy()), axis=0)
    days = legs.index[1:][(r <= np.quantile(r, 0.05, axis=0)).all(axis=1)]
    dots = [tr for tr in legs.sth.crashes().data if tr.mode == "markers"]
    assert len(dots) == 2 and len(days) > 10
    for tr, c in zip(dots, legs.columns):
        assert list(tr.x) == list(days) and np.array_equal(tr.y, legs.loc[days, c])


def test_tails():
    # Each point is a return size and the share of all paths' daily log returns
    # larger than it in size, P(|r| > x) = (n - i) / n, at most 2,000 of them
    # (the largest kept); the normal has their median and interquartile range,
    # and is left out when that range is 0
    prices = sth.LevyStable(2000, 2, seed=5).transform()
    r = np.diff(np.log(prices.to_numpy()), axis=0).ravel()
    size, n = np.sort(np.abs(r)), r.size
    paths, normal = prices.sth.tails().data
    i = np.round(n - np.asarray(paths.y) * n).astype(int)
    assert np.allclose(paths.y, (n - i) / n) and np.allclose(paths.x, 100 * size[i])
    assert len(paths.x) <= 2000 < n and i[0] == 0 and i[-1] == n - 1
    q1, med, q3 = np.quantile(r, [0.25, 0.5, 0.75])
    s = (q3 - q1) / (2 * norm.ppf(0.75))
    x = np.asarray(normal.x) / 100
    assert np.allclose(normal.y, norm.sf(x, med, s) + norm.cdf(-x, med, s))
    many = sth.GeometricBrownianMotion(2520, 4, seed=1).transform()  # 10,076 returns, 2,000 points
    assert len(many.sth.tails().data[0].x) <= 2000
    flat = sth.GeometricBrownianMotion(100, seed=1).transform() * 0 + 100.0
    assert [tr.name for tr in flat.sth.tails().data] == ["the paths"]


def test_ohlc():
    # One OHLC trace per leg with its open, high, low and close
    bars = sth.Bates(60, 2, seed=6).transform(ohlc=0.3)
    for tr, leg in zip(bars.sth.ohlc().data, ("path_1", "path_2")):
        for field in ("open", "high", "low", "close"):
            assert np.array_equal(getattr(tr, field), bars[field.capitalize()][leg])
    single = sth.GeometricBrownianMotion(60, seed=7).transform(ohlc=0.3)
    assert np.array_equal(single.sth.ohlc().data[0].high, single["High"])
    # Business days leave the weekends out of the axis; calendar days keep them
    assert not single.sth.ohlc().layout.xaxis.rangebreaks
    weekdays = sth.GeometricBrownianMotion(60, freq="B", seed=7).transform(ohlc=0.3)
    assert tuple(weekdays.sth.ohlc().layout.xaxis.rangebreaks[0].bounds) == ("sat", "mon")


def test_side_by_side():
    # A dict draws one titled panel per entry, side by side, one legend entry per path
    m = sth.GeometricBrownianMotion(200, 2, seed=8)
    fig = plot.paths({"apart": m.transform(), "tied": m.transform(matrix=TIED)}, title="two")
    assert [a.text for a in fig.layout.annotations] == ["apart", "tied"]
    assert [tr.xaxis for tr in fig.data] == ["x", "x", "x2", "x2"]
    assert sum(tr.showlegend is not False for tr in fig.data) == 2
    assert fig.layout.title.text == "two"
    # A path keeps its colour in every panel, whatever the column order
    prices = m.transform()
    fig = plot.paths({"A": prices[["path_1", "path_2"]], "B": prices[["path_2", "path_1"]]})
    colors = {}
    for tr in fig.data:
        colors.setdefault(tr.name, set()).add(tr.line.color)
    assert colors == {"path_1": {LIGHT["series"][0]}, "path_2": {LIGHT["series"][1]}}


@pytest.mark.parametrize("chart", ["fan", "ranks", "crashes", "tails", "ohlc"])
def test_side_by_side_every_chart(chart):
    # Every chart takes a dict, one titled panel per entry (the panel titles
    # come first among the annotations; fan labels its quantiles after them)
    prices = PRICES[["path_1", "path_2"]]
    if chart == "ohlc":
        prices = sth.GeometricBrownianMotion(60, 2, seed=7).transform(ohlc=0.3)
    fig = getattr(plot, chart)({"A": prices, "B": prices})
    assert [a.text for a in fig.layout.annotations][:2] == ["A", "B"]
    assert {tr.xaxis for tr in fig.data} == {"x", "x2"}


def test_reload_is_quiet():
    # Jupyter's autoreload re-imports synthetica: replacing its own accessor is not a clash
    import subprocess
    import sys
    code = ("import importlib, warnings, synthetica; warnings.simplefilter('error'); "
            "importlib.reload(synthetica)")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_plotly_loads_on_first_chart():
    # import synthetica works without plotly: the charts load it when first drawn
    import subprocess
    import sys
    code = ("import sys, synthetica as sth; assert 'plotly' not in sys.modules; "
            "sth.plot.paths; assert 'plotly' in sys.modules")
    subprocess.run([sys.executable, "-c", code], check=True)
