"""
Plotly charts of synthetica's output: pip install python-synthetica[plot].

Every price table gets them as `.sth`: `model.transform().sth.paths()`, and
`.fan()`, `.ranks()`, `.crashes()`, `.tails()`, `.ohlc()`. Each returns a plotly
Figure to show, save or serve (in Dash, for example). The functions here take
the same arguments, and also a dict {title: prices}, which draws one panel per
entry side by side. Keyword arguments they do not name go to the figure's
layout (`title="..."`, `height=400`). `theme` is 'light' or 'dark'; the plotly
templates 'synthetica' and 'synthetica_dark' carry the same look.

Example
-------
>>> import synthetica as sth
>>> model = sth.Heston(504, 3, seed=4)
>>> model.transform().sth.paths(model=model).show()   # prices, and the variance below
"""
import numpy as np
import pandas as pd
from scipy.stats import norm

try:
    import plotly.graph_objects as go
    import plotly.io as pio
    from plotly.subplots import make_subplots
except ImportError as e:  # pragma: no cover
    raise ImportError("synthetica's charts need plotly: pip install python-synthetica[plot]") from e

# The README palette: three categorical slots validated in both modes (the
# light aqua is under 3:1 on the surface, so lines are labelled directly)
THEMES = {
    "light": dict(
        surface="#fcfcfb", ink="#0b0b0b", ink2="#52514e", muted="#898781",
        grid="#e1e0d9", axis="#c3c2b7", band="#b7d3f6",
        series=["#2a78d6", "#eb6834", "#1baf7a"],
    ),
    "dark": dict(
        surface="#1a1a19", ink="#ffffff", ink2="#c3c2b7", muted="#898781",
        grid="#2c2c2a", axis="#383835", band="#184f95",
        series=["#3987e5", "#d95926", "#199e70"],
    ),
}
TEMPLATES = {"light": "synthetica", "dark": "synthetica_dark"}

for _theme, _name in TEMPLATES.items():
    _t = THEMES[_theme]
    _axis = dict(linecolor=_t["axis"], tickcolor=_t["axis"], ticks="outside", zeroline=False,
                 title_font=dict(color=_t["ink2"]))
    pio.templates[_name] = go.layout.Template(layout=dict(
        paper_bgcolor=_t["surface"], plot_bgcolor=_t["surface"], colorway=_t["series"],
        font=dict(family="Inter, Helvetica Neue, Helvetica, Arial, sans-serif", size=12, color=_t["ink2"]),
        title=dict(x=0, xanchor="left", font=dict(color=_t["ink"], size=16),
                   subtitle=dict(font=dict(color=_t["ink2"], size=12))),
        xaxis=dict(showgrid=False, **_axis),
        yaxis=dict(gridcolor=_t["grid"], **_axis),
        legend=dict(orientation="h", x=0, y=1.02, yanchor="bottom", font=dict(color=_t["ink2"])),
        hovermode="x unified",
        margin=dict(l=60, r=110, t=50, b=50),
    ))


def _start(fig, theme):
    """The theme's colours, and `fig` or a new figure in the theme."""
    if theme not in THEMES:
        raise ValueError(f"theme is 'light' or 'dark', not {theme!r}.")
    return THEMES[theme], go.Figure(layout=dict(template=TEMPLATES[theme])) if fig is None else fig


def _side_by_side(chart, panels: dict, theme, layout, **kwargs) -> go.Figure:
    """One panel per entry of {title: prices}, side by side, sharing their y axis."""
    _start(None, theme)
    fig = make_subplots(1, len(panels), subplot_titles=list(panels), shared_yaxes=True, horizontal_spacing=0.06)
    fig.update_layout(template=TEMPLATES[theme], margin=dict(r=50, t=80), legend_y=1.1)  # legend above panel titles
    fig.update_annotations(font=dict(size=12, color=THEMES[theme]["ink2"]))  # the panel titles
    for j, data in enumerate(panels.values()):
        chart(data, fig=fig, row=1, col=j + 1, theme=theme, **kwargs)
    return fig.update_layout(**layout)


def _frame(data) -> pd.DataFrame:
    return data.to_frame() if isinstance(data, pd.Series) else data


def _legend(fig) -> set:
    """The names that already have a legend entry: a path drawn in two panels gets one entry for both."""
    return {tr.name for tr in fig.data if tr.showlegend is not False}


def _first(shown: set, name) -> bool:
    """Whether `name` gets its legend entry now (its first trace), noting it."""
    new = name not in shown
    shown.add(name)
    return new


def _color(t, j, color):
    """Path j's colour: the palette's first three, then muted; or `color` (a slot or any colour) for all."""
    if color is None:
        return t["series"][j] if j < 3 else t["muted"]
    return t["series"][color] if isinstance(color, int) else color


def _end_labels(fig, x, ys, texts, t, span, row, col, gap=0.08):
    """Labels just right of the line ends, pushed apart by at least `gap` of the y span."""
    last = -np.inf
    for i in np.argsort(ys):
        y = max(ys[i], last + gap * span)
        fig.add_annotation(x=x, y=y, text=str(texts[i]), xanchor="left", xshift=6, showarrow=False,
                           font=dict(color=t["ink2"], size=11), row=row, col=col)
        last = y


def _lines(fig, df, t, labels, color, row, col):
    """
    One line per column, end labels for two to four. A name already drawn keeps
    its colour (so panels agree with their shared legend entry).
    """
    shown = _legend(fig)
    drawn = {tr.name: tr.line.color for tr in fig.data if tr.type == "scatter" and tr.mode == "lines"}
    for j, name in enumerate(map(str, df.columns)):
        c = _color(t, j, color) if color is not None else drawn.get(name, _color(t, j, None))
        thin = color is None and c == t["muted"]
        fig.add_trace(go.Scatter(x=df.index, y=df.iloc[:, j], name=name, mode="lines", zorder=0 if thin else 1,
                                 legendgroup=name, showlegend=_first(shown, name) and df.shape[1] > 1,
                                 line=dict(color=c, width=1 if thin else 2)), row=row, col=col)
    if (2 <= df.shape[1] <= 4) if labels is None else labels:
        y = df.to_numpy(dtype=float)
        _end_labels(fig, df.index[-1], y[-1], list(df.columns), t, np.nanmax(y) - np.nanmin(y), row, col)


# What a model keeps after transform, each drawn in a panel under its prices
STATES = {"variance": "variance", "cycle": "cycle (log)", "spreads": "spread (log)"}


def paths(prices, model=None, labels=None, color=None, fig=None, row=None, col=None, theme="light",
          **layout) -> go.Figure:
    """
    One line per column (path) on the index. The first three take the palette's
    colours and the rest a thin muted grey; `color` (a palette slot 0 to 2, or
    any colour) draws them all in one. Up to four are labelled at their ends
    (`labels` forces it on or off), and all of them in the legend.

    `model`, the model whose `transform` gave `prices`, adds what it kept: a
    panel each for its `variance`, `cycle` and `spreads`, a dot on each day of
    its `jumps`, and its `regime`'s spells shaded (every regime but the first,
    darker for later ones). Not with `fig`.
    """
    if isinstance(prices, dict):
        return _side_by_side(paths, prices, theme, layout, labels=False, color=color)
    if model is not None and fig is not None:
        raise ValueError("model= draws its own panels: pass it without fig.")
    t, fig = _start(fig, theme)
    df = _frame(prices)
    last = getattr(model, "_prices", None)
    if last is not None and not _frame(last).equals(df):
        raise ValueError("model= draws what the model kept from its last transform, which did not give these "
                         "prices: plot them as model.transform(...).sth.paths(model=model).")
    if isinstance(getattr(model, "regime", None), pd.DataFrame):
        raise ValueError("Shading needs one regime chain for all paths (Regimes with shared=True): plot each "
                         "path's own regime separately, or plot without model=.")
    states = [] if model is None else [
        (title, _frame(getattr(model, attr))) for attr, title in STATES.items()
        if isinstance(getattr(model, attr, None), (pd.Series, pd.DataFrame))
    ]
    if states:
        fig = make_subplots(len(states) + 1, 1, shared_xaxes=True, vertical_spacing=0.04,
                            row_heights=[2] + [1] * len(states))
        fig.update_layout(template=TEMPLATES[theme])
        row, col = 1, 1
    _lines(fig, df, t, labels, color, row, col)
    for i, (title, state) in enumerate(states):
        # The paths' own states keep their colours (by name); other series (spreads) are grey
        same = list(state.columns) == list(df.columns)
        _lines(fig, state, t, False, color if same else t["ink2"], i + 2, 1)
        fig.update_yaxes(title_text=title, row=i + 2, col=1)
    jumps = getattr(model, "jumps", None)
    if isinstance(jumps, (pd.Series, pd.DataFrame)):
        on = _frame(jumps).to_numpy() != 0
        shown = _legend(fig)
        for j, name in enumerate(df.columns):
            fig.add_trace(go.Scatter(x=df.index[on[:, j]], y=df[name][on[:, j]], mode="markers", name="jumps",
                                     legendgroup="jumps", showlegend=_first(shown, "jumps"),
                                     marker=dict(color=t["ink"], size=7, line=dict(color=t["surface"], width=1.5))),
                          row=row, col=col)
    regime = getattr(model, "regime", None)
    if isinstance(regime, pd.Series):
        codes, names = regime.cat.codes.to_numpy(), regime.cat.categories
        starts = np.flatnonzero(np.r_[True, codes[1:] != codes[:-1]])
        ends = np.r_[starts[1:], len(codes) - 1]
        shown, spells = set(), []
        for a, b in zip(starts, ends):
            k = codes[a]
            if k > 0:  # the full height of every panel, on the shared dates
                spells.append(dict(type="rect", xref="x", yref="paper", x0=df.index[a], x1=df.index[b], y0=0, y1=1,
                                   fillcolor=t["muted"], opacity=0.15 + 0.3 * (k - 1) / max(len(names) - 2, 1),
                                   line=dict(width=0), layer="below", name=str(names[k]), legendgroup=str(names[k]),
                                   showlegend=_first(shown, k)))
        fig.update_layout(shapes=list(fig.layout.shapes) + spells)  # one update: add_vrect per spell is quadratic
    return fig.update_layout(**layout)


def fan(prices, mean=None, q=(5, 95), thin=6, fig=None, row=None, col=None, theme="light", **layout) -> go.Figure:
    """
    Many paths as a fan: the band between their `q` percentiles at each row,
    their median, `thin` of the paths drawn thin, and `mean` (a Series or array
    on the same index, such as the exact mean) when given.
    """
    if isinstance(prices, dict):
        return _side_by_side(fan, prices, theme, layout, q=q, thin=thin)
    t, fig = _start(fig, theme)
    df = _frame(prices)
    shown = _legend(fig)
    lo, med, hi = np.percentile(df.to_numpy(dtype=float), [q[0], 50, q[1]], axis=1)
    band = f"{q[0]:g}–{q[1]:g}% of paths"
    fig.add_trace(go.Scatter(x=df.index, y=hi, mode="lines", line=dict(width=0), name=band, legendgroup=band,
                             showlegend=False), row=row, col=col)
    fig.add_trace(go.Scatter(x=df.index, y=lo, mode="lines", line=dict(width=0), fill="tonexty",
                             fillcolor=t["band"], name=band, legendgroup=band, showlegend=_first(shown, band)),
                  row=row, col=col)
    for j in range(min(thin, df.shape[1])):
        fig.add_trace(go.Scatter(x=df.index, y=df.iloc[:, j], mode="lines", opacity=0.3, showlegend=False,
                                 line=dict(color=t["series"][0], width=1), hoverinfo="skip"), row=row, col=col)
    lines = [("median", med, t["series"][0])]
    if mean is not None:
        # A Series sits on its own dates; an array needs one value per row
        mean = np.asarray(mean.reindex(df.index) if isinstance(mean, pd.Series) else mean, dtype=float)
        if mean.shape != (len(df),):
            raise ValueError(f"mean needs one value per row of prices ({len(df)}), not shape {mean.shape}.")
        lines.append(("mean", mean, t["series"][1]))
    for name, y, c in lines:
        fig.add_trace(go.Scatter(x=df.index, y=y, name=name, mode="lines", line=dict(color=c, width=2),
                                 legendgroup=name, showlegend=_first(shown, name)), row=row, col=col)
    ends = [hi[-1], lo[-1]] + [y[-1] for _, y, _ in lines]
    texts = [f"{q[1]:g}% quantile", f"{q[0]:g}% quantile"] + [name for name, _, _ in lines]
    _end_labels(fig, df.index[-1], np.array(ends), texts, t, np.max(hi) - np.min(lo), row, col)
    return fig.update_layout(**layout)


def _log_returns(prices) -> pd.DataFrame:
    return np.log(_frame(prices).astype(float)).diff().iloc[1:]


def ranks(prices, q=0.05, fig=None, row=None, col=None, theme="light", **layout) -> go.Figure:
    """
    Two paths' daily log-return ranks, scaled into (0, 1): a sample of their
    copula. The days both are in their worst or best `q` stand out in the
    corners, which tail dependence fills.
    """
    if isinstance(prices, dict):
        return _side_by_side(ranks, prices, theme, layout, q=q)
    t, fig = _start(fig, theme)
    r = _log_returns(prices)
    if r.shape[1] != 2:
        raise ValueError("ranks takes two paths.")
    u = r.rank() / (len(r) + 1)
    corner = (u < q).all(axis=1) | (u > 1 - q).all(axis=1)
    shown = _legend(fig)
    for x0 in (0, 1 - q):
        fig.add_shape(type="rect", x0=x0, x1=x0 + q, y0=x0, y1=x0 + q, fillcolor=t["band"], line_width=0,
                      layer="below", row=row, col=col)
    for name, on, c, size in (("other days", ~corner, t["series"][0], 3),
                              (f"both in their worst or best {q:.0%}", corner, t["series"][1], 5)):
        fig.add_trace(go.Scatter(x=u.iloc[:, 0][on], y=u.iloc[:, 1][on], mode="markers", name=name,
                                 legendgroup=name, showlegend=_first(shown, name),
                                 marker=dict(color=c, size=size, opacity=0.6 if size == 3 else 1, line_width=0)),
                      row=row, col=col)
    x = fig.get_subplot(row, col).yaxis.anchor if row is not None else "x"  # square: one rank, one length
    fig.update_xaxes(range=[0, 1], constrain="domain", title_text=f"{r.columns[0]}, return rank", row=row, col=col)
    fig.update_yaxes(range=[0, 1], title_text=f"{r.columns[1]}, return rank", scaleanchor=x, row=row, col=col)
    return fig.update_layout(hovermode="closest", **layout)


def crashes(prices, q=0.05, fig=None, row=None, col=None, theme="light", **layout) -> go.Figure:
    """The paths, with a dot on each day all of them are in their worst `q` of daily log returns."""
    if isinstance(prices, dict):
        return _side_by_side(crashes, prices, theme, layout, q=q)
    t, fig = _start(fig, theme)
    df = _frame(prices)
    _lines(fig, df, t, None if row is None else False, None, row, col)
    r = _log_returns(df)
    days = r.index[(r <= r.quantile(q)).all(axis=1)]
    name, shown = f"all in their worst {q:.0%}", _legend(fig)
    for c in df.columns:
        fig.add_trace(go.Scatter(x=days, y=df.loc[days, c], mode="markers", name=name, legendgroup=name,
                                 showlegend=_first(shown, name), marker=dict(color=t["ink"], size=6)),
                      row=row, col=col)
    return fig.update_layout(**layout)


def tails(prices, fig=None, row=None, col=None, theme="light", **layout) -> go.Figure:
    """
    How often a daily log return is larger than x in size, P(|r| > x), on a
    log scale, for all paths together, against a normal with the same median
    and interquartile range: fat tails fall slowly, the normal's off a cliff.
    """
    if isinstance(prices, dict):
        return _side_by_side(tails, prices, theme, layout)
    t, fig = _start(fig, theme)
    r = _log_returns(prices).to_numpy().ravel()
    r = r[np.isfinite(r)]
    n, size = len(r), np.sort(np.abs(r))
    # The i-th smallest size has P(|r| > x) = (n - i) / n. ponytail: 2,000 points, log-spaced in n - i,
    # draw the curve on the log scale (every point would be one per return: 67 MB at 2,520 x 1,000)
    i = np.unique(np.clip(np.round(n - np.geomspace(1, n, 2000)).astype(int), 0, n - 1))
    curves = [("the paths", size[i], (n - i) / n, t["series"][0])]
    q1, med, q3 = np.quantile(r, [0.25, 0.5, 0.75])
    s = (q3 - q1) / (2 * norm.ppf(0.75))
    if s > 0:  # no spread, no normal to compare with
        x = np.linspace(0, size[-1], 400)
        curves.append(("normal, same median and IQR", x, norm.sf(x, med, s) + norm.cdf(-x, med, s), t["series"][1]))
    shown = _legend(fig)
    for name, xs, ys, c in curves:
        fig.add_trace(go.Scatter(x=100 * xs, y=ys, mode="lines", name=name, legendgroup=name,
                                 showlegend=_first(shown, name), line=dict(color=c, width=2)), row=row, col=col)
    fig.update_xaxes(title_text="x, size of a daily log return (%)", row=row, col=col)
    fig.update_yaxes(type="log", range=[np.log10(0.5 / n), 0.1], dtick=1, exponentformat="power",
                     title_text="P(|r| > x)", row=row, col=col)
    return fig.update_layout(**layout)


def ohlc(bars, color=None, fig=None, row=None, col=None, theme="light", **layout) -> go.Figure:
    """
    Open, high, low and close bars from a price model's `transform(ohlc=...)`,
    one colour per path (or `color`, as in `paths`).
    """
    if isinstance(bars, dict):
        return _side_by_side(ohlc, bars, theme, layout, color=color)
    t, fig = _start(fig, theme)
    legs = {"bars": bars} if bars.columns.nlevels == 1 else {
        name: bars.xs(name, axis=1, level=1) for name in bars["Close"].columns
    }
    shown = _legend(fig)
    for j, (name, b) in enumerate(legs.items()):
        c = _color(t, j, color)
        fig.add_trace(go.Ohlc(x=b.index, open=b["Open"], high=b["High"], low=b["Low"], close=b["Close"],
                              name=str(name), legendgroup=str(name), showlegend=_first(shown, str(name)),
                              increasing_line_color=c, decreasing_line_color=c), row=row, col=col)
    fig.update_xaxes(rangeslider_visible=False, row=row, col=col)
    if isinstance(bars.index, pd.DatetimeIndex) and (bars.index.day_of_week < 5).all():
        fig.update_xaxes(rangebreaks=[dict(bounds=["sat", "mon"])], row=row, col=col)  # business days: no gaps
    return fig.update_layout(**layout)
