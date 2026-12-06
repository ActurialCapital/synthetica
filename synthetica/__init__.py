# =============================================================================
# Synthetica Module
# =============================================================================

from .config import SyntheticConfig
from .stats import nearest_positive_definite, cointegrate
from .decorators import callback
from .base import BaseSynthetic
from .models import *
from .regimes import Regimes

import warnings as _warnings

import pandas as _pd

AR = AutoRegressive
CAR = MeanReverting
OrnsteinUhlenbeck = MeanReverting


def __getattr__(name):
    # sth.plot without importing plotly with synthetica
    if name == "plot":
        import importlib  # not `from . import plot`: its hasattr check would call this again
        return importlib.import_module(".plot", __name__)
    raise AttributeError(f"module 'synthetica' has no attribute {name!r}")


def _chart(name):
    def chart(self, *args, **kwargs):
        from . import plot  # plotly loads only when a chart is drawn
        return getattr(plot, name)(self._obj, *args, **kwargs)
    chart.__name__ = name
    chart.__doc__ = f"synthetica.plot.{name} of this price table (plotly): see help(synthetica.plot.{name})."
    return chart


class _Charts:
    """synthetica's charts of a price table: .paths(), .fan(), .ranks(), .crashes(), .tails(), .ohlc()."""

    def __init__(self, obj):
        self._obj = obj

    paths, fan, ranks, crashes, tails, ohlc = map(_chart, ("paths", "fan", "ranks", "crashes", "tails", "ohlc"))


with _warnings.catch_warnings():
    if getattr(getattr(_pd.DataFrame, "sth", None), "__module__", None) == __name__:
        _warnings.simplefilter("ignore", UserWarning)  # a reload (Jupyter's autoreload) replaces our own
    _pd.api.extensions.register_dataframe_accessor("sth")(_Charts)
    _pd.api.extensions.register_series_accessor("sth")(_Charts)

__all__ = [
    "SyntheticConfig",
    "BaseSynthetic",
    "GeometricBrownianMotion",
    "Heston",
    "Merton",
    "LevyStable",
    "CIR",
    "MeanReverting",
    "CAR",
    "OrnsteinUhlenbeck",
    "AR",
    "AutoRegressive",
    "NARMA",
    "Seasonal",
    "Cyclical",
    "Bates",
    "SeasonalHeston",
    "CyclicalHeston",
    "SeasonalMerton",
    "CyclicalMerton",
    "Regimes",
    "cointegrate",
    "nearest_positive_definite",
]
