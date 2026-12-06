# =============================================================================
# Synthetica Module
# =============================================================================

from .config import SyntheticConfig
from .stats import nearest_positive_definite, cointegrate
from .decorators import callback
from .base import BaseSynthetic
from .models import *

AR = AutoRegressive
CAR = MeanReverting
OrnsteinUhlenbeck = MeanReverting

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
    "NARMA",
    "Seasonal",
    "Cyclical",
    "Bates",
    "SeasonalHeston",
    "CyclicalHeston",
    "SeasonalMerton",
    "CyclicalMerton",
    "Regimes",
    "cointegrate"
]
