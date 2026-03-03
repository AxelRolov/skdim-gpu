"""
Intrinsic dimension estimation module for skdim-gpu.

Provides native GPU-accelerated estimators that run entirely on the
selected backend (numpy / cupy / torch).
"""

from .base import BaseEstimator, BaseLocalEstimator
from .twonn import TwoNN
from .mle import MLE
from .mada import MADA
from .mind_ml import MiND_ML
from .corrint import CorrInt
from .fishers import FisherS
from .danco import DANCo
from .ess import ESS
from .lpca import lPCA

__all__ = [
    "BaseEstimator",
    "BaseLocalEstimator",
    # Global estimators
    "DANCo",
    "TwoNN",
    "MiND_ML",
    "FisherS",
    "CorrInt",
    "ESS",
    "MLE",
    "MADA",
    # Local estimators
    "lPCA",
]
