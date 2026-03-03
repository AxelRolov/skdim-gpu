"""
Intrinsic dimension estimation module for skdim-gpu.

Provides native GPU-accelerated estimators that run entirely on the
selected backend (numpy / cupy / torch).
"""

from .base import BaseEstimator, BaseLocalEstimator
from .corrint import CorrInt
from .danco import DANCo
from .ess import ESS
from .fishers import FisherS
from .lpca import lPCA
from .mada import MADA
from .mind_ml import MiND_ML
from .mle import MLE
from .twonn import TwoNN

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
