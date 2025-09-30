"""
Intrinsic dimension estimation module for skdim-gpu.

Provides GPU-accelerated wrappers for scikit-dimension estimators
with optimized preprocessing pipelines and seamless fallbacks.
"""

from .base import BaseEstimator
from .global_estimators import (
    DANCo,
    TwoNN,
    MiND_ML,
    FisherS,
    CorrInt,
    ESS,
    MLE,
    MADA
)
from .local_estimators import (
    lPCA,
    ESS_local,
    CorrInt_local
)

__all__ = [
    "BaseEstimator",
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
    "ESS_local",
    "CorrInt_local",
]
