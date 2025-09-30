"""
GPU-accelerated local intrinsic dimension estimators.

Provides wrappers for scikit-dimension local estimators that compute
pointwise dimensionality estimates with GPU-accelerated preprocessing.
"""

import numpy as np
from typing import Optional, Any

from .base import BaseEstimator
from ..utils.logging import get_logger

logger = get_logger(__name__)

# Import skdim estimators with fallback handling
try:
    import skdim
    SKDIM_AVAILABLE = True
except ImportError as e:
    logger.error(f"scikit-dimension not available: {e}")
    skdim = None
    SKDIM_AVAILABLE = False


class lPCA(BaseEstimator):
    """
    GPU-accelerated local PCA estimator.
    
    lPCA estimates local intrinsic dimensionality using PCA in
    neighborhoods around each point.
    
    Parameters
    ----------
    ver : str, default='FO'
        Version of the algorithm ('FO' for Fukunaga-Olsen, 'fan' for Fan et al.).
    device : str, default="auto"
        Device specification ("auto", "cpu", "cuda").
    backend : str, default="auto"
        Backend specification ("auto", "numpy", "cupy", "faiss", "torch").
    **kwargs
        Additional arguments passed to the underlying skdim estimator.
    """
    
    def __init__(
        self,
        ver: str = 'FO',
        device: str = "auto",
        backend: str = "auto",
        **kwargs
    ):
        self.ver = ver
        
        super().__init__(
            device=device,
            backend=backend,
            ver=ver,
            **kwargs
        )
    
    def _create_skdim_estimator(self) -> Any:
        """Create lPCA estimator."""
        if not SKDIM_AVAILABLE:
            raise ImportError("scikit-dimension is required for lPCA estimator")
        
        return skdim.id.lPCA(**self.skdim_kwargs)
    
    def _get_estimator_name(self) -> str:
        return "lPCA"


class ESS_local(BaseEstimator):
    """
    GPU-accelerated local ESS (Expected Simplex Skewness) estimator.
    
    ESS_local estimates local intrinsic dimensionality by analyzing
    the skewness of simplices in neighborhoods around each point.
    
    Parameters
    ----------
    d : int, default=1
        Dimension parameter for simplex construction.
    device : str, default="auto"
        Device specification ("auto", "cpu", "cuda").
    backend : str, default="auto"
        Backend specification ("auto", "numpy", "cupy", "faiss", "torch").
    **kwargs
        Additional arguments passed to the underlying skdim estimator.
    """
    
    def __init__(
        self,
        d: int = 1,
        device: str = "auto",
        backend: str = "auto",
        **kwargs
    ):
        self.d = d
        
        super().__init__(
            device=device,
            backend=backend,
            d=d,
            **kwargs
        )
    
    def _create_skdim_estimator(self) -> Any:
        """Create ESS estimator for local use."""
        if not SKDIM_AVAILABLE:
            raise ImportError("scikit-dimension is required for ESS estimator")
        
        return skdim.id.ESS(**self.skdim_kwargs)
    
    def _get_estimator_name(self) -> str:
        return "ESS (local)"


class CorrInt_local(BaseEstimator):
    """
    GPU-accelerated local Correlation Integral estimator.
    
    CorrInt_local estimates local intrinsic dimensionality using the
    correlation integral approach in neighborhoods around each point.
    
    Parameters
    ----------
    k1 : int, default=10
        Lower bound for neighbor count.
    k2 : int, default=20
        Upper bound for neighbor count.
    device : str, default="auto"
        Device specification ("auto", "cpu", "cuda").
    backend : str, default="auto"
        Backend specification ("auto", "numpy", "cupy", "faiss", "torch").
    **kwargs
        Additional arguments passed to the underlying skdim estimator.
    """
    
    def __init__(
        self,
        k1: int = 10,
        k2: int = 20,
        device: str = "auto",
        backend: str = "auto",
        **kwargs
    ):
        self.k1 = k1
        self.k2 = k2
        
        super().__init__(
            device=device,
            backend=backend,
            k1=k1,
            k2=k2,
            **kwargs
        )
    
    def _create_skdim_estimator(self) -> Any:
        """Create CorrInt estimator for local use."""
        if not SKDIM_AVAILABLE:
            raise ImportError("scikit-dimension is required for CorrInt estimator")
        
        return skdim.id.CorrInt(**self.skdim_kwargs)
    
    def _get_estimator_name(self) -> str:
        return "CorrInt (local)"
