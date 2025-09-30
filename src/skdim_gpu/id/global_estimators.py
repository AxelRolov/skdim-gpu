"""
GPU-accelerated global intrinsic dimension estimators.

Provides wrappers for scikit-dimension global estimators with
GPU-accelerated preprocessing for improved performance.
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


class DANCo(BaseEstimator):
    """
    GPU-accelerated DANCo (Dimensionality from Angle and Norm Concentration) estimator.
    
    DANCo estimates intrinsic dimensionality by analyzing the concentration
    of angles and norms in high-dimensional data.
    
    Parameters
    ----------
    fractal : bool, default=True
        Whether to use fractal dimension estimation.
    D : int, default=10
        Number of reference points.
    ver : str, default='DANCo'
        Version of the algorithm ('DANCo' or 'DANCo_fast').
    device : str, default="auto"
        Device specification ("auto", "cpu", "cuda").
    backend : str, default="auto"
        Backend specification ("auto", "numpy", "cupy", "faiss", "torch").
    **kwargs
        Additional arguments passed to the underlying skdim estimator.
    """
    
    def __init__(
        self,
        fractal: bool = True,
        D: int = 10,
        ver: str = 'DANCo',
        device: str = "auto",
        backend: str = "auto",
        **kwargs
    ):
        self.fractal = fractal
        self.D = D
        self.ver = ver
        
        super().__init__(
            device=device,
            backend=backend,
            fractal=fractal,
            D=D,
            ver=ver,
            **kwargs
        )
    
    def _create_skdim_estimator(self) -> Any:
        """Create DANCo estimator."""
        if not SKDIM_AVAILABLE:
            raise ImportError("scikit-dimension is required for DANCo estimator")
        
        return skdim.id.DANCo(**self.skdim_kwargs)
    
    def _get_estimator_name(self) -> str:
        return "DANCo"


class TwoNN(BaseEstimator):
    """
    GPU-accelerated TwoNN (Two Nearest Neighbors) estimator.
    
    TwoNN estimates intrinsic dimensionality based on the ratio of distances
    to the first and second nearest neighbors.
    
    Parameters
    ----------
    device : str, default="auto"
        Device specification ("auto", "cpu", "cuda").
    backend : str, default="auto"
        Backend specification ("auto", "numpy", "cupy", "faiss", "torch").
    **kwargs
        Additional arguments passed to the underlying skdim estimator.
    """
    
    def _create_skdim_estimator(self) -> Any:
        """Create TwoNN estimator."""
        if not SKDIM_AVAILABLE:
            raise ImportError("scikit-dimension is required for TwoNN estimator")
        
        return skdim.id.TwoNN(**self.skdim_kwargs)
    
    def _get_estimator_name(self) -> str:
        return "TwoNN"


class MiND_ML(BaseEstimator):
    """
    GPU-accelerated MiND_ML (Manifold-adaptive Nearest Neighbor Distances with Maximum Likelihood) estimator.
    
    MiND_ML estimates intrinsic dimensionality using maximum likelihood estimation
    based on nearest neighbor distances.
    
    Parameters
    ----------
    k : int, default=20
        Number of nearest neighbors to use.
    device : str, default="auto"
        Device specification ("auto", "cpu", "cuda").
    backend : str, default="auto"
        Backend specification ("auto", "numpy", "cupy", "faiss", "torch").
    **kwargs
        Additional arguments passed to the underlying skdim estimator.
    """
    
    def __init__(
        self,
        k: int = 20,
        device: str = "auto",
        backend: str = "auto",
        **kwargs
    ):
        self.k = k
        
        super().__init__(
            device=device,
            backend=backend,
            k=k,
            **kwargs
        )
    
    def _create_skdim_estimator(self) -> Any:
        """Create MiND_ML estimator."""
        if not SKDIM_AVAILABLE:
            raise ImportError("scikit-dimension is required for MiND_ML estimator")
        
        return skdim.id.MiND_ML(**self.skdim_kwargs)
    
    def _get_estimator_name(self) -> str:
        return "MiND_ML"


class FisherS(BaseEstimator):
    """
    GPU-accelerated Fisher Separability estimator.
    
    FisherS estimates intrinsic dimensionality using Fisher's linear discriminant
    analysis on nearest neighbor relationships.
    
    Parameters
    ----------
    conditional_number : float, default=10
        Conditional number threshold for matrix inversion.
    produce_plots : bool, default=False
        Whether to produce diagnostic plots.
    project_on_sphere : bool, default=True
        Whether to project data onto unit sphere.
    device : str, default="auto"
        Device specification ("auto", "cpu", "cuda").
    backend : str, default="auto"
        Backend specification ("auto", "numpy", "cupy", "faiss", "torch").
    **kwargs
        Additional arguments passed to the underlying skdim estimator.
    """
    
    def __init__(
        self,
        conditional_number: float = 10,
        produce_plots: bool = False,
        project_on_sphere: bool = True,
        device: str = "auto",
        backend: str = "auto",
        **kwargs
    ):
        self.conditional_number = conditional_number
        self.produce_plots = produce_plots
        self.project_on_sphere = project_on_sphere
        
        super().__init__(
            device=device,
            backend=backend,
            conditional_number=conditional_number,
            produce_plots=produce_plots,
            project_on_sphere=project_on_sphere,
            **kwargs
        )
    
    def _create_skdim_estimator(self) -> Any:
        """Create FisherS estimator."""
        if not SKDIM_AVAILABLE:
            raise ImportError("scikit-dimension is required for FisherS estimator")
        
        return skdim.id.FisherS(**self.skdim_kwargs)
    
    def _get_estimator_name(self) -> str:
        return "FisherS"


class CorrInt(BaseEstimator):
    """
    GPU-accelerated Correlation Integral estimator.
    
    CorrInt estimates intrinsic dimensionality using the correlation integral
    approach based on the Grassberger-Procaccia algorithm.
    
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
        """Create CorrInt estimator."""
        if not SKDIM_AVAILABLE:
            raise ImportError("scikit-dimension is required for CorrInt estimator")
        
        return skdim.id.CorrInt(**self.skdim_kwargs)
    
    def _get_estimator_name(self) -> str:
        return "CorrInt"


class ESS(BaseEstimator):
    """
    GPU-accelerated ESS (Expected Simplex Skewness) estimator.
    
    ESS estimates intrinsic dimensionality by analyzing the skewness
    of simplices formed by nearest neighbors.
    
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
        """Create ESS estimator."""
        if not SKDIM_AVAILABLE:
            raise ImportError("scikit-dimension is required for ESS estimator")
        
        return skdim.id.ESS(**self.skdim_kwargs)
    
    def _get_estimator_name(self) -> str:
        return "ESS"


class MLE(BaseEstimator):
    """
    GPU-accelerated MLE (Maximum Likelihood Estimation) estimator.
    
    MLE estimates intrinsic dimensionality using maximum likelihood
    estimation based on nearest neighbor distances.
    
    Parameters
    ----------
    device : str, default="auto"
        Device specification ("auto", "cpu", "cuda").
    backend : str, default="auto"
        Backend specification ("auto", "numpy", "cupy", "faiss", "torch").
    **kwargs
        Additional arguments passed to the underlying skdim estimator.
    """
    
    def __init__(
        self,
        device: str = "auto",
        backend: str = "auto",
        **kwargs
    ):        
        super().__init__(
            device=device,
            backend=backend,
            **kwargs
        )
    
    def _create_skdim_estimator(self) -> Any:
        """Create MLE estimator."""
        if not SKDIM_AVAILABLE:
            raise ImportError("scikit-dimension is required for MLE estimator")
        
        return skdim.id.MLE(**self.skdim_kwargs)
    
    def _get_estimator_name(self) -> str:
        return "MLE"


class MADA(BaseEstimator):
    """
    GPU-accelerated MADA (Manifold-Adaptive Dimension Analysis) estimator.
    
    MADA estimates intrinsic dimensionality using adaptive analysis
    of local manifold structure.
    
    Parameters
    ----------
    k : int, default=20
        Number of nearest neighbors to use.
    device : str, default="auto"
        Device specification ("auto", "cpu", "cuda").
    backend : str, default="auto"
        Backend specification ("auto", "numpy", "cupy", "faiss", "torch").
    **kwargs
        Additional arguments passed to the underlying skdim estimator.
    """
    
    def __init__(
        self,
        k: int = 20,
        device: str = "auto",
        backend: str = "auto",
        **kwargs
    ):
        self.k = k
        
        super().__init__(
            device=device,
            backend=backend,
            k=k,
            **kwargs
        )
    
    def _create_skdim_estimator(self) -> Any:
        """Create MADA estimator."""
        if not SKDIM_AVAILABLE:
            raise ImportError("scikit-dimension is required for MADA estimator")
        
        return skdim.id.MADA(**self.skdim_kwargs)
    
    def _get_estimator_name(self) -> str:
        return "MADA"
