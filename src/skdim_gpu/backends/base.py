"""
Base backend interface for skdim-gpu.

Defines the common interface that all backends must implement for
consistent array operations across different computational backends.
"""

from abc import ABC, abstractmethod
import numpy as np
from typing import Union, Tuple, Optional, Any, Literal
from ..utils.logging import get_logger

logger = get_logger(__name__)

ArrayLike = Union[np.ndarray, Any]  # Will be specialized per backend


class BaseBackend(ABC):
    """
    Abstract base class for computational backends.
    
    All backends must implement this interface to provide consistent
    array operations for distance computation, k-NN search, and
    dimensionality reduction.
    """
    
    def __init__(self, device: str = "auto"):
        """
        Initialize the backend.
        
        Parameters
        ----------
        device : str, default="auto"
            Device specification ("auto", "cpu", "cuda").
        """
        self.device = device
        self._validate_device()
    
    @property
    @abstractmethod
    def name(self) -> str:
        """Backend name identifier."""
        pass
    
    @property
    @abstractmethod
    def is_gpu(self) -> bool:
        """Whether this backend uses GPU acceleration."""
        pass
    
    @abstractmethod
    def is_available(self) -> bool:
        """Check if backend is available on the system."""
        pass
    
    @abstractmethod
    def to_backend(self, X: np.ndarray) -> ArrayLike:
        """
        Convert numpy array to backend-specific format.
        
        Parameters
        ----------
        X : np.ndarray
            Input array.
            
        Returns
        -------
        ArrayLike
            Array in backend-specific format.
        """
        pass
    
    @abstractmethod
    def to_numpy(self, X: ArrayLike) -> np.ndarray:
        """
        Convert backend array to numpy format.
        
        Parameters
        ----------
        X : ArrayLike
            Backend-specific array.
            
        Returns
        -------
        np.ndarray
            Array in numpy format.
        """
        pass
    
    @abstractmethod
    def pairwise_distances(
        self, 
        X: ArrayLike, 
        Y: Optional[ArrayLike] = None,
        metric: str = "euclidean",
        batch_size: Optional[int] = None
    ) -> ArrayLike:
        """
        Compute pairwise distances between samples.
        
        Parameters
        ----------
        X : ArrayLike
            First set of samples.
        Y : ArrayLike, optional
            Second set of samples. If None, computes distances within X.
        metric : str, default="euclidean"
            Distance metric to use.
        batch_size : int, optional
            Batch size for memory-efficient computation.
            
        Returns
        -------
        ArrayLike
            Pairwise distance matrix.
        """
        pass
    
    @abstractmethod
    def knn_search(
        self, 
        X: ArrayLike, 
        k: int,
        query: Optional[ArrayLike] = None,
        metric: str = "euclidean",
        return_distances: bool = True
    ) -> Union[ArrayLike, Tuple[ArrayLike, ArrayLike]]:
        """
        Find k-nearest neighbors.
        
        Parameters
        ----------
        X : ArrayLike
            Reference data points.
        k : int
            Number of neighbors to find.
        query : ArrayLike, optional
            Query points. If None, searches within X.
        metric : str, default="euclidean"
            Distance metric to use.
        return_distances : bool, default=True
            Whether to return distances along with indices.
            
        Returns
        -------
        ArrayLike or Tuple[ArrayLike, ArrayLike]
            If return_distances=False: neighbor indices.
            If return_distances=True: (neighbor_indices, distances).
        """
        pass
    
    @abstractmethod
    def pca(
        self, 
        X: ArrayLike, 
        n_components: Optional[int] = None,
        whiten: bool = False
    ) -> Tuple[ArrayLike, ArrayLike, ArrayLike]:
        """
        Compute Principal Component Analysis.
        
        Parameters
        ----------
        X : ArrayLike
            Input data.
        n_components : int, optional
            Number of components. If None, keeps all components.
        whiten : bool, default=False
            Whether to whiten the components.
            
        Returns
        -------
        Tuple[ArrayLike, ArrayLike, ArrayLike]
            (transformed_data, components, explained_variance_ratio).
        """
        pass
    
    def _validate_device(self) -> None:
        """Validate device specification for this backend."""
        valid_devices = {"auto", "cpu", "cuda"}
        if self.device not in valid_devices:
            raise ValueError(
                f"Invalid device '{self.device}' for {self.name} backend. "
                f"Valid options: {valid_devices}"
            )
    
    def __str__(self) -> str:
        return f"{self.name}Backend(device='{self.device}')"
    
    def __repr__(self) -> str:
        return self.__str__()
