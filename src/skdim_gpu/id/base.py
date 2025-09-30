"""
Base classes for GPU-accelerated intrinsic dimension estimators.

Provides the foundation for wrapping scikit-dimension estimators with
GPU-accelerated preprocessing and unified interfaces.
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import Union, Optional, Tuple, Any, Literal
import warnings

from ..backends import get_backend, BaseBackend
from ..utils.logging import get_logger
from ..utils.validation import (
    validate_array, 
    validate_neighbors_distances,
    validate_device_backend,
    validate_positive_int
)
from ..utils.memory import MemoryMonitor, cleanup_memory

logger = get_logger(__name__)

DeviceType = Literal["auto", "cpu", "cuda"]
BackendType = Literal["auto", "numpy", "cupy", "faiss", "torch"]


class BaseEstimator(ABC):
    """
    Base class for GPU-accelerated intrinsic dimension estimators.
    
    Provides common functionality for preprocessing, backend management,
    and interfacing with scikit-dimension estimators.
    """
    
    def __init__(
        self,
        device: DeviceType = "auto",
        backend: BackendType = "auto",
        n_jobs: int = 1,
        random_state: Optional[int] = None,
        **skdim_kwargs
    ):
        """
        Initialize the estimator.
        
        Parameters
        ----------
        device : DeviceType, default="auto"
            Device specification ("auto", "cpu", "cuda").
        backend : BackendType, default="auto"
            Backend specification ("auto", "numpy", "cupy", "faiss", "torch").
        n_jobs : int, default=1
            Number of parallel jobs (used for CPU backends).
        random_state : int, optional
            Random seed for reproducibility.
        **skdim_kwargs
            Additional arguments passed to the underlying skdim estimator.
        """
        self.device, self.backend = validate_device_backend(device, backend)
        self.n_jobs = validate_positive_int(n_jobs, "n_jobs", minimum=1)
        self.random_state = random_state
        self.skdim_kwargs = skdim_kwargs
        
        # Initialize backend
        self._backend: Optional[BaseBackend] = None
        self._skdim_estimator: Optional[Any] = None
        
        # Fitted state
        self.dimension_: Optional[float] = None
        self.dimension_pw_: Optional[np.ndarray] = None  # For local estimators
        self._is_fitted = False
    
    def _get_backend(self) -> BaseBackend:
        """Get or create backend instance."""
        if self._backend is None:
            self._backend = get_backend(
                backend=self.backend,
                device=self.device
            )
        return self._backend
    
    @abstractmethod
    def _create_skdim_estimator(self) -> Any:
        """Create the underlying scikit-dimension estimator."""
        pass
    
    @abstractmethod
    def _get_estimator_name(self) -> str:
        """Get the name of the underlying estimator."""
        pass
    
    def _preprocess_data(
        self,
        X: np.ndarray,
        neighbors: Optional[np.ndarray] = None,
        distances: Optional[np.ndarray] = None,
        k: Optional[int] = None
    ) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Preprocess data using GPU-accelerated backend.
        
        Parameters
        ----------
        X : np.ndarray
            Input data.
        neighbors : np.ndarray, optional
            Precomputed neighbor indices.
        distances : np.ndarray, optional
            Precomputed neighbor distances.
        k : int, optional
            Number of neighbors to compute if not provided.
            
        Returns
        -------
        Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]
            (processed_data, neighbor_indices, neighbor_distances)
        """
        backend = self._get_backend()
        
        # Convert to backend format
        X_backend = backend.to_backend(X)
        
        # Compute neighbors and distances if needed
        if neighbors is None or distances is None:
            if k is None:
                # Default k based on data size (common heuristic)
                k = min(max(10, int(np.log2(X.shape[0]))), X.shape[0] - 1)
            
            logger.debug(f"Computing {k}-NN using {backend.name} backend")
            
            with MemoryMonitor(f"{backend.name} k-NN computation"):
                indices, dists = backend.knn_search(
                    X_backend, k=k, return_distances=True
                )
            
            # Convert back to numpy for skdim
            neighbors = backend.to_numpy(indices)
            distances = backend.to_numpy(dists)
        
        # Convert data back to numpy for skdim
        X_processed = backend.to_numpy(X_backend)
        
        return X_processed, neighbors, distances
    
    def fit(
        self,
        X: Union[np.ndarray, Tuple[np.ndarray, np.ndarray]],
        neighbors: Optional[np.ndarray] = None,
        distances: Optional[np.ndarray] = None,
        k: Optional[int] = None
    ) -> "BaseEstimator":
        """
        Fit the intrinsic dimension estimator.
        
        Parameters
        ----------
        X : np.ndarray or Tuple[np.ndarray, np.ndarray]
            Input data or (neighbors, distances) tuple.
        neighbors : np.ndarray, optional
            Precomputed neighbor indices (ignored if X is tuple).
        distances : np.ndarray, optional
            Precomputed neighbor distances (ignored if X is tuple).
        k : int, optional
            Number of neighbors to compute if not provided.
            
        Returns
        -------
        self
            Fitted estimator.
        """
        # Handle tuple input (neighbors, distances)
        if isinstance(X, tuple) and len(X) == 2:
            neighbors, distances = X
            neighbors, distances = validate_neighbors_distances(neighbors, distances)
            X = None  # Will be handled by skdim estimator
        else:
            # Validate input array
            X = validate_array(X, name="X", min_samples=2)
            neighbors, distances = validate_neighbors_distances(neighbors, distances)
        
        # Create skdim estimator
        if self._skdim_estimator is None:
            self._skdim_estimator = self._create_skdim_estimator()
        
        # Preprocess data if needed
        if X is not None:
            X, neighbors, distances = self._preprocess_data(X, neighbors, distances, k)
        
        # Fit the underlying estimator
        try:
            if X is not None:
                if neighbors is not None and distances is not None:
                    # Use precomputed neighbors/distances if supported
                    if hasattr(self._skdim_estimator, 'fit_neighbors'):
                        logger.debug(f"Using precomputed neighbors for {self._get_estimator_name()}")
                        self._skdim_estimator.fit_neighbors(neighbors, distances)
                    else:
                        logger.debug(f"Fitting {self._get_estimator_name()} with data")
                        self._skdim_estimator.fit(X)
                else:
                    self._skdim_estimator.fit(X)
            else:
                # Only neighbors/distances provided
                if hasattr(self._skdim_estimator, 'fit_neighbors'):
                    self._skdim_estimator.fit_neighbors(neighbors, distances)
                else:
                    raise ValueError(
                        f"{self._get_estimator_name()} does not support "
                        "fitting with only neighbors/distances"
                    )
            
            # Extract results
            self.dimension_ = getattr(self._skdim_estimator, 'dimension_', None)
            self.dimension_pw_ = getattr(self._skdim_estimator, 'dimension_pw_', None)
            self._is_fitted = True
            
            logger.info(
                f"Fitted {self._get_estimator_name()} estimator "
                f"(dimension: {self.dimension_})"
            )
            
        except Exception as e:
            logger.error(f"Failed to fit {self._get_estimator_name()}: {e}")
            raise
        finally:
            # Clean up GPU memory
            cleanup_memory(self._backend.name if self._backend else "auto")
        
        return self
    
    def fit_pw(
        self,
        X: Union[np.ndarray, Tuple[np.ndarray, np.ndarray]],
        n_neighbors: int = 100,
        neighbors: Optional[np.ndarray] = None,
        distances: Optional[np.ndarray] = None,
        **kwargs
    ) -> "BaseEstimator":
        """
        Fit pointwise (local) intrinsic dimension estimator.
        
        Parameters
        ----------
        X : np.ndarray or Tuple[np.ndarray, np.ndarray]
            Input data or (neighbors, distances) tuple.
        n_neighbors : int, default=100
            Number of neighbors for local estimation.
        neighbors : np.ndarray, optional
            Precomputed neighbor indices.
        distances : np.ndarray, optional
            Precomputed neighbor distances.
        **kwargs
            Additional arguments passed to the skdim estimator.
            
        Returns
        -------
        self
            Fitted estimator.
        """
        # Handle tuple input
        if isinstance(X, tuple) and len(X) == 2:
            neighbors, distances = X
            X = None
        else:
            X = validate_array(X, name="X", min_samples=n_neighbors + 1)
        
        # Create skdim estimator
        if self._skdim_estimator is None:
            self._skdim_estimator = self._create_skdim_estimator()
        
        # Check if estimator supports pointwise estimation
        if not hasattr(self._skdim_estimator, 'fit_pw'):
            raise ValueError(
                f"{self._get_estimator_name()} does not support pointwise estimation"
            )
        
        # Preprocess data if needed
        if X is not None:
            X, neighbors, distances = self._preprocess_data(
                X, neighbors, distances, k=n_neighbors
            )
        
        # Fit pointwise
        try:
            if X is not None:
                self._skdim_estimator.fit_pw(
                    X, n_neighbors=n_neighbors, 
                    n_jobs=self.n_jobs, **kwargs
                )
            else:
                # Use precomputed neighbors/distances
                if hasattr(self._skdim_estimator, 'fit_pw_neighbors'):
                    self._skdim_estimator.fit_pw_neighbors(
                        neighbors, distances, **kwargs
                    )
                else:
                    raise ValueError(
                        f"{self._get_estimator_name()} does not support "
                        "pointwise fitting with precomputed neighbors"
                    )
            
            # Extract results
            self.dimension_pw_ = getattr(self._skdim_estimator, 'dimension_pw_', None)
            self.dimension_ = np.mean(self.dimension_pw_) if self.dimension_pw_ is not None else None
            self._is_fitted = True
            
            logger.info(
                f"Fitted pointwise {self._get_estimator_name()} estimator "
                f"(mean dimension: {self.dimension_:.2f})"
            )
            
        except Exception as e:
            logger.error(f"Failed to fit pointwise {self._get_estimator_name()}: {e}")
            raise
        finally:
            cleanup_memory(self._backend.name if self._backend else "auto")
        
        return self
    
    def transform(self, X: np.ndarray) -> np.ndarray:
        """
        Transform data using the fitted estimator (if supported).
        
        Parameters
        ----------
        X : np.ndarray
            Input data to transform.
            
        Returns
        -------
        np.ndarray
            Transformed data.
        """
        if not self._is_fitted:
            raise ValueError("Estimator must be fitted before transform")
        
        if not hasattr(self._skdim_estimator, 'transform'):
            raise ValueError(
                f"{self._get_estimator_name()} does not support transform"
            )
        
        X = validate_array(X, name="X")
        return self._skdim_estimator.transform(X)
    
    def __str__(self) -> str:
        return (
            f"{self._get_estimator_name()}("
            f"device='{self.device}', "
            f"backend='{self.backend}'"
            f")"
        )
    
    def __repr__(self) -> str:
        return self.__str__()
