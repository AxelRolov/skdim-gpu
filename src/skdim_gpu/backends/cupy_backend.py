"""
CuPy backend implementation for GPU computations.

Provides GPU-accelerated implementations using CuPy and cuML for
high-performance array operations and machine learning algorithms.
"""

import numpy as np
from typing import Union, Tuple, Optional, Any, TYPE_CHECKING

from .base import BaseBackend
from ..utils.logging import get_logger
from ..utils.memory import batch_iterator, get_gpu_memory

logger = get_logger(__name__)

try:
    import cupy as cp
    import cuml
    from cuml.neighbors import NearestNeighbors as cumlNearestNeighbors
    from cuml.decomposition import PCA as cumlPCA
    from cuml.metrics import pairwise_distances as cuml_pairwise_distances
    CUPY_AVAILABLE = True
except ImportError as e:
    logger.debug(f"CuPy/cuML not available: {e}")
    cp = None
    cuml = None
    CUPY_AVAILABLE = False

# Type hints that work even when CuPy is not available
if TYPE_CHECKING or CUPY_AVAILABLE:
    if CUPY_AVAILABLE:
        CupyArray = cp.ndarray
    else:
        CupyArray = Any
else:
    CupyArray = Any


class CupyBackend(BaseBackend):
    """CuPy-based backend for GPU computations."""
    
    def __init__(self, device: str = "auto"):
        super().__init__(device)
        if self.is_available():
            self._setup_gpu()
    
    @property
    def name(self) -> str:
        return "cupy"
    
    @property
    def is_gpu(self) -> bool:
        return True
    
    def is_available(self) -> bool:
        """Check if CuPy and CUDA are available."""
        if not CUPY_AVAILABLE:
            return False
        
        try:
            cp.cuda.runtime.getDeviceCount()
            return True
        except Exception:
            return False
    
    def _setup_gpu(self) -> None:
        """Setup GPU device and memory pool."""
        if self.device == "cuda" or (self.device == "auto" and self.is_available()):
            try:
                # Use default device (can be extended for multi-GPU)
                device_id = 0
                cp.cuda.Device(device_id).use()
                
                # Configure memory pool for better memory management
                mempool = cp.get_default_memory_pool()
                mempool.set_limit(fraction=0.9)  # Use up to 90% of GPU memory
                
                logger.info(f"Initialized CuPy backend on GPU {device_id}")
            except Exception as e:
                logger.warning(f"Failed to setup GPU: {e}")
                raise
    
    def to_backend(self, X: np.ndarray) -> CupyArray:
        """Convert numpy array to CuPy array."""
        if isinstance(X, cp.ndarray):
            return X
        return cp.asarray(X)
    
    def to_numpy(self, X: CupyArray) -> np.ndarray:
        """Convert CuPy array to numpy array."""
        if isinstance(X, np.ndarray):
            return X
        return X.get()
    
    def pairwise_distances(
        self, 
        X: CupyArray, 
        Y: Optional[CupyArray] = None,
        metric: str = "euclidean",
        batch_size: Optional[int] = None
    ) -> CupyArray:
        """
        Compute pairwise distances using cuML.
        
        Uses GPU-optimized distance computation with automatic batching
        for memory management.
        """
        X = self.to_backend(X)
        
        # Check if we need batching based on GPU memory
        free_memory, _ = get_gpu_memory()
        estimated_memory = X.shape[0] * X.shape[0] * X.dtype.itemsize
        
        if batch_size is None and estimated_memory > free_memory * 0.8:
            # Calculate batch size based on available GPU memory
            max_samples = int(np.sqrt(free_memory * 0.8 / X.dtype.itemsize))
            batch_size = min(max_samples, X.shape[0] // 2)
            logger.debug(f"Using batch size {batch_size} for GPU memory management")
        
        if Y is None:
            # Symmetric case
            if batch_size is None or X.shape[0] <= batch_size:
                try:
                    return cuml_pairwise_distances(X, metric=metric)
                except Exception as e:
                    logger.warning(f"cuML pairwise_distances failed: {e}, using CuPy")
                    return self._cupy_pairwise_distances(X, metric=metric)
            else:
                # Batched computation
                return self._batched_pairwise_distances(X, batch_size, metric)
        else:
            # Asymmetric case
            Y = self.to_backend(Y)
            try:
                return cuml_pairwise_distances(X, Y, metric=metric)
            except Exception as e:
                logger.warning(f"cuML pairwise_distances failed: {e}, using CuPy")
                return self._cupy_pairwise_distances(X, Y, metric=metric)
    
    def _cupy_pairwise_distances(
        self, 
        X: CupyArray, 
        Y: Optional[CupyArray] = None, 
        metric: str = "euclidean"
    ) -> CupyArray:
        """Fallback pairwise distances using raw CuPy."""
        if metric != "euclidean":
            raise NotImplementedError(f"CuPy fallback only supports euclidean, got {metric}")
        
        if Y is None:
            # ||x - y||^2 = ||x||^2 + ||y||^2 - 2<x,y>
            X_sqnorms = cp.sum(X**2, axis=1, keepdims=True)
            distances = X_sqnorms + X_sqnorms.T - 2 * cp.dot(X, X.T)
            distances = cp.sqrt(cp.maximum(distances, 0))  # Avoid numerical issues
            return distances
        else:
            X_sqnorms = cp.sum(X**2, axis=1, keepdims=True)
            Y_sqnorms = cp.sum(Y**2, axis=1, keepdims=True)
            distances = X_sqnorms + Y_sqnorms.T - 2 * cp.dot(X, Y.T)
            distances = cp.sqrt(cp.maximum(distances, 0))
            return distances
    
    def _batched_pairwise_distances(
        self, 
        X: CupyArray, 
        batch_size: int, 
        metric: str = "euclidean"
    ) -> CupyArray:
        """Compute pairwise distances in batches to manage GPU memory."""
        n_samples = X.shape[0]
        distances = cp.zeros((n_samples, n_samples), dtype=X.dtype)
        
        for i in range(0, n_samples, batch_size):
            end_i = min(i + batch_size, n_samples)
            X_batch_i = X[i:end_i]
            
            for j in range(i, n_samples, batch_size):  # Upper triangle only
                end_j = min(j + batch_size, n_samples)
                X_batch_j = X[j:end_j]
                
                batch_distances = self._cupy_pairwise_distances(
                    X_batch_i, X_batch_j, metric
                )
                distances[i:end_i, j:end_j] = batch_distances
                
                # Fill lower triangle (symmetric)
                if i != j:
                    distances[j:end_j, i:end_i] = batch_distances.T
        
        return distances
    
    def knn_search(
        self, 
        X: CupyArray, 
        k: int,
        query: Optional[CupyArray] = None,
        metric: str = "euclidean",
        return_distances: bool = True
    ) -> Union[CupyArray, Tuple[CupyArray, CupyArray]]:
        """Find k-nearest neighbors using cuML."""
        X = self.to_backend(X)
        
        try:
            # Use cuML for GPU-accelerated k-NN
            nn = cumlNearestNeighbors(
                n_neighbors=k + 1 if query is None else k,
                metric=metric
            )
            nn.fit(X)
            
            if query is None:
                # Self-search: exclude self (first neighbor)
                if return_distances:
                    distances, indices = nn.kneighbors(X)
                    return indices[:, 1:], distances[:, 1:]  # Exclude self
                else:
                    indices = nn.kneighbors(X, return_distance=False)
                    return indices[:, 1:]  # Exclude self
            else:
                # Query search
                query = self.to_backend(query)
                if return_distances:
                    distances, indices = nn.kneighbors(query)
                    return indices, distances
                else:
                    indices = nn.kneighbors(query, return_distance=False)
                    return indices
                    
        except Exception as e:
            logger.warning(f"cuML k-NN failed: {e}, falling back to distance-based search")
            return self._fallback_knn_search(X, k, query, metric, return_distances)
    
    def _fallback_knn_search(
        self, 
        X: CupyArray, 
        k: int,
        query: Optional[CupyArray] = None,
        metric: str = "euclidean",
        return_distances: bool = True
    ) -> Union[CupyArray, Tuple[CupyArray, CupyArray]]:
        """Fallback k-NN using distance computation and sorting."""
        if query is None:
            distances = self.pairwise_distances(X, metric=metric)
            # Set diagonal to infinity to exclude self
            cp.fill_diagonal(distances, cp.inf)
            indices = cp.argsort(distances, axis=1)[:, :k]
            
            if return_distances:
                sorted_distances = cp.sort(distances, axis=1)[:, :k]
                return indices, sorted_distances
            else:
                return indices
        else:
            distances = self.pairwise_distances(query, X, metric=metric)
            indices = cp.argsort(distances, axis=1)[:, :k]
            
            if return_distances:
                sorted_distances = cp.sort(distances, axis=1)[:, :k]
                return indices, sorted_distances
            else:
                return indices
    
    def pca(
        self, 
        X: CupyArray, 
        n_components: Optional[int] = None,
        whiten: bool = False
    ) -> Tuple[CupyArray, CupyArray, CupyArray]:
        """Compute PCA using cuML."""
        X = self.to_backend(X)
        
        if n_components is None:
            n_components = min(X.shape)
        
        try:
            pca = cumlPCA(n_components=n_components, whiten=whiten)
            X_transformed = pca.fit_transform(X)
            
            return (
                X_transformed,
                pca.components_,
                pca.explained_variance_ratio_
            )
        except Exception as e:
            logger.warning(f"cuML PCA failed: {e}, falling back to CuPy SVD")
            return self._fallback_pca(X, n_components, whiten)
    
    def _fallback_pca(
        self, 
        X: CupyArray, 
        n_components: int,
        whiten: bool = False
    ) -> Tuple[CupyArray, CupyArray, CupyArray]:
        """Fallback PCA using CuPy SVD."""
        # Center the data
        X_centered = X - cp.mean(X, axis=0, keepdims=True)
        
        # Compute SVD
        U, s, Vt = cp.linalg.svd(X_centered, full_matrices=False)
        
        # Select components
        components = Vt[:n_components]
        explained_variance = (s[:n_components] ** 2) / (X.shape[0] - 1)
        explained_variance_ratio = explained_variance / cp.sum(explained_variance)
        
        # Transform data
        X_transformed = cp.dot(X_centered, components.T)
        
        if whiten:
            X_transformed /= cp.sqrt(explained_variance)
        
        return X_transformed, components, explained_variance_ratio
    
    def _validate_device(self) -> None:
        """CuPy backend requires CUDA device."""
        if self.device == "cpu":
            raise ValueError("CuPy backend requires CUDA device, not CPU")
        
        if not self.is_available():
            raise RuntimeError(
                "CuPy backend not available. Please install cupy and cuml, "
                "and ensure CUDA is properly configured."
            )
