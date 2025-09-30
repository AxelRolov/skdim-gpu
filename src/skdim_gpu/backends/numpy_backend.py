"""
NumPy backend implementation for CPU computations.

Provides CPU-based implementations using NumPy and SciPy for all
computational operations as the primary fallback backend.
"""

import numpy as np
from scipy.spatial.distance import pdist, cdist, squareform
from scipy.linalg import svd
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA
from typing import Union, Tuple, Optional

from .base import BaseBackend
from ..utils.logging import get_logger
from ..utils.memory import batch_iterator

logger = get_logger(__name__)


class NumpyBackend(BaseBackend):
    """NumPy-based backend for CPU computations."""
    
    @property
    def name(self) -> str:
        return "numpy"
    
    @property
    def is_gpu(self) -> bool:
        return False
    
    def is_available(self) -> bool:
        """NumPy is always available."""
        return True
    
    def to_backend(self, X: np.ndarray) -> np.ndarray:
        """Convert to numpy (no-op)."""
        return np.asarray(X)
    
    def to_numpy(self, X: np.ndarray) -> np.ndarray:
        """Convert to numpy (no-op)."""
        return np.asarray(X)
    
    def pairwise_distances(
        self, 
        X: np.ndarray, 
        Y: Optional[np.ndarray] = None,
        metric: str = "euclidean",
        batch_size: Optional[int] = None
    ) -> np.ndarray:
        """
        Compute pairwise distances using SciPy.
        
        Uses batched computation for large arrays to manage memory usage.
        """
        X = self.to_backend(X)
        
        if Y is None:
            # Symmetric case - more memory efficient
            if batch_size is None or X.shape[0] <= batch_size:
                distances = pdist(X, metric=metric)
                return squareform(distances)
            else:
                # Batched symmetric computation
                n_samples = X.shape[0]
                distance_matrix = np.zeros((n_samples, n_samples), dtype=X.dtype)
                
                for batch_X, batch_slice_i in batch_iterator(X, batch_size):
                    for batch_Y, batch_slice_j in batch_iterator(X, batch_size):
                        if batch_slice_i.start <= batch_slice_j.start:  # Upper triangle
                            batch_distances = cdist(batch_X, batch_Y, metric=metric)
                            distance_matrix[batch_slice_i, batch_slice_j] = batch_distances
                            
                            # Fill lower triangle (symmetric)
                            if batch_slice_i != batch_slice_j:
                                distance_matrix[batch_slice_j, batch_slice_i] = batch_distances.T
                
                return distance_matrix
        else:
            # Asymmetric case
            Y = self.to_backend(Y)
            
            if batch_size is None or (X.shape[0] <= batch_size and Y.shape[0] <= batch_size):
                return cdist(X, Y, metric=metric)
            else:
                # Batched asymmetric computation
                distance_matrix = np.zeros((X.shape[0], Y.shape[0]), dtype=X.dtype)
                
                for batch_X, batch_slice_i in batch_iterator(X, batch_size):
                    for batch_Y, batch_slice_j in batch_iterator(Y, batch_size):
                        batch_distances = cdist(batch_X, batch_Y, metric=metric)
                        distance_matrix[batch_slice_i, batch_slice_j] = batch_distances
                
                return distance_matrix
    
    def knn_search(
        self, 
        X: np.ndarray, 
        k: int,
        query: Optional[np.ndarray] = None,
        metric: str = "euclidean",
        return_distances: bool = True
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """Find k-nearest neighbors using sklearn."""
        X = self.to_backend(X)
        
        # Create NearestNeighbors object
        nn = NearestNeighbors(
            n_neighbors=k + 1 if query is None else k,
            metric=metric,
            n_jobs=-1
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
    
    def pca(
        self, 
        X: np.ndarray, 
        n_components: Optional[int] = None,
        whiten: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute PCA using sklearn."""
        X = self.to_backend(X)
        
        if n_components is None:
            n_components = min(X.shape)
        
        pca = PCA(n_components=n_components, whiten=whiten)
        X_transformed = pca.fit_transform(X)
        
        return (
            X_transformed,
            pca.components_,
            pca.explained_variance_ratio_
        )
    
    def _validate_device(self) -> None:
        """NumPy backend only supports CPU."""
        if self.device not in {"auto", "cpu"}:
            logger.warning(
                f"NumPy backend does not support device '{self.device}', "
                "using CPU instead"
            )
            self.device = "cpu"
