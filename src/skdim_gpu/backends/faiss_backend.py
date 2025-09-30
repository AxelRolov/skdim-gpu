"""
FAISS backend implementation for fast similarity search.

Provides GPU-accelerated k-NN search using FAISS with optimized
indexing strategies for different data sizes and dimensionalities.
"""

import numpy as np
from typing import Union, Tuple, Optional, Any

from .base import BaseBackend
from ..utils.logging import get_logger
from ..utils.memory import get_gpu_memory

logger = get_logger(__name__)

try:
    import faiss
    import faiss.contrib.torch_utils
    FAISS_AVAILABLE = True
    FAISS_GPU_AVAILABLE = hasattr(faiss, 'StandardGpuResources')
except ImportError as e:
    logger.debug(f"FAISS not available: {e}")
    faiss = None
    FAISS_AVAILABLE = False
    FAISS_GPU_AVAILABLE = False


class FaissBackend(BaseBackend):
    """FAISS-based backend optimized for k-NN search."""
    
    def __init__(self, device: str = "auto"):
        super().__init__(device)
        self._gpu_resource = None
        if self.is_available() and self.is_gpu:
            self._setup_gpu_resources()
    
    @property
    def name(self) -> str:
        return "faiss"
    
    @property
    def is_gpu(self) -> bool:
        return self.device in {"cuda", "auto"} and FAISS_GPU_AVAILABLE
    
    def is_available(self) -> bool:
        """Check if FAISS is available."""
        return FAISS_AVAILABLE
    
    def _setup_gpu_resources(self) -> None:
        """Setup FAISS GPU resources."""
        if not FAISS_GPU_AVAILABLE:
            logger.warning("FAISS GPU not available, falling back to CPU")
            return
        
        try:
            self._gpu_resource = faiss.StandardGpuResources()
            
            # Configure memory usage (use up to 80% of GPU memory)
            free_memory, _ = get_gpu_memory()
            if free_memory > 0:
                self._gpu_resource.setTempMemory(int(free_memory * 0.8))
            
            logger.info("Initialized FAISS GPU resources")
        except Exception as e:
            logger.warning(f"Failed to setup FAISS GPU resources: {e}")
            self._gpu_resource = None
    
    def to_backend(self, X: np.ndarray) -> np.ndarray:
        """FAISS works with numpy arrays."""
        return np.asarray(X, dtype=np.float32)  # FAISS prefers float32
    
    def to_numpy(self, X: np.ndarray) -> np.ndarray:
        """Convert to numpy (no-op for FAISS)."""
        return np.asarray(X)
    
    def pairwise_distances(
        self, 
        X: np.ndarray, 
        Y: Optional[np.ndarray] = None,
        metric: str = "euclidean",
        batch_size: Optional[int] = None
    ) -> np.ndarray:
        """
        Compute pairwise distances using FAISS index.
        
        Note: This is not the most efficient use of FAISS, but provides
        compatibility with the backend interface.
        """
        if metric != "euclidean":
            raise NotImplementedError(f"FAISS backend only supports euclidean metric, got {metric}")
        
        X = self.to_backend(X)
        
        if Y is None:
            # Symmetric case - use k-NN with k=n_samples-1
            k = X.shape[0] - 1
            indices, distances = self.knn_search(X, k=k, return_distances=True)
            
            # Reconstruct full distance matrix
            distance_matrix = np.zeros((X.shape[0], X.shape[0]), dtype=np.float32)
            for i in range(X.shape[0]):
                # Add distances to neighbors
                distance_matrix[i, indices[i]] = distances[i]
                # Add self-distance (0)
                distance_matrix[i, i] = 0.0
            
            # Make symmetric
            distance_matrix = (distance_matrix + distance_matrix.T) / 2
            return distance_matrix
        else:
            # Asymmetric case - build index on Y, query with X
            Y = self.to_backend(Y)
            k = Y.shape[0]  # All points in Y
            indices, distances = self.knn_search(Y, k=k, query=X, return_distances=True)
            return distances
    
    def knn_search(
        self, 
        X: np.ndarray, 
        k: int,
        query: Optional[np.ndarray] = None,
        metric: str = "euclidean",
        return_distances: bool = True
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        Find k-nearest neighbors using FAISS index.
        
        This is where FAISS really shines - optimized k-NN search.
        """
        if metric != "euclidean":
            raise NotImplementedError(f"FAISS backend only supports euclidean metric, got {metric}")
        
        X = self.to_backend(X)
        n_samples, n_features = X.shape
        
        # Choose appropriate index based on data size and dimensionality
        index = self._create_index(n_features, n_samples)
        
        # Add vectors to index
        if self.is_gpu and self._gpu_resource is not None:
            try:
                gpu_index = faiss.index_cpu_to_gpu(self._gpu_resource, 0, index)
                gpu_index.add(X)
                index = gpu_index
            except Exception as e:
                logger.warning(f"Failed to use GPU index: {e}, falling back to CPU")
                index.add(X)
        else:
            index.add(X)
        
        # Perform search
        if query is None:
            # Self-search: need k+1 to exclude self
            search_k = k + 1
            query_vectors = X
        else:
            search_k = k
            query_vectors = self.to_backend(query)
        
        distances, indices = index.search(query_vectors, search_k)
        
        if query is None:
            # Exclude self (first neighbor should be self with distance 0)
            indices = indices[:, 1:]
            distances = distances[:, 1:]
        
        if return_distances:
            return indices.astype(np.int32), distances.astype(np.float64)
        else:
            return indices.astype(np.int32)
    
    def _create_index(self, n_features: int, n_samples: int) -> Any:
        """
        Create appropriate FAISS index based on data characteristics.
        
        Parameters
        ----------
        n_features : int
            Number of features/dimensions.
        n_samples : int
            Number of samples.
            
        Returns
        -------
        faiss.Index
            Configured FAISS index.
        """
        # Choose index type based on data size and dimensionality
        if n_samples < 10000:
            # Small dataset: use brute force (exact search)
            index = faiss.IndexFlatL2(n_features)
            logger.debug(f"Using IndexFlatL2 for {n_samples} samples")
        
        elif n_features <= 64:
            # Low-dimensional: use IVF with PQ
            nlist = min(int(np.sqrt(n_samples)), 4096)  # Number of clusters
            m = max(4, n_features // 4)  # PQ segments
            index = faiss.IndexIVFPQ(
                faiss.IndexFlatL2(n_features), 
                n_features, 
                nlist, 
                m, 
                8  # 8 bits per PQ code
            )
            logger.debug(f"Using IndexIVFPQ with nlist={nlist}, m={m}")
        
        elif n_features <= 256:
            # Medium-dimensional: use IVF with scalar quantizer
            nlist = min(int(np.sqrt(n_samples)), 4096)
            index = faiss.IndexIVFScalarQuantizer(
                faiss.IndexFlatL2(n_features),
                n_features,
                nlist,
                faiss.METRIC_L2
            )
            logger.debug(f"Using IndexIVFScalarQuantizer with nlist={nlist}")
        
        else:
            # High-dimensional: use HNSW for better performance
            M = 32  # Number of connections per node
            index = faiss.IndexHNSWFlat(n_features, M)
            index.hparams.efConstruction = 200
            index.hparams.efSearch = 100
            logger.debug(f"Using IndexHNSWFlat with M={M}")
        
        return index
    
    def pca(
        self, 
        X: np.ndarray, 
        n_components: Optional[int] = None,
        whiten: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Compute PCA using FAISS PCA transform.
        
        FAISS provides efficient PCA for dimensionality reduction
        as a preprocessing step.
        """
        X = self.to_backend(X)
        n_samples, n_features = X.shape
        
        if n_components is None:
            n_components = min(n_samples, n_features)
        
        try:
            # Use FAISS PCA
            pca = faiss.PCAMatrix(n_features, n_components, 0, not whiten)
            pca.train(X)
            
            X_transformed = pca.apply_py(X)
            
            # Extract components and explained variance
            # Note: FAISS doesn't directly provide explained variance ratio
            # We approximate it from the eigenvalues
            components = pca.A.reshape(n_components, n_features)
            eigenvalues = pca.eigenvalues[:n_components]
            explained_variance_ratio = eigenvalues / np.sum(eigenvalues)
            
            return X_transformed, components, explained_variance_ratio
            
        except Exception as e:
            logger.warning(f"FAISS PCA failed: {e}, falling back to numpy SVD")
            return self._fallback_pca(X, n_components, whiten)
    
    def _fallback_pca(
        self, 
        X: np.ndarray, 
        n_components: int,
        whiten: bool = False
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Fallback PCA using NumPy SVD."""
        # Center the data
        X_centered = X - np.mean(X, axis=0, keepdims=True)
        
        # Compute SVD
        U, s, Vt = np.linalg.svd(X_centered, full_matrices=False)
        
        # Select components
        components = Vt[:n_components]
        explained_variance = (s[:n_components] ** 2) / (X.shape[0] - 1)
        explained_variance_ratio = explained_variance / np.sum(explained_variance)
        
        # Transform data
        X_transformed = np.dot(X_centered, components.T)
        
        if whiten:
            X_transformed /= np.sqrt(explained_variance)
        
        return X_transformed, components, explained_variance_ratio
    
    def _validate_device(self) -> None:
        """Validate device for FAISS backend."""
        if self.device == "cuda" and not FAISS_GPU_AVAILABLE:
            logger.warning("FAISS GPU not available, falling back to CPU")
            self.device = "cpu"
