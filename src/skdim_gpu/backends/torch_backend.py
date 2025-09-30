"""
PyTorch backend implementation for tensor-based computations.

Provides PyTorch-based implementations that integrate well with
existing PyTorch pipelines and leverage GPU acceleration.
"""

import numpy as np
from typing import Union, Tuple, Optional, Any, TYPE_CHECKING

from .base import BaseBackend
from ..utils.logging import get_logger

logger = get_logger(__name__)

try:
    import torch
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError as e:
    logger.debug(f"PyTorch not available: {e}")
    torch = None
    F = None
    TORCH_AVAILABLE = False

# Type hints that work even when PyTorch is not available
if TYPE_CHECKING or TORCH_AVAILABLE:
    if TORCH_AVAILABLE:
        TorchTensor = torch.Tensor
        TorchDevice = torch.device
    else:
        TorchTensor = Any
        TorchDevice = Any
else:
    TorchTensor = Any
    TorchDevice = Any


class TorchBackend(BaseBackend):
    """PyTorch-based backend for tensor computations."""
    
    def __init__(self, device: str = "auto"):
        super().__init__(device)
        self._torch_device = self._get_torch_device()
    
    @property
    def name(self) -> str:
        return "torch"
    
    @property
    def is_gpu(self) -> bool:
        return self._torch_device.type == "cuda"
    
    def is_available(self) -> bool:
        """Check if PyTorch is available."""
        return TORCH_AVAILABLE
    
    def _get_torch_device(self) -> TorchDevice:
        """Get PyTorch device based on configuration."""
        if not TORCH_AVAILABLE:
            return None
        
        if self.device == "cpu":
            return torch.device("cpu")
        elif self.device == "cuda":
            if torch.cuda.is_available():
                return torch.device("cuda")
            else:
                logger.warning("CUDA not available, falling back to CPU")
                return torch.device("cpu")
        else:  # auto
            return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    def to_backend(self, X: np.ndarray) -> TorchTensor:
        """Convert numpy array to PyTorch tensor."""
        if isinstance(X, torch.Tensor):
            return X.to(self._torch_device)
        return torch.from_numpy(X).float().to(self._torch_device)
    
    def to_numpy(self, X: TorchTensor) -> np.ndarray:
        """Convert PyTorch tensor to numpy array."""
        if isinstance(X, np.ndarray):
            return X
        return X.detach().cpu().numpy()
    
    def pairwise_distances(
        self, 
        X: TorchTensor, 
        Y: Optional[TorchTensor] = None,
        metric: str = "euclidean",
        batch_size: Optional[int] = None
    ) -> TorchTensor:
        """
        Compute pairwise distances using PyTorch.
        
        Uses efficient tensor operations with automatic batching
        for memory management.
        """
        if metric != "euclidean":
            raise NotImplementedError(f"PyTorch backend only supports euclidean metric, got {metric}")
        
        X = self.to_backend(X)
        
        if Y is None:
            # Symmetric case
            if batch_size is None or X.shape[0] <= batch_size:
                return self._torch_pairwise_distances(X)
            else:
                return self._batched_pairwise_distances(X, batch_size)
        else:
            # Asymmetric case
            Y = self.to_backend(Y)
            return self._torch_pairwise_distances(X, Y)
    
    def _torch_pairwise_distances(
        self, 
        X: TorchTensor, 
        Y: Optional[TorchTensor] = None
    ) -> TorchTensor:
        """Compute pairwise distances using efficient PyTorch operations."""
        if Y is None:
            # ||x - y||^2 = ||x||^2 + ||y||^2 - 2<x,y>
            X_sqnorms = torch.sum(X**2, dim=1, keepdim=True)
            distances = X_sqnorms + X_sqnorms.T - 2 * torch.mm(X, X.T)
            distances = torch.sqrt(torch.clamp(distances, min=0))  # Avoid numerical issues
            return distances
        else:
            X_sqnorms = torch.sum(X**2, dim=1, keepdim=True)
            Y_sqnorms = torch.sum(Y**2, dim=1, keepdim=True)
            distances = X_sqnorms + Y_sqnorms.T - 2 * torch.mm(X, Y.T)
            distances = torch.sqrt(torch.clamp(distances, min=0))
            return distances
    
    def _batched_pairwise_distances(
        self, 
        X: TorchTensor, 
        batch_size: int
    ) -> TorchTensor:
        """Compute pairwise distances in batches."""
        n_samples = X.shape[0]
        distances = torch.zeros((n_samples, n_samples), device=self._torch_device)
        
        for i in range(0, n_samples, batch_size):
            end_i = min(i + batch_size, n_samples)
            X_batch_i = X[i:end_i]
            
            for j in range(i, n_samples, batch_size):  # Upper triangle only
                end_j = min(j + batch_size, n_samples)
                X_batch_j = X[j:end_j]
                
                batch_distances = self._torch_pairwise_distances(X_batch_i, X_batch_j)
                distances[i:end_i, j:end_j] = batch_distances
                
                # Fill lower triangle (symmetric)
                if i != j:
                    distances[j:end_j, i:end_i] = batch_distances.T
        
        return distances
    
    def knn_search(
        self, 
        X: TorchTensor, 
        k: int,
        query: Optional[TorchTensor] = None,
        metric: str = "euclidean",
        return_distances: bool = True
    ) -> Union[TorchTensor, Tuple[TorchTensor, TorchTensor]]:
        """
        Find k-nearest neighbors using PyTorch operations.
        
        Uses distance computation followed by topk for neighbor selection.
        """
        if metric != "euclidean":
            raise NotImplementedError(f"PyTorch backend only supports euclidean metric, got {metric}")
        
        X = self.to_backend(X)
        
        if query is None:
            # Self-search
            distances = self.pairwise_distances(X, metric=metric)
            # Set diagonal to infinity to exclude self
            distances.fill_diagonal_(float('inf'))
            
            # Get k smallest distances and indices
            sorted_distances, indices = torch.topk(
                distances, k, dim=1, largest=False, sorted=True
            )
            
        else:
            # Query search
            query = self.to_backend(query)
            distances = self.pairwise_distances(query, X, metric=metric)
            
            # Get k smallest distances and indices
            sorted_distances, indices = torch.topk(
                distances, k, dim=1, largest=False, sorted=True
            )
        
        if return_distances:
            return indices.int(), sorted_distances
        else:
            return indices.int()
    
    def pca(
        self, 
        X: TorchTensor, 
        n_components: Optional[int] = None,
        whiten: bool = False
    ) -> Tuple[TorchTensor, TorchTensor, TorchTensor]:
        """
        Compute PCA using PyTorch SVD.
        
        Provides GPU-accelerated PCA computation using PyTorch's
        efficient SVD implementation.
        """
        X = self.to_backend(X)
        n_samples, n_features = X.shape
        
        if n_components is None:
            n_components = min(n_samples, n_features)
        
        # Center the data
        X_mean = torch.mean(X, dim=0, keepdim=True)
        X_centered = X - X_mean
        
        # Compute SVD
        try:
            U, s, Vt = torch.linalg.svd(X_centered, full_matrices=False)
        except Exception as e:
            logger.warning(f"PyTorch SVD failed: {e}, trying alternative method")
            # Fallback to covariance-based approach for numerical stability
            return self._fallback_pca(X_centered, n_components, whiten)
        
        # Select components
        components = Vt[:n_components]
        explained_variance = (s[:n_components] ** 2) / (n_samples - 1)
        total_variance = torch.sum(explained_variance)
        explained_variance_ratio = explained_variance / total_variance
        
        # Transform data
        X_transformed = torch.mm(X_centered, components.T)
        
        if whiten:
            X_transformed = X_transformed / torch.sqrt(explained_variance)
        
        return X_transformed, components, explained_variance_ratio
    
    def _fallback_pca(
        self, 
        X_centered: TorchTensor, 
        n_components: int,
        whiten: bool = False
    ) -> Tuple[TorchTensor, TorchTensor, TorchTensor]:
        """Fallback PCA using covariance matrix eigendecomposition."""
        n_samples, n_features = X_centered.shape
        
        if n_samples > n_features:
            # More samples than features: use covariance matrix
            cov_matrix = torch.mm(X_centered.T, X_centered) / (n_samples - 1)
            eigenvalues, eigenvectors = torch.linalg.eigh(cov_matrix)
            
            # Sort in descending order
            idx = torch.argsort(eigenvalues, descending=True)
            eigenvalues = eigenvalues[idx]
            eigenvectors = eigenvectors[:, idx]
            
            # Select components
            components = eigenvectors[:, :n_components].T
            explained_variance = eigenvalues[:n_components]
            
        else:
            # More features than samples: use Gram matrix
            gram_matrix = torch.mm(X_centered, X_centered.T) / (n_samples - 1)
            eigenvalues, eigenvectors = torch.linalg.eigh(gram_matrix)
            
            # Sort in descending order
            idx = torch.argsort(eigenvalues, descending=True)
            eigenvalues = eigenvalues[idx]
            eigenvectors = eigenvectors[:, idx]
            
            # Compute components
            components = torch.mm(eigenvectors[:, :n_components].T, X_centered)
            components = F.normalize(components, p=2, dim=1)
            explained_variance = eigenvalues[:n_components]
        
        explained_variance_ratio = explained_variance / torch.sum(explained_variance)
        
        # Transform data
        X_transformed = torch.mm(X_centered, components.T)
        
        if whiten:
            X_transformed = X_transformed / torch.sqrt(explained_variance)
        
        return X_transformed, components, explained_variance_ratio
    
    def _validate_device(self) -> None:
        """Validate device for PyTorch backend."""
        if not TORCH_AVAILABLE:
            raise RuntimeError(
                "PyTorch backend not available. Please install torch."
            )
        
        if self.device == "cuda" and not torch.cuda.is_available():
            logger.warning("CUDA not available for PyTorch, falling back to CPU")
            self.device = "cpu"
            self._torch_device = torch.device("cpu")
