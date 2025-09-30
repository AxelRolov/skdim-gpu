"""
Memory management utilities for skdim-gpu.

Provides functions for efficient memory management, batching strategies,
and memory usage monitoring across different backends.
"""

import gc
import psutil
import numpy as np
from typing import Iterator, Tuple, Optional, Union, Any
from ..utils.logging import get_logger

logger = get_logger(__name__)


def get_available_memory() -> int:
    """
    Get available system memory in bytes.
    
    Returns
    -------
    int
        Available memory in bytes.
    """
    return psutil.virtual_memory().available


def get_gpu_memory() -> Tuple[int, int]:
    """
    Get GPU memory information if available.
    
    Returns
    -------
    Tuple[int, int]
        (free_memory, total_memory) in bytes. Returns (0, 0) if no GPU.
    """
    try:
        import cupy as cp
        mempool = cp.get_default_memory_pool()
        free_bytes = mempool.free_bytes()
        total_bytes = mempool.total_bytes()
        return free_bytes, total_bytes
    except ImportError:
        return 0, 0


def estimate_memory_usage(
    n_samples: int, 
    n_features: int, 
    dtype: np.dtype = np.float64,
    operation: str = "pairwise_distances"
) -> int:
    """
    Estimate memory usage for common operations.
    
    Parameters
    ----------
    n_samples : int
        Number of samples.
    n_features : int
        Number of features.
    dtype : np.dtype, default=np.float64
        Data type.
    operation : str, default="pairwise_distances"
        Operation type ("pairwise_distances", "knn", "pca").
        
    Returns
    -------
    int
        Estimated memory usage in bytes.
    """
    element_size = np.dtype(dtype).itemsize
    
    if operation == "pairwise_distances":
        # Input data + distance matrix
        input_memory = n_samples * n_features * element_size
        distance_memory = n_samples * n_samples * element_size
        return input_memory + distance_memory
        
    elif operation == "knn":
        # Input data + neighbors + distances (assume k=10% of n_samples)
        k = max(10, n_samples // 10)
        input_memory = n_samples * n_features * element_size
        neighbors_memory = n_samples * k * 4  # int32
        distances_memory = n_samples * k * element_size
        return input_memory + neighbors_memory + distances_memory
        
    elif operation == "pca":
        # Input data + transformed data + components
        input_memory = n_samples * n_features * element_size
        components_memory = n_features * n_features * element_size
        transformed_memory = n_samples * n_features * element_size
        return input_memory + components_memory + transformed_memory
        
    else:
        # Default: just input data
        return n_samples * n_features * element_size


def calculate_batch_size(
    n_samples: int,
    n_features: int,
    available_memory: Optional[int] = None,
    memory_fraction: float = 0.8,
    operation: str = "pairwise_distances",
    dtype: np.dtype = np.float64
) -> int:
    """
    Calculate optimal batch size for memory-efficient processing.
    
    Parameters
    ----------
    n_samples : int
        Total number of samples.
    n_features : int
        Number of features.
    available_memory : int, optional
        Available memory in bytes. If None, uses system available memory.
    memory_fraction : float, default=0.8
        Fraction of available memory to use.
    operation : str, default="pairwise_distances"
        Operation type for memory estimation.
    dtype : np.dtype, default=np.float64
        Data type.
        
    Returns
    -------
    int
        Optimal batch size.
    """
    if available_memory is None:
        available_memory = get_available_memory()
    
    usable_memory = int(available_memory * memory_fraction)
    
    # Binary search for optimal batch size
    min_batch = 1
    max_batch = n_samples
    
    while min_batch < max_batch:
        batch_size = (min_batch + max_batch + 1) // 2
        estimated_usage = estimate_memory_usage(
            batch_size, n_features, dtype, operation
        )
        
        if estimated_usage <= usable_memory:
            min_batch = batch_size
        else:
            max_batch = batch_size - 1
    
    batch_size = max(1, min_batch)
    logger.debug(
        f"Calculated batch size: {batch_size} for {n_samples} samples "
        f"({available_memory / 1e9:.1f}GB available memory)"
    )
    
    return batch_size


def batch_iterator(
    X: np.ndarray, 
    batch_size: Optional[int] = None,
    memory_fraction: float = 0.8
) -> Iterator[Tuple[np.ndarray, slice]]:
    """
    Create batches of data for memory-efficient processing.
    
    Parameters
    ----------
    X : np.ndarray
        Input data array.
    batch_size : int, optional
        Batch size. If None, calculates optimal size.
    memory_fraction : float, default=0.8
        Fraction of available memory to use.
        
    Yields
    ------
    Tuple[np.ndarray, slice]
        (batch_data, batch_slice) for each batch.
    """
    n_samples, n_features = X.shape
    
    if batch_size is None:
        batch_size = calculate_batch_size(
            n_samples, n_features, memory_fraction=memory_fraction
        )
    
    for start in range(0, n_samples, batch_size):
        end = min(start + batch_size, n_samples)
        batch_slice = slice(start, end)
        yield X[batch_slice], batch_slice


class MemoryMonitor:
    """Context manager for monitoring memory usage during operations."""
    
    def __init__(self, operation_name: str = "operation"):
        self.operation_name = operation_name
        self.start_memory = None
        self.peak_memory = None
        
    def __enter__(self):
        gc.collect()  # Clean up before monitoring
        self.start_memory = psutil.Process().memory_info().rss
        return self
        
    def __exit__(self, exc_type, exc_val, exc_tb):
        gc.collect()
        end_memory = psutil.Process().memory_info().rss
        self.peak_memory = end_memory
        
        memory_used = (end_memory - self.start_memory) / 1e6  # MB
        logger.info(
            f"{self.operation_name} used {memory_used:.1f}MB "
            f"(peak: {end_memory / 1e6:.1f}MB)"
        )


def cleanup_memory(backend: str = "auto") -> None:
    """
    Clean up memory for the specified backend.
    
    Parameters
    ----------
    backend : str, default="auto"
        Backend to clean up ("auto", "numpy", "cupy", "torch").
    """
    if backend in {"auto", "numpy"}:
        gc.collect()
    
    if backend in {"auto", "cupy"}:
        try:
            import cupy as cp
            cp.get_default_memory_pool().free_all_blocks()
            logger.debug("Cleaned up CuPy memory pool")
        except ImportError:
            pass
    
    if backend in {"auto", "torch"}:
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
                logger.debug("Cleaned up PyTorch CUDA cache")
        except ImportError:
            pass
