"""
Input validation utilities for skdim-gpu.

Provides functions for validating arrays, parameters, and device specifications
across different backends.
"""

import numpy as np
from typing import Union, Tuple, Optional, Any, Literal
from ..utils.logging import get_logger

logger = get_logger(__name__)

DeviceType = Literal["auto", "cpu", "cuda"]
BackendType = Literal["auto", "numpy", "cupy", "faiss", "torch"]


def validate_array(
    X: Union[np.ndarray, Any], 
    name: str = "X",
    min_samples: int = 2,
    min_features: int = 1,
    ensure_2d: bool = True,
    dtype: Optional[np.dtype] = None
) -> np.ndarray:
    """
    Validate input array and convert to numpy if needed.
    
    Parameters
    ----------
    X : array-like
        Input array to validate.
    name : str, default="X"
        Name of the array for error messages.
    min_samples : int, default=2
        Minimum number of samples required.
    min_features : int, default=1
        Minimum number of features required.
    ensure_2d : bool, default=True
        Whether to ensure the array is 2D.
    dtype : np.dtype, optional
        Desired dtype. If None, preserves original dtype.
        
    Returns
    -------
    np.ndarray
        Validated array.
        
    Raises
    ------
    ValueError
        If validation fails.
    """
    # Convert to numpy array if needed
    if hasattr(X, 'get'):  # CuPy array
        X = X.get()
    elif hasattr(X, 'cpu'):  # PyTorch tensor
        X = X.cpu().numpy()
    elif hasattr(X, '__array__'):
        X = np.asarray(X)
    else:
        X = np.array(X)
    
    # Check dtype
    if dtype is not None and X.dtype != dtype:
        X = X.astype(dtype)
    
    # Ensure 2D if requested
    if ensure_2d and X.ndim != 2:
        if X.ndim == 1:
            X = X.reshape(1, -1)
        else:
            raise ValueError(
                f"{name} must be 2D, got {X.ndim}D array with shape {X.shape}"
            )
    
    # Check minimum dimensions
    if X.shape[0] < min_samples:
        raise ValueError(
            f"{name} must have at least {min_samples} samples, "
            f"got {X.shape[0]}"
        )
    
    if ensure_2d and X.shape[1] < min_features:
        raise ValueError(
            f"{name} must have at least {min_features} features, "
            f"got {X.shape[1]}"
        )
    
    logger.debug(f"Validated {name} with shape {X.shape} and dtype {X.dtype}")
    return X


def validate_neighbors_distances(
    neighbors: Optional[np.ndarray] = None,
    distances: Optional[np.ndarray] = None,
    n_samples: Optional[int] = None,
    k: Optional[int] = None
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """
    Validate precomputed neighbors and distances arrays.
    
    Parameters
    ----------
    neighbors : np.ndarray, optional
        Precomputed k-nearest neighbors indices.
    distances : np.ndarray, optional  
        Precomputed k-nearest neighbor distances.
    n_samples : int, optional
        Expected number of samples.
    k : int, optional
        Expected number of neighbors.
        
    Returns
    -------
    Tuple[np.ndarray, np.ndarray]
        Validated neighbors and distances arrays.
        
    Raises
    ------
    ValueError
        If validation fails.
    """
    if neighbors is not None:
        neighbors = validate_array(
            neighbors, "neighbors", ensure_2d=True, dtype=np.int32
        )
        
        if n_samples is not None and neighbors.shape[0] != n_samples:
            raise ValueError(
                f"neighbors must have {n_samples} rows, got {neighbors.shape[0]}"
            )
            
        if k is not None and neighbors.shape[1] != k:
            raise ValueError(
                f"neighbors must have {k} columns, got {neighbors.shape[1]}"
            )
    
    if distances is not None:
        distances = validate_array(
            distances, "distances", ensure_2d=True, dtype=np.float64
        )
        
        if n_samples is not None and distances.shape[0] != n_samples:
            raise ValueError(
                f"distances must have {n_samples} rows, got {distances.shape[0]}"
            )
            
        if k is not None and distances.shape[1] != k:
            raise ValueError(
                f"distances must have {k} columns, got {distances.shape[1]}"
            )
    
    # Check consistency between neighbors and distances
    if neighbors is not None and distances is not None:
        if neighbors.shape != distances.shape:
            raise ValueError(
                f"neighbors and distances must have same shape, "
                f"got {neighbors.shape} and {distances.shape}"
            )
    
    return neighbors, distances


def validate_device_backend(
    device: DeviceType, 
    backend: BackendType
) -> Tuple[DeviceType, BackendType]:
    """
    Validate and resolve device and backend specifications.
    
    Parameters
    ----------
    device : DeviceType
        Device specification ("auto", "cpu", "cuda").
    backend : BackendType
        Backend specification ("auto", "numpy", "cupy", "faiss", "torch").
        
    Returns
    -------
    Tuple[DeviceType, BackendType]
        Validated device and backend.
        
    Raises
    ------
    ValueError
        If combination is invalid.
    """
    valid_devices = {"auto", "cpu", "cuda"}
    valid_backends = {"auto", "numpy", "cupy", "faiss", "torch"}
    
    if device not in valid_devices:
        raise ValueError(f"device must be one of {valid_devices}, got '{device}'")
        
    if backend not in valid_backends:
        raise ValueError(f"backend must be one of {valid_backends}, got '{backend}'")
    
    # Check for incompatible combinations
    if device == "cpu" and backend in {"cupy"}:
        raise ValueError(f"backend '{backend}' requires CUDA device")
        
    if device == "cuda" and backend == "numpy":
        logger.warning(
            "Using numpy backend with CUDA device may not provide GPU acceleration"
        )
    
    return device, backend


def validate_positive_int(value: int, name: str, minimum: int = 1) -> int:
    """
    Validate that a value is a positive integer.
    
    Parameters
    ----------
    value : int
        Value to validate.
    name : str
        Parameter name for error messages.
    minimum : int, default=1
        Minimum allowed value.
        
    Returns
    -------
    int
        Validated value.
        
    Raises
    ------
    ValueError
        If validation fails.
    """
    if not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {type(value)}")
        
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}")
        
    return value
