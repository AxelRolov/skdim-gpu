"""
Backend registry and selection system for skdim-gpu.

Provides centralized backend management with automatic detection,
fallback mechanisms, and performance-based selection.
"""

from typing import Dict, List, Optional, Type, Literal
import os

from .base import BaseBackend
from .numpy_backend import NumpyBackend
from .cupy_backend import CupyBackend
from .faiss_backend import FaissBackend
from .torch_backend import TorchBackend
from ..utils.logging import get_logger

logger = get_logger(__name__)

DeviceType = Literal["auto", "cpu", "cuda"]
BackendType = Literal["auto", "numpy", "cupy", "faiss", "torch"]

# Global backend registry
_BACKEND_REGISTRY: Dict[str, Type[BaseBackend]] = {
    "numpy": NumpyBackend,
    "cupy": CupyBackend,
    "faiss": FaissBackend,
    "torch": TorchBackend,
}

# Global default backend
_DEFAULT_BACKEND: str = "auto"


def register_backend(name: str, backend_class: Type[BaseBackend]) -> None:
    """
    Register a new backend.
    
    Parameters
    ----------
    name : str
        Backend name identifier.
    backend_class : Type[BaseBackend]
        Backend class implementing BaseBackend interface.
    """
    _BACKEND_REGISTRY[name] = backend_class
    logger.debug(f"Registered backend: {name}")


def list_available_backends() -> List[str]:
    """
    List all available backends on the current system.
    
    Returns
    -------
    List[str]
        List of available backend names.
    """
    available = []
    for name, backend_class in _BACKEND_REGISTRY.items():
        try:
            backend = backend_class()
            if backend.is_available():
                available.append(name)
        except Exception as e:
            logger.debug(f"Backend {name} not available: {e}")
    
    return available


def detect_best_backend(
    device: DeviceType = "auto",
    data_size: Optional[int] = None,
    prefer_gpu: bool = True
) -> str:
    """
    Automatically detect the best available backend.
    
    Parameters
    ----------
    device : DeviceType, default="auto"
        Target device preference.
    data_size : int, optional
        Expected data size for optimization hints.
    prefer_gpu : bool, default=True
        Whether to prefer GPU backends when available.
        
    Returns
    -------
    str
        Name of the best available backend.
    """
    available_backends = list_available_backends()
    
    if not available_backends:
        raise RuntimeError("No backends available")
    
    # Always have numpy as fallback
    if "numpy" not in available_backends:
        available_backends.append("numpy")
    
    # Filter by device preference
    if device == "cpu":
        # CPU-only backends
        cpu_backends = ["numpy"]
        available_backends = [b for b in available_backends if b in cpu_backends]
    elif device == "cuda":
        # GPU-capable backends
        gpu_backends = ["cupy", "faiss", "torch"]
        gpu_available = [b for b in available_backends if b in gpu_backends]
        if gpu_available:
            available_backends = gpu_available
        else:
            logger.warning("No GPU backends available, falling back to CPU")
            available_backends = ["numpy"]
    
    # Rank backends by performance and suitability
    backend_scores = {}
    
    for backend_name in available_backends:
        score = 0
        
        # Base scores
        if backend_name == "cupy":
            score += 100  # Best overall GPU performance
        elif backend_name == "faiss":
            score += 90   # Excellent for k-NN search
        elif backend_name == "torch":
            score += 80   # Good GPU performance, great ecosystem
        elif backend_name == "numpy":
            score += 50   # Reliable fallback
        
        # Size-based adjustments
        if data_size is not None:
            if data_size > 100000:  # Large datasets
                if backend_name == "faiss":
                    score += 20  # FAISS excels with large datasets
                elif backend_name == "cupy":
                    score += 15  # CuPy handles large arrays well
            elif data_size < 1000:  # Small datasets
                if backend_name == "numpy":
                    score += 10  # NumPy overhead is minimal for small data
        
        # GPU preference adjustment
        if prefer_gpu:
            backend_class = _BACKEND_REGISTRY[backend_name]
            try:
                backend = backend_class(device=device)
                if backend.is_gpu:
                    score += 30
            except Exception:
                pass
        
        backend_scores[backend_name] = score
    
    # Select highest scoring backend
    best_backend = max(backend_scores, key=backend_scores.get)
    
    logger.info(
        f"Selected backend: {best_backend} "
        f"(device={device}, data_size={data_size})"
    )
    
    return best_backend


def get_backend(
    backend: BackendType = "auto",
    device: DeviceType = "auto",
    **kwargs
) -> BaseBackend:
    """
    Get a backend instance.
    
    Parameters
    ----------
    backend : BackendType, default="auto"
        Backend specification.
    device : DeviceType, default="auto"
        Device specification.
    **kwargs
        Additional arguments passed to backend constructor.
        
    Returns
    -------
    BaseBackend
        Configured backend instance.
        
    Raises
    ------
    ValueError
        If backend is not available or invalid.
    RuntimeError
        If no suitable backend can be found.
    """
    global _DEFAULT_BACKEND
    
    # Resolve backend selection
    if backend == "auto":
        backend = _DEFAULT_BACKEND
        if backend == "auto":
            backend = detect_best_backend(device=device)
    
    # Validate backend
    if backend not in _BACKEND_REGISTRY:
        available = list(_BACKEND_REGISTRY.keys())
        raise ValueError(
            f"Unknown backend '{backend}'. Available backends: {available}"
        )
    
    # Create backend instance
    backend_class = _BACKEND_REGISTRY[backend]
    
    try:
        backend_instance = backend_class(device=device, **kwargs)
        
        if not backend_instance.is_available():
            logger.warning(f"Backend {backend} not available, trying fallback")
            return _get_fallback_backend(device)
        
        return backend_instance
        
    except Exception as e:
        logger.warning(f"Failed to create {backend} backend: {e}, trying fallback")
        return _get_fallback_backend(device)


def _get_fallback_backend(device: DeviceType) -> BaseBackend:
    """Get a fallback backend when primary choice fails."""
    fallback_order = ["numpy"]  # Always available
    
    if device in {"auto", "cuda"}:
        fallback_order = ["cupy", "torch", "faiss", "numpy"]
    
    for backend_name in fallback_order:
        if backend_name in _BACKEND_REGISTRY:
            try:
                backend_class = _BACKEND_REGISTRY[backend_name]
                backend_instance = backend_class(device=device)
                
                if backend_instance.is_available():
                    logger.info(f"Using fallback backend: {backend_name}")
                    return backend_instance
                    
            except Exception as e:
                logger.debug(f"Fallback backend {backend_name} failed: {e}")
                continue
    
    # Last resort: NumPy with CPU
    try:
        return NumpyBackend(device="cpu")
    except Exception as e:
        raise RuntimeError(f"All backends failed, including NumPy fallback: {e}")


def set_default_backend(backend: BackendType) -> None:
    """
    Set the default backend for automatic selection.
    
    Parameters
    ----------
    backend : BackendType
        Default backend name.
    """
    global _DEFAULT_BACKEND
    
    if backend != "auto" and backend not in _BACKEND_REGISTRY:
        available = list(_BACKEND_REGISTRY.keys()) + ["auto"]
        raise ValueError(
            f"Unknown backend '{backend}'. Available backends: {available}"
        )
    
    _DEFAULT_BACKEND = backend
    logger.info(f"Set default backend to: {backend}")


def get_backend_info() -> Dict[str, Dict[str, any]]:
    """
    Get information about all registered backends.
    
    Returns
    -------
    Dict[str, Dict[str, any]]
        Backend information including availability and capabilities.
    """
    info = {}
    
    for name, backend_class in _BACKEND_REGISTRY.items():
        try:
            backend = backend_class()
            info[name] = {
                "available": backend.is_available(),
                "is_gpu": backend.is_gpu,
                "class": backend_class.__name__,
                "module": backend_class.__module__,
            }
        except Exception as e:
            info[name] = {
                "available": False,
                "error": str(e),
                "class": backend_class.__name__,
                "module": backend_class.__module__,
            }
    
    return info


# Initialize default backend from environment variable
_env_backend = os.environ.get("SKDIM_GPU_BACKEND", "auto")
if _env_backend in list(_BACKEND_REGISTRY.keys()) + ["auto"]:
    _DEFAULT_BACKEND = _env_backend
    logger.debug(f"Using backend from environment: {_env_backend}")
else:
    logger.warning(f"Invalid backend in environment variable: {_env_backend}")
