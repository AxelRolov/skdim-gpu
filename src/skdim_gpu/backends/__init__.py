"""
Backend abstraction layer for skdim-gpu.

Provides unified interfaces for NumPy, CuPy, and PyTorch backends
with automatic device detection and fallback mechanisms.
"""

from .base import BaseBackend
from .numpy_backend import NumpyBackend
from .cupy_backend import CupyBackend  
from .torch_backend import TorchBackend
from .registry import (
    get_backend, 
    set_default_backend, 
    list_available_backends,
    detect_best_backend,
    get_backend_info
)

__all__ = [
    "BaseBackend",
    "NumpyBackend", 
    "CupyBackend",
    "TorchBackend",
    "get_backend",
    "set_default_backend", 
    "list_available_backends",
    "detect_best_backend",
    "get_backend_info",
]
