"""
Backend abstraction layer for skdim-gpu.

Provides unified interfaces for NumPy, CuPy, and PyTorch backends
with automatic device detection and fallback mechanisms.
"""

from .base import BaseBackend
from .cupy_backend import CupyBackend
from .numpy_backend import NumpyBackend
from .registry import (
    detect_best_backend,
    get_backend,
    get_backend_info,
    list_available_backends,
    set_default_backend,
)
from .torch_backend import TorchBackend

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
