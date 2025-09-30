"""
skdim-gpu: GPU-accelerated scikit-dimension wrapper

A high-performance wrapper for scikit-dimension that leverages GPU acceleration
for fast intrinsic dimension estimation with seamless CPU fallbacks.
"""

__version__ = "0.1.0"

# Import main modules
from . import backends
from . import utils
from . import id
from . import datasets

# Import key classes for convenience
from .backends import get_backend, set_default_backend
from .utils.logging import get_logger

__all__ = [
    "backends",
    "utils", 
    "id",
    "datasets",
    "get_backend",
    "set_default_backend",
    "get_logger",
]
