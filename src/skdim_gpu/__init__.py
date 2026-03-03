"""
skdim-gpu: Native GPU-accelerated intrinsic dimension estimation.

Provides intrinsic dimension estimators that run entirely on GPU
(via CuPy or PyTorch) with seamless CPU/NumPy fallbacks.
"""

__version__ = "0.2.0"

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
