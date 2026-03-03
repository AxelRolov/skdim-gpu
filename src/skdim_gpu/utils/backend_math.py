"""
Backend-agnostic math utilities for skdim-gpu.

Provides get_xp() to obtain the appropriate array module (numpy, cupy, or
a thin torch wrapper) so estimator code can be written once and run on any
backend.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from ..backends.base import BaseBackend

from .logging import get_logger

logger = get_logger(__name__)


class TorchCompat:
    """Thin wrapper that gives torch a numpy-compatible interface.

    Normalises the most common API differences so that estimator code
    can call ``xp.log(arr)`` etc. regardless of whether xp is numpy,
    cupy, or this wrapper.
    """

    def __init__(self):
        import torch

        self._torch = torch

    # --- array creation ---
    def array(self, data, dtype=None):
        import torch

        if isinstance(data, torch.Tensor):
            return data
        t = torch.as_tensor(data)
        if dtype is not None:
            t = t.to(dtype)
        return t

    def zeros(self, shape, dtype=None):
        return self._torch.zeros(shape, dtype=dtype)

    def ones(self, shape, dtype=None):
        return self._torch.ones(shape, dtype=dtype)

    def arange(self, *args, **kwargs):
        return self._torch.arange(*args, **kwargs)

    def linspace(self, start, stop, num, **kwargs):
        return self._torch.linspace(start, stop, num, **kwargs)

    def empty(self, shape, dtype=None):
        return self._torch.empty(shape, dtype=dtype)

    def full(self, shape, fill_value, dtype=None):
        return self._torch.full(shape, fill_value, dtype=dtype)

    def eye(self, n, dtype=None):
        return self._torch.eye(n, dtype=dtype)

    # --- element-wise math ---
    def log(self, x):
        return self._torch.log(x)

    def log2(self, x):
        return self._torch.log2(x)

    def exp(self, x):
        return self._torch.exp(x)

    def sqrt(self, x):
        return self._torch.sqrt(x)

    def abs(self, x):
        return self._torch.abs(x)

    def sign(self, x):
        return self._torch.sign(x)

    def floor(self, x):
        return self._torch.floor(x)

    def ceil(self, x):
        return self._torch.ceil(x)

    def clip(self, x, a_min=None, a_max=None):
        return self._torch.clamp(x, min=a_min, max=a_max)

    def maximum(self, x, y):
        return self._torch.maximum(x, y)

    def minimum(self, x, y):
        return self._torch.minimum(x, y)

    def power(self, x, p):
        return self._torch.pow(x, p)

    # --- reductions ---
    def sum(self, x, axis=None, keepdims=False):
        if axis is None:
            return self._torch.sum(x)
        return self._torch.sum(x, dim=axis, keepdim=keepdims)

    def mean(self, x, axis=None, keepdims=False):
        if axis is None:
            return self._torch.mean(x.float())
        return self._torch.mean(x.float(), dim=axis, keepdim=keepdims)

    def std(self, x, axis=None, keepdims=False, ddof=0):
        if axis is None:
            return self._torch.std(x.float(), correction=ddof)
        return self._torch.std(x.float(), dim=axis, keepdim=keepdims, correction=ddof)

    def var(self, x, axis=None, keepdims=False, ddof=0):
        if axis is None:
            return self._torch.var(x.float(), correction=ddof)
        return self._torch.var(x.float(), dim=axis, keepdim=keepdims, correction=ddof)

    def max(self, x, axis=None, keepdims=False):
        if axis is None:
            return self._torch.max(x)
        result = self._torch.max(x, dim=axis, keepdim=keepdims)
        return result.values

    def min(self, x, axis=None, keepdims=False):
        if axis is None:
            return self._torch.min(x)
        result = self._torch.min(x, dim=axis, keepdim=keepdims)
        return result.values

    def argmax(self, x, axis=None):
        return self._torch.argmax(x, dim=axis)

    def argmin(self, x, axis=None):
        return self._torch.argmin(x, dim=axis)

    def cumsum(self, x, axis=0):
        return self._torch.cumsum(x, dim=axis)

    # --- sorting / searching ---
    def sort(self, x, axis=-1):
        result = self._torch.sort(x, dim=axis)
        return result.values

    def argsort(self, x, axis=-1):
        return self._torch.argsort(x, dim=axis)

    def searchsorted(self, sorted_seq, values, side="left"):
        return self._torch.searchsorted(sorted_seq, values, right=(side == "right"))

    def unique(self, x, return_counts=False):
        return self._torch.unique(x, return_counts=return_counts)

    # --- linear algebra ---
    def dot(self, a, b):
        return self._torch.matmul(a, b)

    def matmul(self, a, b):
        return self._torch.matmul(a, b)

    def norm(self, x, axis=None, keepdims=False):
        if axis is None:
            return self._torch.linalg.norm(x)
        return self._torch.linalg.norm(x, dim=axis, keepdim=keepdims)

    def svd(self, x, full_matrices=False):
        return self._torch.linalg.svd(x, full_matrices=full_matrices)

    def eigh(self, x):
        return self._torch.linalg.eigh(x)

    def solve(self, a, b):
        return self._torch.linalg.solve(a, b)

    # --- shape manipulation ---
    def reshape(self, x, shape):
        return x.reshape(shape)

    def squeeze(self, x, axis=None):
        if axis is None:
            return self._torch.squeeze(x)
        return self._torch.squeeze(x, dim=axis)

    def expand_dims(self, x, axis):
        return self._torch.unsqueeze(x, dim=axis)

    def concatenate(self, arrays, axis=0):
        return self._torch.cat(arrays, dim=axis)

    def stack(self, arrays, axis=0):
        return self._torch.stack(arrays, dim=axis)

    def tile(self, x, reps):
        return x.repeat(reps)

    # --- boolean / comparison ---
    def where(self, condition, x, y):
        return self._torch.where(condition, x, y)

    def any(self, x, axis=None):
        if axis is None:
            return self._torch.any(x)
        return self._torch.any(x, dim=axis)

    def all(self, x, axis=None):
        if axis is None:
            return self._torch.all(x)
        return self._torch.all(x, dim=axis)

    def isnan(self, x):
        return self._torch.isnan(x)

    def isinf(self, x):
        return self._torch.isinf(x)

    def isfinite(self, x):
        return self._torch.isfinite(x)

    # --- constants ---
    @property
    def pi(self):
        import math

        return math.pi

    @property
    def inf(self):
        return float("inf")

    @property
    def nan(self):
        return float("nan")

    # --- type conversions ---
    @property
    def float32(self):
        return self._torch.float32

    @property
    def float64(self):
        return self._torch.float64

    @property
    def int32(self):
        return self._torch.int32

    @property
    def int64(self):
        return self._torch.int64

    def astype(self, x, dtype):
        return x.to(dtype)

    # --- misc ---
    def item(self, x):
        """Extract scalar value from array."""
        if hasattr(x, "item"):
            return x.item()
        return float(x)


# Singleton instance, created lazily
_torch_compat = None


def get_xp(backend: BaseBackend) -> Any:
    """Return the array module matching the given backend.

    Parameters
    ----------
    backend : BaseBackend
        The active backend instance.

    Returns
    -------
    module or TorchCompat
        numpy, cupy, or a TorchCompat wrapper providing a numpy-like API.
    """
    name = backend.name

    if name == "numpy":
        return np

    if name == "cupy":
        import cupy

        return cupy

    if name == "torch":
        global _torch_compat
        if _torch_compat is None:
            _torch_compat = TorchCompat()
        return _torch_compat

    # Unknown backend — fall back to numpy
    logger.warning(f"Unknown backend '{name}', falling back to numpy for math ops")
    return np
