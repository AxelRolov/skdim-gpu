"""
Native GPU-accelerated MADA (Manifold-Adaptive Dimension Analysis) estimator.

Reference
---------
Farahmand, A.M., Szepesvári, C. & Audibert, J.Y.
"Manifold-adaptive dimension estimation."
International Conference on Machine Learning (2007).

Algorithm
---------
For each point x_i with neighbors at distances R_1 <= R_2 <= ... <= R_k:
    d_i = log(2) / log(R_k / R_{k/2})

Global estimate = mean(d_i).
"""

import numpy as np
from typing import Optional

from .base import BaseEstimator, BaseBackend
from ..utils.logging import get_logger
from ..utils.backend_math import get_xp

logger = get_logger(__name__)


class MADA(BaseEstimator):
    """GPU-accelerated MADA intrinsic dimension estimator.

    Parameters
    ----------
    k : int, default=20
        Number of nearest neighbors. Must be even.
    device : str, default="auto"
        Device specification.
    backend : str, default="auto"
        Backend specification.
    """

    def __init__(
        self,
        k: int = 20,
        device: str = "auto",
        backend: str = "auto",
        **kwargs,
    ):
        self.k = k
        super().__init__(device=device, backend=backend, **kwargs)

    def _get_estimator_name(self) -> str:
        return "MADA"

    def _estimate_dimension(self, X_backend, backend: BaseBackend) -> float:
        n_samples = X_backend.shape[0]
        k = min(self.k, n_samples - 1)

        # Ensure k is even for the half-way index
        if k % 2 != 0:
            k = k - 1
        if k < 2:
            k = 2
        half_k = k // 2

        # k-NN search
        _indices, distances = backend.knn_search(
            X_backend, k=k, return_distances=True
        )

        # Convert to numpy (small per-point computation)
        dist_np = backend.to_numpy(distances).astype(np.float64)

        # R_k (0-indexed: column k-1) and R_{k/2} (column half_k - 1)
        R_k = dist_np[:, k - 1]
        R_half = dist_np[:, half_k - 1]

        # Guard against zeros / equal distances
        eps = 1e-300
        R_half = np.maximum(R_half, eps)
        ratio = R_k / R_half
        ratio = np.maximum(ratio, 1.0 + 1e-10)  # ratio must be > 1

        log_ratio = np.log(ratio)
        d_i = np.log(2.0) / log_ratio

        # Filter out non-finite values
        valid = np.isfinite(d_i) & (d_i > 0)
        if not np.any(valid):
            logger.warning("MADA: no valid per-point estimates")
            return 1.0

        return float(np.mean(d_i[valid]))
