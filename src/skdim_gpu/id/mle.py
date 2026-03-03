"""
Native GPU-accelerated MLE (Maximum Likelihood Estimation) estimator.

Reference
---------
Levina, E. & Bickel, P.J.
"Maximum Likelihood Estimation of Intrinsic Dimension."
Advances in Neural Information Processing Systems 17 (2004).

Algorithm
---------
For each point x_i with k nearest neighbors at distances R_{i,1} <= ... <= R_{i,k}:

    d_hat_i(k) = (k - 2) / sum_{j=1}^{k-1} log(R_{i,k} / R_{i,j})

The global estimate averages over all points:

    d_hat = (1/n) * sum_i d_hat_i

Or for multiple k values (k1..k2), average the per-k estimates
(MacKay & Ghahramani aggregation).
"""

import numpy as np
from typing import Optional

from .base import BaseEstimator, BaseLocalEstimator, BaseBackend
from ..utils.logging import get_logger
from ..utils.backend_math import get_xp

logger = get_logger(__name__)


class MLE(BaseEstimator):
    """GPU-accelerated Levina-Bickel MLE intrinsic dimension estimator.

    Parameters
    ----------
    k1 : int, default=6
        Minimum number of neighbors to use.
    k2 : int, default=20
        Maximum number of neighbors to use.
        The final estimate averages over k in [k1, k2].
    device : str, default="auto"
        Device specification.
    backend : str, default="auto"
        Backend specification.
    """

    def __init__(
        self,
        k1: int = 6,
        k2: int = 20,
        device: str = "auto",
        backend: str = "auto",
        **kwargs,
    ):
        self.k1 = k1
        self.k2 = k2
        super().__init__(device=device, backend=backend, **kwargs)

    def _get_estimator_name(self) -> str:
        return "MLE"

    def _estimate_dimension(self, X_backend, backend: BaseBackend) -> float:
        n_samples = X_backend.shape[0]
        k2 = min(self.k2, n_samples - 1)
        k1 = min(self.k1, k2)

        # k-NN search for k2 neighbors
        _indices, distances = backend.knn_search(
            X_backend, k=k2, return_distances=True
        )

        # distances: (n, k2), already sorted ascending per row
        dist_np = backend.to_numpy(distances).astype(np.float64)

        # Guard against zeros
        dist_np = np.maximum(dist_np, 1e-300)

        log_dist = np.log(dist_np)  # (n, k2)

        estimates = []
        for k in range(k1, k2 + 1):
            # log(R_{i,k}) for each point
            log_Rk = log_dist[:, k - 1]  # (n,)

            # sum_{j=1}^{k-1} log(R_{i,k} / R_{i,j}) = (k-1)*log(R_k) - sum_{j=0..k-2} log(R_{i,j+1})
            # Note: distances are 0-indexed, so j-th NN distance is dist[:,j]
            sum_log_ratios = (k - 1) * log_Rk - np.sum(log_dist[:, :k - 1], axis=1)

            # Avoid division by zero
            sum_log_ratios = np.maximum(sum_log_ratios, 1e-300)

            # Per-point estimate
            d_hat_i = (k - 2) / sum_log_ratios  # (n,)

            # Average over points (exclude non-finite)
            valid = np.isfinite(d_hat_i) & (d_hat_i > 0)
            if np.any(valid):
                estimates.append(np.mean(d_hat_i[valid]))

        if not estimates:
            logger.warning("MLE: no valid estimates produced")
            return 1.0

        return float(np.mean(estimates))
