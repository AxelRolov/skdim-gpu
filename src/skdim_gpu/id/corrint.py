"""
Native GPU-accelerated CorrInt (Correlation Integral) estimator.

Reference
---------
Grassberger, P. & Procaccia, I.
"Measuring the strangeness of strange attractors."
Physica D 9, 189–208 (1983).

Algorithm
---------
The correlation integral C(r) counts the fraction of point pairs within
distance r:

    C(r) = (2 / n(n-1)) * #{(i,j) : ||x_i - x_j|| < r}

For data on a d-dimensional manifold, C(r) ~ r^d for small r.
Taking the log-log slope of C(r) vs r gives the correlation dimension.

Implementation uses k-NN distances to derive C(r) at multiple radii and
performs a linear regression on the log-log plot.
"""

import numpy as np
from typing import Optional

from .base import BaseEstimator, BaseBackend
from ..utils.logging import get_logger

logger = get_logger(__name__)


class CorrInt(BaseEstimator):
    """GPU-accelerated Correlation Integral dimension estimator.

    Parameters
    ----------
    k1 : int, default=10
        Minimum number of neighbors for radius selection.
    k2 : int, default=20
        Maximum number of neighbors for radius selection.
    device : str, default="auto"
        Device specification.
    backend : str, default="auto"
        Backend specification.
    """

    def __init__(
        self,
        k1: int = 10,
        k2: int = 20,
        device: str = "auto",
        backend: str = "auto",
        **kwargs,
    ):
        self.k1 = k1
        self.k2 = k2
        super().__init__(device=device, backend=backend, **kwargs)

    def _get_estimator_name(self) -> str:
        return "CorrInt"

    def _estimate_dimension(self, X_backend, backend: BaseBackend) -> float:
        n_samples = X_backend.shape[0]
        k2 = min(self.k2, n_samples - 1)
        k1 = min(self.k1, k2)

        # k-NN search for k2 neighbors
        _indices, distances = backend.knn_search(
            X_backend, k=k2, return_distances=True
        )

        dist_np = backend.to_numpy(distances).astype(np.float64)

        # Use k-th NN distances (for k in [k1..k2]) as radii
        # For each k, the correlation integral C(r_k) ≈ k / n
        # because approximately k out of n points fall within distance r_k.
        log_r = []
        log_C = []

        for k in range(k1, k2 + 1):
            # Median of k-th NN distances as a robust radius estimate
            r_k = np.median(dist_np[:, k - 1])
            if r_k <= 0:
                continue

            # C(r_k) ≈ k / (n - 1)  (fraction of neighbors within r_k)
            C_k = k / (n_samples - 1)

            log_r.append(np.log(r_k))
            log_C.append(np.log(C_k))

        log_r = np.array(log_r)
        log_C = np.array(log_C)

        if len(log_r) < 2:
            logger.warning("CorrInt: too few valid radii for regression")
            return 1.0

        # Linear regression: log(C) = d * log(r) + const
        # d = slope of log-log plot
        A = np.vstack([log_r, np.ones(len(log_r))]).T
        result = np.linalg.lstsq(A, log_C, rcond=None)
        d_hat = result[0][0]

        return float(max(d_hat, 0.1))
