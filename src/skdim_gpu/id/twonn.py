"""
Native GPU-accelerated TwoNN (Two Nearest Neighbors) estimator.

Reference
---------
Facco, E., d'Errico, M., Rodriguez, A. & Laio, A.
"Estimating the intrinsic dimension of datasets by a minimal neighborhood
information."  Scientific Reports 7, 12140 (2017).

Algorithm
---------
1. For each point, compute distances to the 1st and 2nd nearest neighbors.
2. Compute mu_i = r2_i / r1_i  (ratio of distances).
3. Sort the mu values: mu_(1) <= mu_(2) <= ... <= mu_(n).
4. The empirical CDF is F(mu_(i)) = i / n.
5. The Pareto distribution CDF is F(mu) = 1 - mu^{-d}.
6. Taking logs: log(1 - F(mu_(i))) = -d * log(mu_(i)).
7. Linear regression of -log(1-F) on log(mu) gives the slope d.
"""

import numpy as np

from ..utils.backend_math import get_xp
from ..utils.logging import get_logger
from .base import BaseBackend, BaseEstimator

logger = get_logger(__name__)


class TwoNN(BaseEstimator):
    """GPU-accelerated TwoNN intrinsic dimension estimator.

    Parameters
    ----------
    discard_fraction : float, default=0.1
        Fraction of largest mu values to discard (outlier trimming).
    device : str, default="auto"
        Device specification ("auto", "cpu", "cuda").
    backend : str, default="auto"
        Backend specification ("auto", "numpy", "cupy", "torch").
    """

    def __init__(
        self,
        discard_fraction: float = 0.1,
        device: str = "auto",
        backend: str = "auto",
        **kwargs,
    ):
        self.discard_fraction = discard_fraction
        super().__init__(device=device, backend=backend, **kwargs)

    def _get_estimator_name(self) -> str:
        return "TwoNN"

    def _estimate_dimension(self, X_backend, backend: BaseBackend) -> float:
        xp = get_xp(backend)
        n_samples = X_backend.shape[0]

        # 1. k-NN search for 2 nearest neighbors
        indices, distances = backend.knn_search(X_backend, k=2, return_distances=True)

        # distances shape: (n, 2)  — col 0 is NN1, col 1 is NN2
        r1 = distances[:, 0]
        r2 = distances[:, 1]

        # Guard against zero distances
        eps = 1e-10
        if backend.name == "torch":
            import torch

            r1 = torch.clamp(r1, min=eps)
        elif backend.name == "cupy":
            import cupy

            r1 = cupy.maximum(r1, eps)
        else:
            r1 = np.maximum(r1, eps)

        mu = r2 / r1  # shape (n,)

        # 2. Sort mu
        mu_sorted = xp.sort(mu)

        # Convert to numpy for the regression (small vector — no perf concern)
        mu_np = backend.to_numpy(mu_sorted).astype(np.float64)

        # 3. Discard top fraction (outliers)
        n_keep = max(2, int(n_samples * (1 - self.discard_fraction)))
        mu_np = mu_np[:n_keep]
        n = len(mu_np)

        # 4. Empirical CDF:  F_i = i / n_samples   (i = 1..n_keep)
        #    The denominator is the ORIGINAL sample count, not the number of
        #    ratios left after the discard. F is the CDF of the whole sample;
        #    the discarded ratios are the largest ones, so the retained range
        #    tops out at F = 1 - discard_fraction, not at F = 1. Dividing by
        #    n_keep instead pushes F to 1 at the end of the retained range,
        #    which blows up -log(1 - F) there and inflates the fitted slope by
        #    ~45% at the default discard_fraction=0.1.
        F = np.arange(1, n + 1, dtype=np.float64) / n_samples

        # 5. Linear regression:  y = d * x  where
        #    x = log(mu),  y = -log(1 - F)
        #    We exclude any point where F = 1 (log(0) undefined). That only
        #    happens at discard_fraction=0, where the reference implementation
        #    raises instead; dropping the point keeps this estimator usable
        #    across the whole range of discard_fraction.
        mask = F < 1.0
        x = np.log(mu_np[mask])
        y = -np.log(1.0 - F[mask])

        # Remove non-finite values
        valid = np.isfinite(x) & np.isfinite(y)
        x = x[valid]
        y = y[valid]

        if len(x) < 2:
            logger.warning("TwoNN: too few valid data points for regression")
            return 1.0

        # OLS through origin:  d = sum(x*y) / sum(x^2)
        d_hat = np.dot(x, y) / np.dot(x, x)

        return float(d_hat)
