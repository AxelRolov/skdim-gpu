"""
Native GPU-accelerated MiND_ML estimator.

Reference
---------
Lombardi, G., Rozza, A., Ceruti, C., Casiraghi, E. & Campadelli, P.
"Minimum Neighbor Distance Estimators of Intrinsic Dimension."
ECML PKDD (2011).

Algorithm
---------
1. For each point, compute rho_i = r_{1} / r_{k+1}  (ratio of 1st to (k+1)-th
   nearest neighbor distance).
2. Under a d-dimensional uniform model,  rho^d ~ Beta(1, k).
3. The log-likelihood of {rho_i} given d is:
       L(d) = n*log(d*k) + (d-1)*sum(log(rho_i)) + (k-1)*sum(log(1 - rho_i^d))
4. Maximize L(d) over d using scalar optimisation (bounded between 1 and D).
"""

import numpy as np
from scipy.optimize import minimize_scalar

from ..utils.logging import get_logger
from .base import BaseBackend, BaseEstimator

logger = get_logger(__name__)


class MiND_ML(BaseEstimator):
    """GPU-accelerated MiND_ML intrinsic dimension estimator.

    Parameters
    ----------
    k : int, default=20
        Number of nearest neighbors for the outer radius.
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
        return "MiND_ML"

    def _estimate_dimension(self, X_backend, backend: BaseBackend) -> float:
        n_samples = X_backend.shape[0]
        n_features = X_backend.shape[1]
        k = min(self.k, n_samples - 2)  # need at least k+1 neighbors

        # k-NN search for k+1 neighbors (first is r_1, last is r_{k+1})
        _indices, distances = backend.knn_search(
            X_backend, k=k + 1, return_distances=True
        )

        dist_np = backend.to_numpy(distances).astype(np.float64)

        # r1 = first NN distance, r_{k+1} = (k+1)-th NN distance
        r1 = dist_np[:, 0]
        r_kp1 = dist_np[:, k]  # 0-indexed, so column k = (k+1)-th neighbor

        # Guard against zeros
        eps = 1e-300
        r_kp1 = np.maximum(r_kp1, eps)
        rho = r1 / r_kp1  # (n,)

        # Clip rho to (0, 1) exclusive
        rho = np.clip(rho, eps, 1.0 - eps)

        n = len(rho)
        log_rho = np.log(rho)

        # Negative log-likelihood to minimize
        def neg_log_likelihood(d):
            d = max(d, 0.01)
            rho_d = np.power(rho, d)
            # Clip to avoid log(0)
            one_minus_rho_d = np.maximum(1.0 - rho_d, eps)

            ll = (
                n * np.log(d * k)
                + (d - 1.0) * np.sum(log_rho)
                + (k - 1.0) * np.sum(np.log(one_minus_rho_d))
            )
            return -ll

        # Optimise d in [0.5, n_features]
        result = minimize_scalar(
            neg_log_likelihood,
            bounds=(0.5, float(n_features)),
            method="bounded",
        )

        if result.success or np.isfinite(result.fun):
            return float(result.x)

        logger.warning(
            "MiND_ML: optimisation did not converge, " "returning MLE fallback"
        )
        # Fallback: moment estimator
        # E[rho^d] = 1/(k+1) => d ~ log(1/(k+1)) / mean(log(rho))
        mean_log_rho = np.mean(log_rho)
        if abs(mean_log_rho) < eps:
            return 1.0
        return float(-np.log(k + 1) / mean_log_rho)
