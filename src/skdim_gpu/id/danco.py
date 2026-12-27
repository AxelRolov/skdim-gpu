"""
Native GPU-accelerated DANCo estimator.

Reference
---------
Ceruti, C., Bassis, S., Rozza, A., Lombardi, G., Casiraghi, E. & Campadelli, P.
"DANCo: Dimensionality from Angle and Norm Concentration."
arXiv:1206.3881 (2012).

Algorithm
---------
1. For each point, find k nearest neighbors.
2. Compute:
   - Norm ratios:   rho_i = ||nn1_i|| / ||nn_k_i||
     (ratio of nearest to k-th NN distances)
   - Angles:        theta_i = angle between vectors (nn1_i - x_i) and (nn2_i - x_i)
3. The distributions of rho and theta depend on intrinsic dimension d.
4. For each candidate d, compute the theoretical distributions and measure
   the KL divergence to the empirical distributions.
5. Select d that minimizes the total KL divergence.
"""

import numpy as np

from ..utils.logging import get_logger
from .base import BaseBackend, BaseEstimator

logger = get_logger(__name__)

# ``np.trapz`` was renamed to ``np.trapezoid`` in NumPy 2.0 and the old alias was
# removed in NumPy 2.4.  This project declares ``numpy>=1.24``, a range that spans
# the rename, so resolve the name once at import time rather than calling either
# spelling directly.
_trapezoid = getattr(np, "trapezoid", None) or np.trapz


class DANCo(BaseEstimator):
    """GPU-accelerated DANCo intrinsic dimension estimator.

    Parameters
    ----------
    k : int, default=10
        Number of nearest neighbors.
    D : int, default=100
        Maximum dimension to search.
    n_angle_bins : int, default=10
        Number of bins for angle histogram.
    n_norm_bins : int, default=10
        Number of bins for norm ratio histogram.
    device : str, default="auto"
        Device specification.
    backend : str, default="auto"
        Backend specification.
    """

    def __init__(
        self,
        k: int = 10,
        D: int = 100,
        n_angle_bins: int = 10,
        n_norm_bins: int = 10,
        device: str = "auto",
        backend: str = "auto",
        **kwargs,
    ):
        self.k = k
        self.D = D
        self.n_angle_bins = n_angle_bins
        self.n_norm_bins = n_norm_bins
        super().__init__(device=device, backend=backend, **kwargs)

    def _get_estimator_name(self) -> str:
        return "DANCo"

    def _estimate_dimension(self, X_backend, backend: BaseBackend) -> float:
        n_samples = X_backend.shape[0]
        n_features = X_backend.shape[1]
        k = min(self.k, n_samples - 1)
        D_max = min(self.D, n_features)

        # k-NN search (GPU-accelerated)
        indices, distances = backend.knn_search(X_backend, k=k, return_distances=True)

        # Convert to numpy for the calibration loop
        X = backend.to_numpy(X_backend).astype(np.float64)
        idx = backend.to_numpy(indices).astype(np.int64)
        dist = backend.to_numpy(distances).astype(np.float64)

        # --- Compute empirical statistics ---

        # Norm ratios: rho = r_1 / r_k
        r1 = dist[:, 0]
        rk = dist[:, k - 1]
        rk = np.maximum(rk, 1e-300)
        rho = r1 / rk
        rho = np.clip(rho, 1e-10, 1.0 - 1e-10)

        # Angles between vectors to 1st and 2nd NN
        nn1 = X[idx[:, 0]] - X  # vector to 1st NN
        nn2 = X[idx[:, 1]] - X  # vector to 2nd NN

        norm1 = np.linalg.norm(nn1, axis=1, keepdims=True)
        norm2 = np.linalg.norm(nn2, axis=1, keepdims=True)
        norm1 = np.maximum(norm1, 1e-10)
        norm2 = np.maximum(norm2, 1e-10)

        cos_theta = np.sum((nn1 / norm1) * (nn2 / norm2), axis=1)
        cos_theta = np.clip(cos_theta, -1.0, 1.0)
        theta = np.arccos(cos_theta)  # in [0, pi]

        # Empirical histograms
        angle_bins = np.linspace(0, np.pi, self.n_angle_bins + 1)
        norm_bins = np.linspace(0, 1, self.n_norm_bins + 1)

        emp_angle_hist = np.histogram(theta, bins=angle_bins, density=True)[0]
        emp_norm_hist = np.histogram(rho, bins=norm_bins, density=True)[0]

        # Normalise to proper probability distributions
        emp_angle_hist = emp_angle_hist / (np.sum(emp_angle_hist) + 1e-300)
        emp_norm_hist = emp_norm_hist / (np.sum(emp_norm_hist) + 1e-300)

        # --- Calibration: find d minimizing KL divergence ---
        best_d = 1
        best_kl = np.inf

        for d in range(1, D_max + 1):
            # Theoretical angle distribution for dimension d:
            # p(theta | d) ∝ sin(theta)^{d-2}  for theta in [0, pi]
            theo_angle_hist = self._theoretical_angle_pdf(d, angle_bins)
            theo_norm_hist = self._theoretical_norm_pdf(d, k, norm_bins)

            # KL divergence (symmetrised)
            kl_angle = self._kl_divergence(emp_angle_hist, theo_angle_hist)
            kl_norm = self._kl_divergence(emp_norm_hist, theo_norm_hist)
            kl_total = kl_angle + kl_norm

            if kl_total < best_kl:
                best_kl = kl_total
                best_d = d

        return float(best_d)

    @staticmethod
    def _theoretical_angle_pdf(d: int, bins: np.ndarray) -> np.ndarray:
        """Theoretical angle distribution for d dimensions.

        p(theta) ∝ sin(theta)^{d-2} for theta in [0, pi].
        """
        n_bins = len(bins) - 1
        if d <= 1:
            # Uniform
            return np.ones(n_bins) / n_bins

        # Integrate sin^{d-2}(theta) over each bin
        pdf = np.zeros(n_bins)
        n_quad = 50  # quadrature points per bin
        for i in range(n_bins):
            t = np.linspace(bins[i], bins[i + 1], n_quad)
            integrand = np.power(np.sin(t), d - 2)
            pdf[i] = _trapezoid(integrand, t)

        total = np.sum(pdf)
        if total > 0:
            pdf = pdf / total
        else:
            pdf = np.ones(n_bins) / n_bins

        return pdf

    @staticmethod
    def _theoretical_norm_pdf(d: int, k: int, bins: np.ndarray) -> np.ndarray:
        """Theoretical norm ratio distribution for d dimensions and k neighbors.

        rho^d ~ Beta(d, d*(k-1)) approximately.  We use rho ~ Beta(1, k-1)
        raised to power 1/d as a simpler approximation.
        In practice, the ratio r_1/r_k for uniform data in d dimensions
        follows  rho^d ~ Beta(1, k-1).
        So the pdf of rho is:  p(rho) = d*(k-1) * rho^{d-1} * (1-rho^d)^{k-2}
        """
        n_bins = len(bins) - 1
        pdf = np.zeros(n_bins)

        n_quad = 50
        for i in range(n_bins):
            r = np.linspace(max(bins[i], 1e-10), min(bins[i + 1], 1.0 - 1e-10), n_quad)
            # p(rho) = d*(k-1) * rho^{d-1} * (1 - rho^d)^{k-2}
            rho_d = np.power(r, d)
            integrand = (
                d
                * (k - 1)
                * np.power(r, d - 1)
                * np.power(np.maximum(1.0 - rho_d, 1e-300), k - 2)
            )
            pdf[i] = _trapezoid(integrand, r)

        total = np.sum(pdf)
        if total > 0:
            pdf = pdf / total
        else:
            pdf = np.ones(n_bins) / n_bins

        return pdf

    @staticmethod
    def _kl_divergence(p: np.ndarray, q: np.ndarray) -> float:
        """Compute symmetrised KL divergence between distributions p and q."""
        eps = 1e-10
        p = np.maximum(p, eps)
        q = np.maximum(q, eps)
        kl_pq = np.sum(p * np.log(p / q))
        kl_qp = np.sum(q * np.log(q / p))
        return 0.5 * (kl_pq + kl_qp)
