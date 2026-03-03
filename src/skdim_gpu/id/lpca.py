"""
Native GPU-accelerated lPCA (local PCA) estimator.

Reference
---------
Fukunaga, K. & Olsen, D.R.
"An algorithm for finding intrinsic dimensionality of data."
IEEE Transactions on Computers 20(2), 176-183 (1971).

Fan, M. et al.
"Intrinsic dimension estimation of manifolds by incising balls."
Pattern Recognition 42(5), 780-787 (2009).

Algorithm
---------
1. For each point, find its k nearest neighbors.
2. Compute PCA (SVD) on the local neighborhood.
3. Determine local dimension from the eigenvalue spectrum using a gap/ratio
   criterion (Fukunaga-Olsen) or broken-stick model (Fan).
"""

import numpy as np
from typing import Optional

from .base import BaseLocalEstimator, BaseBackend
from ..utils.logging import get_logger

logger = get_logger(__name__)


class lPCA(BaseLocalEstimator):
    """GPU-accelerated local PCA intrinsic dimension estimator.

    Parameters
    ----------
    ver : str, default="FO"
        Version of the algorithm:
        - "FO" : Fukunaga-Olsen ratio criterion
        - "fan" : Fan et al. broken-stick model
        - "maxgap" : Select dimension at the largest eigenvalue gap
    n_neighbors : int, default=100
        Number of neighbors for local neighborhoods.
    device : str, default="auto"
        Device specification.
    backend : str, default="auto"
        Backend specification.
    """

    def __init__(
        self,
        ver: str = "FO",
        n_neighbors: int = 100,
        device: str = "auto",
        backend: str = "auto",
        **kwargs,
    ):
        self.ver = ver
        self.n_neighbors = n_neighbors
        super().__init__(device=device, backend=backend, **kwargs)

    def _get_estimator_name(self) -> str:
        return "lPCA"

    def _estimate_dimension(self, X_backend, backend: BaseBackend) -> float:
        """Global estimate = mean of pointwise estimates."""
        pw = self._estimate_dimension_pointwise(X_backend, backend)
        valid = np.isfinite(pw) & (pw > 0)
        if not np.any(valid):
            return 1.0
        return float(np.mean(pw[valid]))

    def _estimate_dimension_pointwise(
        self, X_backend, backend: BaseBackend
    ) -> np.ndarray:
        n_samples = X_backend.shape[0]
        n_features = X_backend.shape[1]
        k = min(self.n_neighbors, n_samples - 1)

        # k-NN search (GPU accelerated)
        indices, _distances = backend.knn_search(
            X_backend, k=k, return_distances=True
        )

        X = backend.to_numpy(X_backend).astype(np.float64)
        idx = backend.to_numpy(indices).astype(np.int64)

        results = np.zeros(n_samples)

        for i in range(n_samples):
            # Local neighborhood
            local_idx = idx[i, :k]
            local_points = X[local_idx]  # (k, n_features)

            # Center the neighborhood
            center = np.mean(local_points, axis=0)
            local_centered = local_points - center

            # SVD to get eigenvalues
            try:
                _, s, _ = np.linalg.svd(local_centered, full_matrices=False)
            except np.linalg.LinAlgError:
                results[i] = 1.0
                continue

            eigenvalues = s ** 2 / (k - 1)

            if len(eigenvalues) < 2:
                results[i] = 1.0
                continue

            # Determine local dimension
            if self.ver == "FO":
                results[i] = self._fukunaga_olsen(eigenvalues)
            elif self.ver == "fan":
                results[i] = self._broken_stick(eigenvalues)
            elif self.ver == "maxgap":
                results[i] = self._max_gap(eigenvalues)
            else:
                results[i] = self._fukunaga_olsen(eigenvalues)

        return results

    @staticmethod
    def _fukunaga_olsen(eigenvalues: np.ndarray, threshold: float = 0.05) -> float:
        """Fukunaga-Olsen ratio criterion.

        Find the largest d such that lambda_{d} / lambda_{1} > threshold.
        """
        if eigenvalues[0] < 1e-10:
            return 1.0

        ratios = eigenvalues / eigenvalues[0]
        d = np.sum(ratios > threshold)
        return float(max(d, 1))

    @staticmethod
    def _broken_stick(eigenvalues: np.ndarray) -> float:
        """Broken-stick model for eigenvalue significance.

        Compare eigenvalue proportions to the broken-stick distribution.
        """
        p = len(eigenvalues)
        total = np.sum(eigenvalues)
        if total < 1e-10:
            return 1.0

        proportions = eigenvalues / total

        # Broken-stick expected proportions
        bs = np.zeros(p)
        for j in range(p):
            bs[j] = np.sum(1.0 / np.arange(j + 1, p + 1)) / p

        # Count how many eigenvalues exceed the broken-stick threshold
        d = np.sum(proportions > bs)
        return float(max(d, 1))

    @staticmethod
    def _max_gap(eigenvalues: np.ndarray) -> float:
        """Select dimension at the largest eigenvalue gap.

        The intrinsic dimension is placed at the position of the largest
        relative drop in eigenvalues.
        """
        if len(eigenvalues) < 2:
            return 1.0

        # Log-eigenvalues (more stable for gap detection)
        pos = eigenvalues[eigenvalues > 1e-10]
        if len(pos) < 2:
            return 1.0

        log_eig = np.log(pos)
        gaps = -np.diff(log_eig)  # positive gaps = drops in eigenvalue

        if len(gaps) == 0:
            return 1.0

        d = int(np.argmax(gaps)) + 1
        return float(max(d, 1))
