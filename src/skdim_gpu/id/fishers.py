"""
Native GPU-accelerated FisherS (Fisher Separability) estimator.

Reference
---------
Albergante, L., Bac, J. & Zinovyev, A.
"Estimating the effective dimension of large biological datasets using
Fisher separability analysis."
IJCNN 2019.

Algorithm
---------
1. Preprocess: centre the data, rotate it onto its principal axes, drop the
   components whose variance has fallen below the leading one by more than
   ``conditional_number``, whiten what is left, then (optionally) project
   every point onto the unit sphere.
2. For each margin ``alpha`` in a grid, measure the *inseparability*
   probability: the fraction of ordered pairs ``(i, j)``, ``j != i``, with
   ``<x_i, x_j> / <x_i, x_i> >= alpha``.  A point that a linear Fisher
   discriminant separates from every other point contributes nothing.
3. For points drawn uniformly from a d-sphere that probability has the closed
   form ``p(alpha, d) = (1 - alpha^2)^((d-1)/2) / (alpha * sqrt(2*pi*d))``.
   Inverting it for ``d`` with the Lambert W function turns the measured
   probability into an effective dimension ``n(alpha)``.
4. Report ``n(alpha)`` at the alpha nearest ``0.9 * alpha_max``, where
   ``alpha_max`` is the largest margin at which the data is not yet fully
   separable.

The separability probability is a property of how the points sit relative to
one another, so steps 2-4 see the intrinsic dimension and not the ambient one;
step 1 is what makes that true, by discarding the directions the data does not
actually occupy.  An implementation that skips the PCA and the whitening, or
that infers the dimension from a count of separable points alone, measures the
width of the embedding instead.
"""

import warnings
from typing import Optional, Sequence, Tuple

import numpy as np
from scipy.special import lambertw

from ..utils.backend_math import get_xp
from ..utils.logging import get_logger
from .base import BaseBackend, BaseEstimator

logger = get_logger(__name__)

# Rows of the Gram matrix held at once.  Caps the working set at
# _BLOCK_ROWS x n_samples entries; the reference implementation uses the
# same figure.
_BLOCK_ROWS = 2000

# Smallest squared norm treated as non-zero.  A point sitting exactly on the
# centroid has no direction, so it is inseparable from nothing; the floor
# keeps it out of the counts instead of turning the row into NaNs.  Kept well
# above the float32 denormal range so the guard still bites on backends that
# compute in single precision.
_EPS = 1e-30


def _default_alphas() -> np.ndarray:
    """The reference margin grid: 0.60, 0.62, ..., 0.98."""
    return np.arange(0.6, 1.0, 0.02)


class FisherS(BaseEstimator):
    """GPU-accelerated Fisher Separability dimension estimator.

    Parameters
    ----------
    conditional_number : float, default=10
        Principal components are retained while their variance stays within
        this factor of the leading component's.  Larger values keep more
        components.
    project_on_sphere : bool, default=True
        Whether to scale every point to unit length after whitening.
    alphas : sequence of float, optional
        Margins at which separability is measured, strictly inside ``(0, 1)``
        and increasing.  Defaults to ``np.arange(0.6, 1.0, 0.02)``.
    n_repeat : int, optional
        Deprecated and ignored.  The estimator is deterministic, so there is
        nothing to average over.
    device : str, default="auto"
        Device specification.
    backend : str, default="auto"
        Backend specification.

    Attributes
    ----------
    dimension_ : float
        The estimated intrinsic dimension.
    alphas_ : np.ndarray
        The margin grid that was used.
    n_alpha_ : np.ndarray
        Effective dimension as a function of alpha, ``NaN`` where the data is
        fully separable.  A profile that is flat over the middle of the grid
        indicates a trustworthy estimate.
    """

    def __init__(
        self,
        conditional_number: float = 10,
        project_on_sphere: bool = True,
        alphas: Optional[Sequence[float]] = None,
        n_repeat: Optional[int] = None,
        device: str = "auto",
        backend: str = "auto",
        **kwargs,
    ):
        self.conditional_number = conditional_number
        self.project_on_sphere = project_on_sphere
        self.alphas = alphas

        if n_repeat is not None:
            warnings.warn(
                "FisherS(n_repeat=...) is deprecated and ignored: the "
                "estimator is deterministic and averages over a grid of "
                "margins rather than over random repeats.",
                DeprecationWarning,
                stacklevel=2,
            )
        self.n_repeat = n_repeat

        self.alphas_: Optional[np.ndarray] = None
        self.n_alpha_: Optional[np.ndarray] = None

        super().__init__(device=device, backend=backend, **kwargs)

    def _get_estimator_name(self) -> str:
        return "FisherS"

    # ------------------------------------------------------------------
    # Estimation
    # ------------------------------------------------------------------

    def _estimate_dimension(self, X_backend, backend: BaseBackend) -> float:
        xp = get_xp(backend)
        alphas = self._validated_alphas()

        Xp = self._preprocess(X_backend, backend, xp)
        py_mean = self._mean_inseparability(Xp, xp, alphas)

        n_alpha, n_single = self._dimension_uniform_sphere(py_mean, alphas)

        self.alphas_ = alphas
        self.n_alpha_ = n_alpha

        return float(np.max(n_single))

    def _validated_alphas(self) -> np.ndarray:
        alphas = (
            _default_alphas()
            if self.alphas is None
            else np.asarray(self.alphas, dtype=np.float64).ravel()
        )
        if alphas.size == 0:
            raise ValueError("FisherS: 'alphas' must not be empty")
        if np.any(alphas <= 0) or np.any(alphas >= 1):
            raise ValueError(
                "FisherS: every alpha must lie strictly inside (0, 1), got "
                f"[{alphas.min()}, {alphas.max()}]"
            )
        return alphas

    def _preprocess(self, X_backend, backend: BaseBackend, xp):
        """Centre, rotate onto principal axes, truncate, whiten, normalise.

        Preprocessing is not cosmetic here: the separability statistic is
        measured on these coordinates, so dropping the near-empty principal
        directions and equalising the variance of the rest is what makes the
        estimate track the intrinsic dimension.
        """
        n_samples = X_backend.shape[0]

        # PCA centres internally, so its scores are the centred data in the
        # principal basis.
        scores, _components, variance_ratio = backend.pca(X_backend)

        ratio = backend.to_numpy(variance_ratio).astype(np.float64).ravel()
        if ratio.size == 0 or ratio[0] <= 0:
            raise ValueError("FisherS: data has no variance to analyse")

        # Components come back in decreasing order of variance, so the
        # retained set is the leading block.
        n_keep = max(
            1, int(np.count_nonzero(ratio / ratio[0] > 1.0 / self.conditional_number))
        )
        logger.debug(
            "FisherS: retained %d of %d principal components "
            "(conditional_number=%s)",
            n_keep,
            ratio.size,
            self.conditional_number,
        )
        Xp = scores[:, :n_keep]

        # Whiten: unit sample variance per component (ddof=1, as the
        # reference).  The scores are already centred, so the sum of squares
        # is the sum of squared deviations.
        variance = xp.sum(Xp * Xp, axis=0) / max(n_samples - 1, 1)
        Xp = Xp / xp.sqrt(xp.clip(variance, _EPS, None))

        if self.project_on_sphere:
            sq_norm = xp.sum(Xp * Xp, axis=1)
            Xp = Xp / xp.sqrt(xp.clip(sq_norm, _EPS, None))[:, None]

        return Xp

    def _mean_inseparability(self, Xp, xp, alphas: np.ndarray) -> np.ndarray:
        """Mean inseparability probability at each alpha.

        Returns ``py_mean[b]``, the fraction of ordered pairs ``(i, j)`` with
        ``i != j`` whose projection ``<x_i, x_j> / <x_i, x_i>`` reaches
        ``alphas[b]``.
        """
        n_samples = Xp.shape[0]
        if n_samples < 2:
            return np.zeros(len(alphas))

        sq_norm = xp.clip(xp.sum(Xp * Xp, axis=1), _EPS, None)
        counts = np.zeros(len(alphas), dtype=np.float64)

        for start in range(0, n_samples, _BLOCK_ROWS):
            end = min(start + _BLOCK_ROWS, n_samples)
            gram = Xp[start:end] @ Xp.T

            # Drop the self-products: <x_i, x_i> / <x_i, x_i> is 1 and would
            # otherwise be counted at every alpha.
            rows = xp.arange(end - start)
            gram[rows, rows + start] = 0.0

            ratios = gram / sq_norm[start:end][:, None]
            for b, alpha in enumerate(alphas):
                counts[b] += float(xp.sum(ratios >= float(alpha)))

        # Each of the n points is compared against the other n - 1.
        return counts / (n_samples * (n_samples - 1))

    def _dimension_uniform_sphere(
        self, py_mean: np.ndarray, alphas: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Invert the sphere inseparability law and pick a single estimate."""
        n_alpha = np.full(len(alphas), np.nan)

        # py == 0 means every point is separable at this margin: the law has
        # nothing to invert there.
        measurable = py_mean > 0
        if np.any(measurable):
            p = py_mean[measurable]
            a2 = alphas[measurable] ** 2
            w = np.log(1 - a2)
            arg = -(w / (2 * np.pi * p * p * a2 * (1 - a2)))
            n_alpha[measurable] = np.real(lambertw(arg)) / (-w)

        n_alpha[~np.isfinite(n_alpha)] = np.nan

        valid = np.where(np.isfinite(n_alpha))[0]
        if valid.size == 0:
            warnings.warn(
                "FisherS: every point is separable at every alpha tested, so "
                "the dimension is above what this alpha grid can resolve. "
                "Pass larger 'alphas' (closer to 1) to extend the range.",
                RuntimeWarning,
                stacklevel=2,
            )
            return n_alpha, np.array([np.nan])

        # Read the profile off at 90% of the largest still-measurable margin:
        # far enough out that the sphere law holds, short of the tail where
        # the counts are too sparse to be stable.
        alpha_ref = alphas[valid].max() * 0.9
        offsets = np.abs(alphas[valid] - alpha_ref)
        selected = np.where(offsets == np.min(np.abs(alphas - alpha_ref)))[0]
        if selected.size == 0:
            # The globally nearest alpha is fully separable; take the nearest
            # one that is not.
            selected = np.array([int(np.argmin(offsets))])

        return n_alpha, n_alpha[valid[selected]]
