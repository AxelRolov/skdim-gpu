"""
Base classes for native GPU-accelerated intrinsic dimension estimators.

Estimators implement _estimate_dimension() which runs entirely on the active
backend (numpy / cupy / torch).  No scikit-dimension dependency at runtime.
"""

import numpy as np
from abc import ABC, abstractmethod
from typing import Union, Optional, Tuple, Literal

from ..backends import get_backend, BaseBackend
from ..utils.logging import get_logger
from ..utils.validation import (
    validate_array,
    validate_neighbors_distances,
    validate_device_backend,
    validate_positive_int,
)
from ..utils.memory import MemoryMonitor, cleanup_memory
from ..utils.backend_math import get_xp

logger = get_logger(__name__)

DeviceType = Literal["auto", "cpu", "cuda"]
BackendType = Literal["auto", "numpy", "cupy", "torch"]


class BaseEstimator(ABC):
    """Base class for GPU-accelerated intrinsic dimension estimators.

    Sub-classes must implement :meth:`_estimate_dimension` which receives
    backend-native arrays and returns a scalar dimension estimate.
    """

    def __init__(
        self,
        device: DeviceType = "auto",
        backend: BackendType = "auto",
        n_jobs: int = 1,
        random_state: Optional[int] = None,
    ):
        self.device, self.backend = validate_device_backend(device, backend)
        self.n_jobs = validate_positive_int(n_jobs, "n_jobs", minimum=1)
        self.random_state = random_state

        self._backend: Optional[BaseBackend] = None

        # Fitted state
        self.dimension_: Optional[float] = None
        self.dimension_pw_: Optional[np.ndarray] = None
        self._is_fitted = False

    # ------------------------------------------------------------------
    # Backend helpers
    # ------------------------------------------------------------------

    def _get_backend(self) -> BaseBackend:
        if self._backend is None:
            self._backend = get_backend(backend=self.backend, device=self.device)
        return self._backend

    def _get_xp(self):
        """Shorthand for ``get_xp(self._get_backend())``."""
        return get_xp(self._get_backend())

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abstractmethod
    def _estimate_dimension(self, X_backend, backend: BaseBackend) -> float:
        """Compute intrinsic-dimension estimate on backend-native arrays.

        Parameters
        ----------
        X_backend : backend array
            Data already converted via ``backend.to_backend()``.
        backend : BaseBackend
            The active backend (for calling knn_search, pca, etc.).

        Returns
        -------
        float
            Estimated intrinsic dimension.
        """

    @abstractmethod
    def _get_estimator_name(self) -> str:
        """Human-readable name of this estimator."""

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(
        self,
        X: np.ndarray,
        y=None,
    ) -> "BaseEstimator":
        """Fit the intrinsic dimension estimator.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input data.
        y : ignored
            Present for sklearn-compatible API.

        Returns
        -------
        self
        """
        X = validate_array(X, name="X", min_samples=2)

        backend = self._get_backend()
        X_backend = backend.to_backend(X)

        try:
            with MemoryMonitor(f"{self._get_estimator_name()} fit"):
                self.dimension_ = float(
                    self._estimate_dimension(X_backend, backend)
                )
            self._is_fitted = True

            logger.info(
                f"Fitted {self._get_estimator_name()} "
                f"(dimension: {self.dimension_:.4f})"
            )
        except Exception:
            logger.error(
                f"Failed to fit {self._get_estimator_name()}", exc_info=True
            )
            raise
        finally:
            cleanup_memory(backend.name)

        return self

    def __str__(self) -> str:
        return (
            f"{self._get_estimator_name()}("
            f"device='{self.device}', "
            f"backend='{self.backend}')"
        )

    def __repr__(self) -> str:
        return self.__str__()


class BaseLocalEstimator(BaseEstimator):
    """Base for estimators that can produce both global and per-point estimates.

    Sub-classes must also implement :meth:`_estimate_dimension_pointwise`.
    """

    @abstractmethod
    def _estimate_dimension_pointwise(
        self, X_backend, backend: BaseBackend
    ) -> np.ndarray:
        """Return per-point dimension estimates as a numpy 1-D array.

        Parameters
        ----------
        X_backend : backend array
            Data in backend format.
        backend : BaseBackend
            The active backend.

        Returns
        -------
        np.ndarray of shape (n_samples,)
        """

    def fit_pw(
        self,
        X: np.ndarray,
        n_neighbors: int = 100,
        y=None,
    ) -> "BaseLocalEstimator":
        """Compute per-point (local) intrinsic dimension estimates.

        Parameters
        ----------
        X : array-like of shape (n_samples, n_features)
            Input data.
        n_neighbors : int, default=100
            Number of neighbors for local estimation.
        y : ignored

        Returns
        -------
        self
        """
        X = validate_array(X, name="X", min_samples=n_neighbors + 1)

        backend = self._get_backend()
        X_backend = backend.to_backend(X)

        try:
            with MemoryMonitor(f"{self._get_estimator_name()} fit_pw"):
                self.dimension_pw_ = self._estimate_dimension_pointwise(
                    X_backend, backend
                )
            self.dimension_ = float(np.nanmean(self.dimension_pw_))
            self._is_fitted = True

            logger.info(
                f"Fitted pointwise {self._get_estimator_name()} "
                f"(mean dimension: {self.dimension_:.4f})"
            )
        except Exception:
            logger.error(
                f"Failed to fit pointwise {self._get_estimator_name()}",
                exc_info=True,
            )
            raise
        finally:
            cleanup_memory(backend.name)

        return self
