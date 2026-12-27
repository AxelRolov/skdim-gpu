"""
Unit tests for native intrinsic dimension estimators.

Tests estimator functionality, accuracy, and GPU acceleration
with synthetic datasets of known dimensionality.
"""

from typing import Dict, List

import numpy as np
import pytest

from skdim_gpu.backends import list_available_backends
from skdim_gpu.datasets import generate_manifold_data, hyperBall
from skdim_gpu.id import ESS, MADA, MLE, CorrInt, DANCo, FisherS, MiND_ML, TwoNN, lPCA
from skdim_gpu.utils.logging import get_logger

logger = get_logger(__name__)


class TestEstimatorBasics:
    """Test basic estimator functionality."""

    @pytest.fixture
    def test_data(self):
        """Generate test data with known intrinsic dimension."""
        return hyperBall(n=500, d=5, ambient_dim=10, random_state=42), 5

    @pytest.fixture
    def available_backends(self) -> List[str]:
        """Get available backends for testing."""
        return list_available_backends()

    def test_estimator_creation(self, available_backends):
        """Test that estimators can be created with different backends."""
        estimators = [DANCo, TwoNN, MiND_ML, FisherS, CorrInt, ESS, MLE, MADA]

        for EstimatorClass in estimators:
            for backend in available_backends:
                estimator = EstimatorClass(backend=backend, device="auto")
                assert estimator is not None
                assert estimator.backend == backend

    def test_estimator_fitting(self, test_data, available_backends):
        """Test that estimators can fit data."""
        X, true_dim = test_data

        estimators = [TwoNN, MLE, MADA]

        for EstimatorClass in estimators:
            for backend in available_backends:
                estimator = EstimatorClass(backend=backend, device="auto")
                estimator.fit(X)

                assert estimator.dimension_ is not None
                assert isinstance(estimator.dimension_, float)
                assert estimator.dimension_ > 0

    def test_local_estimator_fit(self, test_data, available_backends):
        """Test local (pointwise) estimators."""
        X, true_dim = test_data

        for backend in available_backends:
            estimator = lPCA(backend=backend, device="auto", n_neighbors=50)
            estimator.fit_pw(X, n_neighbors=50)

            assert estimator.dimension_pw_ is not None
            assert isinstance(estimator.dimension_pw_, np.ndarray)
            assert len(estimator.dimension_pw_) == X.shape[0]
            assert estimator.dimension_ is not None

    def test_estimator_str_repr(self):
        """Test string representation."""
        est = TwoNN(backend="numpy", device="cpu")
        s = str(est)
        assert "TwoNN" in s
        assert "numpy" in s


class TestEstimatorAccuracy:
    """Test estimator accuracy on synthetic datasets."""

    @pytest.fixture
    def synthetic_datasets(self) -> List[Dict]:
        """Generate synthetic datasets with known dimensions."""
        datasets = []
        test_cases = [
            ("ball", 500, 3, 6),
            ("ball", 1000, 5, 10),
        ]
        for manifold_type, n_samples, intrinsic_dim, ambient_dim in test_cases:
            data, true_dim = generate_manifold_data(
                manifold_type=manifold_type,
                n_samples=n_samples,
                intrinsic_dim=intrinsic_dim,
                ambient_dim=ambient_dim,
                noise=0.0,
                random_state=42,
            )
            datasets.append(
                {
                    "data": data,
                    "true_dim": true_dim,
                    "name": (
                        f"{manifold_type}_{n_samples}"
                        f"x{intrinsic_dim}d_amb{ambient_dim}"
                    ),
                }
            )
        return datasets

    def test_twonn_accuracy(self, synthetic_datasets):
        """TwoNN should estimate within 20% relative error on clean data.

        This was 50%, which is wide enough to pass an estimator that is wrong by
        half. A ~45% empirical-CDF normalisation error lived behind that bound
        until it was found from outside the project. Measured error on these
        fixtures is 6.7% (d=3) and 5.6% (d=5), so 20% still leaves room for
        TwoNN's genuine finite-sample underestimate without waving through a
        systematic defect.
        """
        for ds in synthetic_datasets:
            est = TwoNN(backend="numpy", device="cpu")
            est.fit(ds["data"])
            rel_err = abs(est.dimension_ - ds["true_dim"]) / ds["true_dim"]
            assert rel_err < 0.2, (
                f"TwoNN on {ds['name']}: rel_err={rel_err:.2%}, "
                f"est={est.dimension_:.2f}, true={ds['true_dim']}"
            )

    def test_mle_accuracy(self, synthetic_datasets):
        """MLE should estimate within 50% relative error on clean data."""
        for ds in synthetic_datasets:
            est = MLE(backend="numpy", device="cpu")
            est.fit(ds["data"])
            rel_err = abs(est.dimension_ - ds["true_dim"]) / ds["true_dim"]
            assert rel_err < 0.5, (
                f"MLE on {ds['name']}: rel_err={rel_err:.2%}, "
                f"est={est.dimension_:.2f}, true={ds['true_dim']}"
            )

    def test_mada_accuracy(self, synthetic_datasets):
        """MADA should estimate within 50% relative error on clean data."""
        for ds in synthetic_datasets:
            est = MADA(backend="numpy", device="cpu")
            est.fit(ds["data"])
            rel_err = abs(est.dimension_ - ds["true_dim"]) / ds["true_dim"]
            assert rel_err < 0.5, (
                f"MADA on {ds['name']}: rel_err={rel_err:.2%}, "
                f"est={est.dimension_:.2f}, true={ds['true_dim']}"
            )

    def test_mind_ml_accuracy(self, synthetic_datasets):
        """MiND_ML should produce a reasonable estimate."""
        for ds in synthetic_datasets:
            est = MiND_ML(backend="numpy", device="cpu")
            est.fit(ds["data"])
            assert est.dimension_ is not None
            assert est.dimension_ > 0

    def test_corrint_accuracy(self, synthetic_datasets):
        """CorrInt should produce a reasonable estimate."""
        for ds in synthetic_datasets:
            est = CorrInt(backend="numpy", device="cpu")
            est.fit(ds["data"])
            assert est.dimension_ is not None
            assert est.dimension_ > 0

    def test_danco_accuracy(self, synthetic_datasets):
        """DANCo should produce a positive integer estimate."""
        for ds in synthetic_datasets:
            est = DANCo(backend="numpy", device="cpu")
            est.fit(ds["data"])
            assert est.dimension_ is not None
            assert est.dimension_ > 0

    def test_lpca_accuracy(self, synthetic_datasets):
        """lPCA global estimate should be reasonable."""
        for ds in synthetic_datasets:
            est = lPCA(backend="numpy", device="cpu", n_neighbors=50)
            est.fit(ds["data"])
            assert est.dimension_ is not None
            assert est.dimension_ > 0

    def test_noise_robustness(self):
        """Test that noise doesn't completely destroy estimates."""
        X_clean, true_dim = generate_manifold_data(
            "ball",
            n_samples=1000,
            intrinsic_dim=5,
            ambient_dim=10,
            noise=0.0,
            random_state=42,
        )
        X_noisy, _ = generate_manifold_data(
            "ball",
            n_samples=1000,
            intrinsic_dim=5,
            ambient_dim=10,
            noise=0.1,
            random_state=42,
        )

        for EstimatorClass in [TwoNN, MLE]:
            est_clean = EstimatorClass(backend="numpy", device="cpu")
            est_clean.fit(X_clean)

            est_noisy = EstimatorClass(backend="numpy", device="cpu")
            est_noisy.fit(X_noisy)

            noise_effect = abs(est_noisy.dimension_ - est_clean.dimension_) / max(
                est_clean.dimension_, 1e-10
            )
            assert noise_effect < 1.0, (
                f"{EstimatorClass.__name__} too sensitive: "
                f"clean={est_clean.dimension_:.2f}, noisy={est_noisy.dimension_:.2f}"
            )


class TestPerformanceComparison:
    """Test performance improvements of GPU backends."""

    @pytest.mark.skipif(
        len([b for b in list_available_backends() if b != "numpy"]) == 0,
        reason="No GPU backends available for performance comparison",
    )
    def test_backend_performance(self):
        """Compare performance across backends."""
        import time

        available_backends = list_available_backends()
        if len(available_backends) < 2:
            pytest.skip("Need multiple backends for performance comparison")

        data, _ = generate_manifold_data(
            "ball",
            n_samples=1000,
            intrinsic_dim=10,
            ambient_dim=20,
            random_state=42,
        )

        for backend in available_backends:
            est = TwoNN(backend=backend, device="auto")
            start = time.time()
            est.fit(data)
            duration = time.time() - start
            logger.info(f"{backend}: {duration:.3f}s, dim={est.dimension_:.2f}")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
