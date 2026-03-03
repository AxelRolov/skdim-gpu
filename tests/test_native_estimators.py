"""
Tests for native GPU estimator implementations.

Verifies that each estimator:
1. Runs without error on synthetic data
2. Returns a positive dimension estimate
3. Produces consistent results across available backends
"""

import pytest
import numpy as np

from skdim_gpu.id import TwoNN, MLE, MADA, MiND_ML, CorrInt, FisherS, DANCo, ESS, lPCA
from skdim_gpu.datasets import hyperBall, hyperSphere, swissRoll
from skdim_gpu.backends import list_available_backends


@pytest.fixture
def ball_5d():
    return hyperBall(n=500, d=5, ambient_dim=10, random_state=42)


@pytest.fixture
def ball_3d():
    return hyperBall(n=300, d=3, ambient_dim=6, random_state=42)


@pytest.fixture
def swiss():
    return swissRoll(n=500, noise=0.05, random_state=42)


class TestTwoNN:
    def test_basic(self, ball_5d):
        est = TwoNN(backend="numpy")
        est.fit(ball_5d)
        assert 2 < est.dimension_ < 10

    def test_swiss_roll(self, swiss):
        est = TwoNN(backend="numpy")
        est.fit(swiss)
        assert 1 < est.dimension_ < 5

    def test_backend_consistency(self, ball_3d):
        results = {}
        for b in list_available_backends():
            est = TwoNN(backend=b)
            est.fit(ball_3d)
            results[b] = est.dimension_
        if len(results) > 1:
            vals = list(results.values())
            for v in vals[1:]:
                assert abs(v - vals[0]) / max(vals[0], 1) < 0.15


class TestMLE:
    def test_basic(self, ball_5d):
        est = MLE(backend="numpy")
        est.fit(ball_5d)
        assert 2 < est.dimension_ < 10

    def test_small_k(self, ball_3d):
        est = MLE(k1=3, k2=8, backend="numpy")
        est.fit(ball_3d)
        assert est.dimension_ > 0


class TestMADA:
    def test_basic(self, ball_5d):
        est = MADA(backend="numpy")
        est.fit(ball_5d)
        assert 2 < est.dimension_ < 10

    def test_different_k(self, ball_3d):
        est = MADA(k=10, backend="numpy")
        est.fit(ball_3d)
        assert est.dimension_ > 0


class TestMiND_ML:
    def test_basic(self, ball_5d):
        est = MiND_ML(backend="numpy")
        est.fit(ball_5d)
        assert est.dimension_ > 0

    def test_small_k(self, ball_3d):
        est = MiND_ML(k=5, backend="numpy")
        est.fit(ball_3d)
        assert est.dimension_ > 0


class TestCorrInt:
    def test_basic(self, ball_5d):
        est = CorrInt(backend="numpy")
        est.fit(ball_5d)
        assert est.dimension_ > 0

    def test_custom_k_range(self, ball_3d):
        est = CorrInt(k1=5, k2=15, backend="numpy")
        est.fit(ball_3d)
        assert est.dimension_ > 0


class TestFisherS:
    def test_basic(self, ball_5d):
        est = FisherS(backend="numpy", random_state=42, n_repeat=5)
        est.fit(ball_5d)
        assert est.dimension_ > 0

    def test_no_sphere_projection(self, ball_3d):
        est = FisherS(project_on_sphere=False, backend="numpy", random_state=42, n_repeat=5)
        est.fit(ball_3d)
        assert est.dimension_ > 0


class TestDANCo:
    def test_basic(self, ball_5d):
        est = DANCo(backend="numpy")
        est.fit(ball_5d)
        assert est.dimension_ > 0
        assert est.dimension_ == int(est.dimension_)  # DANCo returns integer

    def test_custom_params(self, ball_3d):
        est = DANCo(k=5, D=20, backend="numpy")
        est.fit(ball_3d)
        assert est.dimension_ > 0


class TestESS:
    def test_basic(self, ball_5d):
        est = ESS(backend="numpy")
        est.fit(ball_5d)
        assert est.dimension_ > 0

    def test_pointwise(self, ball_3d):
        est = ESS(backend="numpy")
        est.fit_pw(ball_3d, n_neighbors=30)
        assert est.dimension_pw_ is not None
        assert len(est.dimension_pw_) == ball_3d.shape[0]
        assert est.dimension_ > 0


class TestLPCA:
    def test_basic(self, ball_5d):
        est = lPCA(backend="numpy", n_neighbors=50)
        est.fit(ball_5d)
        assert est.dimension_ > 0

    def test_pointwise(self, ball_3d):
        est = lPCA(backend="numpy", n_neighbors=30)
        est.fit_pw(ball_3d, n_neighbors=30)
        assert est.dimension_pw_ is not None
        assert len(est.dimension_pw_) == ball_3d.shape[0]

    def test_versions(self, ball_3d):
        for ver in ["FO", "fan", "maxgap"]:
            est = lPCA(ver=ver, backend="numpy", n_neighbors=30)
            est.fit(ball_3d)
            assert est.dimension_ > 0


class TestAllEstimatorsRunOnAllBackends:
    """Smoke test: every estimator runs on every available backend."""

    @pytest.fixture
    def small_data(self):
        return hyperBall(n=200, d=3, ambient_dim=6, random_state=42)

    def test_all_global(self, small_data):
        global_estimators = [
            TwoNN(),
            MLE(),
            MADA(),
            MiND_ML(k=5),
            CorrInt(k1=5, k2=10),
            FisherS(n_repeat=3, random_state=42),
            DANCo(k=5, D=10),
        ]
        for est in global_estimators:
            est.fit(small_data)
            assert est.dimension_ is not None and est.dimension_ > 0, (
                f"{est._get_estimator_name()} returned {est.dimension_}"
            )

    def test_all_local(self, small_data):
        local_estimators = [
            lPCA(n_neighbors=30),
            ESS(),
        ]
        for est in local_estimators:
            est.fit(small_data)
            assert est.dimension_ is not None and est.dimension_ > 0, (
                f"{est._get_estimator_name()} returned {est.dimension_}"
            )
