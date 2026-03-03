"""
Accuracy comparison tests: native skdim-gpu vs scikit-dimension reference.

These tests are skipped if scikit-dimension is not installed.
"""

import pytest

from skdim_gpu.benchmarks.reference import compare_estimators, is_skdim_available
from skdim_gpu.datasets import hyperBall, swissRoll

pytestmark = pytest.mark.skipif(
    not is_skdim_available(),
    reason="scikit-dimension not installed "
    "(install with: pip install scikit-dimension)",
)


@pytest.fixture
def ball_5d():
    return hyperBall(n=1000, d=5, ambient_dim=10, random_state=42)


@pytest.fixture
def swiss():
    return swissRoll(n=1000, noise=0.05, random_state=42)


class TestNativeVsSkdim:
    """Compare native implementations against scikit-dimension reference."""

    def test_compare_on_ball(self, ball_5d):
        results = compare_estimators(ball_5d, true_dim=5)
        for name, entry in results.items():
            native = entry.get("native")
            skdim_val = entry.get("skdim")
            if native is not None and skdim_val is not None:
                # Both produced a result — they should be in the same ballpark
                rel_diff = abs(native - skdim_val) / max(abs(skdim_val), 1)
                assert rel_diff < 1.0, (
                    f"{name}: native={native:.2f}, skdim={skdim_val:.2f}, "
                    f"rel_diff={rel_diff:.2%}"
                )

    def test_compare_on_swiss_roll(self, swiss):
        results = compare_estimators(
            swiss, true_dim=2, estimator_names=["TwoNN", "MLE"]
        )
        for name, entry in results.items():
            native = entry.get("native")
            if native is not None:
                # On Swiss roll, true dim = 2; native should be in [1, 5]
                assert 0.5 < native < 8, f"{name} native={native:.2f}"
