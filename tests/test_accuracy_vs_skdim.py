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


# The native implementations are meant to reproduce the reference, not merely
# resemble it. This bound was 1.0 - a 100% relative difference - which is no
# bound at all: an estimator returning double the right answer passed it. A ~45%
# TwoNN error sat behind it undetected, and FisherS still does (below).
TOLERANCE = 0.10

# Estimators whose native implementation does not yet reproduce the reference.
# An entry here records a known bug; it is not a waiver. Keep it shrinking.
KNOWN_DIVERGENT = {
    "FisherS": (
        "native FisherS tracks the AMBIENT dimension rather than the intrinsic "
        "one: on a d=5 ball it returns 10.000 in 10 ambient dims and 19.253 in "
        "20, against the reference's 5.029 in both"
    ),
}


class TestNativeVsSkdim:
    """Compare native implementations against scikit-dimension reference."""

    def test_compare_on_ball(self, ball_5d):
        results = compare_estimators(ball_5d, true_dim=5)

        compared, skipped = {}, []
        for name, entry in results.items():
            native, skdim_val = entry.get("native"), entry.get("skdim")
            if native is None or skdim_val is None:
                skipped.append(name)
                continue
            if name in KNOWN_DIVERGENT:
                continue
            compared[name] = (
                native,
                skdim_val,
                abs(native - skdim_val) / max(abs(skdim_val), 1),
            )

        assert compared, (
            "no estimator produced both a native and a reference value "
            f"(missing one side: {sorted(skipped)})"
        )
        offenders = {n: v for n, v in compared.items() if v[2] >= TOLERANCE}
        detail = ", ".join(
            f"{n}: native={nat:.3f} skdim={ref:.3f} rel_diff={rel:.2%}"
            for n, (nat, ref, rel) in sorted(offenders.items())
        )
        assert not offenders, (
            "native implementations disagree with the reference: " + detail
        )

    @pytest.mark.xfail(strict=True, reason=KNOWN_DIVERGENT["FisherS"])
    def test_fishers_matches_reference(self, ball_5d):
        """Tracks the FisherS bug so it cannot go quiet again.

        When FisherS is fixed this test starts passing, pytest reports XPASS as
        a failure because of ``strict=True``, and whoever fixed it deletes this
        marker and the KNOWN_DIVERGENT entry.
        """
        results = compare_estimators(ball_5d, true_dim=5, estimator_names=["FisherS"])
        entry = results["FisherS"]
        native, skdim_val = entry["native"], entry["skdim"]
        rel_diff = abs(native - skdim_val) / max(abs(skdim_val), 1)
        assert rel_diff < TOLERANCE, (
            f"FisherS: native={native:.3f}, skdim={skdim_val:.3f}, "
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
