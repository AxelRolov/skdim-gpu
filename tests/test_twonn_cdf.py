"""Regression tests for TwoNN's empirical-CDF normalisation.

TwoNN discards the largest ``discard_fraction`` of the ratios mu = r2/r1 as
outliers, then fits ``-log(1 - F(mu)) = d log(mu)`` through the origin.

``F`` is the empirical CDF of the *whole* sample, so it must be normalised by
the original sample count. Normalising by the number of ratios that survive the
discard makes ``F`` reach 1 at the end of the retained range instead of
``1 - discard_fraction``, which inflates ``-log(1 - F)`` and so inflates the
fitted slope. At the default ``discard_fraction=0.1`` that inflated every
estimate by roughly 45%.

Two independent ways to catch it, so the tests still bite if scikit-dimension
is not installed:
  * the estimate must be nearly invariant to ``discard_fraction`` - trimming a
    few outliers is not supposed to change the answer by half;
  * where scikit-dimension is available, the numbers must match it.
"""

import pytest

from skdim_gpu.datasets import hyperBall, swissRoll
from skdim_gpu.id import TwoNN

try:
    import skdim  # noqa: F401

    HAVE_SKDIM = True
except ImportError:  # pragma: no cover
    HAVE_SKDIM = False


CASES = [
    ("ball d=2", 2, hyperBall(n=2000, d=2, ambient_dim=10, random_state=0)),
    ("ball d=5", 5, hyperBall(n=2000, d=5, ambient_dim=20, random_state=1)),
    ("ball d=10", 10, hyperBall(n=2000, d=10, ambient_dim=30, random_state=2)),
    ("swiss roll", 2, swissRoll(n=2000, noise=0.0, random_state=3)),
]
IDS = [c[0] for c in CASES]


def _fit(data, discard):
    return (
        TwoNN(discard_fraction=discard, backend="numpy", device="cpu")
        .fit(data)
        .dimension_
    )


@pytest.mark.parametrize("name,true_d,data", CASES, ids=IDS)
def test_estimate_is_stable_across_discard_fractions(name, true_d, data):
    """Trimming outliers must not move the estimate much. This is the check that
    does not need scikit-dimension, and it is the one that failed at ~45%."""
    estimates = [_fit(data, f) for f in (0.0, 0.05, 0.1, 0.2)]
    spread = max(estimates) - min(estimates)
    shown = [f"{e:.2f}" for e in estimates]
    assert spread < 0.15 * true_d, (
        f"{name}: estimates {shown} vary by {spread:.2f} across discard "
        f"fractions; the empirical CDF is probably normalised by the "
        f"retained count instead of the original sample count"
    )


@pytest.mark.parametrize("name,true_d,data", CASES, ids=IDS)
def test_accuracy_at_default_discard_fraction(name, true_d, data):
    """Within 20% of truth at the shipped default. TwoNN genuinely underestimates
    at larger d, so this is one-sided room below and tight above."""
    est = _fit(data, 0.1)
    assert est < true_d * 1.2, f"{name}: {est:.2f} overestimates true {true_d}"
    assert est > true_d * 0.75, f"{name}: {est:.2f} underestimates true {true_d}"


@pytest.mark.skipif(not HAVE_SKDIM, reason="scikit-dimension not installed")
@pytest.mark.parametrize("name,true_d,data", CASES, ids=IDS)
# discard_fraction=0 is excluded: the reference raises there (its F reaches
# exactly 1, giving -log(0) = inf, which sklearn rejects). skdim-gpu masks
# that point instead and keeps working, which is a deliberate difference.
@pytest.mark.parametrize("discard", [0.05, 0.1, 0.2])
def test_matches_scikit_dimension(name, true_d, data, discard):
    """The native implementation must reproduce the reference, not merely
    resemble it. Tolerance is 2% to absorb nearest-neighbour tie-breaking."""
    ours = _fit(data, discard)
    theirs = (
        skdim.id.TwoNN(discard_fraction=discard, method="linear").fit(data).dimension_
    )
    assert ours == pytest.approx(theirs, rel=0.02), (
        f"{name} at discard={discard}: " f"native {ours:.3f} vs skdim {theirs:.3f}"
    )
