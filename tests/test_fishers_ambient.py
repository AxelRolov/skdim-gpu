"""Regression tests for FisherS tracking the intrinsic, not the ambient, dim.

FisherS measures how often a point fails to be linearly separable from the
rest. That is a property of the data's own geometry, so padding a dataset with
empty dimensions must not move the answer. The earlier implementation had no
PCA truncation and inferred the dimension from a count of separable points via
``log2(n / (1 - p))``, clamped to the ambient dimension; it returned the
ambient width (10.000 on a d=5 ball in 10 dims, 19.253 in 20) and saturated
near 20 whatever the data actually looked like.

Two independent ways to catch a regression, so these tests still bite if
scikit-dimension is not installed:
  * the estimate must barely move as the same manifold is embedded in wider
    and wider ambient spaces - this is the check that failed outright;
  * where scikit-dimension is available, the numbers must match it.
"""

import numpy as np
import pytest

from skdim_gpu.datasets import hyperBall
from skdim_gpu.id import FisherS

try:
    import skdim  # noqa: F401

    HAVE_SKDIM = True
except ImportError:  # pragma: no cover
    HAVE_SKDIM = False


AMBIENT_DIMS = [10, 20, 40]


def _fit(data, **kwargs):
    return FisherS(backend="numpy", device="cpu", **kwargs).fit(data).dimension_


def _ball(d, ambient_dim, n=1000, seed=42):
    return hyperBall(n=n, d=d, ambient_dim=ambient_dim, random_state=seed)


@pytest.mark.parametrize("true_d", [3, 5, 10])
def test_invariant_to_ambient_dimension(true_d):
    """Padding with empty dimensions must not change the estimate."""
    estimates = [_fit(_ball(true_d, amb)) for amb in AMBIENT_DIMS]
    spread = max(estimates) - min(estimates)
    shown = dict(zip(AMBIENT_DIMS, [f"{e:.3f}" for e in estimates]))
    assert spread < 0.05 * true_d, (
        f"d={true_d}: estimates {shown} move by {spread:.3f} across ambient "
        f"dimensions; FisherS is tracking the embedding width, not the "
        f"intrinsic dimension"
    )


@pytest.mark.parametrize("true_d", [3, 5, 10])
def test_accuracy_on_ball(true_d):
    """Within 15% of truth, in an ambient space four times as wide."""
    est = _fit(_ball(true_d, ambient_dim=4 * true_d))
    assert est == pytest.approx(
        true_d, rel=0.15
    ), f"d={true_d} in {4 * true_d} ambient dims: estimated {est:.3f}"


def test_does_not_saturate_at_ambient_dimension():
    """The estimate must not be pinned to the ambient dimension.

    The old implementation clamped to ``X.shape[1]`` and returned exactly that
    whenever the clamp bit, which is how a d=5 ball in 10 dims scored 10.000.
    """
    for amb in AMBIENT_DIMS:
        est = _fit(_ball(5, amb))
        assert est < amb - 1, f"estimate {est:.3f} is pinned to ambient dim {amb}"


def test_alphas_must_lie_inside_unit_interval():
    data = _ball(5, 10, n=200)
    for bad in ([0.0, 0.5], [0.5, 1.0], [0.5, 1.5]):
        with pytest.raises(ValueError, match="strictly inside"):
            _fit(data, alphas=bad)


def test_n_repeat_is_deprecated_and_ignored():
    data = _ball(5, 10, n=200)
    with pytest.deprecated_call():
        with_repeat = _fit(data, n_repeat=3)
    assert with_repeat == _fit(data)


def test_dimension_profile_is_exposed():
    """``n_alpha_`` is the diagnostic that says whether to trust the estimate."""
    est = FisherS(backend="numpy", device="cpu").fit(_ball(5, 10))
    assert est.alphas_ is not None and est.n_alpha_ is not None
    assert len(est.n_alpha_) == len(est.alphas_)
    assert np.any(est.n_alpha_ == est.dimension_)
    # On a clean ball the profile is smooth and near the truth throughout.
    assert np.nanmax(np.abs(est.n_alpha_ - 5)) < 1.0


@pytest.mark.skipif(not HAVE_SKDIM, reason="scikit-dimension not installed")
@pytest.mark.parametrize("true_d,ambient_dim", [(3, 8), (5, 10), (5, 20), (10, 30)])
def test_matches_scikit_dimension(true_d, ambient_dim):
    """The native implementation must reproduce the reference, not resemble it.

    Both run the same deterministic algorithm on the same preprocessing, so
    they agree to floating-point noise on one scikit-dimension version. The
    tolerance is 0.1% rather than exact to absorb normalisation tweaks across
    reference versions - 0.3.4 and 0.6.1 differ by 0.02% because the older one
    divides the inseparability counts by n instead of n - 1. Any real
    algorithmic divergence is orders of magnitude larger: the bug this file
    guards against was 98.8%.
    """
    data = _ball(true_d, ambient_dim)
    ours = _fit(data)
    theirs = float(skdim.id.FisherS().fit(data).dimension_)
    assert ours == pytest.approx(
        theirs, rel=1e-3
    ), f"d={true_d} amb={ambient_dim}: native {ours:.4f} vs skdim {theirs:.4f}"


@pytest.mark.skipif(not HAVE_SKDIM, reason="scikit-dimension not installed")
@pytest.mark.parametrize("conditional_number", [5, 10, 20])
@pytest.mark.parametrize("project_on_sphere", [True, False])
def test_matches_scikit_dimension_across_parameters(
    conditional_number, project_on_sphere
):
    """Preprocessing materially changes the answer, so it must match too."""
    data = _ball(4, ambient_dim=8, n=1500)
    ours = _fit(
        data,
        conditional_number=conditional_number,
        project_on_sphere=project_on_sphere,
    )
    theirs = float(
        skdim.id.FisherS(
            conditional_number=conditional_number,
            project_on_sphere=project_on_sphere,
        )
        .fit(data)
        .dimension_
    )
    assert ours == pytest.approx(theirs, rel=1e-3), (
        f"cond={conditional_number} sphere={project_on_sphere}: "
        f"native {ours:.4f} vs skdim {theirs:.4f}"
    )
