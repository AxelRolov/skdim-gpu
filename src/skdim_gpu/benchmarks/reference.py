"""
Reference implementations using scikit-dimension for comparison.

This module wraps scikit-dimension estimators so that native skdim-gpu
results can be compared side-by-side.  scikit-dimension is an optional
dependency — this module gracefully degrades if it is not installed.
"""

from typing import Any, Dict, List, Optional

import numpy as np

from ..utils.logging import get_logger

logger = get_logger(__name__)

try:
    import skdim

    SKDIM_AVAILABLE = True
except ImportError:
    skdim = None
    SKDIM_AVAILABLE = False


def is_skdim_available() -> bool:
    """Return True if scikit-dimension is installed."""
    return SKDIM_AVAILABLE


def _get_skdim_estimators() -> Dict[str, Any]:
    """Return a dict of skdim estimator instances keyed by name."""
    if not SKDIM_AVAILABLE:
        return {}

    return {
        "TwoNN": skdim.id.TwoNN(),
        "MLE": skdim.id.MLE(),
        "DANCo": skdim.id.DANCo(),
        "MiND_ML": skdim.id.MiND_ML(),
        "CorrInt": skdim.id.CorrInt(),
        "FisherS": skdim.id.FisherS(),
        "MADA": skdim.id.MADA(),
        "ESS": skdim.id.ESS(),
        "lPCA": skdim.id.lPCA(),
    }


def run_skdim_estimator(name: str, X: np.ndarray, **kwargs) -> Optional[float]:
    """Run a single scikit-dimension estimator and return the dimension estimate.

    Parameters
    ----------
    name : str
        Estimator name (e.g. "TwoNN", "MLE").
    X : np.ndarray
        Input data.

    Returns
    -------
    float or None
        Estimated dimension, or None if skdim is not available or the
        estimator failed.
    """
    if not SKDIM_AVAILABLE:
        logger.warning("scikit-dimension not installed — skipping reference run")
        return None

    estimators = _get_skdim_estimators()
    if name not in estimators:
        logger.warning(f"Unknown skdim estimator: {name}")
        return None

    try:
        est = estimators[name]
        est.fit(X)
        return float(getattr(est, "dimension_", None))
    except Exception as e:
        logger.warning(f"skdim {name} failed: {e}")
        return None


def compare_estimators(
    X: np.ndarray,
    true_dim: Optional[float] = None,
    estimator_names: Optional[List[str]] = None,
) -> Dict[str, Dict[str, Optional[float]]]:
    """Run both native and skdim estimators and compare results.

    Parameters
    ----------
    X : np.ndarray
        Input data.
    true_dim : float, optional
        True intrinsic dimension (if known).
    estimator_names : list of str, optional
        Which estimators to compare.  Defaults to all available.

    Returns
    -------
    dict
        Keyed by estimator name, each value is a dict with keys
        "native", "skdim", "true", "native_error", "skdim_error".
    """
    from .. import id as native_id

    if estimator_names is None:
        estimator_names = [
            "TwoNN",
            "MLE",
            "MiND_ML",
            "MADA",
            "CorrInt",
            "FisherS",
            "DANCo",
        ]

    native_map = {
        "TwoNN": native_id.TwoNN,
        "MLE": native_id.MLE,
        "MiND_ML": native_id.MiND_ML,
        "MADA": native_id.MADA,
        "CorrInt": native_id.CorrInt,
        "FisherS": native_id.FisherS,
        "DANCo": native_id.DANCo,
        "ESS": native_id.ESS,
        "lPCA": native_id.lPCA,
    }

    results = {}

    for name in estimator_names:
        entry: Dict[str, Optional[float]] = {
            "true": true_dim,
            "native": None,
            "skdim": None,
        }

        # Native
        if name in native_map:
            try:
                est = native_map[name](backend="numpy", device="cpu")
                est.fit(X)
                entry["native"] = est.dimension_
            except Exception as e:
                logger.warning(f"Native {name} failed: {e}")

        # skdim reference
        entry["skdim"] = run_skdim_estimator(name, X)

        # Errors
        if true_dim is not None:
            if entry["native"] is not None:
                entry["native_error"] = abs(entry["native"] - true_dim)
            if entry["skdim"] is not None:
                entry["skdim_error"] = abs(entry["skdim"] - true_dim)

        results[name] = entry

    return results
