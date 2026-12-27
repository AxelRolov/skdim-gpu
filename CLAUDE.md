# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

skdim-gpu provides native GPU-accelerated intrinsic dimension estimation. All estimation algorithms are implemented directly using backend array operations (numpy / cupy / torch) — scikit-dimension is an **optional** dependency used only for benchmarking comparisons via `benchmarks/reference.py`.

## Build & Development Commands

```bash
# Install dependencies (uses uv)
uv sync                  # CPU-only core deps
uv sync --extra gpu      # With CuPy/cuML GPU support
uv sync --extra all      # Everything including dev/benchmarks

# Run tests
uv run pytest tests/ -v
uv run pytest tests/ -v -m gpu          # GPU-specific tests
uv run pytest tests/ --cov=skdim_gpu    # With coverage

# Linting
uv run black --check src/ tests/
uv run isort --check src/ tests/
uv run flake8 src/ tests/

# Run examples
uv run python examples/basic_usage.py
```

## Architecture

### Backend Abstraction Layer (`src/skdim_gpu/backends/`)

All GPU/CPU compute goes through a `BaseBackend` interface with three implementations:

- **NumpyBackend** (`numpy_backend.py`) — CPU fallback, always available
- **CupyBackend** (`cupy_backend.py`) — GPU via CuPy + cuML (CUDA required)
- **TorchBackend** (`torch_backend.py`) — GPU/CPU via PyTorch

Backend selection is managed by `registry.py`:
- `get_backend("auto", "auto")` auto-selects the best available backend using a scoring system
- `SKDIM_GPU_BACKEND` env var overrides the default
- Falls back to NumPy if GPU backends are unavailable

Each backend must implement: `to_backend()`, `to_numpy()`, `pairwise_distances()`, `knn_search()`, `pca()`.

### Backend Math Utility (`src/skdim_gpu/utils/backend_math.py`)

`get_xp(backend)` returns the appropriate array module (numpy, cupy, or a TorchCompat wrapper) so estimator code can use a single API (`xp.log()`, `xp.sort()`, etc.) regardless of backend.

### Native Estimator System (`src/skdim_gpu/id/`)

`BaseEstimator` (`id/base.py`) defines the pattern for all estimators:

1. `fit(X)` → `backend.to_backend(X)` → `_estimate_dimension(X_backend, backend)` → result stored in `dimension_`

Concrete estimators implement `_estimate_dimension()` using backend ops directly. Each estimator lives in its own file:

| File | Estimator | Algorithm |
|------|-----------|-----------|
| `twonn.py` | TwoNN | mu=r2/r1, sort, linear regression on empirical CDF |
| `mle.py` | MLE | Levina-Bickel: d_i = (k-2) / sum(log(Rk/Rj)) |
| `mada.py` | MADA | d_i = log(2) / log(Rk/R_{k/2}) |
| `mind_ml.py` | MiND_ML | ML on rho=r1/r_{k+1}, bounded scalar optimisation |
| `corrint.py` | CorrInt | Count pairs within distance thresholds, log-log regression |
| `fishers.py` | FisherS | Fisher separability: PCA truncation + whitening, inseparability vs. margin alpha, Lambert W inversion |
| `danco.py` | DANCo | Angle/norm concentration, KL divergence calibration |
| `ess.py` | ESS | Simplex skewness in neighborhoods |
| `lpca.py` | lPCA | Eigenvalue spectrum of local neighborhoods |

`BaseLocalEstimator` (`base.py`) adds `_estimate_dimension_pointwise()` and `fit_pw()` for per-point estimates (used by lPCA, ESS).

### Benchmarking (`src/skdim_gpu/benchmarks/`)

- `reference.py` — wraps scikit-dimension estimators for side-by-side comparison (guarded by `try: import skdim`)
- `accuracy.py` — accuracy benchmarks across estimators/backends/datasets
- `performance.py` — timing and memory benchmarks

### Utilities (`src/skdim_gpu/utils/`)

- `backend_math.py` — `get_xp()` + TorchCompat adapter
- `memory.py` — Memory-aware batching, `MemoryMonitor` context manager, `cleanup_memory()` for GPU cache clearing
- `validation.py` — Input validation for arrays, neighbors/distances, device/backend combos
- `logging.py` — Centralized logging

### Synthetic Datasets (`src/skdim_gpu/datasets/`)

Test data generators (hyperBall, hyperSphere, etc.) for benchmarking estimator accuracy.

## Key Patterns

**Estimator usage:**
```python
import skdim_gpu as skdim
estimator = skdim.id.TwoNN(device="auto", backend="auto")
estimator.fit(data)  # dimension_ attribute holds result
```

**Comparing with scikit-dimension (requires `pip install scikit-dimension`):**
```python
from skdim_gpu.benchmarks import compare_estimators
results = compare_estimators(data, true_dim=5)
```

## Environment

- Python >= 3.11 required
- GPU support needs CUDA 12.x with CuPy and/or PyTorch
- Build system: hatchling (managed with uv)
- scikit-dimension is an optional dependency (install via `uv sync --extra benchmark`)
