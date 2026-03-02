# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

skdim-gpu is a GPU-accelerated wrapper for [scikit-dimension](https://github.com/scikit-learn-contrib/scikit-dimension) that provides intrinsic dimension estimation with seamless CPU fallbacks. It wraps skdim estimators with GPU-accelerated preprocessing (k-NN, PCA, pairwise distances) while the actual estimation runs on CPU via scikit-dimension.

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

### Estimator Wrapper System (`src/skdim_gpu/id/`)

`BaseEstimator` (`id/base.py`) wraps scikit-dimension estimators. The GPU acceleration pattern is:

1. Convert data to backend format (`to_backend`)
2. Compute k-NN on GPU (`knn_search`)
3. Convert results back to NumPy (`to_numpy`)
4. Run scikit-dimension estimator on CPU with precomputed neighbors

Concrete estimators only need to implement `_create_skdim_estimator()` and `_get_estimator_name()`.

**Global estimators** (`global_estimators.py`): DANCo, TwoNN, MLE, MiND_ML, FisherS, CorrInt, ESS, MADA
**Local estimators** (`local_estimators.py`): lPCA, ESS_local, CorrInt_local (support `fit_pw` for pointwise estimation)

### Utilities (`src/skdim_gpu/utils/`)

- `memory.py` — Memory-aware batching, `MemoryMonitor` context manager, `cleanup_memory()` for GPU cache clearing
- `validation.py` — Input validation for arrays, neighbors/distances, device/backend combos
- `logging.py` — Centralized logging

### Synthetic Datasets (`src/skdim_gpu/datasets/`)

Test data generators (hyperBall, hyperSphere, etc.) for benchmarking estimator accuracy.

## Key Patterns

**Estimator usage:**
```python
import skdim_gpu as skdim
estimator = skdim.id.DANCo(device="auto", backend="auto")
estimator.fit(data)  # dimension_ attribute holds result
```

**Precomputed neighbors (GPU→CPU pipeline):**
```python
backend = skdim.get_backend("cupy", "cuda")
neighbors, distances = backend.knn_search(backend.to_backend(data), k=30)
estimator.fit(data, neighbors=backend.to_numpy(neighbors), distances=backend.to_numpy(distances))
```

## Environment

- Python >= 3.11 required
- GPU support needs CUDA 12.x with CuPy and/or PyTorch
- Build system: hatchling (managed with uv)
