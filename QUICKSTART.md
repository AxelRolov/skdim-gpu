# skdim-gpu Quick Start Guide

## Installation

### 1. Basic Installation (CPU only)
```bash
git clone https://github.com/AxelRolov/skdim-gpu
cd skdim-gpu
pdm install
```

### 2. GPU Acceleration (when CUDA available)
```bash
# Install GPU dependencies
pdm add "skdim-gpu[gpu]"     # CuPy + cuML + cuGraph  
pdm add "skdim-gpu[torch]"   # PyTorch support
pdm add faiss-gpu            # Ultra-fast k-NN search
```

## Basic Usage

```python
import skdim_gpu as skdim
import numpy as np

# Generate test data (5D manifold in 10D space)
data = skdim.datasets.hyperBall(n=10000, d=5, ambient_dim=10, random_state=42)

# GPU-accelerated estimation (auto-fallback to CPU)
estimator = skdim.id.DANCo(device="auto", backend="auto")
estimator.fit(data)
print(f"Estimated dimension: {estimator.dimension_:.2f}")
```

## Performance Comparison

```python
# Compare different estimators
estimators = [
    skdim.id.TwoNN(),      # Fast, reliable
    skdim.id.DANCo(),      # Most accurate  
    skdim.id.MLE(),        # Good balance
]

for est in estimators:
    est.fit(data)
    print(f"{est.__class__.__name__}: {est.dimension_:.2f}")
```

## Advanced Features

### Precomputed Neighbors (GPU → CPU pipeline)
```python
# Precompute on GPU
backend = skdim.get_backend("cupy", "cuda")  # GPU preprocessing
data_gpu = backend.to_backend(data)
neighbors, distances = backend.knn_search(data_gpu, k=30, return_distances=True)

# Estimate on CPU
estimator = skdim.id.TwoNN(backend="numpy")
estimator.fit(data, neighbors=neighbors, distances=distances)
```

### Local Dimension Analysis
```python
# Pointwise dimensionality estimation
local_est = skdim.id.lPCA(backend="auto", device="auto")
local_est.fit_pw(data, n_neighbors=100)

local_dims = local_est.dimension_pw_
print(f"Local dimensions: {local_dims.mean():.2f} ± {local_dims.std():.2f}")
```

## Testing & Validation

```bash
# Run functionality demo
pdm run python examples/comprehensive_demo.py

# Run performance benchmarks  
pdm run python examples/performance_comparison.py

# Run accuracy validation
pdm run python examples/accuracy_validation.py

# Run unit tests
pdm run pytest tests/ -v
```

## Expected Performance

| Dataset Size | CPU Baseline | GPU Target | Speedup |
|--------------|--------------|-------------|---------|
| 50k × 64     | ~5s         | ~1s        | 5x      |
| 200k × 256   | ~120s       | ~12s       | 10x     |

*GPU results require CUDA-capable hardware and GPU dependencies*

## Backend Options

| Backend | Device | Best For | Requirements |
|---------|--------|----------|--------------|
| `numpy` | CPU | Fallback, small data | Always available |
| `cupy` | GPU | Large arrays, general compute | CuPy + cuML |
| `faiss` | GPU/CPU | k-NN search, similarity | FAISS(-GPU) |
| `torch` | GPU/CPU | PyTorch integration | PyTorch |

## GPU Readiness Check

```python
from skdim_gpu.backends import list_available_backends, get_backend_info

print("Available backends:", list_available_backends())
print("Backend details:", get_backend_info())
```

## Troubleshooting

### "No GPU backends available"
1. Install GPU dependencies: `pdm add "skdim-gpu[gpu]"`
2. Verify CUDA: `nvidia-smi`
3. Test CuPy: `pdm run python -c "import cupy; cupy.cuda.runtime.getDeviceCount()"`

### "Memory errors on large datasets"  
- Automatic batching should handle this
- Reduce batch size manually if needed
- Monitor memory usage in logs

### "Estimator accuracy issues"
- Check data preprocessing (normalization, outliers)
- Try different estimators (DANCo most robust)
- Validate on synthetic data first

## Next Steps

1. ✅ **Validate installation**: Run `examples/comprehensive_demo.py`
2. 🚀 **Install GPU deps**: Add `[gpu]` extras for acceleration  
3. 📊 **Run benchmarks**: Compare performance across backends
4. 🎯 **Production use**: Replace existing skdim calls with skdim_gpu
