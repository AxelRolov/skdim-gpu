# skdim-gpu

GPU-accelerated wrapper for [scikit-dimension](https://github.com/scikit-learn-contrib/scikit-dimension) providing fast intrinsic dimension estimation with seamless CPU fallbacks.

## Features

- 🚀 **GPU Acceleration**: Leverage CuPy, cuML, cuGraph, and FAISS-GPU for 5-10x speedups
- 🔄 **Backend Abstraction**: Seamless switching between NumPy, CuPy, FAISS, and PyTorch backends  
- 📊 **scikit-dimension Integration**: Full compatibility with skdim estimators (TwoNN, DANCo, MiND_ML, FisherS, CorrInt, ESS)
- 🛡️ **Robust Fallbacks**: Automatic CPU fallback when CUDA is unavailable
- 📈 **Scalable**: Handle datasets with 200k+ samples efficiently
- 🎯 **API Compatible**: Drop-in replacement with preserved function signatures

## Installation

### Basic Installation
```bash
pdm add skdim-gpu
```

### With GPU Support
```bash
pdm add "skdim-gpu[gpu]"
```

### Development Installation
```bash
git clone https://github.com/AxelRolov/skdim-gpu
cd skdim-gpu
pdm install -G all
```

## Quick Start

```python
import skdim_gpu as skdim
import numpy as np

# Generate test data
data = np.random.randn(50000, 64)

# GPU-accelerated intrinsic dimension estimation
estimator = skdim.id.DANCo(device="cuda", backend="cupy")
estimator.fit(data)
print(f"Estimated dimension: {estimator.dimension_}")

# Automatic device selection
estimator = skdim.id.TwoNN(device="auto")  # Uses GPU if available
estimator.fit(data)
```

## Performance Targets

- **50k × 64 samples**: ≥5x speedup vs CPU
- **200k × 256 samples**: ≥10x speedup vs CPU  
- **Memory Efficient**: No OOM on target datasets with batched operations

## Supported Estimators

All major scikit-dimension estimators with GPU preprocessing:
- DANCo, TwoNN, MiND_ML
- FisherS, CorrInt, ESS
- lPCA, MLE, and more

## License

MIT License - see [LICENSE](LICENSE) for details.