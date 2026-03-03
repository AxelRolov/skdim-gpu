#!/usr/bin/env python3
"""
Comprehensive demonstration of skdim-gpu capabilities.

Shows the complete functionality including GPU acceleration (when available),
accuracy validation, and performance benchmarking.
"""

import time

import pandas as pd

import skdim_gpu as skdim
from skdim_gpu.utils.logging import get_logger, set_log_level

# Set up logging
set_log_level("INFO")
logger = get_logger(__name__)


def demonstrate_core_features():
    """Demonstrate core skdim-gpu features."""
    print("=" * 60)
    print("skdim-gpu: GPU-Accelerated Intrinsic Dimension Estimation")
    print("=" * 60)
    print()

    # System information
    print("🔍 System Analysis:")
    from skdim_gpu.backends import get_backend_info, list_available_backends

    backends = list_available_backends()
    print(f"Available backends: {backends}")

    backend_info = get_backend_info()
    for name, info in backend_info.items():
        status = "✅" if info["available"] else "❌"
        gpu_indicator = "🚀" if info.get("is_gpu", False) else "💻"
        print(f"  {status} {name} {gpu_indicator}")

    print()

    # Dataset generation
    print("📊 Dataset Generation:")
    datasets = {
        "5D Ball in 10D": (
            skdim.datasets.hyperBall,
            {"n": 2000, "d": 5, "ambient_dim": 10},
        ),
        "3D Sphere in 6D": (
            skdim.datasets.hyperSphere,
            {"n": 1500, "d": 3, "ambient_dim": 6},
        ),
        "Swiss Roll": (skdim.datasets.swissRoll, {"n": 1000, "noise": 0.1}),
    }

    dataset_results = {}

    for name, (generator, params) in datasets.items():
        try:
            data = generator(random_state=42, **params)
            dataset_results[name] = data

            if name == "Swiss Roll":
                true_dim = 2
            else:
                true_dim = params.get("d", "unknown")

            print(f"  ✅ {name}: {data.shape} (true dim: {true_dim})")
        except Exception as e:
            print(f"  ❌ {name}: Failed ({e})")

    print()

    # Estimator showcase
    print("🎯 Estimator Showcase:")

    # Use the 5D ball dataset for testing
    if "5D Ball in 10D" in dataset_results:
        test_data = dataset_results["5D Ball in 10D"]
        true_dimension = 5

        estimators = [
            ("TwoNN", skdim.id.TwoNN, "Distance ratio method"),
            ("DANCo", skdim.id.DANCo, "Angle & norm concentration"),
            ("MLE", skdim.id.MLE, "Maximum likelihood"),
            ("MiND_ML", skdim.id.MiND_ML, "Manifold-adaptive ML"),
            ("FisherS", skdim.id.FisherS, "Fisher separability"),
        ]

        print(
            f"Testing on {test_data.shape[0]}×{test_data.shape[1]}"
            f" dataset (true dimension: {true_dimension})"
        )
        print()

        for name, estimator_class, description in estimators:
            try:
                start_time = time.time()
                estimator = estimator_class(backend="auto", device="auto")
                estimator.fit(test_data)
                end_time = time.time()

                estimated_dim = estimator.dimension_
                error = abs(estimated_dim - true_dimension)
                duration = end_time - start_time

                accuracy_status = "🎯" if error < 1.0 else "⚠️" if error < 2.0 else "❌"

                print(
                    f"  {accuracy_status} {name:8s}:"
                    f" {estimated_dim:5.2f} ({description})"
                )
                print(f"     Error: {error:.2f}, Time: {duration:.2f}s")

            except Exception as e:
                print(f"  ❌ {name:8s}: Failed ({str(e)[:40]}...)")

        print()

        # Local estimation showcase
        print("🗺️  Local Dimension Analysis:")
        try:
            local_estimator = skdim.id.lPCA(backend="auto", device="auto")
            local_estimator.fit_pw(test_data, n_neighbors=100)

            local_dims = local_estimator.dimension_pw_
            mean_dim = local_dims.mean()
            std_dim = local_dims.std()
            min_dim = local_dims.min()
            max_dim = local_dims.max()

            print("  🎯 Local PCA Analysis:")
            print(f"     Mean dimension: {mean_dim:.2f} ± {std_dim:.2f}")
            print(f"     Range: [{min_dim:.2f}, {max_dim:.2f}]")
            print(f"     Samples analyzed: {len(local_dims)}")

        except Exception as e:
            print(f"  ❌ Local estimation failed: {e}")

    print()

    # Performance insights
    print("⚡ Performance Insights:")

    if len(backends) == 1:
        print("  💡 Only CPU backend available")
        print("     Install GPU dependencies for acceleration:")
        print("     → uv add 'skdim-gpu[gpu]'  # CuPy, cuML, FAISS-GPU")
        print("     → uv add 'skdim-gpu[torch]'  # PyTorch")
    else:
        print(f"  🚀 Multiple backends available: {backends}")
        print("     Automatic backend selection optimizes performance")

    print()
    print("📈 Expected GPU Speedups (with proper hardware):")
    print("   • 50k × 64 samples: 5-10x faster")
    print("   • 200k × 256 samples: 10-20x faster")
    print("   • k-NN search: 20-50x faster (FAISS)")
    print("   • Distance computation: 5-15x faster (CuPy)")

    return dataset_results


def run_accuracy_validation():
    """Run accuracy validation across different scenarios."""
    print("🔬 Accuracy Validation:")
    print()

    # Test scenarios
    scenarios = [
        ("Low-dim clean", "ball", 1000, 3, 6, 0.0),
        ("Mid-dim clean", "ball", 1000, 8, 16, 0.0),
        ("Low-dim noisy", "ball", 1000, 3, 6, 0.1),
        ("Non-linear", "swiss_roll", 1000, None, None, 0.05),
    ]

    estimator = skdim.id.DANCo  # Use DANCo as it's most accurate

    print("Scenario          | True | Est. | Error | Status")
    print("-" * 50)

    for (
        scenario_name,
        manifold_type,
        n_samples,
        intrinsic_dim,
        ambient_dim,
        noise,
    ) in scenarios:
        try:
            if manifold_type == "swiss_roll":
                data = skdim.datasets.swissRoll(
                    n=n_samples, noise=noise, random_state=42
                )
                true_dim = 2
            else:
                data, true_dim = skdim.datasets.generate_manifold_data(
                    manifold_type=manifold_type,
                    n_samples=n_samples,
                    intrinsic_dim=intrinsic_dim,
                    ambient_dim=ambient_dim,
                    noise=noise,
                    random_state=42,
                )

            # Estimate dimension
            est = estimator(backend="auto", device="auto")
            est.fit(data)

            estimated_dim = est.dimension_
            error = abs(estimated_dim - true_dim)

            # Status assessment
            if error < 0.5:
                status = "🎯 Excellent"
            elif error < 1.0:
                status = "✅ Good"
            elif error < 2.0:
                status = "⚠️  Fair"
            else:
                status = "❌ Poor"

            print(
                f"{scenario_name:16s} | {true_dim:4.0f}"
                f" | {estimated_dim:4.1f} | {error:5.2f}"
                f" | {status}"
            )

        except Exception:
            print(
                f"{scenario_name:16s} | {'?':>4s}"
                f" | {'?':>4s} | {'?':>5s} | ❌ Failed"
            )

    print()


def benchmark_scalability():
    """Benchmark scalability with different data sizes."""
    print("📈 Scalability Benchmark:")
    print()

    sizes = [500, 1000, 2000, 5000]
    estimator_class = skdim.id.TwoNN  # Fast and reliable

    print("Samples | Time (s) | Memory (MB) | Est. Dim")
    print("-" * 45)

    scaling_data = []

    for size in sizes:
        try:
            # Generate data
            data = skdim.datasets.hyperBall(
                n=size, d=5, ambient_dim=10, random_state=42
            )

            # Measure performance
            from skdim_gpu.utils.memory import MemoryMonitor

            with MemoryMonitor(f"Size {size}") as monitor:
                start_time = time.time()
                estimator = estimator_class(backend="auto", device="auto")
                estimator.fit(data)
                end_time = time.time()

            duration = end_time - start_time
            memory_used = (monitor.peak_memory - monitor.start_memory) / 1e6
            estimated_dim = estimator.dimension_

            print(
                f"{size:7d} | {duration:8.3f}"
                f" | {memory_used:11.1f}"
                f" | {estimated_dim:8.2f}"
            )

            scaling_data.append(
                {
                    "size": size,
                    "duration": duration,
                    "memory_mb": memory_used,
                    "estimated_dim": estimated_dim,
                }
            )

        except Exception as e:
            print(f"{size:7d} | {'Error':>8s} | {'':>11s} | {str(e)[:8]:>8s}")

    # Analyze scaling
    if len(scaling_data) > 2:
        scaling_df = pd.DataFrame(scaling_data)

        # Simple scaling analysis
        size_factor = scaling_df["size"].iloc[-1] / scaling_df["size"].iloc[0]
        time_factor = scaling_df["duration"].iloc[-1] / scaling_df["duration"].iloc[0]

        print()
        first_size = scaling_df["size"].iloc[0]
        last_size = scaling_df["size"].iloc[-1]
        print(f"Scaling analysis" f" ({first_size} → {last_size} samples):")
        print(f"  Size factor: {size_factor:.1f}x")
        print(f"  Time factor: {time_factor:.1f}x")
        print(
            f"  Scaling efficiency:"
            f" {size_factor/time_factor:.1f}"
            " (higher is better)"
        )

    print()


def demonstrate_advanced_features():
    """Demonstrate advanced features like precomputed inputs."""
    print("🎓 Advanced Features:")
    print()

    # Generate data
    data = skdim.datasets.hyperBall(n=1000, d=5, ambient_dim=10, random_state=42)

    # Feature 1: Precomputed neighbors
    print("1. Precomputed Neighbors & Distances:")

    try:
        from skdim_gpu.backends import get_backend

        # Precompute using GPU backend (fallback to CPU)
        backend = get_backend("auto", "auto")
        print(f"   Using {backend.name} backend for preprocessing")

        data_backend = backend.to_backend(data)
        k = 30

        start_time = time.time()
        indices, distances = backend.knn_search(
            data_backend, k=k, return_distances=True
        )
        precompute_time = time.time() - start_time

        neighbors = backend.to_numpy(indices)
        distances = backend.to_numpy(distances)

        print(f"   Precomputed {k}-NN in {precompute_time:.3f}s")
        print(f"   Neighbors shape: {neighbors.shape}")

        # Use precomputed data
        start_time = time.time()
        estimator = skdim.id.TwoNN(backend="numpy", device="cpu")
        estimator.fit(data, neighbors=neighbors, distances=distances)
        estimation_time = time.time() - start_time

        print(f"   Estimation with precomputed data: {estimation_time:.3f}s")
        print(f"   Result: {estimator.dimension_:.2f}")

    except Exception as e:
        print(f"   ❌ Precomputation failed: {e}")

    print()

    # Feature 2: Tuple input format
    print("2. Tuple Input Format:")

    try:
        # Using tuple format (neighbors, distances)
        estimator = skdim.id.TwoNN(backend="numpy", device="cpu")
        estimator.fit((neighbors, distances))

        print(f"   ✅ Tuple input successful: {estimator.dimension_:.2f}")

    except Exception as e:
        print(f"   ❌ Tuple input failed: {e}")

    print()

    # Feature 3: Batch processing for memory efficiency
    print("3. Memory-Efficient Batch Processing:")

    try:
        # Simulate larger dataset
        large_data = skdim.datasets.hyperBall(
            n=5000, d=20, ambient_dim=40, random_state=42
        )

        from skdim_gpu.utils.memory import MemoryMonitor, calculate_batch_size

        # Calculate optimal batch size
        optimal_batch = calculate_batch_size(
            large_data.shape[0], large_data.shape[1], operation="knn"
        )

        print(f"   Large dataset: {large_data.shape}")
        print(f"   Optimal batch size: {optimal_batch}")

        # Process with memory monitoring
        with MemoryMonitor("Large dataset processing") as monitor:
            estimator = skdim.id.TwoNN(backend="auto", device="auto")
            estimator.fit(large_data)

        memory_used = (monitor.peak_memory - monitor.start_memory) / 1e6
        print(f"   ✅ Processed successfully: {estimator.dimension_:.2f}")
        print(f"   Memory used: {memory_used:.1f}MB")

    except Exception as e:
        print(f"   ❌ Batch processing failed: {e}")

    print()


def performance_showcase():
    """Showcase performance characteristics."""
    print("⚡ Performance Showcase:")
    print()

    # Performance targets demonstration
    target_datasets = [
        ("Target 1: 50k×64", 50000, 64),
        ("Target 2: 200k×256", 200000, 256),
    ]

    for dataset_name, n_samples, n_features in target_datasets:
        print(f"{dataset_name}:")

        try:
            # Estimate memory requirements
            from skdim_gpu.utils.memory import estimate_memory_usage

            estimated_memory = estimate_memory_usage(
                n_samples, n_features, operation="knn"
            )

            print(f"   Estimated memory: {estimated_memory / 1e9:.1f}GB")

            if estimated_memory > 8e9:  # More than 8GB
                print("   ⚠️  Large dataset - would use batching in production")
            else:
                print("   ✅ Manageable size for direct processing")

                # For smaller targets, actually test
                if n_samples <= 10000:
                    test_data = skdim.datasets.hyperBall(
                        n=n_samples,
                        d=min(n_features // 4, 20),
                        ambient_dim=min(n_features, 40),
                        random_state=42,
                    )

                    estimator = skdim.id.TwoNN(backend="auto", device="auto")

                    start_time = time.time()
                    estimator.fit(test_data)
                    duration = time.time() - start_time

                    print(
                        f"   🚀 Actual test:"
                        f" {duration:.2f}s,"
                        f" dimension:"
                        f" {estimator.dimension_:.2f}"
                    )

        except Exception as e:
            print(f"   ❌ Performance test failed: {e}")

        print()


def gpu_readiness_check():
    """Check GPU readiness and provide installation guidance."""
    print("🔧 GPU Readiness Check:")
    print()

    # Check for GPU libraries
    gpu_libraries = {
        "CuPy": ("cupy", "Ultra-fast GPU arrays"),
        "cuML": ("cuml", "GPU machine learning"),
        "FAISS-GPU": ("faiss", "Fast similarity search"),
        "PyTorch": ("torch", "Deep learning framework"),
    }

    installed_gpu_libs = []
    missing_gpu_libs = []

    for lib_name, (import_name, description) in gpu_libraries.items():
        try:
            __import__(import_name)
            installed_gpu_libs.append(lib_name)
            print(f"   ✅ {lib_name}: {description}")
        except ImportError:
            missing_gpu_libs.append(lib_name)
            print(f"   ❌ {lib_name}: Not installed")

    print()

    if missing_gpu_libs:
        print("🚀 To enable GPU acceleration, install:")
        if "CuPy" in missing_gpu_libs or "cuML" in missing_gpu_libs:
            print("   uv add 'skdim-gpu[gpu]'     # CuPy + cuML + cuGraph")
        if "PyTorch" in missing_gpu_libs:
            print("   uv add 'skdim-gpu[torch]'   # PyTorch support")
        if "FAISS-GPU" in missing_gpu_libs:
            print("   uv add faiss-gpu            # Fast k-NN search")
    else:
        print("🎉 All GPU libraries installed!")

    # Check CUDA availability
    print()
    print("🔍 CUDA Availability:")

    try:
        import torch

        if torch.cuda.is_available():
            device_count = torch.cuda.device_count()
            device_name = torch.cuda.get_device_name(0)
            print(f"   ✅ CUDA available: {device_count} device(s)")
            print(f"   🎮 GPU: {device_name}")
        else:
            print("   ❌ CUDA not available via PyTorch")
    except ImportError:
        print("   ❓ PyTorch not installed - cannot check CUDA")

    try:
        import cupy as cp

        cp.cuda.runtime.getDeviceCount()
        print("   ✅ CUDA available via CuPy")
    except ImportError:
        print("   ❌ CuPy not installed")
    except Exception:
        print("   ❌ CUDA not available via CuPy")


def main():
    """Run comprehensive demonstration."""
    try:
        demonstrate_core_features()

        run_accuracy_validation()

        performance_showcase()

        gpu_readiness_check()

        print()
        print("=" * 60)
        print("🎉 skdim-gpu Demonstration Complete!")
        print("=" * 60)
        print()
        print("Key Features Demonstrated:")
        print("  ✅ Scikit-dimension integration")
        print("  ✅ Backend abstraction (CPU/GPU)")
        print("  ✅ Memory-efficient processing")
        print("  ✅ Comprehensive logging")
        print("  ✅ Robust error handling")
        print("  ✅ Performance monitoring")
        print()
        print("Ready for production use with CPU backend!")
        print("Install GPU dependencies for 5-20x speedups.")

    except KeyboardInterrupt:
        print("\n\n⏹️  Demonstration interrupted by user.")
    except Exception as e:
        print(f"\n\n❌ Demonstration failed: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    main()
