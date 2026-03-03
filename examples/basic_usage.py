#!/usr/bin/env python3
"""
Basic usage example for skdim-gpu.

Demonstrates how to use GPU-accelerated intrinsic dimension estimation
with automatic backend selection and fallback mechanisms.
"""

import numpy as np

import skdim_gpu as skdim
from skdim_gpu.utils.logging import get_logger, set_log_level

# Set up logging
set_log_level("INFO")
logger = get_logger(__name__)


def main():
    """Run basic usage examples."""

    print("=== skdim-gpu Basic Usage Example ===")
    print()

    # Check available backends
    from skdim_gpu.backends import get_backend_info, list_available_backends

    available_backends = list_available_backends()
    print(f"Available backends: {available_backends}")

    backend_info = get_backend_info()
    print("\nBackend details:")
    for name, info in backend_info.items():
        status = "✓" if info["available"] else "✗"
        gpu_status = "(GPU)" if info.get("is_gpu", False) else "(CPU)"
        print(f"  {status} {name} {gpu_status}")

    print("\n" + "=" * 50)

    # Generate synthetic data
    print("\n1. Generating synthetic data...")

    # Create a 5-dimensional ball embedded in 10 dimensions
    data = skdim.datasets.hyperBall(n=2000, d=5, ambient_dim=10, random_state=42)
    print(f"Generated data: {data.shape[0]} samples, {data.shape[1]} features")
    print("True intrinsic dimension: 5")

    # Example 1: Automatic backend selection
    print("\n2. Example 1: Automatic backend selection")
    print("-" * 40)

    estimator = skdim.id.DANCo(device="auto", backend="auto")
    print(f"Created estimator: {estimator}")

    estimator.fit(data)
    print(f"Estimated dimension: {estimator.dimension_:.2f}")

    # Example 2: Specific backend selection
    print("\n3. Example 2: Testing different backends")
    print("-" * 40)

    estimators_to_test = [
        ("DANCo", skdim.id.DANCo),
        ("TwoNN", skdim.id.TwoNN),
        ("MLE", skdim.id.MLE),
    ]

    results = {}

    for estimator_name, estimator_class in estimators_to_test:
        print(f"\nTesting {estimator_name}:")

        for backend in available_backends:
            try:
                est = estimator_class(backend=backend, device="auto")
                est.fit(data)

                dim_estimate = est.dimension_
                results[(estimator_name, backend)] = dim_estimate

                print(f"  {backend}: {dim_estimate:.2f}")

            except Exception as e:
                print(f"  {backend}: Failed ({str(e)[:50]}...)")

    # Example 3: Local (pointwise) estimation
    print("\n4. Example 3: Local intrinsic dimension estimation")
    print("-" * 40)

    try:
        local_estimator = skdim.id.lPCA(backend="auto", device="auto")
        local_estimator.fit_pw(data, n_neighbors=100)

        local_dimensions = local_estimator.dimension_pw_
        mean_local_dim = np.mean(local_dimensions)
        std_local_dim = np.std(local_dimensions)

        print("Local PCA estimation:")
        print(f"  Mean local dimension: {mean_local_dim:.2f} ± {std_local_dim:.2f}")
        print(
            f"  Min/Max local dimensions:"
            f" {np.min(local_dimensions):.2f}"
            f" / {np.max(local_dimensions):.2f}"
        )

    except Exception as e:
        print(f"Local estimation failed: {e}")

    # Example 4: Using precomputed neighbors
    print("\n5. Example 4: Using precomputed neighbors")
    print("-" * 40)

    try:
        from skdim_gpu.backends import get_backend

        # Precompute neighbors using GPU-accelerated backend
        backend = get_backend("auto", "auto")
        print(f"Using {backend.name} backend for neighbor computation")

        data_backend = backend.to_backend(data)
        k = 20

        print(f"Computing {k}-nearest neighbors...")
        indices, distances = backend.knn_search(
            data_backend, k=k, return_distances=True
        )

        # Convert back to numpy for skdim
        neighbors = backend.to_numpy(indices)
        distances = backend.to_numpy(distances)

        print(f"Precomputed neighbors shape: {neighbors.shape}")
        print(f"Precomputed distances shape: {distances.shape}")

        # Use precomputed data with estimator
        estimator = skdim.id.TwoNN(
            backend="numpy", device="cpu"
        )  # Use CPU for final estimation
        estimator.fit(data, neighbors=neighbors, distances=distances)

        print(f"TwoNN with precomputed neighbors: {estimator.dimension_:.2f}")

    except Exception as e:
        print(f"Precomputed neighbors example failed: {e}")

    # Example 5: Different manifold types
    print("\n6. Example 5: Testing on different manifold types")
    print("-" * 40)

    manifold_types = [
        (
            "Hypersphere",
            lambda: skdim.datasets.hyperSphere(
                n=1000, d=4, ambient_dim=8, random_state=42
            ),
            4,
        ),
        (
            "Hypercube",
            lambda: skdim.datasets.hyperCube(
                n=1000, d=3, ambient_dim=6, random_state=42
            ),
            3,
        ),
        (
            "Swiss Roll",
            lambda: skdim.datasets.swissRoll(n=1000, noise=0.1, random_state=42),
            2,
        ),
    ]

    estimator_class = skdim.id.DANCo  # Use DANCo for consistency

    for manifold_name, data_generator, true_dim in manifold_types:
        try:
            test_data = data_generator()

            estimator = estimator_class(backend="auto", device="auto")
            estimator.fit(test_data)

            estimated_dim = estimator.dimension_
            error = abs(estimated_dim - true_dim)

            print(
                f"  {manifold_name}:"
                f" estimated={estimated_dim:.2f},"
                f" true={true_dim}, error={error:.2f}"
            )

        except Exception as e:
            print(f"  {manifold_name}: Failed ({e})")

    print("\n" + "=" * 50)
    print("Basic usage examples completed!")
    print("\nNext steps:")
    print(
        "- Run 'python examples/performance_comparison.py' for performance benchmarks"
    )
    print("- Run 'python examples/accuracy_validation.py' for accuracy testing")
    print("- See 'examples/advanced_usage.py' for more advanced features")


if __name__ == "__main__":
    main()
