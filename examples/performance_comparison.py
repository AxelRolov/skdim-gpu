#!/usr/bin/env python3
"""
Performance comparison example for skdim-gpu.

Demonstrates performance improvements from GPU acceleration
and compares different backends across various dataset sizes.
"""

import time

import numpy as np
import pandas as pd

import skdim_gpu as skdim
from skdim_gpu.benchmarks import compare_backends, run_performance_benchmark
from skdim_gpu.utils.logging import get_logger, set_log_level

# Set up logging
set_log_level("INFO")
logger = get_logger(__name__)


def quick_performance_demo():
    """Run a quick performance demonstration."""
    print("=== Quick Performance Demo ===")
    print()

    # Generate test data
    sizes = [1000, 5000, 10000]
    results = []

    for size in sizes:
        print(f"\nTesting with {size} samples...")

        # Generate data
        data = skdim.datasets.hyperBall(n=size, d=10, ambient_dim=20, random_state=42)

        # Compare backends
        comparison_results = compare_backends(
            estimator_class=skdim.id.TwoNN, data=data, n_runs=3
        )

        print(f"Results for {size} samples:")
        print(
            comparison_results[["backend", "mean_duration", "speedup"]].to_string(
                index=False
            )
        )

        # Store results
        for _, row in comparison_results.iterrows():
            results.append(
                {
                    "size": size,
                    "backend": row["backend"],
                    "duration": row["mean_duration"],
                    "speedup": row.get("speedup", 1.0),
                }
            )

    # Summary
    results_df = pd.DataFrame(results)

    if len(results_df) > 0:
        print("\n=== Performance Summary ===")

        # Average speedups by backend
        avg_speedups = (
            results_df.groupby("backend")["speedup"].mean().sort_values(ascending=False)
        )
        print("\nAverage speedups across all sizes:")
        for backend, speedup in avg_speedups.items():
            print(f"  {backend}: {speedup:.1f}x")

        # Best performer per size
        print("\nFastest backend by dataset size:")
        for size in sizes:
            size_data = results_df[results_df["size"] == size]
            if len(size_data) > 0:
                fastest = size_data.loc[size_data["duration"].idxmin()]
                print(
                    f"  {size} samples:"
                    f" {fastest['backend']}"
                    f" ({fastest['duration']:.3f}s)"
                )


def comprehensive_benchmark():
    """Run comprehensive performance benchmark."""
    print("\n=== Comprehensive Performance Benchmark ===")
    print()
    print("This may take several minutes...")

    try:
        # Run benchmark
        results = run_performance_benchmark(
            output_dir="benchmark_results", quick=True  # Use quick mode for demo
        )

        print(f"\nBenchmark completed! {len(results)} tests run.")

        # Show summary statistics
        successful = results[results["success"]]

        if len(successful) > 0:
            print("\nTop performers by mean duration:")
            top_performers = (
                successful.groupby(["estimator", "backend"])["duration"]
                .mean()
                .sort_values()
                .head(10)
            )

            for (estimator, backend), duration in top_performers.items():
                print(f"  {estimator} ({backend}): {duration:.3f}s")

            # Memory usage summary
            print("\nMemory usage by backend:")
            memory_usage = (
                successful.groupby("backend")["memory_mb"].mean().sort_values()
            )

            for backend, memory in memory_usage.items():
                print(f"  {backend}: {memory:.1f}MB")

        return results

    except Exception as e:
        print(f"Benchmark failed: {e}")
        return None


def scaling_analysis():
    """Analyze how performance scales with data size."""
    print("\n=== Scaling Analysis ===")
    print()

    # Test different sizes with fixed estimator/backend
    sizes = [500, 1000, 2000, 5000]
    estimator_class = skdim.id.TwoNN

    from skdim_gpu.backends import list_available_backends

    available_backends = list_available_backends()

    scaling_results = []

    for backend in available_backends[:2]:  # Test first 2 backends to save time
        print(f"\nTesting {backend} backend scaling:")

        backend_times = []

        for size in sizes:
            try:
                # Generate data
                data = skdim.datasets.hyperBall(
                    n=size, d=10, ambient_dim=20, random_state=42
                )

                # Time the estimation
                estimator = estimator_class(backend=backend, device="auto")

                start_time = time.time()
                estimator.fit(data)
                end_time = time.time()

                duration = end_time - start_time
                backend_times.append(duration)

                print(f"  {size} samples: {duration:.3f}s")

                scaling_results.append(
                    {"backend": backend, "size": size, "duration": duration}
                )

            except Exception as e:
                print(f"  {size} samples: Failed ({e})")

        # Analyze scaling for this backend
        if len(backend_times) >= 3:
            # Simple linear regression on log-log scale
            log_sizes = np.log(sizes[: len(backend_times)])
            log_times = np.log(backend_times)

            slope = np.polyfit(log_sizes, log_times, 1)[0]
            print(
                f"  Scaling exponent: {slope:.2f}"
                " (linear would be 1.0,"
                " quadratic would be 2.0)"
            )

    # Plot scaling if we have results
    if scaling_results:
        scaling_df = pd.DataFrame(scaling_results)

        print("\nScaling comparison:")
        pivot_table = scaling_df.pivot(
            index="size", columns="backend", values="duration"
        )
        print(pivot_table.round(3))


def memory_efficiency_test():
    """Test memory efficiency with large datasets."""
    print("\n=== Memory Efficiency Test ===")
    print()

    # Test with progressively larger datasets
    sizes = [5000, 10000, 20000]

    for size in sizes:
        print(f"\nTesting memory efficiency with {size} samples...")

        try:
            # Generate large dataset
            data = skdim.datasets.hyperBall(
                n=size, d=50, ambient_dim=100, random_state=42
            )
            print(
                f"Generated {data.shape[0]}×{data.shape[1]}"
                f" dataset ({data.nbytes/1e6:.1f}MB)"
            )

            # Test with automatic batching
            from skdim_gpu.utils.memory import MemoryMonitor

            estimator = skdim.id.TwoNN(backend="auto", device="auto")

            with MemoryMonitor(f"Large dataset test ({size} samples)") as monitor:
                estimator.fit(data)

            memory_used = (monitor.peak_memory - monitor.start_memory) / 1e6
            print(f"  Estimated dimension: {estimator.dimension_:.2f}")
            print(f"  Memory used: {memory_used:.1f}MB")
            print("  Success: ✓")

        except Exception as e:
            print(f"  Failed: {e}")


def main():
    """Run all performance examples."""
    print("=== skdim-gpu Performance Comparison ===")
    print()

    # Check what's available
    from skdim_gpu.backends import list_available_backends

    available_backends = list_available_backends()
    print(f"Available backends for testing: {available_backends}")

    if len(available_backends) < 2:
        print(
            "Warning: Only one backend available."
            " Performance comparison will be limited."
        )

    print("\n" + "=" * 60)

    # Run demonstrations
    try:
        quick_performance_demo()

        scaling_analysis()

        memory_efficiency_test()

        # Optionally run comprehensive benchmark
        run_comprehensive = (
            input("\nRun comprehensive benchmark? (y/N): ").lower().strip() == "y"
        )

        if run_comprehensive:
            comprehensive_benchmark()
        else:
            print("Skipping comprehensive benchmark (use 'y' to run)")

    except KeyboardInterrupt:
        print("\n\nBenchmark interrupted by user.")

    except Exception as e:
        print(f"\nBenchmark failed with error: {e}")
        import traceback

        traceback.print_exc()

    print("\n" + "=" * 60)
    print("Performance comparison completed!")
    print("\nFor more detailed benchmarks, run:")
    print(
        "  python -c "
        '"from skdim_gpu.benchmarks'
        " import run_performance_benchmark;"
        ' run_performance_benchmark()"'
    )


if __name__ == "__main__":
    main()
