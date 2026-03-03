#!/usr/bin/env python3
"""
FisherS Benchmark for skdim-gpu.

Comprehensive benchmarking of the FisherS estimator across different
datasets and parameter configurations.
"""

import time

import numpy as np

import skdim_gpu as skdim
from skdim_gpu.utils.logging import get_logger, set_log_level

# Set up logging
set_log_level("INFO")
logger = get_logger(__name__)


def test_fishers_accuracy():
    """Test FisherS accuracy across different scenarios."""
    print("🔬 FisherS Accuracy Benchmark")
    print("=" * 50)
    print()

    # Test scenarios with known ground truth
    scenarios = [
        ("2D Ball", "ball", 1000, 2, 4, 0.0),
        ("3D Ball", "ball", 1000, 3, 6, 0.0),
        ("5D Ball", "ball", 1000, 5, 10, 0.0),
        ("8D Ball", "ball", 1000, 8, 16, 0.0),
        ("3D Sphere", "sphere", 1000, 3, 6, 0.0),
        ("5D Sphere", "sphere", 1000, 5, 10, 0.0),
        ("Swiss Roll", "swiss_roll", 1000, None, None, 0.1),
        ("3D Ball + Noise", "ball", 1000, 3, 6, 0.1),
        ("5D Ball + Noise", "ball", 1000, 5, 10, 0.1),
    ]

    results = []

    print("Scenario           | True | Est. | Error | Time  | Status")
    print("-" * 60)

    for (
        scenario_name,
        manifold_type,
        n_samples,
        intrinsic_dim,
        ambient_dim,
        noise,
    ) in scenarios:
        try:
            # Generate data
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

            # Test FisherS
            start_time = time.time()
            estimator = skdim.id.FisherS(backend="auto", device="auto")
            estimator.fit(data)
            duration = time.time() - start_time

            estimated_dim = estimator.dimension_
            error = abs(estimated_dim - true_dim)
            relative_error = error / true_dim if true_dim > 0 else float("inf")

            # Status assessment
            if relative_error < 0.2:
                status = "🎯 Excellent"
            elif relative_error < 0.4:
                status = "✅ Good"
            elif relative_error < 0.8:
                status = "⚠️  Fair"
            else:
                status = "❌ Poor"

            print(
                f"{scenario_name:18s} | {true_dim:4.0f}"
                f" | {estimated_dim:4.1f} | {error:5.2f}"
                f" | {duration:5.2f}s | {status}"
            )

            results.append(
                {
                    "scenario": scenario_name,
                    "manifold_type": manifold_type,
                    "n_samples": n_samples,
                    "true_dimension": true_dim,
                    "estimated_dimension": estimated_dim,
                    "absolute_error": error,
                    "relative_error": relative_error,
                    "duration": duration,
                    "success": True,
                }
            )

        except Exception as e:
            print(
                f"{scenario_name:18s} | {'?':>4s}"
                f" | {'?':>4s} | {'?':>5s}"
                f" | {'?':>5s} | ❌ Failed"
            )

            results.append(
                {
                    "scenario": scenario_name,
                    "manifold_type": manifold_type,
                    "n_samples": n_samples,
                    "true_dimension": true_dim if "true_dim" in locals() else None,
                    "estimated_dimension": None,
                    "absolute_error": None,
                    "relative_error": None,
                    "duration": None,
                    "success": False,
                    "error": str(e),
                }
            )

    print()

    # Analysis
    successful_results = [r for r in results if r["success"]]

    if successful_results:
        mean_rel_error = np.mean([r["relative_error"] for r in successful_results])
        success_rate = len(successful_results) / len(results)
        mean_duration = np.mean([r["duration"] for r in successful_results])

        print("📊 FisherS Performance Summary:")
        print(f"   Success rate: {success_rate:.1%}")
        print(f"   Mean relative error: {mean_rel_error:.1%}")
        print(f"   Mean computation time: {mean_duration:.2f}s")

        # Best and worst performers
        best_result = min(successful_results, key=lambda x: x["relative_error"])
        worst_result = max(successful_results, key=lambda x: x["relative_error"])

        print(
            f"   Best case: {best_result['scenario']}"
            f" ({best_result['relative_error']:.1%} error)"
        )
        print(
            f"   Worst case: {worst_result['scenario']}"
            f" ({worst_result['relative_error']:.1%} error)"
        )

    return results


def compare_fishers_with_others():
    """Compare FisherS with other estimators."""
    print("\n🏆 FisherS vs Other Estimators")
    print("=" * 50)
    print()

    # Generate test data
    data = skdim.datasets.hyperBall(n=2000, d=5, ambient_dim=10, random_state=42)
    true_dim = 5

    estimators = [
        ("TwoNN", skdim.id.TwoNN),
        ("DANCo", skdim.id.DANCo),
        ("MLE", skdim.id.MLE),
        ("MiND_ML", skdim.id.MiND_ML),
        ("FisherS", skdim.id.FisherS),
    ]

    print(f"Test data: {data.shape[0]}×{data.shape[1]} (true dimension: {true_dim})")
    print()
    print("Estimator | Est. Dim | Error | Time  | Status")
    print("-" * 45)

    results = []

    for name, estimator_class in estimators:
        try:
            start_time = time.time()
            estimator = estimator_class(backend="auto", device="auto")
            estimator.fit(data)
            duration = time.time() - start_time

            estimated_dim = estimator.dimension_
            error = abs(estimated_dim - true_dim)

            status = "🎯" if error < 0.5 else "✅" if error < 1.0 else "⚠️"

            print(
                f"{name:9s} | {estimated_dim:8.2f}"
                f" | {error:5.2f} | {duration:5.2f}s"
                f" | {status}"
            )

            results.append(
                {
                    "estimator": name,
                    "estimated_dim": estimated_dim,
                    "error": error,
                    "duration": duration,
                    "success": True,
                }
            )

        except Exception as e:
            print(f"{name:9s} | {'?':>8s} | {'?':>5s} | {'?':>5s} | ❌")

            results.append(
                {
                    "estimator": name,
                    "estimated_dim": None,
                    "error": None,
                    "duration": None,
                    "success": False,
                    "error_msg": str(e),
                }
            )

    print()

    # Analysis
    successful = [r for r in results if r["success"]]

    if len(successful) > 1:
        print("📈 Comparative Analysis:")

        # Accuracy ranking
        accuracy_ranking = sorted(successful, key=lambda x: x["error"])
        print("   Accuracy ranking (best to worst):")
        for i, result in enumerate(accuracy_ranking, 1):
            print(f"     {i}. {result['estimator']} (error: {result['error']:.2f})")

        # Speed ranking
        speed_ranking = sorted(successful, key=lambda x: x["duration"])
        print("   Speed ranking (fastest to slowest):")
        for i, result in enumerate(speed_ranking, 1):
            print(f"     {i}. {result['estimator']} ({result['duration']:.2f}s)")

        # Find FisherS position
        fishers_result = next(
            (r for r in successful if r["estimator"] == "FisherS"), None
        )
        if fishers_result:
            accuracy_rank = next(
                i
                for i, r in enumerate(accuracy_ranking, 1)
                if r["estimator"] == "FisherS"
            )
            speed_rank = next(
                i for i, r in enumerate(speed_ranking, 1) if r["estimator"] == "FisherS"
            )

            print("   FisherS performance:")
            print(
                f"     Accuracy: #{accuracy_rank} out of {len(successful)} estimators"
            )
            print(f"     Speed: #{speed_rank} out of {len(successful)} estimators")

    return results


def fishers_parameter_study():
    """Study FisherS parameter sensitivity."""
    print("\n🔬 FisherS Parameter Study")
    print("=" * 50)
    print()

    # Generate test data
    data = skdim.datasets.hyperBall(n=1500, d=4, ambient_dim=8, random_state=42)
    true_dim = 4

    # Parameter configurations to test
    parameter_configs = [
        {"conditional_number": 10, "project_on_sphere": True},
        {"conditional_number": 5, "project_on_sphere": True},
        {"conditional_number": 20, "project_on_sphere": True},
        {"conditional_number": 10, "project_on_sphere": False},
        {"conditional_number": 15, "project_on_sphere": True},
    ]

    print(f"Test data: {data.shape[0]}×{data.shape[1]} (true dimension: {true_dim})")
    print()
    print("Config | Cond.Num | Sphere | Est. Dim | Error | Time  | Status")
    print("-" * 65)

    results = []

    for i, params in enumerate(parameter_configs, 1):
        try:
            start_time = time.time()
            estimator = skdim.id.FisherS(backend="auto", device="auto", **params)
            estimator.fit(data)
            duration = time.time() - start_time

            estimated_dim = estimator.dimension_
            error = abs(estimated_dim - true_dim)

            status = "🎯" if error < 0.5 else "✅" if error < 1.0 else "⚠️"

            cond_num = params["conditional_number"]
            sphere = "Yes" if params["project_on_sphere"] else "No"

            print(
                f"  {i:2d}   | {cond_num:8.0f}"
                f" | {sphere:6s} | {estimated_dim:8.2f}"
                f" | {error:5.2f} | {duration:5.2f}s"
                f" | {status}"
            )

            results.append(
                {
                    "config_id": i,
                    "conditional_number": cond_num,
                    "project_on_sphere": params["project_on_sphere"],
                    "estimated_dim": estimated_dim,
                    "error": error,
                    "duration": duration,
                    "success": True,
                }
            )

        except Exception as e:
            cond_num = params["conditional_number"]
            sphere = "Yes" if params["project_on_sphere"] else "No"
            print(
                f"  {i:2d}   | {cond_num:8.0f}"
                f" | {sphere:6s} | {'?':>8s}"
                f" | {'?':>5s} | {'?':>5s} | ❌"
            )

            results.append(
                {
                    "config_id": i,
                    "conditional_number": cond_num,
                    "project_on_sphere": params["project_on_sphere"],
                    "estimated_dim": None,
                    "error": None,
                    "duration": None,
                    "success": False,
                    "error_msg": str(e),
                }
            )

    print()

    # Analysis
    successful = [r for r in results if r["success"]]

    if successful:
        best_config = min(successful, key=lambda x: x["error"])
        print("📊 Parameter Analysis:")
        print(f"   Best configuration: Config #{best_config['config_id']}")
        print(f"     Conditional number: {best_config['conditional_number']}")
        print(f"     Project on sphere: {best_config['project_on_sphere']}")
        print(f"     Error: {best_config['error']:.3f}")
        print(f"     Time: {best_config['duration']:.2f}s")

    return results


def fishers_scalability_test():
    """Test FisherS scalability with different data sizes."""
    print("\n📈 FisherS Scalability Test")
    print("=" * 50)
    print()

    # Different data sizes to test
    test_sizes = [500, 1000, 2000, 5000]

    print("Samples | Dimensions | Est. Dim | Error | Time  | Memory | Status")
    print("-" * 70)

    results = []

    for size in test_sizes:
        try:
            # Generate data (keep dimension reasonable for larger sizes)
            dim = min(5, max(3, size // 200))  # Scale dimension with size
            ambient_dim = dim * 2

            data = skdim.datasets.hyperBall(
                n=size, d=dim, ambient_dim=ambient_dim, random_state=42
            )

            # Test FisherS with memory monitoring
            from skdim_gpu.utils.memory import MemoryMonitor

            with MemoryMonitor(f"FisherS {size} samples") as monitor:
                start_time = time.time()
                estimator = skdim.id.FisherS(backend="auto", device="auto")
                estimator.fit(data)
                duration = time.time() - start_time

            estimated_dim = estimator.dimension_
            error = abs(estimated_dim - dim)
            memory_used = (monitor.peak_memory - monitor.start_memory) / 1e6

            status = "🎯" if error < 1.0 else "✅" if error < 2.0 else "⚠️"

            print(
                f"{size:7d} | {dim}D → {ambient_dim}D    "
                f"| {estimated_dim:8.2f} | {error:5.2f}"
                f" | {duration:5.2f}s"
                f" | {memory_used:6.1f}MB | {status}"
            )

            results.append(
                {
                    "n_samples": size,
                    "intrinsic_dim": dim,
                    "ambient_dim": ambient_dim,
                    "estimated_dim": estimated_dim,
                    "error": error,
                    "duration": duration,
                    "memory_mb": memory_used,
                    "success": True,
                }
            )

        except Exception as e:
            print(
                f"{size:7d} | {'?':>10s} | {'?':>8s}"
                f" | {'?':>5s} | {'?':>5s}"
                f" | {'?':>6s} | ❌"
            )

            results.append(
                {
                    "n_samples": size,
                    "estimated_dim": None,
                    "error": None,
                    "duration": None,
                    "memory_mb": None,
                    "success": False,
                    "error_msg": str(e),
                }
            )

    print()

    # Scaling analysis
    successful = [r for r in results if r["success"]]

    if len(successful) > 2:
        print("📊 Scaling Analysis:")

        # Time scaling
        size_factor = successful[-1]["n_samples"] / successful[0]["n_samples"]
        time_factor = successful[-1]["duration"] / successful[0]["duration"]

        first = successful[0]
        last = successful[-1]
        print(
            f"   Size scaling: {first['n_samples']}"
            f" → {last['n_samples']} samples"
            f" ({size_factor:.1f}x)"
        )
        print(
            f"   Time scaling: {first['duration']:.2f}s"
            f" → {last['duration']:.2f}s"
            f" ({time_factor:.1f}x)"
        )
        print(f"   Efficiency:" f" {size_factor/time_factor:.2f}" " (higher is better)")

        # Memory scaling
        memory_factor = last["memory_mb"] / first["memory_mb"]
        print(
            f"   Memory scaling:"
            f" {first['memory_mb']:.1f}MB"
            f" → {last['memory_mb']:.1f}MB"
            f" ({memory_factor:.1f}x)"
        )

    return results


def main():
    """Run comprehensive FisherS benchmark."""
    print("🔍 Comprehensive FisherS Benchmark for skdim-gpu")
    print("=" * 60)
    print()

    try:
        # Run all benchmark components
        accuracy_results = test_fishers_accuracy()

        comparison_results = compare_fishers_with_others()

        parameter_results = fishers_parameter_study()

        scalability_results = fishers_scalability_test()

        # Overall summary
        print("\n" + "=" * 60)
        print("🎉 FisherS Benchmark Complete!")
        print("=" * 60)
        print()

        # Count successes
        total_tests = (
            len(accuracy_results)
            + len(comparison_results)
            + len(parameter_results)
            + len(scalability_results)
        )

        successful_tests = sum(
            [
                sum(1 for r in accuracy_results if r.get("success", False)),
                sum(1 for r in comparison_results if r.get("success", False)),
                sum(1 for r in parameter_results if r.get("success", False)),
                sum(1 for r in scalability_results if r.get("success", False)),
            ]
        )

        success_rate = successful_tests / total_tests if total_tests > 0 else 0

        print("📊 Overall Results:")
        print(f"   Total tests: {total_tests}")
        print(f"   Successful: {successful_tests}")
        print(f"   Success rate: {success_rate:.1%}")
        print()

        print("✅ FisherS is successfully integrated into skdim-gpu benchmarking!")
        print("🚀 Ready for GPU acceleration when dependencies are installed")

        # Save results
        import json

        benchmark_data = {
            "accuracy_results": accuracy_results,
            "comparison_results": comparison_results,
            "parameter_results": parameter_results,
            "scalability_results": scalability_results,
            "summary": {
                "total_tests": total_tests,
                "successful_tests": successful_tests,
                "success_rate": success_rate,
            },
        }

        with open("fishers_benchmark_results.json", "w") as f:
            json.dump(benchmark_data, f, indent=2, default=str)

        print("📁 Detailed results saved to: fishers_benchmark_results.json")

    except KeyboardInterrupt:
        print("\n\n⏹️  Benchmark interrupted by user.")
    except Exception as e:
        print(f"\n\n❌ Benchmark failed: {e}")
        import traceback

        traceback.print_exc()


if __name__ == "__main__":
    main()
