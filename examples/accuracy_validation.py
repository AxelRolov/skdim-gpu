#!/usr/bin/env python3
"""
Accuracy validation example for skdim-gpu.

Validates the accuracy of GPU-accelerated estimators against
known ground truth on synthetic datasets.
"""

import numpy as np
import pandas as pd

import skdim_gpu as skdim
from skdim_gpu.benchmarks import run_accuracy_benchmark
from skdim_gpu.utils.logging import get_logger, set_log_level

# Set up logging
set_log_level("INFO")
logger = get_logger(__name__)


def basic_accuracy_test():
    """Run basic accuracy validation on simple datasets."""
    print("=== Basic Accuracy Validation ===")
    print()

    # Test cases: (manifold_type, n_samples, intrinsic_dim,
    #              ambient_dim, expected_accuracy)
    test_cases = [
        ("ball", 1000, 2, 4, 0.3),  # Should be within 30% of true dimension
        ("ball", 1000, 5, 10, 0.3),
        ("sphere", 1000, 3, 6, 0.4),  # Slightly harder
        ("cube", 1000, 4, 8, 0.3),
        ("swiss_roll", 1000, None, None, 0.5),  # 2D intrinsic, can be challenging
    ]

    # Test different estimators
    estimators = [
        ("DANCo", skdim.id.DANCo, {}),
        ("TwoNN", skdim.id.TwoNN, {}),
        ("MLE", skdim.id.MLE, {"k": 20}),
    ]

    results = []

    for manifold_type, n_samples, intrinsic_dim, ambient_dim, tolerance in test_cases:
        print(f"\nTesting on {manifold_type} manifold:")

        # Generate data
        data, true_dim = skdim.datasets.generate_manifold_data(
            manifold_type=manifold_type,
            n_samples=n_samples,
            intrinsic_dim=intrinsic_dim,
            ambient_dim=ambient_dim,
            noise=0.0,
            random_state=42,
        )

        print(f"  Data: {data.shape[0]}×{data.shape[1]}, true dimension: {true_dim}")

        for estimator_name, estimator_class, params in estimators:
            try:
                estimator = estimator_class(backend="auto", device="auto", **params)
                estimator.fit(data)

                estimated_dim = estimator.dimension_
                error = abs(estimated_dim - true_dim)
                relative_error = error / true_dim

                success = relative_error <= tolerance
                status = "✓" if success else "✗"

                print(
                    f"    {estimator_name}: {estimated_dim:.2f}"
                    f" (error: {error:.2f},"
                    f" {relative_error:.1%}) {status}"
                )

                results.append(
                    {
                        "manifold": manifold_type,
                        "estimator": estimator_name,
                        "true_dim": true_dim,
                        "estimated_dim": estimated_dim,
                        "absolute_error": error,
                        "relative_error": relative_error,
                        "within_tolerance": success,
                    }
                )

            except Exception as e:
                print(f"    {estimator_name}: Failed ({e})")
                results.append(
                    {
                        "manifold": manifold_type,
                        "estimator": estimator_name,
                        "true_dim": true_dim,
                        "estimated_dim": None,
                        "absolute_error": None,
                        "relative_error": None,
                        "within_tolerance": False,
                    }
                )

    # Summary
    results_df = pd.DataFrame(results)

    if len(results_df) > 0:
        print("\n=== Accuracy Summary ===")

        # Success rate by estimator
        success_rates = results_df.groupby("estimator")["within_tolerance"].mean()
        print("\nSuccess rates (within tolerance):")
        for estimator, rate in success_rates.sort_values(ascending=False).items():
            print(f"  {estimator}: {rate:.1%}")

        # Mean relative error by estimator
        valid_results = results_df.dropna(subset=["relative_error"])
        if len(valid_results) > 0:
            mean_errors = valid_results.groupby("estimator")["relative_error"].mean()
            print("\nMean relative errors:")
            for estimator, error in mean_errors.sort_values().items():
                print(f"  {estimator}: {error:.1%}")

    return results_df


def noise_robustness_test():
    """Test robustness to different noise levels."""
    print("\n=== Noise Robustness Test ===")
    print()

    # Test with different noise levels
    noise_levels = [0.0, 0.05, 0.1, 0.2, 0.3]
    estimator_class = skdim.id.DANCo  # Use DANCo as it's generally robust

    base_data_config = {
        "manifold_type": "ball",
        "n_samples": 1000,
        "intrinsic_dim": 5,
        "ambient_dim": 10,
        "random_state": 42,
    }

    results = []

    print("Testing DANCo estimator with different noise levels:")
    print("Noise Level | Estimated Dim | Error | Relative Error")
    print("-" * 50)

    for noise in noise_levels:
        try:
            # Generate noisy data
            data, true_dim = skdim.datasets.generate_manifold_data(
                noise=noise, **base_data_config
            )

            # Estimate dimension
            estimator = estimator_class(backend="auto", device="auto")
            estimator.fit(data)

            estimated_dim = estimator.dimension_
            error = abs(estimated_dim - true_dim)
            relative_error = error / true_dim

            print(
                f"{noise:9.2f} | {estimated_dim:11.2f}"
                f" | {error:5.2f} | {relative_error:11.1%}"
            )

            results.append(
                {
                    "noise_level": noise,
                    "estimated_dim": estimated_dim,
                    "absolute_error": error,
                    "relative_error": relative_error,
                }
            )

        except Exception as e:
            print(f"{noise:9.2f} | Failed: {e}")

    # Analyze noise sensitivity
    if len(results) > 1:
        results_df = pd.DataFrame(results)

        # Check if performance degrades gracefully
        clean_error = results_df[results_df["noise_level"] == 0.0][
            "relative_error"
        ].iloc[0]
        max_noisy_error = results_df[results_df["noise_level"] > 0.0][
            "relative_error"
        ].max()

        degradation = max_noisy_error / clean_error if clean_error > 0 else float("inf")

        print("\nNoise sensitivity analysis:")
        print(f"  Clean data error: {clean_error:.1%}")
        print(f"  Max noisy data error: {max_noisy_error:.1%}")
        print(f"  Performance degradation: {degradation:.1f}x")

        if degradation < 3.0:
            print("  Assessment: Good noise robustness ✓")
        elif degradation < 5.0:
            print("  Assessment: Moderate noise robustness ⚠")
        else:
            print("  Assessment: Poor noise robustness ✗")


def dimension_range_test():
    """Test accuracy across different intrinsic dimensions."""
    print("\n=== Dimension Range Test ===")
    print()

    # Test different intrinsic dimensions
    dimensions = [2, 3, 5, 8, 12, 20]
    estimator_class = skdim.id.TwoNN  # TwoNN is generally reliable across dimensions

    results = []

    print("Testing TwoNN estimator across different dimensions:")
    print("True Dim | Estimated Dim | Error | Relative Error | Status")
    print("-" * 60)

    for dim in dimensions:
        try:
            # Generate data
            ambient_dim = min(dim * 3, 50)  # Reasonable ambient dimension

            data, true_dim = skdim.datasets.generate_manifold_data(
                manifold_type="ball",
                n_samples=1000,
                intrinsic_dim=dim,
                ambient_dim=ambient_dim,
                noise=0.0,
                random_state=42,
            )

            # Estimate dimension
            estimator = estimator_class(backend="auto", device="auto")
            estimator.fit(data)

            estimated_dim = estimator.dimension_
            error = abs(estimated_dim - true_dim)
            relative_error = error / true_dim

            # Assess accuracy
            good_accuracy = relative_error <= 0.3
            status = "✓" if good_accuracy else "✗"

            print(
                f"{dim:7d} | {estimated_dim:11.2f}"
                f" | {error:5.2f} | {relative_error:11.1%}"
                f" | {status:6s}"
            )

            results.append(
                {
                    "true_dim": dim,
                    "estimated_dim": estimated_dim,
                    "absolute_error": error,
                    "relative_error": relative_error,
                    "good_accuracy": good_accuracy,
                }
            )

        except Exception as e:
            print(f"{dim:7d} | Failed: {e}")

    # Analysis
    if len(results) > 1:
        results_df = pd.DataFrame(results)

        success_rate = results_df["good_accuracy"].mean()
        mean_rel_error = results_df["relative_error"].mean()

        print("\nDimension range analysis:")
        print(f"  Success rate (≤30% error): {success_rate:.1%}")
        print(f"  Mean relative error: {mean_rel_error:.1%}")

        # Check if accuracy degrades with dimension
        correlation = results_df[["true_dim", "relative_error"]].corr().iloc[0, 1]

        if correlation > 0.5:
            print("  Assessment: Accuracy degrades significantly with dimension ✗")
        elif correlation > 0.2:
            print("  Assessment: Moderate degradation with dimension ⚠")
        else:
            print("  Assessment: Good stability across dimensions ✓")


def backend_consistency_test():
    """Test that different backends give consistent results."""
    print("\n=== Backend Consistency Test ===")
    print()

    from skdim_gpu.backends import list_available_backends

    available_backends = list_available_backends()

    if len(available_backends) < 2:
        print("Only one backend available - skipping consistency test")
        return

    # Generate test data
    data, true_dim = skdim.datasets.generate_manifold_data(
        manifold_type="ball",
        n_samples=1000,
        intrinsic_dim=5,
        ambient_dim=10,
        noise=0.0,
        random_state=42,
    )

    print(
        f"Testing backend consistency on"
        f" {data.shape[0]}×{data.shape[1]} dataset"
        f" (true_dim={true_dim})"
    )

    # Test with reliable estimator
    estimator_class = skdim.id.TwoNN

    backend_results = {}

    for backend in available_backends:
        try:
            estimator = estimator_class(backend=backend, device="auto")
            estimator.fit(data)

            estimated_dim = estimator.dimension_
            backend_results[backend] = estimated_dim

            print(f"  {backend}: {estimated_dim:.3f}")

        except Exception as e:
            print(f"  {backend}: Failed ({e})")

    # Check consistency
    if len(backend_results) > 1:
        estimates = list(backend_results.values())
        mean_estimate = np.mean(estimates)
        std_estimate = np.std(estimates)
        max_diff = max(estimates) - min(estimates)

        print("\nConsistency analysis:")
        print(f"  Mean estimate: {mean_estimate:.3f}")
        print(f"  Standard deviation: {std_estimate:.3f}")
        print(f"  Max difference: {max_diff:.3f}")

        if max_diff < 0.5:
            print("  Assessment: Excellent consistency ✓")
        elif max_diff < 1.0:
            print("  Assessment: Good consistency ✓")
        elif max_diff < 2.0:
            print("  Assessment: Moderate consistency ⚠")
        else:
            print("  Assessment: Poor consistency ✗")


def comprehensive_accuracy_benchmark():
    """Run comprehensive accuracy benchmark."""
    print("\n=== Comprehensive Accuracy Benchmark ===")
    print()
    print("This may take several minutes...")

    try:
        results = run_accuracy_benchmark(
            output_dir="accuracy_results", quick=True  # Use quick mode for demo
        )

        print(f"\nAccuracy benchmark completed! {len(results)} tests run.")

        # Show summary
        successful = results[results["success"]]

        if len(successful) > 0:
            print("\nBest performers by mean relative error:")
            best_performers = (
                successful.groupby("estimator")["relative_error"]
                .mean()
                .sort_values()
                .head(5)
            )

            for estimator, error in best_performers.items():
                print(f"  {estimator}: {error:.1%}")

            # Overall statistics
            overall_success_rate = successful.shape[0] / len(results)
            mean_relative_error = successful["relative_error"].mean()

            print("\nOverall statistics:")
            print(f"  Success rate: {overall_success_rate:.1%}")
            print(f"  Mean relative error: {mean_relative_error:.1%}")

        return results

    except Exception as e:
        print(f"Comprehensive benchmark failed: {e}")
        return None


def main():
    """Run all accuracy validation examples."""
    print("=== skdim-gpu Accuracy Validation ===")
    print()

    # Check what's available
    from skdim_gpu.backends import list_available_backends

    available_backends = list_available_backends()
    print(f"Available backends for testing: {available_backends}")
    print()

    try:
        # Run validation tests
        basic_accuracy_test()

        noise_robustness_test()

        dimension_range_test()

        backend_consistency_test()

        # Optionally run comprehensive benchmark
        run_comprehensive = (
            input("\nRun comprehensive accuracy benchmark? (y/N): ").lower().strip()
            == "y"
        )

        if run_comprehensive:
            comprehensive_accuracy_benchmark()
        else:
            print("Skipping comprehensive benchmark (use 'y' to run)")

    except KeyboardInterrupt:
        print("\n\nValidation interrupted by user.")

    except Exception as e:
        print(f"\nValidation failed with error: {e}")
        import traceback

        traceback.print_exc()

    print("\n" + "=" * 60)
    print("Accuracy validation completed!")
    print("\nFor more detailed accuracy analysis, run:")
    print(
        "  python -c "
        '"from skdim_gpu.benchmarks import run_accuracy_benchmark;'
        ' run_accuracy_benchmark()"'
    )


if __name__ == "__main__":
    main()
