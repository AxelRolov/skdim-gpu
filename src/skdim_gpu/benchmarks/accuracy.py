"""
Accuracy benchmarking utilities for skdim-gpu.

Provides tools for measuring and comparing accuracy of intrinsic dimension
estimation across different estimators, backends, and datasets.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from ..datasets import generate_manifold_data
from ..id import MLE, DANCo, FisherS, MiND_ML, TwoNN
from ..utils.logging import get_logger

logger = get_logger(__name__)


@dataclass
class AccuracyResult:
    """Container for accuracy benchmark results."""

    estimator: str
    backend: str
    dataset_name: str
    true_dimension: float
    estimated_dimension: Optional[float]
    absolute_error: Optional[float]
    relative_error: Optional[float]
    success: bool
    error_message: Optional[str]


class AccuracyBenchmark:
    """
    Comprehensive accuracy benchmark for intrinsic dimension estimators.

    Evaluates estimator accuracy across different synthetic datasets
    with known ground truth dimensions.
    """

    def __init__(
        self,
        output_dir: str = "accuracy_results",
        save_results: bool = True,
        verbose: bool = True,
    ):
        """
        Initialize accuracy benchmark.

        Parameters
        ----------
        output_dir : str, default="accuracy_results"
            Directory to save results.
        save_results : bool, default=True
            Whether to save results to files.
        verbose : bool, default=True
            Whether to print progress information.
        """
        self.output_dir = Path(output_dir)
        self.save_results = save_results
        self.verbose = verbose

        if self.save_results:
            self.output_dir.mkdir(exist_ok=True)

        self.results: List[AccuracyResult] = []

    def run_single_accuracy_test(
        self,
        estimator_class: Any,
        backend: str,
        data: np.ndarray,
        true_dimension: float,
        dataset_name: str,
        **estimator_kwargs,
    ) -> AccuracyResult:
        """
        Run a single accuracy test.

        Parameters
        ----------
        estimator_class : class
            Estimator class to test.
        backend : str
            Backend to use.
        data : np.ndarray
            Input data.
        true_dimension : float
            Ground truth dimension.
        dataset_name : str
            Dataset identifier.
        **estimator_kwargs
            Additional estimator parameters.

        Returns
        -------
        AccuracyResult
            Accuracy test result.
        """
        estimator_name = estimator_class.__name__

        if self.verbose:
            logger.info(
                f"Testing {estimator_name}({backend}) on {dataset_name} "
                f"(true_dim={true_dimension})"
            )

        try:
            estimator = estimator_class(
                backend=backend, device="auto", **estimator_kwargs
            )
            estimator.fit(data)

            estimated_dim = estimator.dimension_

            if estimated_dim is not None:
                abs_error = abs(estimated_dim - true_dimension)
                rel_error = abs_error / true_dimension if true_dimension > 0 else np.inf

                result = AccuracyResult(
                    estimator=estimator_name,
                    backend=backend,
                    dataset_name=dataset_name,
                    true_dimension=true_dimension,
                    estimated_dimension=estimated_dim,
                    absolute_error=abs_error,
                    relative_error=rel_error,
                    success=True,
                    error_message=None,
                )

                if self.verbose:
                    logger.info(
                        f"✓ Estimated: {estimated_dim:.2f}, "
                        f"Error: {abs_error:.2f} ({rel_error:.1%})"
                    )
            else:
                result = AccuracyResult(
                    estimator=estimator_name,
                    backend=backend,
                    dataset_name=dataset_name,
                    true_dimension=true_dimension,
                    estimated_dimension=None,
                    absolute_error=None,
                    relative_error=None,
                    success=False,
                    error_message="Estimator returned None",
                )

                if self.verbose:
                    logger.warning("✗ Estimator returned None")

        except Exception as e:
            error_msg = str(e)

            result = AccuracyResult(
                estimator=estimator_name,
                backend=backend,
                dataset_name=dataset_name,
                true_dimension=true_dimension,
                estimated_dimension=None,
                absolute_error=None,
                relative_error=None,
                success=False,
                error_message=error_msg,
            )

            if self.verbose:
                logger.warning(f"✗ Failed: {error_msg}")

        return result

    def run_comprehensive_accuracy_benchmark(
        self,
        estimators: Optional[List] = None,
        backends: Optional[List[str]] = None,
        test_noise_robustness: bool = True,
        test_dimension_range: bool = True,
    ) -> pd.DataFrame:
        """
        Run comprehensive accuracy benchmark.

        Parameters
        ----------
        estimators : List, optional
            List of estimator classes to test.
        backends : List[str], optional
            List of backends to test.
        test_noise_robustness : bool, default=True
            Whether to test robustness to noise.
        test_dimension_range : bool, default=True
            Whether to test across different dimension ranges.

        Returns
        -------
        pd.DataFrame
            Accuracy benchmark results.
        """
        from ..backends import list_available_backends

        # Set defaults
        if estimators is None:
            estimators = [DANCo, TwoNN, MLE, MiND_ML, FisherS]

        if backends is None:
            backends = list_available_backends()

        # Generate test datasets
        test_datasets = self._generate_accuracy_test_datasets(
            test_noise_robustness=test_noise_robustness,
            test_dimension_range=test_dimension_range,
        )

        n_tests = len(estimators) * len(backends) * len(test_datasets)
        logger.info(
            f"Starting accuracy benchmark: "
            f"{len(estimators)} estimators x "
            f"{len(backends)} backends x "
            f"{len(test_datasets)} datasets = {n_tests} tests"
        )

        # Run all combinations
        for dataset_info in test_datasets:
            data = dataset_info["data"]
            true_dim = dataset_info["true_dimension"]
            dataset_name = dataset_info["name"]

            for estimator_class in estimators:
                for backend in backends:
                    result = self.run_single_accuracy_test(
                        estimator_class=estimator_class,
                        backend=backend,
                        data=data,
                        true_dimension=true_dim,
                        dataset_name=dataset_name,
                    )

                    self.results.append(result)

        # Convert to DataFrame
        df_results = pd.DataFrame(
            [
                {
                    "estimator": r.estimator,
                    "backend": r.backend,
                    "dataset": r.dataset_name,
                    "true_dimension": r.true_dimension,
                    "estimated_dimension": r.estimated_dimension,
                    "absolute_error": r.absolute_error,
                    "relative_error": r.relative_error,
                    "success": r.success,
                    "error_message": r.error_message,
                }
                for r in self.results
            ]
        )

        # Save results
        if self.save_results:
            timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
            filename = self.output_dir / f"accuracy_benchmark_{timestamp}.csv"
            df_results.to_csv(filename, index=False)
            logger.info(f"Saved results to {filename}")

        return df_results

    def _generate_accuracy_test_datasets(
        self, test_noise_robustness: bool = True, test_dimension_range: bool = True
    ) -> List[Dict]:
        """Generate datasets for accuracy testing."""
        datasets = []

        # Basic test cases
        basic_configs = [
            ("ball", 1000, 2, 4),
            ("ball", 1000, 5, 10),
            ("ball", 1000, 10, 20),
            ("sphere", 1000, 3, 6),
            ("sphere", 1000, 7, 14),
            ("cube", 1000, 4, 8),
            ("swiss_roll", 1000, None, None),  # Fixed 2D intrinsic dimension
        ]

        for manifold_type, n_samples, intrinsic_dim, ambient_dim in basic_configs:
            data, true_dim = generate_manifold_data(
                manifold_type=manifold_type,
                n_samples=n_samples,
                intrinsic_dim=intrinsic_dim,
                ambient_dim=ambient_dim,
                noise=0.0,
                random_state=42,
            )

            datasets.append(
                {
                    "data": data,
                    "true_dimension": true_dim,
                    "name": f"{manifold_type}_{n_samples}x{intrinsic_dim}d_clean",
                    "category": "basic",
                }
            )

        # Noise robustness tests
        if test_noise_robustness:
            noise_levels = [0.05, 0.1, 0.2]

            for noise in noise_levels:
                data, true_dim = generate_manifold_data(
                    manifold_type="ball",
                    n_samples=1000,
                    intrinsic_dim=5,
                    ambient_dim=10,
                    noise=noise,
                    random_state=42,
                )

                datasets.append(
                    {
                        "data": data,
                        "true_dimension": true_dim,
                        "name": f"ball_1000x5d_noise{noise}",
                        "category": "noise_robustness",
                    }
                )

        # Dimension range tests
        if test_dimension_range:
            dimensions = [1, 2, 3, 8, 15, 25]

            for dim in dimensions:
                if dim <= 25:  # Avoid very high dimensions for stability
                    ambient_dim = min(dim * 2, 50)

                    data, true_dim = generate_manifold_data(
                        manifold_type="ball",
                        n_samples=1000,
                        intrinsic_dim=dim,
                        ambient_dim=ambient_dim,
                        noise=0.0,
                        random_state=42,
                    )

                    datasets.append(
                        {
                            "data": data,
                            "true_dimension": true_dim,
                            "name": f"ball_1000x{dim}d_range_test",
                            "category": "dimension_range",
                        }
                    )

        return datasets

    def analyze_accuracy_results(self, df_results: pd.DataFrame) -> Dict[str, Any]:
        """
        Analyze accuracy benchmark results.

        Parameters
        ----------
        df_results : pd.DataFrame
            Accuracy benchmark results.

        Returns
        -------
        Dict[str, Any]
            Analysis results.
        """
        successful_results = df_results[df_results["success"]]

        if len(successful_results) == 0:
            logger.warning("No successful results to analyze")
            return {}

        analysis = {}

        # Success rates
        analysis["success_rates"] = df_results.groupby(["estimator", "backend"])[
            "success"
        ].mean()

        # Overall accuracy statistics
        accuracy_stats = (
            successful_results.groupby("estimator")
            .agg(
                {
                    "absolute_error": ["mean", "std", "median"],
                    "relative_error": ["mean", "std", "median"],
                }
            )
            .round(3)
        )
        analysis["accuracy_stats"] = accuracy_stats

        # Backend comparison
        backend_accuracy = (
            successful_results.groupby("backend")
            .agg({"absolute_error": ["mean", "std"], "relative_error": ["mean", "std"]})
            .round(3)
        )
        analysis["backend_accuracy"] = backend_accuracy

        # Best performers by metric
        analysis["best_absolute_error"] = successful_results.loc[
            successful_results.groupby("dataset")["absolute_error"].idxmin()
        ][["estimator", "backend", "dataset", "absolute_error"]]

        analysis["best_relative_error"] = successful_results.loc[
            successful_results.groupby("dataset")["relative_error"].idxmin()
        ][["estimator", "backend", "dataset", "relative_error"]]

        # Dimension-specific performance
        if "true_dimension" in successful_results.columns:
            dim_performance = (
                successful_results.groupby(["estimator", "true_dimension"])
                .agg({"relative_error": "mean"})
                .unstack(fill_value=np.nan)
            )
            analysis["dimension_performance"] = dim_performance

        return analysis


def run_accuracy_benchmark(
    output_dir: str = "accuracy_results", quick: bool = False
) -> pd.DataFrame:
    """
    Run a standard accuracy benchmark.

    Parameters
    ----------
    output_dir : str, default="accuracy_results"
        Output directory for results.
    quick : bool, default=False
        Whether to run a quick benchmark with fewer tests.

    Returns
    -------
    pd.DataFrame
        Accuracy benchmark results.
    """
    benchmark = AccuracyBenchmark(output_dir=output_dir, verbose=True)

    if quick:
        estimators = [DANCo, TwoNN, MLE, FisherS]
        test_noise = False
        test_range = False
    else:
        estimators = [DANCo, TwoNN, MLE, MiND_ML, FisherS]
        test_noise = True
        test_range = True

    results = benchmark.run_comprehensive_accuracy_benchmark(
        estimators=estimators,
        test_noise_robustness=test_noise,
        test_dimension_range=test_range,
    )

    # Analyze and print summary
    analysis = benchmark.analyze_accuracy_results(results)

    logger.info("=== ACCURACY BENCHMARK SUMMARY ===")

    if "accuracy_stats" in analysis:
        logger.info("Mean Relative Errors by Estimator:")
        rel_errors = analysis["accuracy_stats"]["relative_error"]["mean"].sort_values()
        for estimator, error in rel_errors.items():
            logger.info(f"  {estimator}: {error:.1%}")

    if "success_rates" in analysis:
        logger.info("Success Rates by Estimator:")
        success_rates = (
            analysis["success_rates"]
            .groupby("estimator")
            .mean()
            .sort_values(ascending=False)
        )
        for estimator, rate in success_rates.items():
            logger.info(f"  {estimator}: {rate:.1%}")

    return results


def generate_accuracy_report(
    results_df: pd.DataFrame, output_file: str = "accuracy_report.md"
) -> None:
    """
    Generate a markdown accuracy report.

    Parameters
    ----------
    results_df : pd.DataFrame
        Accuracy benchmark results.
    output_file : str, default="accuracy_report.md"
        Output file path.
    """
    successful_results = results_df[results_df["success"]]

    report = []
    report.append("# skdim-gpu Accuracy Benchmark Report")
    report.append("")
    report.append(f"Generated on: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append("")

    # Summary statistics
    report.append("## Summary")
    report.append("")
    report.append(f"- Total tests: {len(results_df)}")
    report.append(f"- Successful tests: {len(successful_results)}")
    report.append(f"- Success rate: {len(successful_results)/len(results_df)*100:.1f}%")
    report.append("")

    # Accuracy by estimator
    if len(successful_results) > 0:
        estimator_accuracy = (
            successful_results.groupby("estimator")
            .agg({"relative_error": ["mean", "std", "count"]})
            .round(3)
        )

        report.append("## Accuracy by Estimator")
        report.append("")
        report.append("| Estimator | Mean Rel. Error | Std Dev | Tests |")
        report.append("|-----------|-----------------|---------|-------|")

        for estimator, row in estimator_accuracy.iterrows():
            mean_err = row[("relative_error", "mean")]
            std_err = row[("relative_error", "std")]
            count = row[("relative_error", "count")]
            report.append(f"| {estimator} | {mean_err:.1%} | {std_err:.1%} | {count} |")

        report.append("")

        # Best performers
        if len(successful_results) > 1:
            best_overall = (
                successful_results.groupby("estimator")["relative_error"]
                .mean()
                .idxmin()
            )
            best_error = (
                successful_results.groupby("estimator")["relative_error"].mean().min()
            )

            report.append(
                f"**Best overall estimator:** {best_overall} "
                f"({best_error:.1%} mean relative error)"
            )
            report.append("")

    # Backend comparison
    if (
        "backend" in successful_results.columns
        and len(successful_results["backend"].unique()) > 1
    ):
        backend_accuracy = (
            successful_results.groupby("backend")["relative_error"]
            .agg(["mean", "std", "count"])
            .round(3)
        )

        report.append("## Accuracy by Backend")
        report.append("")
        report.append("| Backend | Mean Rel. Error | Std Dev | Tests |")
        report.append("|---------|-----------------|---------|-------|")

        for backend, row in backend_accuracy.iterrows():
            report.append(
                f"| {backend} | {row['mean']:.1%} | {row['std']:.1%} | {row['count']} |"
            )

        report.append("")

    # Write report
    with open(output_file, "w") as f:
        f.write("\n".join(report))

    logger.info(f"Generated accuracy report: {output_file}")
