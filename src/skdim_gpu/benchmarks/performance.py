"""
Performance benchmarking utilities for skdim-gpu.

Provides tools for measuring and comparing performance across different
backends, devices, and dataset sizes.
"""

import time
import psutil
import pandas as pd
import numpy as np
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
from pathlib import Path

from ..backends import get_backend, list_available_backends
from ..id import DANCo, TwoNN, MiND_ML, MLE, FisherS
from ..datasets import generate_benchmark_suite
from ..utils.logging import get_logger
from ..utils.memory import get_available_memory, get_gpu_memory, MemoryMonitor

logger = get_logger(__name__)


@dataclass
class BenchmarkResult:
    """Container for benchmark results."""
    estimator: str
    backend: str
    device: str
    dataset_name: str
    n_samples: int
    n_features: int
    intrinsic_dim: int
    duration: float
    memory_used: float
    estimated_dim: Optional[float]
    error: Optional[str]
    success: bool


class BenchmarkRunner:
    """
    Comprehensive benchmark runner for performance evaluation.
    
    Measures execution time, memory usage, and accuracy across different
    backends, estimators, and dataset configurations.
    """
    
    def __init__(
        self,
        output_dir: str = "benchmark_results",
        save_results: bool = True,
        verbose: bool = True
    ):
        """
        Initialize benchmark runner.
        
        Parameters
        ----------
        output_dir : str, default="benchmark_results"
            Directory to save benchmark results.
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
        
        self.results: List[BenchmarkResult] = []
    
    def run_single_benchmark(
        self,
        estimator_class: Any,
        backend: str,
        device: str,
        data: np.ndarray,
        dataset_info: Dict,
        **estimator_kwargs
    ) -> BenchmarkResult:
        """
        Run a single benchmark configuration.
        
        Parameters
        ----------
        estimator_class : class
            Estimator class to benchmark.
        backend : str
            Backend to use.
        device : str
            Device to use.
        data : np.ndarray
            Input data.
        dataset_info : Dict
            Dataset metadata.
        **estimator_kwargs
            Additional estimator parameters.
            
        Returns
        -------
        BenchmarkResult
            Benchmark result.
        """
        estimator_name = estimator_class.__name__
        dataset_name = dataset_info.get('name', 'unknown')
        n_samples, n_features = data.shape
        intrinsic_dim = dataset_info.get('intrinsic_dim', None)
        
        if self.verbose:
            logger.info(
                f"Running {estimator_name}({backend}, {device}) on {dataset_name}"
            )
        
        try:
            # Create estimator
            estimator = estimator_class(
                backend=backend, device=device, **estimator_kwargs
            )
            
            # Measure performance
            with MemoryMonitor(f"{estimator_name}_{backend}") as monitor:
                start_time = time.time()
                estimator.fit(data)
                end_time = time.time()
            
            duration = end_time - start_time
            memory_used = (monitor.peak_memory - monitor.start_memory) / 1e6  # MB
            estimated_dim = estimator.dimension_
            
            result = BenchmarkResult(
                estimator=estimator_name,
                backend=backend,
                device=device,
                dataset_name=dataset_name,
                n_samples=n_samples,
                n_features=n_features,
                intrinsic_dim=intrinsic_dim,
                duration=duration,
                memory_used=memory_used,
                estimated_dim=estimated_dim,
                error=None,
                success=True
            )
            
            if self.verbose:
                logger.info(
                    f"✓ Completed in {duration:.3f}s, "
                    f"memory: {memory_used:.1f}MB, "
                    f"estimated_dim: {estimated_dim:.2f}"
                )
            
        except Exception as e:
            error_msg = str(e)
            
            result = BenchmarkResult(
                estimator=estimator_name,
                backend=backend,
                device=device,
                dataset_name=dataset_name,
                n_samples=n_samples,
                n_features=n_features,
                intrinsic_dim=intrinsic_dim,
                duration=np.nan,
                memory_used=np.nan,
                estimated_dim=None,
                error=error_msg,
                success=False
            )
            
            if self.verbose:
                logger.warning(f"✗ Failed: {error_msg}")
        
        return result
    
    def run_comprehensive_benchmark(
        self,
        estimators: Optional[List] = None,
        backends: Optional[List[str]] = None,
        dataset_configs: Optional[List[Dict]] = None,
        max_samples: int = 50000,
        max_features: int = 256
    ) -> pd.DataFrame:
        """
        Run comprehensive performance benchmark.
        
        Parameters
        ----------
        estimators : List, optional
            List of estimator classes to test. If None, uses default set.
        backends : List[str], optional
            List of backends to test. If None, uses all available.
        dataset_configs : List[Dict], optional
            Dataset configurations. If None, generates default suite.
        max_samples : int, default=50000
            Maximum number of samples for datasets.
        max_features : int, default=256
            Maximum number of features for datasets.
            
        Returns
        -------
        pd.DataFrame
            Benchmark results as DataFrame.
        """
        # Set defaults
        if estimators is None:
            estimators = [DANCo, TwoNN, MLE, FisherS]  # Fast, reliable estimators
        
        if backends is None:
            backends = list_available_backends()
        
        if dataset_configs is None:
            # Generate benchmark suite
            benchmark_datasets = generate_benchmark_suite(
                sizes=[1000, 5000, 20000, 50000],
                dimensions=[5, 10, 20, 50],
                ambient_factors=[2.0, 4.0],
                noise_levels=[0.0, 0.1],
                random_state=42
            )
            
            # Filter by size limits
            dataset_configs = [
                d for d in benchmark_datasets
                if d['n_samples'] <= max_samples and d['ambient_dim'] <= max_features
            ]
        
        logger.info(
            f"Starting comprehensive benchmark: "
            f"{len(estimators)} estimators × {len(backends)} backends × "
            f"{len(dataset_configs)} datasets = {len(estimators) * len(backends) * len(dataset_configs)} tests"
        )
        
        # Run all combinations
        for dataset_config in dataset_configs:
            data = dataset_config['data']
            
            for estimator_class in estimators:
                for backend in backends:
                    # Determine device based on backend
                    if backend in {"cupy", "faiss"}:
                        devices = ["cuda"] if backend != "numpy" else ["cpu"]
                    else:
                        devices = ["auto"]
                    
                    for device in devices:
                        result = self.run_single_benchmark(
                            estimator_class=estimator_class,
                            backend=backend,
                            device=device,
                            data=data,
                            dataset_info=dataset_config
                        )
                        
                        self.results.append(result)
        
        # Convert to DataFrame
        df_results = pd.DataFrame([
            {
                'estimator': r.estimator,
                'backend': r.backend,
                'device': r.device,
                'dataset': r.dataset_name,
                'n_samples': r.n_samples,
                'n_features': r.n_features,
                'intrinsic_dim': r.intrinsic_dim,
                'duration': r.duration,
                'memory_mb': r.memory_used,
                'estimated_dim': r.estimated_dim,
                'success': r.success,
                'error': r.error
            }
            for r in self.results
        ])
        
        # Save results
        if self.save_results:
            timestamp = pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")
            filename = self.output_dir / f"performance_benchmark_{timestamp}.csv"
            df_results.to_csv(filename, index=False)
            logger.info(f"Saved results to {filename}")
        
        return df_results
    
    def analyze_results(self, df_results: pd.DataFrame) -> Dict[str, Any]:
        """
        Analyze benchmark results and compute summary statistics.
        
        Parameters
        ----------
        df_results : pd.DataFrame
            Benchmark results DataFrame.
            
        Returns
        -------
        Dict[str, Any]
            Analysis results.
        """
        successful_results = df_results[df_results['success']]
        
        if len(successful_results) == 0:
            logger.warning("No successful benchmark results to analyze")
            return {}
        
        analysis = {}
        
        # Success rates
        analysis['success_rates'] = df_results.groupby(['estimator', 'backend'])['success'].mean()
        
        # Performance by backend
        backend_performance = successful_results.groupby('backend').agg({
            'duration': ['mean', 'std', 'min', 'max'],
            'memory_mb': ['mean', 'std', 'min', 'max']
        }).round(3)
        analysis['backend_performance'] = backend_performance
        
        # Speedup analysis (relative to NumPy)
        if 'numpy' in successful_results['backend'].values:
            speedups = []
            
            for (estimator, dataset), group in successful_results.groupby(['estimator', 'dataset']):
                numpy_time = group[group['backend'] == 'numpy']['duration']
                
                if len(numpy_time) > 0:
                    numpy_baseline = numpy_time.iloc[0]
                    
                    for _, row in group.iterrows():
                        if row['backend'] != 'numpy':
                            speedup = numpy_baseline / row['duration']
                            speedups.append({
                                'estimator': estimator,
                                'dataset': dataset,
                                'backend': row['backend'],
                                'speedup': speedup
                            })
            
            if speedups:
                speedup_df = pd.DataFrame(speedups)
                analysis['speedups'] = speedup_df.groupby('backend')['speedup'].agg(['mean', 'std', 'min', 'max']).round(2)
        
        # Scaling analysis
        scaling_analysis = {}
        for backend in successful_results['backend'].unique():
            backend_data = successful_results[successful_results['backend'] == backend]
            
            if len(backend_data) > 5:  # Need enough points for correlation
                correlation = backend_data[['n_samples', 'duration']].corr().iloc[0, 1]
                scaling_analysis[backend] = correlation
        
        analysis['scaling_correlations'] = scaling_analysis
        
        return analysis


def run_performance_benchmark(
    output_dir: str = "benchmark_results",
    quick: bool = False
) -> pd.DataFrame:
    """
    Run a standard performance benchmark.
    
    Parameters
    ----------
    output_dir : str, default="benchmark_results"
        Output directory for results.
    quick : bool, default=False
        Whether to run a quick benchmark with smaller datasets.
        
    Returns
    -------
    pd.DataFrame
        Benchmark results.
    """
    runner = BenchmarkRunner(output_dir=output_dir, verbose=True)
    
    if quick:
        # Quick benchmark with smaller datasets
        sizes = [1000, 5000]
        dimensions = [5, 10]
        max_samples = 5000
        max_features = 50
    else:
        # Full benchmark
        sizes = [1000, 5000, 20000, 50000]
        dimensions = [5, 10, 20, 50]
        max_samples = 50000
        max_features = 256
    
    # Generate custom dataset suite
    benchmark_datasets = generate_benchmark_suite(
        sizes=sizes,
        dimensions=dimensions,
        ambient_factors=[2.0, 4.0],
        noise_levels=[0.0],  # Skip noise for performance testing
        random_state=42
    )
    
    results = runner.run_comprehensive_benchmark(
        dataset_configs=benchmark_datasets,
        max_samples=max_samples,
        max_features=max_features
    )
    
    # Analyze and print summary
    analysis = runner.analyze_results(results)
    
    logger.info("=== BENCHMARK SUMMARY ===")
    
    if 'backend_performance' in analysis:
        logger.info("Backend Performance (mean duration):")
        perf = analysis['backend_performance']['duration']['mean'].sort_values()
        for backend, time in perf.items():
            logger.info(f"  {backend}: {time:.3f}s")
    
    if 'speedups' in analysis:
        logger.info("Speedups vs NumPy (mean):")
        speedups = analysis['speedups']['mean'].sort_values(ascending=False)
        for backend, speedup in speedups.items():
            logger.info(f"  {backend}: {speedup:.1f}x")
    
    return results


def compare_backends(
    estimator_class: Any,
    data: np.ndarray,
    backends: Optional[List[str]] = None,
    n_runs: int = 3
) -> pd.DataFrame:
    """
    Compare performance of different backends on the same data.
    
    Parameters
    ----------
    estimator_class : class
        Estimator class to test.
    data : np.ndarray
        Input data.
    backends : List[str], optional
        Backends to compare. If None, uses all available.
    n_runs : int, default=3
        Number of runs for averaging.
        
    Returns
    -------
    pd.DataFrame
        Comparison results.
    """
    if backends is None:
        backends = list_available_backends()
    
    results = []
    
    for backend in backends:
        durations = []
        memory_usages = []
        
        for run in range(n_runs):
            try:
                estimator = estimator_class(backend=backend, device="auto")
                
                with MemoryMonitor() as monitor:
                    start_time = time.time()
                    estimator.fit(data)
                    end_time = time.time()
                
                duration = end_time - start_time
                memory_used = (monitor.peak_memory - monitor.start_memory) / 1e6
                
                durations.append(duration)
                memory_usages.append(memory_used)
                
            except Exception as e:
                logger.warning(f"Backend {backend} failed on run {run+1}: {e}")
        
        if durations:
            results.append({
                'backend': backend,
                'mean_duration': np.mean(durations),
                'std_duration': np.std(durations),
                'mean_memory_mb': np.mean(memory_usages),
                'n_successful_runs': len(durations)
            })
    
    df_results = pd.DataFrame(results)
    
    # Calculate speedups relative to slowest backend
    if len(df_results) > 1:
        slowest_time = df_results['mean_duration'].max()
        df_results['speedup'] = slowest_time / df_results['mean_duration']
    else:
        df_results['speedup'] = 1.0
    
    return df_results.sort_values('mean_duration')


def generate_performance_report(
    results_df: pd.DataFrame,
    output_file: str = "performance_report.md"
) -> None:
    """
    Generate a markdown performance report.
    
    Parameters
    ----------
    results_df : pd.DataFrame
        Benchmark results DataFrame.
    output_file : str, default="performance_report.md"
        Output file path.
    """
    successful_results = results_df[results_df['success']]
    
    report = []
    report.append("# skdim-gpu Performance Benchmark Report")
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
    
    # Backend performance
    if len(successful_results) > 0:
        backend_perf = successful_results.groupby('backend')['duration'].agg(['mean', 'std', 'count']).round(3)
        
        report.append("## Backend Performance")
        report.append("")
        report.append("| Backend | Mean Duration (s) | Std Dev (s) | Tests |")
        report.append("|---------|------------------|-------------|-------|")
        
        for backend, row in backend_perf.iterrows():
            report.append(f"| {backend} | {row['mean']:.3f} | {row['std']:.3f} | {row['count']} |")
        
        report.append("")
        
        # Speedup analysis
        if 'numpy' in backend_perf.index:
            numpy_baseline = backend_perf.loc['numpy', 'mean']
            
            report.append("## Speedup vs NumPy")
            report.append("")
            report.append("| Backend | Speedup |")
            report.append("|---------|---------|")
            
            for backend, row in backend_perf.iterrows():
                if backend != 'numpy':
                    speedup = numpy_baseline / row['mean']
                    report.append(f"| {backend} | {speedup:.1f}x |")
            
            report.append("")
    
    # Dataset scaling
    if 'n_samples' in successful_results.columns:
        report.append("## Scaling Analysis")
        report.append("")
        
        for backend in successful_results['backend'].unique():
            backend_data = successful_results[successful_results['backend'] == backend]
            
            if len(backend_data) > 5:
                correlation = backend_data[['n_samples', 'duration']].corr().iloc[0, 1]
                report.append(f"- {backend}: correlation(n_samples, duration) = {correlation:.3f}")
        
        report.append("")
    
    # Write report
    with open(output_file, 'w') as f:
        f.write('\n'.join(report))
    
    logger.info(f"Generated performance report: {output_file}")
