"""
Benchmarking utilities for skdim-gpu.

Provides comprehensive performance benchmarking and comparison tools
for evaluating GPU acceleration benefits and accuracy.
"""

from .accuracy import (
    AccuracyBenchmark,
    generate_accuracy_report,
    run_accuracy_benchmark,
)
from .performance import (
    BenchmarkRunner,
    compare_backends,
    generate_performance_report,
    run_performance_benchmark,
)
from .reference import compare_estimators, is_skdim_available, run_skdim_estimator

__all__ = [
    "BenchmarkRunner",
    "run_performance_benchmark",
    "compare_backends",
    "generate_performance_report",
    "AccuracyBenchmark",
    "run_accuracy_benchmark",
    "generate_accuracy_report",
    "is_skdim_available",
    "compare_estimators",
    "run_skdim_estimator",
]
