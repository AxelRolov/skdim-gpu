"""
Benchmarking utilities for skdim-gpu.

Provides comprehensive performance benchmarking and comparison tools
for evaluating GPU acceleration benefits and accuracy.
"""

from .performance import (
    BenchmarkRunner,
    run_performance_benchmark,
    compare_backends,
    generate_performance_report,
)
from .accuracy import (
    AccuracyBenchmark,
    run_accuracy_benchmark,
    generate_accuracy_report,
)
from .reference import (
    is_skdim_available,
    compare_estimators,
    run_skdim_estimator,
)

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
