"""
Dataset generation utilities for skdim-gpu.

Provides functions for generating synthetic datasets for testing
and benchmarking intrinsic dimension estimation algorithms.
"""

from .synthetic import (
    generate_benchmark_suite,
    generate_manifold_data,
    hyperBall,
    hyperCube,
    hyperSphere,
    swissRoll,
)

__all__ = [
    "hyperBall",
    "hyperSphere",
    "hyperCube",
    "swissRoll",
    "generate_manifold_data",
    "generate_benchmark_suite",
]
