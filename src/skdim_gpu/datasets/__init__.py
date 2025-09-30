"""
Dataset generation utilities for skdim-gpu.

Provides functions for generating synthetic datasets for testing
and benchmarking intrinsic dimension estimation algorithms.
"""

from .synthetic import (
    hyperBall,
    hyperSphere,
    hyperCube,
    swissRoll,
    generate_manifold_data,
    generate_benchmark_suite
)

__all__ = [
    "hyperBall",
    "hyperSphere", 
    "hyperCube",
    "swissRoll",
    "generate_manifold_data",
    "generate_benchmark_suite",
]
