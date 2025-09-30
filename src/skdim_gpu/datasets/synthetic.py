"""
Synthetic dataset generation for testing and benchmarking.

Provides functions to generate various types of synthetic datasets
with known intrinsic dimensions for validation and performance testing.
"""

import numpy as np
from typing import Tuple, List, Dict, Optional, Literal
from ..utils.logging import get_logger

logger = get_logger(__name__)

# Try to import skdim datasets for compatibility
try:
    import skdim.datasets
    SKDIM_DATASETS_AVAILABLE = True
except ImportError:
    logger.debug("skdim.datasets not available, using custom implementations")
    SKDIM_DATASETS_AVAILABLE = False


def hyperBall(
    n: int = 1000,
    d: int = 5,
    radius: float = 1.0,
    ambient_dim: Optional[int] = None,
    random_state: Optional[int] = None
) -> np.ndarray:
    """
    Generate points uniformly distributed in a d-dimensional hypersphere.
    
    Parameters
    ----------
    n : int, default=1000
        Number of points to generate.
    d : int, default=5
        Intrinsic dimension of the hypersphere.
    radius : float, default=1.0
        Radius of the hypersphere.
    ambient_dim : int, optional
        Ambient dimension. If None, equals d.
    random_state : int, optional
        Random seed for reproducibility.
        
    Returns
    -------
    np.ndarray
        Generated points of shape (n, ambient_dim).
    """
    if SKDIM_DATASETS_AVAILABLE:
        # Use skdim implementation if available
        return skdim.datasets.hyperBall(n=n, d=d, radius=radius, random_state=random_state)
    
    # Custom implementation
    if ambient_dim is None:
        ambient_dim = d
    
    if random_state is not None:
        np.random.seed(random_state)
    
    # Generate points on unit sphere
    points = np.random.randn(n, d)
    points = points / np.linalg.norm(points, axis=1, keepdims=True)
    
    # Scale by random radii to fill the ball
    radii = np.random.uniform(0, radius, (n, 1)) ** (1.0 / d)
    points = points * radii
    
    # Embed in higher dimensional space if needed
    if ambient_dim > d:
        embedded_points = np.zeros((n, ambient_dim))
        embedded_points[:, :d] = points
        return embedded_points
    
    return points


def hyperSphere(
    n: int = 1000,
    d: int = 5,
    ambient_dim: Optional[int] = None,
    random_state: Optional[int] = None
) -> np.ndarray:
    """
    Generate points uniformly distributed on a d-dimensional hypersphere surface.
    
    Parameters
    ----------
    n : int, default=1000
        Number of points to generate.
    d : int, default=5
        Intrinsic dimension of the hypersphere.
    ambient_dim : int, optional
        Ambient dimension. If None, equals d+1.
    random_state : int, optional
        Random seed for reproducibility.
        
    Returns
    -------
    np.ndarray
        Generated points of shape (n, ambient_dim).
    """
    if SKDIM_DATASETS_AVAILABLE:
        # Use skdim implementation if available (without radius parameter)
        return skdim.datasets.hyperSphere(n=n, d=d, random_state=random_state)
    
    # Custom implementation
    if ambient_dim is None:
        ambient_dim = d + 1
    
    if random_state is not None:
        np.random.seed(random_state)
    
    # Generate points on unit sphere surface
    points = np.random.randn(n, d + 1)
    points = points / np.linalg.norm(points, axis=1, keepdims=True)
    
    # Embed in higher dimensional space if needed
    if ambient_dim > d + 1:
        embedded_points = np.zeros((n, ambient_dim))
        embedded_points[:, :d+1] = points
        return embedded_points
    
    return points


def hyperCube(
    n: int = 1000,
    d: int = 5,
    ambient_dim: Optional[int] = None,
    random_state: Optional[int] = None
) -> np.ndarray:
    """
    Generate points uniformly distributed in a d-dimensional hypercube.
    
    Parameters
    ----------
    n : int, default=1000
        Number of points to generate.
    d : int, default=5
        Intrinsic dimension of the hypercube.
    ambient_dim : int, optional
        Ambient dimension. If None, equals d.
    random_state : int, optional
        Random seed for reproducibility.
        
    Returns
    -------
    np.ndarray
        Generated points of shape (n, ambient_dim).
    """
    if ambient_dim is None:
        ambient_dim = d
    
    if random_state is not None:
        np.random.seed(random_state)
    
    # Generate uniform points in [0,1]^d
    points = np.random.uniform(0, 1, (n, d))
    
    # Embed in higher dimensional space if needed
    if ambient_dim > d:
        embedded_points = np.zeros((n, ambient_dim))
        embedded_points[:, :d] = points
        return embedded_points
    
    return points


def swissRoll(
    n: int = 1000,
    noise: float = 0.1,
    random_state: Optional[int] = None
) -> np.ndarray:
    """
    Generate the classic Swiss Roll dataset.
    
    Parameters
    ----------
    n : int, default=1000
        Number of points to generate.
    noise : float, default=0.1
        Amount of noise to add.
    random_state : int, optional
        Random seed for reproducibility.
        
    Returns
    -------
    np.ndarray
        Generated points of shape (n, 3).
    """
    if random_state is not None:
        np.random.seed(random_state)
    
    # Generate parameters
    t = 1.5 * np.pi * (1 + 2 * np.random.uniform(0, 1, n))
    y = 21 * np.random.uniform(0, 1, n)
    
    # Create Swiss roll
    x = t * np.cos(t)
    z = t * np.sin(t)
    
    # Add noise
    if noise > 0:
        x += noise * np.random.randn(n)
        y += noise * np.random.randn(n)
        z += noise * np.random.randn(n)
    
    return np.column_stack([x, y, z])


def generate_manifold_data(
    manifold_type: Literal["ball", "sphere", "cube", "swiss_roll"],
    n_samples: int = 1000,
    intrinsic_dim: int = 5,
    ambient_dim: Optional[int] = None,
    noise: float = 0.0,
    random_state: Optional[int] = None
) -> Tuple[np.ndarray, int]:
    """
    Generate synthetic manifold data of specified type.
    
    Parameters
    ----------
    manifold_type : str
        Type of manifold ("ball", "sphere", "cube", "swiss_roll").
    n_samples : int, default=1000
        Number of samples to generate.
    intrinsic_dim : int, default=5
        Intrinsic dimension of the manifold.
    ambient_dim : int, optional
        Ambient dimension. If None, uses appropriate default.
    noise : float, default=0.0
        Amount of noise to add.
    random_state : int, optional
        Random seed for reproducibility.
        
    Returns
    -------
    Tuple[np.ndarray, int]
        (data, true_intrinsic_dimension)
    """
    if random_state is not None:
        np.random.seed(random_state)
    
    if manifold_type == "ball":
        data = hyperBall(
            n=n_samples, d=intrinsic_dim, 
            ambient_dim=ambient_dim, random_state=random_state
        )
        true_dim = intrinsic_dim
        
    elif manifold_type == "sphere":
        data = hyperSphere(
            n=n_samples, d=intrinsic_dim,
            ambient_dim=ambient_dim, random_state=random_state
        )
        true_dim = intrinsic_dim
        
    elif manifold_type == "cube":
        data = hyperCube(
            n=n_samples, d=intrinsic_dim,
            ambient_dim=ambient_dim, random_state=random_state
        )
        true_dim = intrinsic_dim
        
    elif manifold_type == "swiss_roll":
        data = swissRoll(n=n_samples, noise=noise, random_state=random_state)
        true_dim = 2  # Swiss roll has intrinsic dimension 2
        
    else:
        raise ValueError(f"Unknown manifold type: {manifold_type}")
    
    # Add noise if specified
    if noise > 0 and manifold_type != "swiss_roll":  # Swiss roll handles noise internally
        data += noise * np.random.randn(*data.shape)
    
    return data, true_dim


def generate_benchmark_suite(
    sizes: List[int] = [1000, 10000, 50000],
    dimensions: List[int] = [2, 5, 10, 20],
    ambient_factors: List[float] = [2.0, 4.0],
    noise_levels: List[float] = [0.0, 0.1],
    random_state: Optional[int] = None
) -> List[Dict]:
    """
    Generate a comprehensive benchmark suite for testing.
    
    Parameters
    ----------
    sizes : List[int], default=[1000, 10000, 50000]
        Sample sizes to test.
    dimensions : List[int], default=[2, 5, 10, 20]
        Intrinsic dimensions to test.
    ambient_factors : List[float], default=[2.0, 4.0]
        Factors for ambient dimension (ambient_dim = factor * intrinsic_dim).
    noise_levels : List[float], default=[0.0, 0.1]
        Noise levels to test.
    random_state : int, optional
        Random seed for reproducibility.
        
    Returns
    -------
    List[Dict]
        List of benchmark datasets with metadata.
    """
    benchmark_suite = []
    
    manifold_types = ["ball", "sphere", "cube"]
    
    for size in sizes:
        for dim in dimensions:
            for ambient_factor in ambient_factors:
                ambient_dim = int(dim * ambient_factor)
                
                for noise in noise_levels:
                    for manifold_type in manifold_types:
                        # Skip very large high-dimensional datasets
                        if size > 10000 and dim > 10:
                            continue
                        
                        data, true_dim = generate_manifold_data(
                            manifold_type=manifold_type,
                            n_samples=size,
                            intrinsic_dim=dim,
                            ambient_dim=ambient_dim,
                            noise=noise,
                            random_state=random_state
                        )
                        
                        benchmark_suite.append({
                            'data': data,
                            'true_dimension': true_dim,
                            'manifold_type': manifold_type,
                            'n_samples': size,
                            'intrinsic_dim': dim,
                            'ambient_dim': ambient_dim,
                            'noise_level': noise,
                            'name': f"{manifold_type}_{size}x{dim}d_amb{ambient_dim}_noise{noise}"
                        })
    
    # Add Swiss roll datasets
    for size in sizes:
        for noise in noise_levels:
            if size <= 50000:  # Swiss roll can be memory intensive
                data, true_dim = generate_manifold_data(
                    manifold_type="swiss_roll",
                    n_samples=size,
                    noise=noise,
                    random_state=random_state
                )
                
                benchmark_suite.append({
                    'data': data,
                    'true_dimension': true_dim,
                    'manifold_type': 'swiss_roll',
                    'n_samples': size,
                    'intrinsic_dim': 2,
                    'ambient_dim': 3,
                    'noise_level': noise,
                    'name': f"swiss_roll_{size}x2d_amb3_noise{noise}"
                })
    
    logger.info(f"Generated benchmark suite with {len(benchmark_suite)} datasets")
    return benchmark_suite
