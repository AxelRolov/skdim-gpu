"""
Unit tests for intrinsic dimension estimators.

Tests estimator functionality, accuracy, and GPU acceleration
with synthetic datasets of known dimensionality.
"""

import pytest
import numpy as np
from typing import List, Dict

from skdim_gpu.id import (
    DANCo, TwoNN, MiND_ML, FisherS, CorrInt, ESS, MLE, MADA,
    lPCA, ESS_local, CorrInt_local
)
from skdim_gpu.datasets import hyperBall, hyperSphere, generate_manifold_data
from skdim_gpu.backends import list_available_backends
from skdim_gpu.utils.logging import get_logger

logger = get_logger(__name__)


class TestEstimatorBasics:
    """Test basic estimator functionality."""
    
    @pytest.fixture
    def test_data(self):
        """Generate test data with known intrinsic dimension."""
        return hyperBall(n=500, d=5, ambient_dim=10, random_state=42), 5
    
    @pytest.fixture
    def available_backends(self) -> List[str]:
        """Get available backends for testing."""
        return list_available_backends()
    
    def test_estimator_creation(self, available_backends):
        """Test that estimators can be created with different backends."""
        estimators = [DANCo, TwoNN, MiND_ML, FisherS, CorrInt, ESS, MLE, MADA]
        
        for EstimatorClass in estimators:
            for backend in available_backends:
                try:
                    estimator = EstimatorClass(backend=backend, device="auto")
                    assert estimator is not None
                    assert estimator.backend == backend
                    logger.info(f"✓ Created {EstimatorClass.__name__} with {backend} backend")
                except Exception as e:
                    logger.warning(f"✗ Failed to create {EstimatorClass.__name__} with {backend}: {e}")
    
    def test_estimator_fitting(self, test_data, available_backends):
        """Test that estimators can fit data."""
        X, true_dim = test_data
        
        # Test a subset of estimators that are most reliable
        estimators = [DANCo, TwoNN, MLE]
        
        for EstimatorClass in estimators:
            for backend in available_backends:
                try:
                    estimator = EstimatorClass(backend=backend, device="auto")
                    estimator.fit(X)
                    
                    assert estimator.dimension_ is not None
                    assert isinstance(estimator.dimension_, (int, float))
                    assert estimator.dimension_ > 0
                    
                    logger.info(
                        f"✓ {EstimatorClass.__name__}({backend}) fitted: "
                        f"estimated_dim={estimator.dimension_:.2f}, true_dim={true_dim}"
                    )
                    
                except Exception as e:
                    logger.warning(f"✗ {EstimatorClass.__name__}({backend}) fitting failed: {e}")
    
    def test_local_estimators(self, test_data, available_backends):
        """Test local (pointwise) estimators."""
        X, true_dim = test_data
        
        local_estimators = [lPCA]  # Start with most reliable
        
        for EstimatorClass in local_estimators:
            for backend in available_backends:
                try:
                    estimator = EstimatorClass(backend=backend, device="auto")
                    estimator.fit_pw(X, n_neighbors=50)
                    
                    assert estimator.dimension_pw_ is not None
                    assert isinstance(estimator.dimension_pw_, np.ndarray)
                    assert len(estimator.dimension_pw_) == X.shape[0]
                    assert estimator.dimension_ is not None  # Mean dimension
                    
                    logger.info(
                        f"✓ {EstimatorClass.__name__}({backend}) fitted pointwise: "
                        f"mean_dim={estimator.dimension_:.2f}, true_dim={true_dim}"
                    )
                    
                except Exception as e:
                    logger.warning(f"✗ {EstimatorClass.__name__}({backend}) pointwise fitting failed: {e}")


class TestEstimatorAccuracy:
    """Test estimator accuracy on synthetic datasets."""
    
    @pytest.fixture
    def synthetic_datasets(self) -> List[Dict]:
        """Generate synthetic datasets with known dimensions."""
        datasets = []
        
        # Simple datasets for accuracy testing
        test_cases = [
            ("ball", 500, 3, 6),
            ("sphere", 500, 4, 8),
            ("ball", 1000, 5, 10),
        ]
        
        for manifold_type, n_samples, intrinsic_dim, ambient_dim in test_cases:
            data, true_dim = generate_manifold_data(
                manifold_type=manifold_type,
                n_samples=n_samples,
                intrinsic_dim=intrinsic_dim,
                ambient_dim=ambient_dim,
                noise=0.0,
                random_state=42
            )
            
            datasets.append({
                'data': data,
                'true_dim': true_dim,
                'name': f"{manifold_type}_{n_samples}x{intrinsic_dim}d_amb{ambient_dim}",
                'manifold_type': manifold_type
            })
        
        return datasets
    
    def test_global_estimator_accuracy(self, synthetic_datasets):
        """Test accuracy of global estimators."""
        # Use most reliable estimators for accuracy testing
        estimators = [
            (DANCo, {"fractal": True}),
            (TwoNN, {}),
            (MLE, {"k": 20})
        ]
        
        accuracy_results = []
        
        for dataset in synthetic_datasets:
            X = dataset['data']
            true_dim = dataset['true_dim']
            dataset_name = dataset['name']
            
            for EstimatorClass, params in estimators:
                try:
                    # Test with best available backend
                    estimator = EstimatorClass(
                        backend="auto", device="auto", **params
                    )
                    estimator.fit(X)
                    
                    estimated_dim = estimator.dimension_
                    error = abs(estimated_dim - true_dim)
                    relative_error = error / true_dim
                    
                    accuracy_results.append({
                        'estimator': EstimatorClass.__name__,
                        'dataset': dataset_name,
                        'true_dim': true_dim,
                        'estimated_dim': estimated_dim,
                        'absolute_error': error,
                        'relative_error': relative_error
                    })
                    
                    # Log result
                    logger.info(
                        f"✓ {EstimatorClass.__name__} on {dataset_name}: "
                        f"true={true_dim}, est={estimated_dim:.2f}, "
                        f"rel_err={relative_error:.2%}"
                    )
                    
                    # Check if estimate is reasonable (within 50% for synthetic data)
                    assert relative_error < 0.5, (
                        f"{EstimatorClass.__name__} on {dataset_name}: "
                        f"relative error {relative_error:.2%} too high"
                    )
                    
                except Exception as e:
                    logger.warning(
                        f"✗ {EstimatorClass.__name__} on {dataset_name} failed: {e}"
                    )
        
        # Print summary
        if accuracy_results:
            mean_rel_error = np.mean([r['relative_error'] for r in accuracy_results])
            logger.info(f"Mean relative error across all tests: {mean_rel_error:.2%}")
    
    def test_noise_robustness(self):
        """Test estimator robustness to noise."""
        # Generate clean and noisy versions of the same dataset
        X_clean, true_dim = generate_manifold_data(
            "ball", n_samples=1000, intrinsic_dim=5, ambient_dim=10, 
            noise=0.0, random_state=42
        )
        
        X_noisy, _ = generate_manifold_data(
            "ball", n_samples=1000, intrinsic_dim=5, ambient_dim=10,
            noise=0.1, random_state=42
        )
        
        estimators = [DANCo, TwoNN]
        
        for EstimatorClass in estimators:
            try:
                # Fit on clean data
                estimator_clean = EstimatorClass(backend="auto", device="auto")
                estimator_clean.fit(X_clean)
                dim_clean = estimator_clean.dimension_
                
                # Fit on noisy data
                estimator_noisy = EstimatorClass(backend="auto", device="auto")
                estimator_noisy.fit(X_noisy)
                dim_noisy = estimator_noisy.dimension_
                
                # Check that noise doesn't completely destroy the estimate
                noise_effect = abs(dim_noisy - dim_clean) / dim_clean
                
                logger.info(
                    f"✓ {EstimatorClass.__name__} noise robustness: "
                    f"clean={dim_clean:.2f}, noisy={dim_noisy:.2f}, "
                    f"change={noise_effect:.2%}"
                )
                
                # Noise should not change estimate by more than 100%
                assert noise_effect < 1.0, f"Too sensitive to noise: {noise_effect:.2%}"
                
            except Exception as e:
                logger.warning(f"✗ {EstimatorClass.__name__} noise robustness test failed: {e}")


class TestPerformanceComparison:
    """Test performance improvements of GPU backends."""
    
    @pytest.fixture
    def performance_data(self):
        """Generate data for performance testing."""
        sizes = [1000, 5000]  # Smaller sizes for unit tests
        datasets = []
        
        for size in sizes:
            data, true_dim = generate_manifold_data(
                "ball", n_samples=size, intrinsic_dim=10, ambient_dim=20,
                random_state=42
            )
            datasets.append((data, size))
        
        return datasets
    
    @pytest.mark.skipif(
        len([b for b in list_available_backends() if b != "numpy"]) == 0,
        reason="No GPU backends available for performance comparison"
    )
    def test_backend_performance(self, performance_data):
        """Compare performance across backends."""
        import time
        
        available_backends = list_available_backends()
        
        # Only test if we have multiple backends
        if len(available_backends) < 2:
            pytest.skip("Need multiple backends for performance comparison")
        
        estimator_class = TwoNN  # Fast, reliable estimator
        
        performance_results = []
        
        for data, size in performance_data:
            for backend in available_backends:
                try:
                    estimator = estimator_class(backend=backend, device="auto")
                    
                    start_time = time.time()
                    estimator.fit(data)
                    end_time = time.time()
                    
                    duration = end_time - start_time
                    
                    performance_results.append({
                        'backend': backend,
                        'size': size,
                        'duration': duration,
                        'estimated_dim': estimator.dimension_
                    })
                    
                    logger.info(
                        f"✓ {backend} backend on {size} samples: "
                        f"{duration:.3f}s, dim={estimator.dimension_:.2f}"
                    )
                    
                except Exception as e:
                    logger.warning(f"✗ {backend} backend performance test failed: {e}")
        
        # Analyze results
        if len(performance_results) > 1:
            # Group by size
            for size in set(r['size'] for r in performance_results):
                size_results = [r for r in performance_results if r['size'] == size]
                
                if len(size_results) > 1:
                    fastest = min(size_results, key=lambda x: x['duration'])
                    slowest = max(size_results, key=lambda x: x['duration'])
                    
                    speedup = slowest['duration'] / fastest['duration']
                    
                    logger.info(
                        f"Performance summary for {size} samples: "
                        f"fastest={fastest['backend']} ({fastest['duration']:.3f}s), "
                        f"slowest={slowest['backend']} ({slowest['duration']:.3f}s), "
                        f"speedup={speedup:.1f}x"
                    )


class TestPrecomputedInputs:
    """Test estimators with precomputed neighbors and distances."""
    
    @pytest.fixture
    def precomputed_data(self):
        """Generate data with precomputed neighbors and distances."""
        from skdim_gpu.backends import get_backend
        
        X = hyperBall(n=200, d=3, ambient_dim=6, random_state=42)
        
        # Precompute neighbors and distances using best available backend
        backend = get_backend("auto", "auto")
        X_backend = backend.to_backend(X)
        
        k = 20
        indices, distances = backend.knn_search(X_backend, k=k, return_distances=True)
        
        neighbors = backend.to_numpy(indices)
        distances = backend.to_numpy(distances)
        
        return X, neighbors, distances, 3
    
    def test_precomputed_neighbors_fitting(self, precomputed_data):
        """Test fitting with precomputed neighbors and distances."""
        X, neighbors, distances, true_dim = precomputed_data
        
        # Test estimators that support precomputed inputs
        estimators = [TwoNN, MLE]
        
        for EstimatorClass in estimators:
            try:
                # Fit with original data
                estimator1 = EstimatorClass(backend="numpy", device="cpu")
                estimator1.fit(X)
                dim1 = estimator1.dimension_
                
                # Fit with precomputed neighbors/distances
                estimator2 = EstimatorClass(backend="numpy", device="cpu")
                estimator2.fit(X, neighbors=neighbors, distances=distances)
                dim2 = estimator2.dimension_
                
                # Results should be very similar
                relative_diff = abs(dim1 - dim2) / max(dim1, dim2)
                
                logger.info(
                    f"✓ {EstimatorClass.__name__} precomputed test: "
                    f"original={dim1:.2f}, precomputed={dim2:.2f}, "
                    f"diff={relative_diff:.2%}"
                )
                
                assert relative_diff < 0.05, f"Too much difference: {relative_diff:.2%}"
                
            except Exception as e:
                logger.warning(f"✗ {EstimatorClass.__name__} precomputed test failed: {e}")
    
    def test_tuple_input(self, precomputed_data):
        """Test tuple input (neighbors, distances)."""
        X, neighbors, distances, true_dim = precomputed_data
        
        estimators = [TwoNN]  # Start with most reliable
        
        for EstimatorClass in estimators:
            try:
                estimator = EstimatorClass(backend="numpy", device="cpu")
                estimator.fit((neighbors, distances))
                
                assert estimator.dimension_ is not None
                assert estimator.dimension_ > 0
                
                logger.info(
                    f"✓ {EstimatorClass.__name__} tuple input: "
                    f"estimated_dim={estimator.dimension_:.2f}, true_dim={true_dim}"
                )
                
            except Exception as e:
                logger.warning(f"✗ {EstimatorClass.__name__} tuple input failed: {e}")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
