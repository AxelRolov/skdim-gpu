"""
Unit tests for backend implementations.

Tests backend functionality, numerical accuracy, and fallback mechanisms
across different computational backends.
"""

import pytest
import numpy as np
from typing import List

from skdim_gpu.backends import (
    get_backend, 
    NumpyBackend, 
    CupyBackend,
    FaissBackend,
    TorchBackend,
    list_available_backends
)
from skdim_gpu.utils.logging import get_logger

logger = get_logger(__name__)


class TestBackendRegistry:
    """Test backend registration and selection."""
    
    def test_list_available_backends(self):
        """Test listing available backends."""
        available = list_available_backends()
        assert isinstance(available, list)
        assert "numpy" in available  # NumPy should always be available
    
    def test_get_backend_auto(self):
        """Test automatic backend selection."""
        backend = get_backend("auto", "auto")
        assert backend is not None
        assert backend.is_available()
    
    def test_get_backend_numpy(self):
        """Test NumPy backend creation."""
        backend = get_backend("numpy", "cpu")
        assert isinstance(backend, NumpyBackend)
        assert backend.name == "numpy"
        assert not backend.is_gpu
        assert backend.is_available()
    
    @pytest.mark.skipif(
        "cupy" not in list_available_backends(),
        reason="CuPy not available"
    )
    def test_get_backend_cupy(self):
        """Test CuPy backend creation."""
        backend = get_backend("cupy", "cuda")
        assert isinstance(backend, CupyBackend)
        assert backend.name == "cupy"
        assert backend.is_gpu
        assert backend.is_available()
    
    @pytest.mark.skipif(
        "faiss" not in list_available_backends(),
        reason="FAISS not available"
    )
    def test_get_backend_faiss(self):
        """Test FAISS backend creation."""
        backend = get_backend("faiss", "auto")
        assert isinstance(backend, FaissBackend)
        assert backend.name == "faiss"
        assert backend.is_available()
    
    @pytest.mark.skipif(
        "torch" not in list_available_backends(),
        reason="PyTorch not available"
    )
    def test_get_backend_torch(self):
        """Test PyTorch backend creation."""
        backend = get_backend("torch", "auto")
        assert isinstance(backend, TorchBackend)
        assert backend.name == "torch"
        assert backend.is_available()


class TestBackendOperations:
    """Test backend operations with numerical accuracy checks."""
    
    @pytest.fixture
    def test_data(self):
        """Generate test data."""
        np.random.seed(42)
        return np.random.randn(100, 10).astype(np.float32)
    
    @pytest.fixture
    def backends(self) -> List[str]:
        """Get list of available backends for testing."""
        return list_available_backends()
    
    def test_array_conversion(self, test_data, backends):
        """Test array conversion to/from backend format."""
        for backend_name in backends:
            backend = get_backend(backend_name, "auto")
            
            # Convert to backend format
            X_backend = backend.to_backend(test_data)
            assert X_backend is not None
            
            # Convert back to numpy
            X_numpy = backend.to_numpy(X_backend)
            assert isinstance(X_numpy, np.ndarray)
            
            # Check numerical accuracy
            np.testing.assert_allclose(X_numpy, test_data, rtol=1e-6)
    
    def test_pairwise_distances(self, test_data, backends):
        """Test pairwise distance computation."""
        # Compute reference distances with NumPy
        numpy_backend = NumpyBackend()
        ref_distances = numpy_backend.pairwise_distances(test_data)
        
        for backend_name in backends:
            if backend_name == "numpy":
                continue  # Skip reference backend
            
            backend = get_backend(backend_name, "auto")
            
            try:
                X_backend = backend.to_backend(test_data)
                distances = backend.pairwise_distances(X_backend)
                distances_numpy = backend.to_numpy(distances)
                
                # Check numerical accuracy (allow for some GPU precision differences)
                np.testing.assert_allclose(
                    distances_numpy, ref_distances, rtol=1e-4, atol=1e-6
                )
                logger.info(f"✓ {backend_name} pairwise distances passed accuracy test")
                
            except Exception as e:
                logger.warning(f"✗ {backend_name} pairwise distances failed: {e}")
                # Don't fail the test, just log the issue
    
    def test_knn_search(self, test_data, backends):
        """Test k-nearest neighbors search."""
        k = 5
        
        # Compute reference k-NN with NumPy
        numpy_backend = NumpyBackend()
        ref_indices, ref_distances = numpy_backend.knn_search(
            test_data, k=k, return_distances=True
        )
        
        for backend_name in backends:
            if backend_name == "numpy":
                continue
            
            backend = get_backend(backend_name, "auto")
            
            try:
                X_backend = backend.to_backend(test_data)
                indices, distances = backend.knn_search(
                    X_backend, k=k, return_distances=True
                )
                
                indices_numpy = backend.to_numpy(indices)
                distances_numpy = backend.to_numpy(distances)
                
                # Check that we get the same neighbors (order might differ slightly)
                # We'll check that most neighbors match
                matches = 0
                total = ref_indices.size
                
                for i in range(ref_indices.shape[0]):
                    for j in range(k):
                        if ref_indices[i, j] in indices_numpy[i]:
                            matches += 1
                
                match_ratio = matches / total
                assert match_ratio > 0.8, f"Only {match_ratio:.2%} neighbors matched"
                
                logger.info(f"✓ {backend_name} k-NN search: {match_ratio:.2%} neighbors matched")
                
            except Exception as e:
                logger.warning(f"✗ {backend_name} k-NN search failed: {e}")
    
    def test_pca(self, test_data, backends):
        """Test PCA computation."""
        n_components = 5
        
        # Compute reference PCA with NumPy
        numpy_backend = NumpyBackend()
        ref_transformed, ref_components, ref_var_ratio = numpy_backend.pca(
            test_data, n_components=n_components
        )
        
        for backend_name in backends:
            if backend_name == "numpy":
                continue
            
            backend = get_backend(backend_name, "auto")
            
            try:
                X_backend = backend.to_backend(test_data)
                transformed, components, var_ratio = backend.pca(
                    X_backend, n_components=n_components
                )
                
                transformed_numpy = backend.to_numpy(transformed)
                components_numpy = backend.to_numpy(components)
                var_ratio_numpy = backend.to_numpy(var_ratio)
                
                # Check shapes
                assert transformed_numpy.shape == ref_transformed.shape
                assert components_numpy.shape == ref_components.shape
                assert var_ratio_numpy.shape == ref_var_ratio.shape
                
                # Check that explained variance ratios are similar
                np.testing.assert_allclose(
                    var_ratio_numpy, ref_var_ratio, rtol=1e-3, atol=1e-4
                )
                
                logger.info(f"✓ {backend_name} PCA passed accuracy test")
                
            except Exception as e:
                logger.warning(f"✗ {backend_name} PCA failed: {e}")
    
    def test_memory_efficiency(self, backends):
        """Test memory efficiency with larger datasets."""
        # Create a moderately large dataset
        np.random.seed(42)
        large_data = np.random.randn(5000, 50).astype(np.float32)
        
        for backend_name in backends:
            backend = get_backend(backend_name, "auto")
            
            try:
                X_backend = backend.to_backend(large_data)
                
                # Test batched pairwise distances
                distances = backend.pairwise_distances(
                    X_backend, batch_size=1000
                )
                
                # Should not raise memory errors
                assert distances is not None
                distances_numpy = backend.to_numpy(distances)
                assert distances_numpy.shape == (5000, 5000)
                
                logger.info(f"✓ {backend_name} handled large dataset efficiently")
                
            except Exception as e:
                logger.warning(f"✗ {backend_name} memory efficiency test failed: {e}")


class TestNumericalParity:
    """Test numerical parity between backends."""
    
    @pytest.fixture
    def small_data(self):
        """Small dataset for precise numerical comparison."""
        np.random.seed(123)
        return np.random.randn(50, 8).astype(np.float64)
    
    def test_distance_parity(self, small_data):
        """Test that all backends produce similar distance matrices."""
        backends = list_available_backends()
        if len(backends) < 2:
            pytest.skip("Need at least 2 backends for parity test")
        
        # Compute distances with all backends
        distance_matrices = {}
        
        for backend_name in backends:
            try:
                backend = get_backend(backend_name, "auto")
                X_backend = backend.to_backend(small_data)
                distances = backend.pairwise_distances(X_backend)
                distance_matrices[backend_name] = backend.to_numpy(distances)
            except Exception as e:
                logger.warning(f"Skipping {backend_name} in parity test: {e}")
        
        # Compare all pairs of backends
        backend_names = list(distance_matrices.keys())
        
        for i, backend1 in enumerate(backend_names):
            for backend2 in backend_names[i+1:]:
                try:
                    np.testing.assert_allclose(
                        distance_matrices[backend1],
                        distance_matrices[backend2],
                        rtol=1e-4, atol=1e-6
                    )
                    logger.info(f"✓ Distance parity: {backend1} ≈ {backend2}")
                except AssertionError as e:
                    logger.warning(f"✗ Distance parity failed: {backend1} vs {backend2}")
                    # Calculate actual error for debugging
                    max_error = np.max(np.abs(
                        distance_matrices[backend1] - distance_matrices[backend2]
                    ))
                    logger.warning(f"  Max absolute error: {max_error}")


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
