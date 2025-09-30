#!/usr/bin/env python3
"""
CPU vs GPU Benchmark for skdim-gpu.

Compare performance between NumPy (CPU) and GPU backends
across different estimators and dataset sizes.
"""

import time
import numpy as np
import pandas as pd
import skdim_gpu as skdim
from skdim_gpu.backends import list_available_backends
from skdim_gpu.utils.logging import get_logger, set_log_level
from skdim_gpu.utils.memory import MemoryMonitor

# Set up logging
set_log_level("INFO")
logger = get_logger(__name__)


def run_single_benchmark(estimator_class, data, backend, device, true_dim):
    """Run a single benchmark with specified backend and device."""
    try:
        with MemoryMonitor(f"{estimator_class.__name__}_{backend}") as monitor:
            start_time = time.time()
            
            # Create estimator with specific backend
            estimator = estimator_class(backend=backend, device=device)
            estimator.fit(data)
            
            end_time = time.time()
        
        duration = end_time - start_time
        estimated_dim = estimator.dimension_
        error = abs(estimated_dim - true_dim)
        memory_mb = (monitor.peak_memory - monitor.start_memory) / 1e6
        
        return {
            'success': True,
            'duration': duration,
            'estimated_dim': estimated_dim,
            'error': error,
            'memory_mb': memory_mb,
            'backend_used': estimator._backend.__class__.__name__.replace('Backend', '').lower()
        }
        
    except Exception as e:
        logger.error(f"Benchmark failed: {e}")
        return {
            'success': False,
            'duration': None,
            'estimated_dim': None,
            'error': None,
            'memory_mb': None,
            'backend_used': None,
            'error_msg': str(e)
        }


def run_cpu_gpu_comparison():
    """Run comprehensive CPU vs GPU comparison."""
    print("🏁 CPU vs GPU Performance Benchmark")
    print("=" * 50)
    print()
    
    # Check available backends
    available_backends = list_available_backends()
    print(f"Available backends: {available_backends}")
    
    # Define test configurations
    test_configs = [
        # Dataset size, intrinsic dim, ambient dim, name
        (1000, 3, 6, "Small (1k×6)"),
        (2000, 5, 10, "Medium (2k×10)"),
        (5000, 5, 10, "Large (5k×10)"),
        (10000, 8, 16, "XLarge (10k×16)"),
    ]
    
    # Define estimators to test
    estimators = [
        ("TwoNN", skdim.id.TwoNN),
        ("DANCo", skdim.id.DANCo),
        ("FisherS", skdim.id.FisherS),
    ]
    
    # Define backend configurations
    backend_configs = [
        ("numpy", "cpu", "NumPy CPU"),
    ]
    
    # Add GPU backends if available
    if "cupy" in available_backends:
        backend_configs.append(("cupy", "cuda", "CuPy GPU"))
    if "torch" in available_backends:
        backend_configs.append(("torch", "cuda", "PyTorch GPU"))
    
    print(f"Testing {len(backend_configs)} backends:")
    for backend, device, name in backend_configs:
        print(f"  • {name}")
    print()
    
    # Run benchmarks
    results = []
    
    for size, intrinsic_dim, ambient_dim, size_name in test_configs:
        print(f"📊 Testing {size_name} dataset...")
        
        # Generate test data
        data = skdim.datasets.hyperBall(
            n=size, d=intrinsic_dim, ambient_dim=ambient_dim, random_state=42
        )
        
        for est_name, est_class in estimators:
            for backend, device, backend_name in backend_configs:
                print(f"  Running {est_name} on {backend_name}...", end=" ")
                
                result = run_single_benchmark(
                    est_class, data, backend, device, intrinsic_dim
                )
                
                # Store result
                result_record = {
                    'dataset_size': size,
                    'dataset_name': size_name,
                    'intrinsic_dim': intrinsic_dim,
                    'ambient_dim': ambient_dim,
                    'estimator': est_name,
                    'backend': backend,
                    'device': device,
                    'backend_name': backend_name,
                    **result
                }
                results.append(result_record)
                
                if result['success']:
                    print(f"✅ {result['duration']:.2f}s")
                else:
                    print("❌ Failed")
        
        print()
    
    return results


def analyze_results(results):
    """Analyze and display benchmark results."""
    df = pd.DataFrame(results)
    
    # Filter successful results
    successful = df[df['success'] == True].copy()
    
    if len(successful) == 0:
        print("❌ No successful benchmarks to analyze")
        return df
    
    print("📈 Performance Analysis")
    print("=" * 50)
    print()
    
    # Overall performance by backend
    print("1. Overall Performance by Backend:")
    backend_perf = successful.groupby('backend_name').agg({
        'duration': ['mean', 'std', 'count'],
        'error': 'mean',
        'memory_mb': 'mean'
    }).round(3)
    
    print(backend_perf)
    print()
    
    # Speed comparison table
    print("2. Detailed Speed Comparison:")
    print("Dataset      | Estimator | NumPy CPU | CuPy GPU | PyTorch GPU | Best GPU Speedup")
    print("-" * 85)
    
    for (dataset, estimator), group in successful.groupby(['dataset_name', 'estimator']):
        row_data = {}
        for _, row in group.iterrows():
            row_data[row['backend_name']] = row['duration']
        
        # Calculate speedups
        numpy_time = row_data.get('NumPy CPU', None)
        speedups = []
        
        row_str = f"{dataset:12s} | {estimator:9s} |"
        
        # NumPy time
        if numpy_time:
            row_str += f" {numpy_time:8.2f}s |"
        else:
            row_str += f" {'N/A':>8s} |"
        
        # GPU times and speedups
        for gpu_backend in ['CuPy GPU', 'PyTorch GPU']:
            gpu_time = row_data.get(gpu_backend, None)
            if gpu_time:
                row_str += f" {gpu_time:7.2f}s |"
                if numpy_time:
                    speedup = numpy_time / gpu_time
                    speedups.append(speedup)
            else:
                row_str += f" {'N/A':>7s} |"
        
        # Best speedup
        if speedups:
            best_speedup = max(speedups)
            row_str += f" {best_speedup:13.1f}x"
        else:
            row_str += f" {'N/A':>13s}"
        
        print(row_str)
    
    print()
    
    # Accuracy comparison
    print("3. Accuracy Comparison:")
    accuracy_comparison = successful.groupby(['estimator', 'backend_name'])['error'].mean().unstack(fill_value=np.nan)
    print(accuracy_comparison.round(3))
    print()
    
    # Memory usage comparison
    print("4. Memory Usage Comparison (MB):")
    memory_comparison = successful.groupby(['estimator', 'backend_name'])['memory_mb'].mean().unstack(fill_value=np.nan)
    print(memory_comparison.round(1))
    print()
    
    # Calculate overall speedups
    if 'NumPy CPU' in successful['backend_name'].values:
        numpy_mean = successful[successful['backend_name'] == 'NumPy CPU']['duration'].mean()
        
        print("5. Overall Average Speedups:")
        for backend in successful['backend_name'].unique():
            if backend != 'NumPy CPU':
                backend_mean = successful[successful['backend_name'] == backend]['duration'].mean()
                speedup = numpy_mean / backend_mean
                print(f"   {backend}: {speedup:.1f}x faster than NumPy")
        print()
    
    return df


def save_results(results, filename="cpu_gpu_benchmark_results.csv"):
    """Save results to CSV file."""
    df = pd.DataFrame(results)
    df.to_csv(filename, index=False)
    print(f"📁 Results saved to: {filename}")


def main():
    """Run the complete CPU vs GPU benchmark suite."""
    print("🚀 skdim-gpu: CPU vs GPU Performance Benchmark")
    print("=" * 60)
    print()
    
    try:
        # Run benchmarks
        results = run_cpu_gpu_comparison()
        
        # Analyze results
        df = analyze_results(results)
        
        # Save results
        save_results(results)
        
        # Summary
        successful_count = sum(1 for r in results if r['success'])
        total_count = len(results)
        success_rate = successful_count / total_count if total_count > 0 else 0
        
        print("🎯 Benchmark Summary:")
        print(f"   Total tests: {total_count}")
        print(f"   Successful: {successful_count}")
        print(f"   Success rate: {success_rate:.1%}")
        print()
        
        if successful_count > 0:
            print("✅ CPU vs GPU benchmark completed successfully!")
            print("🚀 Check the detailed results above for performance insights")
        else:
            print("❌ All benchmarks failed - check your GPU setup")
            
    except KeyboardInterrupt:
        print("\n\n⏹️  Benchmark interrupted by user.")
    except Exception as e:
        print(f"\n\n❌ Benchmark failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
