#!/usr/bin/env python
"""
Benchmark runner for skdim-gpu.

Loads a YAML config and runs selected benchmark suites (accuracy, performance,
reference comparison), saving results to a timestamped output directory.

Usage:
    python scripts/run_benchmarks.py                      # uses benchmark_config.yaml
    python scripts/run_benchmarks.py --config my.yaml     # custom config
    python scripts/run_benchmarks.py --quick \
        # small datasets, few estimators
    python scripts/run_benchmarks.py --only accuracy      # run only accuracy suite
    python scripts/run_benchmarks.py --only performance   # run only performance suite
"""

import argparse
import shutil
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml

import skdim_gpu.id as native_id
from skdim_gpu.backends import list_available_backends
from skdim_gpu.benchmarks import (
    AccuracyBenchmark,
    BenchmarkRunner,
    compare_estimators,
    generate_accuracy_report,
    generate_performance_report,
    is_skdim_available,
)
from skdim_gpu.datasets import generate_manifold_data

# ── Config helpers ──────────────────────────────────────────────────────────

DEFAULT_CONFIG_PATH = "benchmark_config.yaml"

QUICK_OVERRIDES = {
    "estimators": ["TwoNN", "MLE", "MADA"],
    "datasets": {
        "manifold_types": ["ball", "sphere"],
        "sample_sizes": [500],
        "intrinsic_dims": [3, 5],
        "ambient_factor": 2.0,
        "noise_levels": [0.0],
    },
    "performance": {"n_runs": 1, "max_samples": 5000, "max_features": 50},
}


def load_config(path: str) -> dict:
    with open(path) as f:
        return yaml.safe_load(f)


def apply_quick_overrides(cfg: dict) -> dict:
    cfg["estimators"] = QUICK_OVERRIDES["estimators"]
    cfg["datasets"] = QUICK_OVERRIDES["datasets"]
    cfg["performance"] = {
        **cfg.get("performance", {}),
        **QUICK_OVERRIDES["performance"],
    }
    return cfg


def apply_only_override(cfg: dict, suite: str) -> dict:
    for key in ("accuracy", "performance", "reference_comparison"):
        cfg.setdefault("run", {})[key] = key == suite
    return cfg


# ── Resolvers ───────────────────────────────────────────────────────────────


def resolve_estimators(names: list) -> list:
    classes = []
    for name in names:
        cls = getattr(native_id, name, None)
        if cls is None:
            print(f"WARNING: Unknown estimator '{name}', skipping")
            continue
        classes.append(cls)
    return classes


def resolve_backends(backends_cfg: list) -> list:
    if backends_cfg == ["auto"] or backends_cfg == "auto":
        return list_available_backends()
    return backends_cfg


# ── Dataset generation ──────────────────────────────────────────────────────


def generate_datasets(cfg: dict) -> list:
    ds_cfg = cfg["datasets"]
    manifold_types = ds_cfg.get("manifold_types", ["ball", "sphere"])
    sample_sizes = ds_cfg.get("sample_sizes", [1000])
    intrinsic_dims = ds_cfg.get("intrinsic_dims", [5])
    ambient_factor = ds_cfg.get("ambient_factor", 2.0)
    noise_levels = ds_cfg.get("noise_levels", [0.0])
    random_state = cfg.get("random_state", None)

    datasets = []
    for mt in manifold_types:
        for n in sample_sizes:
            for d in intrinsic_dims:
                for noise in noise_levels:
                    ambient_dim = (
                        int(d * ambient_factor) if mt != "swiss_roll" else None
                    )
                    data, true_dim = generate_manifold_data(
                        manifold_type=mt,
                        n_samples=n,
                        intrinsic_dim=d,
                        ambient_dim=ambient_dim,
                        noise=noise,
                        random_state=random_state,
                    )
                    name = f"{mt}_{n}x{d}d_noise{noise}"
                    datasets.append(
                        {
                            "data": data,
                            "true_dimension": true_dim,
                            "name": name,
                            "manifold_type": mt,
                            "n_samples": n,
                            "intrinsic_dim": d,
                            "ambient_dim": data.shape[1],
                            "noise_level": noise,
                        }
                    )
    return datasets


# ── Suite runners ───────────────────────────────────────────────────────────


def run_accuracy_suite(
    estimator_classes: list,
    backends: list,
    datasets: list,
    output_dir: Path,
    cfg: dict,
) -> pd.DataFrame:
    print("\n=== Running accuracy benchmark ===")
    bench = AccuracyBenchmark(
        output_dir=str(output_dir), save_results=False, verbose=True
    )

    results = []
    for ds in datasets:
        for est_cls in estimator_classes:
            for backend in backends:
                res = bench.run_single_accuracy_test(
                    estimator_class=est_cls,
                    backend=backend,
                    data=ds["data"],
                    true_dimension=ds["true_dimension"],
                    dataset_name=ds["name"],
                )
                results.append(asdict(res))

    df = pd.DataFrame(results)
    if df.empty:
        print("  No accuracy results produced.")
        return df

    # Save CSV
    if cfg.get("reports", {}).get("generate_csv", True):
        csv_path = output_dir / "accuracy_results.csv"
        df.to_csv(csv_path, index=False)
        print(f"  Saved {csv_path}")

    # Save markdown report
    if cfg.get("reports", {}).get("generate_markdown", True):
        # generate_accuracy_report expects specific column names
        report_df = df.rename(columns={"dataset_name": "dataset"})
        md_path = output_dir / "accuracy_report.md"
        generate_accuracy_report(report_df, output_file=str(md_path))
        print(f"  Saved {md_path}")

    return df


def run_performance_suite(
    estimator_classes: list,
    backends: list,
    datasets: list,
    output_dir: Path,
    cfg: dict,
) -> pd.DataFrame:
    print("\n=== Running performance benchmark ===")
    perf_cfg = cfg.get("performance", {})
    n_runs = perf_cfg.get("n_runs", 3)
    runner = BenchmarkRunner(
        output_dir=str(output_dir), save_results=False, verbose=True
    )

    results = []
    for ds in datasets:
        dataset_info = {
            "name": ds["name"],
            "intrinsic_dim": ds["intrinsic_dim"],
        }
        for est_cls in estimator_classes:
            for backend in backends:
                for run_idx in range(n_runs):
                    res = runner.run_single_benchmark(
                        estimator_class=est_cls,
                        backend=backend,
                        device="auto",
                        data=ds["data"],
                        dataset_info=dataset_info,
                    )
                    results.append(asdict(res))

    df = pd.DataFrame(results)
    if df.empty:
        print("  No performance results produced.")
        return df

    # Rename for report compatibility
    df = df.rename(columns={"dataset_name": "dataset", "memory_used": "memory_mb"})

    # Save CSV
    if cfg.get("reports", {}).get("generate_csv", True):
        csv_path = output_dir / "performance_results.csv"
        df.to_csv(csv_path, index=False)
        print(f"  Saved {csv_path}")

    # Save markdown report
    if cfg.get("reports", {}).get("generate_markdown", True):
        md_path = output_dir / "performance_report.md"
        generate_performance_report(df, output_file=str(md_path))
        print(f"  Saved {md_path}")

    return df


def run_reference_suite(
    estimator_names: list,
    datasets: list,
    output_dir: Path,
    cfg: dict,
) -> pd.DataFrame:
    print("\n=== Running reference comparison (native vs skdim) ===")
    if not is_skdim_available():
        print("  scikit-dimension not installed — skipping reference comparison.")
        return pd.DataFrame()

    rows = []
    for ds in datasets:
        comparison = compare_estimators(
            X=ds["data"],
            true_dim=ds["true_dimension"],
            estimator_names=estimator_names,
        )
        for est_name, entry in comparison.items():
            rows.append(
                {
                    "dataset": ds["name"],
                    "true_dimension": ds["true_dimension"],
                    "estimator": est_name,
                    "native": entry.get("native"),
                    "skdim": entry.get("skdim"),
                    "native_error": entry.get("native_error"),
                    "skdim_error": entry.get("skdim_error"),
                }
            )

    df = pd.DataFrame(rows)
    if df.empty:
        print("  No reference results produced.")
        return df

    # Save CSV
    if cfg.get("reports", {}).get("generate_csv", True):
        csv_path = output_dir / "reference_comparison.csv"
        df.to_csv(csv_path, index=False)
        print(f"  Saved {csv_path}")

    # Save markdown summary
    if cfg.get("reports", {}).get("generate_markdown", True):
        md_path = output_dir / "reference_report.md"
        _write_reference_report(df, str(md_path))
        print(f"  Saved {md_path}")

    return df


def _write_reference_report(df: pd.DataFrame, output_file: str) -> None:
    lines = [
        "# Native vs scikit-dimension Reference Comparison",
        "",
        f"Generated on: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
    ]

    valid = df.dropna(subset=["native", "skdim"])
    if valid.empty:
        lines.append("No side-by-side results available.")
    else:
        summary = (
            valid.groupby("estimator")
            .agg(
                native_mae=("native_error", "mean"),
                skdim_mae=("skdim_error", "mean"),
                count=("estimator", "size"),
            )
            .round(3)
        )

        lines.append("| Estimator | Native MAE | skdim MAE | Tests |")
        lines.append("|-----------|-----------|-----------|-------|")
        for est, row in summary.iterrows():
            native_mae = row["native_mae"]
            skdim_mae = row["skdim_mae"]
            count = int(row["count"])
            lines.append(f"| {est} | {native_mae:.3f} | {skdim_mae:.3f} | {count} |")
        lines.append("")

    with open(output_file, "w") as f:
        f.write("\n".join(lines))


# ── Summary printer ─────────────────────────────────────────────────────────


def print_summary(
    acc_df: pd.DataFrame | None,
    perf_df: pd.DataFrame | None,
    ref_df: pd.DataFrame | None,
) -> None:
    print("\n" + "=" * 60)
    print("BENCHMARK SUMMARY")
    print("=" * 60)

    if acc_df is not None and not acc_df.empty:
        successful = acc_df[acc_df["success"]]
        if not successful.empty:
            print("\nAccuracy (mean absolute error by estimator):")
            summary = (
                successful.groupby("estimator")["absolute_error"].mean().sort_values()
            )
            for est, err in summary.items():
                print(f"  {est:12s}  {err:.3f}")

    if perf_df is not None and not perf_df.empty:
        successful = perf_df[perf_df["success"]]
        if not successful.empty:
            print("\nPerformance (mean duration by estimator):")
            summary = successful.groupby("estimator")["duration"].mean().sort_values()
            for est, dur in summary.items():
                print(f"  {est:12s}  {dur:.3f}s")

    if ref_df is not None and not ref_df.empty:
        valid = ref_df.dropna(subset=["native", "skdim"])
        if not valid.empty:
            print("\nReference comparison (mean error: native vs skdim):")
            summary = (
                valid.groupby("estimator")
                .agg(
                    native=("native_error", "mean"),
                    skdim=("skdim_error", "mean"),
                )
                .round(3)
            )
            for est, row in summary.iterrows():
                print(
                    f"  {est:12s}  native={row['native']:.3f}  skdim={row['skdim']:.3f}"
                )

    print()


# ── Main ────────────────────────────────────────────────────────────────────


def main() -> None:
    parser = argparse.ArgumentParser(description="Run skdim-gpu benchmarks")
    parser.add_argument(
        "--config", default=DEFAULT_CONFIG_PATH, help="Path to YAML config file"
    )
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Override config for a quick run (small datasets, fewer estimators)",
    )
    parser.add_argument(
        "--only",
        choices=["accuracy", "performance", "reference_comparison"],
        help="Run only this benchmark suite",
    )
    args = parser.parse_args()

    # Load and adjust config
    cfg = load_config(args.config)
    if args.quick:
        cfg = apply_quick_overrides(cfg)
    if args.only:
        cfg = apply_only_override(cfg, args.only)

    # Resolve estimators and backends
    estimator_names = cfg.get("estimators", ["TwoNN", "MLE"])
    estimator_classes = resolve_estimators(estimator_names)
    if not estimator_classes:
        print("ERROR: No valid estimators found. Exiting.")
        sys.exit(1)

    backends = resolve_backends(cfg.get("backends", ["auto"]))
    print(f"Estimators: {[c.__name__ for c in estimator_classes]}")
    print(f"Backends:   {backends}")

    # Create timestamped output directory
    base_output = Path(cfg.get("output_dir", "benchmark_results"))
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = base_output / timestamp
    output_dir.mkdir(parents=True, exist_ok=True)

    # Copy config for reproducibility
    shutil.copy2(args.config, output_dir / "config.yaml")
    print(f"Output dir: {output_dir}")

    # Generate datasets
    print("\nGenerating datasets...")
    datasets = generate_datasets(cfg)
    print(f"  Generated {len(datasets)} datasets")

    # Run suites
    run_cfg = cfg.get("run", {})
    acc_df = perf_df = ref_df = None

    if run_cfg.get("accuracy", False):
        acc_df = run_accuracy_suite(
            estimator_classes, backends, datasets, output_dir, cfg
        )

    if run_cfg.get("performance", False):
        perf_df = run_performance_suite(
            estimator_classes, backends, datasets, output_dir, cfg
        )

    if run_cfg.get("reference_comparison", False):
        ref_df = run_reference_suite(estimator_names, datasets, output_dir, cfg)

    # Summary
    print_summary(acc_df, perf_df, ref_df)
    print(f"All results saved to: {output_dir}")


if __name__ == "__main__":
    main()
