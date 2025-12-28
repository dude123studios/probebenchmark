"""Run all benchmark components sequentially."""
import argparse
import subprocess
import sys
from pathlib import Path


def run_benchmark(script_name, args_dict):
    """Run a benchmark script with given arguments."""
    script_path = Path(__file__).parent / script_name
    
    cmd = ["python", str(script_path)]
    for key, value in args_dict.items():
        if value is not None:
            cmd.extend([f"--{key}", str(value)])
    
    print(f"\n{'='*70}")
    print(f"Running: {script_name}")
    print(f"{'='*70}")
    result = subprocess.run(cmd, cwd=Path(__file__).parent.parent)
    
    if result.returncode != 0:
        print(f"\n❌ Error running {script_name}")
        sys.exit(1)
    else:
        print(f"✅ Completed {script_name}\n")


def main():
    parser = argparse.ArgumentParser(description="Run all benchmark components")
    
    # Method selection
    parser.add_argument("--method", type=str, required=True, choices=["probe", "verbal"],
                        help="Confidence estimation method: 'probe' or 'verbal'")
    
    # Common arguments
    parser.add_argument("--model_id", type=str, required=True, help="Model identifier")
    parser.add_argument("--cache_dir", type=str, required=True, help="Cache directory")
    parser.add_argument("--output_dir", type=str, default="results", help="Output directory")
    parser.add_argument("--data_dir", type=str, default="benchmark_data",
                        help="Directory with pre-generated data from Phase 1")
    
    # Probe-specific arguments
    parser.add_argument("--probe_checkpoint", type=str, default=None,
                        help="Path to probe checkpoint (required for probe method)")
    parser.add_argument("--input_size", type=int, default=None,
                        help="Input dimension (required for probe method)")
    parser.add_argument("--select_layer", type=int, default=31,
                        help="Layer index (for probe method, must match training)")
    parser.add_argument("--mode", type=str, default="average", choices=["average", "last"],
                        help="Hidden state aggregation mode (for probe method)")
    parser.add_argument("--confidence_id", type=str, default="frequency",
                        help="Confidence ID (for probe method)")
    
    # Sample sizes
    parser.add_argument("--n_samples_local", type=int, default=500,
                        help="Number of samples for local continuity")
    parser.add_argument("--n_samples_counterfactual", type=int, default=500,
                        help="Number of samples for counterfactual sensitivity")
    parser.add_argument("--n_samples_monotonicity", type=int, default=200,
                        help="Number of samples for monotonicity")
    parser.add_argument("--n_pairs_ranking", type=int, default=200,
                        help="Number of pairs for pairwise ranking")
    parser.add_argument("--n_samples_logical", type=int, default=50,
                        help="Number of samples for logical composition")
    parser.add_argument("--n_pairs_independence", type=int, default=200,
                        help="Number of pairs for independence switch")
    parser.add_argument("--n_samples_calibration", type=int, default=500,
                        help="Number of samples for calibration")
    
    args = parser.parse_args()
    
    # Validate probe-specific arguments
    if args.method == "probe":
        if args.probe_checkpoint is None:
            parser.error("--probe_checkpoint is required for probe method")
        if args.input_size is None:
            parser.error("--input_size is required for probe method")
    
    # Build common arguments
    common_args = {
        "method": args.method,
        "model_id": args.model_id,
        "cache_dir": args.cache_dir,
        "output_dir": args.output_dir,
        "data_dir": args.data_dir,
    }
    
    # Add probe-specific arguments if using probe method
    if args.method == "probe":
        common_args.update({
            "probe_checkpoint": args.probe_checkpoint,
            "input_size": args.input_size,
            "select_layer": args.select_layer,
            "mode": args.mode,
            "confidence_id": args.confidence_id,
        })
    
    # Define benchmarks
    benchmarks = [
        ("local_continuity.py", {**common_args, "n_samples": args.n_samples_local}),
        ("counterfactual_sensitivity.py", {**common_args, "n_samples": args.n_samples_counterfactual}),
        ("monotonicity_evidence.py", {**common_args, "n_samples": args.n_samples_monotonicity}),
        ("pairwise_ranking.py", {**common_args, "n_pairs": args.n_pairs_ranking}),
        ("logical_composition.py", {**common_args, "n_samples": args.n_samples_logical}),
        ("independence_switch.py", {**common_args, "n_pairs": args.n_pairs_independence}),
        ("calibration.py", {**common_args, "n_samples": args.n_samples_calibration}),
    ]
    
    # Print configuration
    print("\n" + "="*70)
    print("BENCHMARK SUITE: Phase 2 - Running All Components")
    print("="*70)
    print(f"Method: {args.method}")
    print(f"Model: {args.model_id}")
    print(f"Output directory: {args.output_dir}")
    print(f"Data directory (Phase 1): {args.data_dir}")
    if args.method == "probe":
        print(f"Probe checkpoint: {args.probe_checkpoint}")
        print(f"Input size: {args.input_size}")
        print(f"Select layer: {args.select_layer}")
        print(f"Mode: {args.mode}")
    print("="*70)
    print("Note: This is Phase 2 (evaluation).")
    print("      Make sure Phase 1 (data generation) has been run first!")
    print("      Run: python benchmarks/generate_data.py")
    print("="*70)
    
    # Run benchmarks
    for script_name, script_args in benchmarks:
        run_benchmark(script_name, script_args)
    
    # Aggregate results
    print(f"\n{'='*70}")
    print("Aggregating results...")
    print(f"{'='*70}")
    agg_script = Path(__file__).parent / "aggregate_results.py"
    subprocess.run(
        ["python", str(agg_script), "--results_dir", args.output_dir, "--output", "summary"],
        cwd=Path(__file__).parent.parent
    )
    
    print(f"\n{'='*70}")
    print("✅ BENCHMARK SUITE COMPLETE")
    print(f"{'='*70}")
    print(f"Results saved to: {args.output_dir}/")
    print(f"Summary: {args.output_dir}/summary.csv")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
