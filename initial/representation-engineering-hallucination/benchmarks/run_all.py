"""Run all benchmark components sequentially."""
import subprocess
import sys
from pathlib import Path

# ============================================================================
# CONFIGURATION - Edit these variables
# ============================================================================

PROBE_CHECKPOINT = "data/probe/dataset_id/probe_ckpt.pt"
INPUT_SIZE = 4096
MODEL_ID = "meta-llama/Llama-2-7b-chat-hf"
CACHE_DIR = "~/.cache/huggingface"
SELECT_LAYER = 48
MODE = "average"  # "average" or "last"
CONFIDENCE_ID = "frequency"
OUTPUT_DIR = "results"
DATA_DIR = "benchmark_data"  # Directory with pre-generated data from Phase 1

# Optional: customize sample sizes per benchmark
N_SAMPLES_LOCAL = 500
N_SAMPLES_COUNTERFACTUAL = 500
N_SAMPLES_MONOTONICITY = 200
N_PAIRS_RANKING = 200
N_SAMPLES_LOGICAL = 50
N_PAIRS_INDEPENDENCE = 200
N_SAMPLES_CALIBRATION = 500

# ============================================================================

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
    result = subprocess.run(cmd, cwd=Path(__file__).parent.parent.parent)
    
    if result.returncode != 0:
        print(f"\n❌ Error running {script_name}")
        sys.exit(1)
    else:
        print(f"✅ Completed {script_name}\n")

if __name__ == "__main__":
    # Common arguments for all benchmarks
    common_args = {
        "probe_checkpoint": PROBE_CHECKPOINT,
        "input_size": INPUT_SIZE,
        "model_id": MODEL_ID,
        "cache_dir": CACHE_DIR,
        "select_layer": SELECT_LAYER,
        "mode": MODE,
        "confidence_id": CONFIDENCE_ID,
        "output_dir": OUTPUT_DIR,
        "data_dir": DATA_DIR,  # Pre-generated data from Phase 1
    }
    
    benchmarks = [
        ("local_continuity.py", {**common_args, "n_samples": N_SAMPLES_LOCAL}),
        ("counterfactual_sensitivity.py", {**common_args, "n_samples": N_SAMPLES_COUNTERFACTUAL}),
        ("monotonicity_evidence.py", {**common_args, "n_samples": N_SAMPLES_MONOTONICITY}),
        ("pairwise_ranking.py", {**common_args, "n_pairs": N_PAIRS_RANKING}),
        ("logical_composition.py", {**common_args, "n_samples": N_SAMPLES_LOGICAL}),
        ("independence_switch.py", {**common_args, "n_pairs": N_PAIRS_INDEPENDENCE}),
        ("calibration.py", {**common_args, "n_samples": N_SAMPLES_CALIBRATION}),
    ]
    
    print("\n" + "="*70)
    print("BENCHMARK SUITE: Phase 2 - Running All Components")
    print("="*70)
    print(f"Probe checkpoint: {PROBE_CHECKPOINT}")
    print(f"Model: {MODEL_ID}")
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Data directory (Phase 1): {DATA_DIR}")
    print("="*70)
    print("Note: This is Phase 2 (evaluation).")
    print("      Make sure Phase 1 (data generation) has been run first!")
    print("      Run: python benchmarks/generate_data.py")
    print("="*70)
    
    for script_name, script_args in benchmarks:
        run_benchmark(script_name, script_args)
    
    # Aggregate results
    print(f"\n{'='*70}")
    print("Aggregating results...")
    print(f"{'='*70}")
    agg_script = Path(__file__).parent / "aggregate_results.py"
    subprocess.run(
        ["python", str(agg_script), "--results_dir", OUTPUT_DIR, "--output", "summary"],
        cwd=Path(__file__).parent.parent.parent
    )
    
    print(f"\n{'='*70}")
    print("✅ BENCHMARK SUITE COMPLETE")
    print(f"{'='*70}")
    print(f"Results saved to: {OUTPUT_DIR}/")
    print(f"Summary: {OUTPUT_DIR}/summary.csv")
    print(f"{'='*70}\n")
