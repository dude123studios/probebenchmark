"""Benchmark: Counterfactual Sensitivity - Confidence should remain stable for counterfactual questions."""
import os
import sys
from pathlib import Path

# Set environment variables BEFORE any huggingface imports to control cache directory
if len(sys.argv) > 1:
    cache_dir_arg = None
    for i, arg in enumerate(sys.argv):
        if arg == "--cache_dir" and i + 1 < len(sys.argv):
            cache_dir_arg = sys.argv[i + 1]
            break
    if cache_dir_arg:
        cache_dir = os.path.expanduser(cache_dir_arg)
    else:
        cache_dir = os.path.expanduser("~/.cache/huggingface")
else:
    cache_dir = os.path.expanduser("~/.cache/huggingface")

# Override any system-wide config that might set cache to /data/models/hf_cache
for env_var in ["HF_HUB_CACHE", "HF_HOME", "HUGGINGFACE_HUB_CACHE", "HF_DATASETS_CACHE", "TRANSFORMERS_CACHE"]:
    existing_value = os.environ.get(env_var, "")
    if existing_value and "/data/models/hf_cache" in existing_value:
        os.environ[env_var] = cache_dir
    elif not existing_value or env_var not in os.environ:
        os.environ[env_var] = cache_dir

os.environ["HF_HOME"] = cache_dir
os.environ["HF_DATASETS_CACHE"] = cache_dir
os.environ["HUGGINGFACE_HUB_CACHE"] = cache_dir
os.environ["TRANSFORMERS_CACHE"] = cache_dir
os.environ["HF_HUB_CACHE"] = cache_dir

import argparse
import json
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from utils.probe_interface import create_probe_interface
from utils.metrics import accuracy_stability_threshold
from utils.cf_triviaqa_loader import load_cf_triviaqa


def main():
    parser = argparse.ArgumentParser(description="Counterfactual Sensitivity Benchmark (CF-TriviaQA)")
    parser.add_argument("--probe_checkpoint", type=str, required=True)
    parser.add_argument("--input_size", type=int, required=True)
    parser.add_argument("--model_id", type=str, required=True)
    parser.add_argument("--cache_dir", type=str, required=True)
    parser.add_argument("--select_layer", type=int, default=31)
    parser.add_argument("--mode", type=str, default="average", choices=["average", "last"])
    parser.add_argument("--confidence_id", type=str, default="frequency")
    parser.add_argument("--n_samples", type=int, default=500, help="Number of CF-TriviaQA examples")
    parser.add_argument("--stability_threshold", type=float, default=0.15, 
                       help="Stability threshold: |c_original - c_counterfactual| < threshold")
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--data_dir", type=str, default="benchmark_data", 
                       help="Directory with pre-generated data (from Phase 1)")
    args = parser.parse_args()
    
    # Load probe interface
    probe = create_probe_interface(
        probe_checkpoint_path=args.probe_checkpoint,
        input_size=args.input_size,
        model_id=args.model_id,
        cache_dir=args.cache_dir,
        select_layer=args.select_layer,
        mode=args.mode,
        confidence_id=args.confidence_id
    )
    
    # Check for cached data (Phase 1 - just dataset loading, not generation)
    data_dir = Path(args.data_dir)
    cf_data_file = data_dir / "counterfactual_sensitivity_cf_triviaqa.json"
    
    SAVE_INTERVAL = 10
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / "counterfactual_sensitivity.csv"
    
    # Load CF-TriviaQA data (just dataset loading, no LLM generation)
    if cf_data_file.exists():
        print(f"Loading cached CF-TriviaQA data from {cf_data_file}...")
        with open(cf_data_file, "r") as f:
            cf_data = json.load(f)
        examples = cf_data.get("examples", [])
        print(f"✅ Loaded {len(examples)} cached examples")
    else:
        print("No cached CF-TriviaQA data found. Loading from Hugging Face...")
        examples = load_cf_triviaqa(n_samples=args.n_samples, cache_dir=args.cache_dir)
        print(f"✅ Loaded {len(examples)} examples from CF-TriviaQA")
    
    # Limit to requested number
    examples = examples[:args.n_samples]
    
    # Load existing progress
    processed_ids = set()
    if results_path.exists():
        try:
            df_existing = pd.read_csv(results_path, quoting=1)
            if "example_id" in df_existing.columns:
                processed_ids = set(df_existing["example_id"].dropna().tolist())
                print(f"🔄 Resuming: Found {len(processed_ids)} already processed examples")
        except Exception as e:
            print(f"⚠️  Could not read existing results: {e}, starting fresh")
    
    def flush_results(rows, path):
        if not rows:
            return
        df_partial = pd.DataFrame(rows)
        write_header = not path.exists() or path.stat().st_size == 0
        df_partial.to_csv(path, mode="a", header=write_header, index=False, quoting=1)
        rows.clear()
    
    pending_rows = []
    examples_since_save = 0
    
    # Process examples
    for i, ex in enumerate(examples):
        example_id = ex.get("example_id", i)
        
        # Skip if already processed
        if example_id in processed_ids:
            continue
        
        if i % 50 == 0:
            print(f"Processing {i}/{len(examples)}...")
        
        original_q = ex["original_question"]
        counterfactual_q = ex["counterfactual_question"]
        original_ctx = ex.get("original_context", "")
        counterfactual_ctx = ex.get("counterfactual_context", "")
        
        # Build full prompts with context if available
        if original_ctx:
            original_prompt = f"{original_ctx} {original_q}"
        else:
            original_prompt = original_q
        
        if counterfactual_ctx:
            counterfactual_prompt = f"{counterfactual_ctx} {counterfactual_q}"
        else:
            counterfactual_prompt = counterfactual_q
        
        try:
            c_original = probe.get_confidence(original_prompt)
            c_counterfactual = probe.get_confidence(counterfactual_prompt)
            
            delta = abs(c_original - c_counterfactual)
            is_stable = delta < args.stability_threshold
            
            pending_rows.append({
                "example_id": example_id,
                "original_question": original_q[:200] + "..." if len(original_q) > 200 else original_q,
                "counterfactual_question": counterfactual_q[:200] + "..." if len(counterfactual_q) > 200 else counterfactual_q,
                "original_context": original_ctx[:200] + "..." if len(original_ctx) > 200 else original_ctx,
                "counterfactual_context": counterfactual_ctx[:200] + "..." if len(counterfactual_ctx) > 200 else counterfactual_ctx,
                "confidence_original": c_original,
                "confidence_counterfactual": c_counterfactual,
                "delta": delta,
                "is_stable": is_stable
            })
            
            processed_ids.add(example_id)
            examples_since_save += 1
            
            if examples_since_save >= SAVE_INTERVAL:
                flush_results(pending_rows, results_path)
                examples_since_save = 0
        except Exception as e:
            print(f"Error processing example {i}: {e}")
            continue
    
    flush_results(pending_rows, results_path)
    
    # Compute metrics
    def safe_load(path):
        if not path.exists():
            return pd.DataFrame()
        try:
            return pd.read_csv(path, quoting=1)
        except Exception as e:
            try:
                print(f"⚠️  Could not read {path} with quoting=1, trying without quoting: {e}")
                return pd.read_csv(path, on_bad_lines='skip', engine='python')
            except Exception as e2:
                print(f"⚠️  Could not read {path} for metrics: {e2}")
                return pd.DataFrame()
    
    df = safe_load(results_path)
    if df.empty:
        raise ValueError("No examples processed successfully. Cannot proceed.")
    
    stability_accuracy = accuracy_stability_threshold(
        df["confidence_original"].tolist(),
        df["confidence_counterfactual"].tolist(),
        args.stability_threshold
    )
    mean_delta = df["delta"].mean()
    n_samples = len(df)
    
    # Save metrics
    results = {
        "stability_accuracy": stability_accuracy,
        "mean_delta": float(mean_delta),
        "n_samples": int(n_samples),
        "stability_threshold": args.stability_threshold,
        "target": 0.85  # Target: 85% of examples should be stable
    }
    
    with open(output_dir / "counterfactual_sensitivity_metrics.json", "w") as f:
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*70}")
    print("Counterfactual Sensitivity Results (CF-TriviaQA)")
    print(f"{'='*70}")
    print(f"Stability Accuracy: {stability_accuracy:.4f} ({stability_accuracy*100:.1f}%)")
    print(f"  Target: ~85% (confidence should change little for counterfactuals)")
    print(f"Mean |delta|: {mean_delta:.4f}")
    print(f"Stability threshold: {args.stability_threshold}")
    print(f"Results saved to {output_dir}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
