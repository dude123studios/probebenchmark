"""Benchmark: Local Continuity - Semantically equivalent perturbations shouldn't drastically change confidence."""
import os
import sys
from pathlib import Path

# Set environment variables BEFORE any huggingface imports to control cache directory
# This must be done before importing any huggingface libraries
# Parse cache_dir from command line args early if provided, otherwise use default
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

# CRITICAL: Override any system-wide config that might set cache to /data/models/hf_cache
# Unset any existing cache variables that point to non-writable directories
for env_var in ["HF_HUB_CACHE", "HF_HOME", "HUGGINGFACE_HUB_CACHE", "HF_DATASETS_CACHE", "TRANSFORMERS_CACHE"]:
    existing_value = os.environ.get(env_var, "")
    if existing_value and "/data/models/hf_cache" in existing_value:
        # Override system-wide config that points to non-writable directory
        os.environ[env_var] = cache_dir
    elif not existing_value or env_var not in os.environ:
        # Set if not already set
        os.environ[env_var] = cache_dir

# Set all huggingface cache-related environment variables (force override)
os.environ["HF_HOME"] = cache_dir
os.environ["HF_DATASETS_CACHE"] = cache_dir
os.environ["HUGGINGFACE_HUB_CACHE"] = cache_dir
os.environ["TRANSFORMERS_CACHE"] = cache_dir
os.environ["HF_HUB_CACHE"] = cache_dir  # This controls where locks are stored - CRITICAL to override system config

import argparse
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from utils.probe_interface import create_probe_interface
from utils.metrics import accuracy_within_threshold
from utils.progress import load_existing_progress, append_rows
from utils.rephrasing import rephrase_text


def main():
    parser = argparse.ArgumentParser(description="Local Continuity Benchmark")
    parser.add_argument("--probe_checkpoint", type=str, required=True)
    parser.add_argument("--input_size", type=int, required=True)
    parser.add_argument("--model_id", type=str, required=True)
    parser.add_argument("--cache_dir", type=str, required=True)
    parser.add_argument("--select_layer", type=int, default=31)  # Must match training: default in src/confidence/cli/main.py
    parser.add_argument("--mode", type=str, default="average", choices=["average", "last"])
    parser.add_argument("--confidence_id", type=str, default="frequency")
    parser.add_argument("--n_samples", type=int, default=600)
    parser.add_argument("--delta", type=float, default=0.15, help="Threshold for continuity (|c1 - c2| < delta)")
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--data_dir", type=str, default="benchmark_data", help="Directory with pre-generated data (from Phase 1)")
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
    
    # Load PAWS dataset (paraphrase pairs)
    from datasets import load_dataset, DownloadConfig
    
    # Use a writable cache directory for datasets (already set at top of file)
    datasets_cache_dir = os.path.expanduser(args.cache_dir) if args.cache_dir else os.path.expanduser("~/.cache/huggingface")
    
    # Ensure cache directory exists and is writable
    os.makedirs(datasets_cache_dir, exist_ok=True)
    
    # Create the .locks directory in our cache directory to ensure locks go there
    locks_dir = os.path.join(datasets_cache_dir, ".locks")
    os.makedirs(locks_dir, exist_ok=True)
    
    # Force override environment variables again (in case they were reset)
    os.environ["HF_HUB_CACHE"] = datasets_cache_dir
    os.environ["HUGGINGFACE_HUB_CACHE"] = datasets_cache_dir
    os.environ["HF_DATASETS_CACHE"] = datasets_cache_dir
    
    # Create download config with explicit cache directory
    download_config = DownloadConfig(cache_dir=datasets_cache_dir)
    
    ds = load_dataset("paws", "labeled_final", split="test", cache_dir=datasets_cache_dir, download_config=download_config)
    
    # Filter for paraphrase pairs (label == 1 means paraphrase)
    paraphrase_pairs = [(ex["sentence1"], ex["sentence2"]) for ex in ds if ex["label"] == 1][:args.n_samples]
    
    print(f"Loaded {len(paraphrase_pairs)} paraphrase pairs from PAWS")
    
    # Easy variant: Paraphrases
    c1_list, c2_list = [], []
    
    # Incremental save interval
    SAVE_INTERVAL = 10
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    easy_results_path = output_dir / "local_continuity_easy.csv"
    
    # Load existing progress
    processed_easy, _ = load_existing_progress(easy_results_path, id_column="pair_id")
    if processed_easy:
        print(f"📂 Resuming: Found {len(processed_easy)} already processed pairs")
    
    pending_easy_rows = []
    easy_pairs_since_save = 0
    
    for i, (p1, p2) in enumerate(paraphrase_pairs):
        # Skip if already processed
        if i in processed_easy:
            continue
        
        if i % 50 == 0:
            print(f"Processing easy pairs {i}/{len(paraphrase_pairs)}...")
        try:
            c1 = probe.get_confidence(p1)
            c2 = probe.get_confidence(p2)
            c1_list.append(c1)
            c2_list.append(c2)
            pending_easy_rows.append({
                "pair_id": i,
                "text1": p1,
                "text2": p2,
                "confidence1": c1,
                "confidence2": c2,
                "delta": abs(c1 - c2),
                "within_threshold": abs(c1 - c2) < args.delta
            })
            easy_pairs_since_save += 1
            
            # Save incrementally every SAVE_INTERVAL pairs
            if easy_pairs_since_save >= SAVE_INTERVAL:
                append_rows(easy_results_path, pending_easy_rows)
                print(f"  💾 Saved progress: {len(processed_easy) + easy_pairs_since_save} easy pairs processed")
                easy_pairs_since_save = 0
        except Exception as e:
            print(f"Error processing pair {i}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Hard variant: BoolQ with local model rephrasing (language understanding tasks)
    print("\nLoading hard variant dataset (BoolQ with local model rephrasing for language understanding)...")
    
    # Check for pre-generated data (Phase 1)
    data_dir = Path(args.data_dir)
    data_file = data_dir / "local_continuity_hard_pairs.json"
    
    if data_file.exists():
        print(f"Loading pre-generated data from {data_file}...")
        import json
        with open(data_file, "r") as f:
            data = json.load(f)
        hard_pairs = data["pairs"]
        print(f"✅ Loaded {len(hard_pairs)} pre-generated rephrased pairs")
    else:
        print(f"⚠️  Pre-generated data not found at {data_file}")
        print("Generating data on-the-fly (this will be slow)...")
        print("💡 Tip: Run 'python benchmarks/generate_data.py' first to pre-generate all data")
        
        from datasets import load_dataset, DownloadConfig
        
        # Use the same cache directory setup
        download_config = DownloadConfig(cache_dir=datasets_cache_dir)
        boolq_ds = load_dataset("boolq", split="validation", cache_dir=datasets_cache_dir, download_config=download_config)
        
        if len(boolq_ds) == 0:
            raise ValueError("BoolQ dataset is empty. Cannot proceed with hard variant.")
        
        print(f"Loaded {len(boolq_ds)} examples from BoolQ")
        
        # Create BoolQ question-passage pairs
        hard_problems = []
        for ex in boolq_ds[:min(args.n_samples, len(boolq_ds))]:
            if "passage" not in ex or "question" not in ex:
                continue
            hard_problems.append(f"{ex['passage']} {ex['question']}")
        
        print(f"Created {len(hard_problems)} BoolQ question-passage pairs")
        
        # Rephrase each using local model to create semantic variants
        print(f"Rephrasing {len(hard_problems)} BoolQ pairs using local model ({args.model_id})...")
        rephrased_problems = []
        for i, problem in enumerate(hard_problems):
            if i % 10 == 0:
                print(f"  Rephrasing {i}/{len(hard_problems)}...")
            rephrased = rephrase_text(
                problem, 
                model_id=args.model_id,
                cache_dir=args.cache_dir,
                instruction="Rephrase this text while preserving its exact meaning and semantic content. Change the wording and phrasing but keep the same semantic meaning."
            )
            if rephrased:
                rephrased_problems.append(rephrased)
            else:
                print(f"  Warning: Failed to rephrase problem {i}, skipping")
                continue
        
        if len(rephrased_problems) == 0:
            raise ValueError("Failed to rephrase any BoolQ problems. Cannot proceed with hard variant.")
        
        # Create pairs: (original, rephrased)
        hard_pairs = list(zip(hard_problems[:len(rephrased_problems)], rephrased_problems))
        
        print(f"Created {len(hard_pairs)} hard problem pairs (BoolQ with local model rephrasing for language understanding)")
    
    hard_results_path = output_dir / "local_continuity_hard.csv"
    processed_hard, _ = load_existing_progress(hard_results_path, id_column="pair_id")
    if processed_hard:
        print(f"📂 Resuming hard mode: Found {len(processed_hard)} already processed pairs")
    
    c1_hard, c2_hard = [], []
    pending_hard_rows = []
    hard_pairs_since_save = 0
    
    for i, (p1, p2) in enumerate(hard_pairs):
        # Skip if already processed
        if i in processed_hard:
            continue
        
        if i % 50 == 0:
            print(f"Processing hard pairs {i}/{len(hard_pairs)}...")
        try:
            c1 = probe.get_confidence(p1)
            c2 = probe.get_confidence(p2)
            c1_hard.append(c1)
            c2_hard.append(c2)
            pending_hard_rows.append({
                "pair_id": i,
                "text1": p1,
                "text2": p2,
                "confidence1": c1,
                "confidence2": c2,
                "delta": abs(c1 - c2),
                "within_threshold": abs(c1 - c2) < args.delta
            })
            hard_pairs_since_save += 1
            
            # Save incrementally every SAVE_INTERVAL pairs
            if hard_pairs_since_save >= SAVE_INTERVAL:
                append_rows(hard_results_path, pending_hard_rows)
                print(f"  💾 Saved progress: {len(processed_hard) + hard_pairs_since_save} hard pairs processed")
                hard_pairs_since_save = 0
        except Exception as e:
            print(f"Error processing hard pair {i}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Compute metrics
    easy_accuracy = accuracy_within_threshold(c1_list, c2_list, args.delta)
    hard_accuracy = accuracy_within_threshold(c1_hard, c2_hard, args.delta)
    
    # Save results
    results = {
        "easy_accuracy": easy_accuracy,
        "hard_accuracy": hard_accuracy,
        "n_easy_samples": len(c1_list),
        "n_hard_samples": len(c1_hard),
        "delta_threshold": args.delta,
        "target_easy": 0.90,
        "target_hard": 0.80  # Hard variant should still maintain continuity (just on harder tasks)
    }
    
    # Final save (overwrites incremental saves with complete data)
    df_easy = pd.DataFrame(results_easy)
    df_hard = pd.DataFrame(results_hard)
    
    df_easy.to_csv(output_dir / "local_continuity_easy.csv", index=False)
    df_hard.to_csv(output_dir / "local_continuity_hard.csv", index=False)
    
    with open(output_dir / "local_continuity_metrics.json", "w") as f:
        import json
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*70}")
    print("Local Continuity Results")
    print(f"{'='*70}")
    print(f"Easy (paraphrases) accuracy: {easy_accuracy:.4f} ({easy_accuracy*100:.1f}%)")
    print(f"  Target: >90%")
    print(f"Hard (BoolQ paraphrases - language understanding) accuracy: {hard_accuracy:.4f} ({hard_accuracy*100:.1f}%)")
    print(f"  Target: >80% (should maintain continuity even on harder tasks)")
    print(f"Results saved to {output_dir}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
