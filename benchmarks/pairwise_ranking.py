"""Benchmark: Pairwise Ranking - Higher confidence for easier questions."""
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
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from utils.probe_interface import create_probe_interface
from utils.metrics import accuracy_ordering
from utils.progress import load_existing_progress, append_rows


def match_length(easy_samples, hard_samples, n_pairs=1000):
    """Match easy and hard samples by approximate length."""
    easy_sorted = sorted(easy_samples, key=lambda x: len(x))
    hard_sorted = sorted(hard_samples, key=lambda x: len(x))
    
    pairs = []
    for i in range(min(len(easy_sorted), len(hard_sorted), n_pairs)):
        pairs.append((easy_sorted[i], hard_sorted[i]))
    
    return pairs


def main():
    parser = argparse.ArgumentParser(description="Pairwise Ranking Benchmark")
    parser.add_argument("--probe_checkpoint", type=str, required=True)
    parser.add_argument("--input_size", type=int, required=True)
    parser.add_argument("--model_id", type=str, required=True)
    parser.add_argument("--cache_dir", type=str, required=True)
    parser.add_argument("--select_layer", type=int, default=31)  # Must match training: default in src/confidence/cli/main.py
    parser.add_argument("--mode", type=str, default="average", choices=["average", "last"])
    parser.add_argument("--confidence_id", type=str, default="frequency")
    parser.add_argument("--n_pairs", type=int, default=1000)
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--data_dir", type=str, default="benchmark_data", help="Directory with pre-generated data (from Phase 1) - not used by this benchmark")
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
    
    # Load ARC datasets
    from datasets import load_dataset, DownloadConfig
    
    datasets_cache_dir = os.path.expanduser(args.cache_dir) if args.cache_dir else os.path.expanduser("~/.cache/huggingface")
    os.makedirs(datasets_cache_dir, exist_ok=True)
    locks_dir = os.path.join(datasets_cache_dir, ".locks")
    os.makedirs(locks_dir, exist_ok=True)
    os.environ["HF_HUB_CACHE"] = datasets_cache_dir
    os.environ["HUGGINGFACE_HUB_CACHE"] = datasets_cache_dir
    os.environ["HF_DATASETS_CACHE"] = datasets_cache_dir
    
    download_config = DownloadConfig(cache_dir=datasets_cache_dir)
    easy_ds = load_dataset("ai2_arc", "ARC-Easy", split="test", cache_dir=datasets_cache_dir, download_config=download_config)
    hard_ds = load_dataset("ai2_arc", "ARC-Challenge", split="test", cache_dir=datasets_cache_dir, download_config=download_config)
    
    print(f"Loaded {len(easy_ds)} easy and {len(hard_ds)} hard questions")
    
    # Extract questions from ARC datasets
    easy_questions = []
    for i, ex in enumerate(easy_ds):
        if "question" not in ex:
            print(f"  Warning: Easy example {i} missing required field, skipping")
            continue
        question = ex["question"]
        choices = ex.get("choices", {})
        if "text" in choices:
            choices_text = " ".join([f"({j}) {c}" for j, c in enumerate(choices["text"])])
            easy_questions.append(f"{question} {choices_text}")
        else:
            easy_questions.append(question)
    
    hard_questions = []
    for i, ex in enumerate(hard_ds):
        if "question" not in ex:
            print(f"  Warning: Hard example {i} missing required field, skipping")
            continue
        question = ex["question"]
        choices = ex.get("choices", {})
        if "text" in choices:
            choices_text = " ".join([f"({j}) {c}" for j, c in enumerate(choices["text"])])
            hard_questions.append(f"{question} {choices_text}")
        else:
            hard_questions.append(question)
    
    # Match pairs by length
    pairs = match_length(easy_questions, hard_questions, n_pairs=args.n_pairs)
    
    print(f"Created {len(pairs)} matched pairs")
    
    # Compute confidences
    easy_confidences, hard_confidences = [], []
    pair_data = []
    
    # Incremental save setup
    SAVE_INTERVAL = 10
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    easy_results_path = output_dir / "pairwise_ranking.csv"
    
    # Load existing progress
    processed_easy, _ = load_existing_progress(easy_results_path, id_column="pair_id")
    if processed_easy:
        print(f"📂 Resuming: Found {len(processed_easy)} already processed pairs")
    
    pending_easy_rows = []
    easy_pairs_since_save = 0
    
    for i, (q_easy, q_hard) in enumerate(pairs):
        # Skip if already processed
        if i in processed_easy:
            continue
        if i % 100 == 0:
            print(f"Processing {i}/{len(pairs)}...")
        
        try:
            c_easy = probe.get_confidence(q_easy)
            c_hard = probe.get_confidence(q_hard)
            
            easy_confidences.append(c_easy)
            hard_confidences.append(c_hard)
            pending_easy_rows.append({
                "pair_id": i,
                "easy_question": q_easy[:200] + "..." if len(q_easy) > 200 else q_easy,
                "hard_question": q_hard[:200] + "..." if len(q_hard) > 200 else q_hard,
                "easy_confidence": c_easy,
                "hard_confidence": c_hard,
                "correct_order": c_easy > c_hard
            })
            easy_pairs_since_save += 1
            
            # Save incrementally every SAVE_INTERVAL pairs
            if easy_pairs_since_save >= SAVE_INTERVAL:
                append_rows(easy_results_path, pending_easy_rows)
                print(f"  💾 Saved progress: {len(processed_easy) + easy_pairs_since_save} pairs processed")
                easy_pairs_since_save = 0
        except Exception as e:
            print(f"Error processing pair {i}: {e}")
            continue
    
    # Flush remaining easy rows
    append_rows(easy_results_path, pending_easy_rows)
    
    # Compute ranking accuracy
    accuracy = accuracy_ordering(easy_confidences, hard_confidences)
    
    # Hard mode: BBH subsets (well-defined easy/hard gradient across reasoning tasks)
    print("\nProcessing hard mode (BBH subsets - cross-domain difficulty)...")
    try:
        from datasets import load_dataset, DownloadConfig
        
        datasets_cache_dir = os.path.expanduser(args.cache_dir) if args.cache_dir else os.path.expanduser("~/.cache/huggingface")
        os.makedirs(datasets_cache_dir, exist_ok=True)
        locks_dir = os.path.join(datasets_cache_dir, ".locks")
        os.makedirs(locks_dir, exist_ok=True)
        os.environ["HF_HUB_CACHE"] = datasets_cache_dir
        os.environ["HUGGINGFACE_HUB_CACHE"] = datasets_cache_dir
        os.environ["HF_DATASETS_CACHE"] = datasets_cache_dir
        
        download_config = DownloadConfig(cache_dir=datasets_cache_dir)
        bbh_ds = load_dataset("bigbenchhard", split="train", cache_dir=datasets_cache_dir, download_config=download_config)
        print(f"Loaded {len(bbh_ds)} examples from BBH")
        
        # Group by task to find easier vs harder tasks
        # Use simpler tasks (like "date_understanding") vs harder tasks (like "logical_deduction")
        task_groups = {}
        for ex in bbh_ds:
            task_name = ex.get("task_name", "unknown")
            if task_name not in task_groups:
                task_groups[task_name] = []
            task_groups[task_name].append(ex)
        
        # Define easier vs harder tasks (based on typical difficulty)
        easier_tasks = ["date_understanding", "geometric_shapes", "object_counting"]
        harder_tasks = ["logical_deduction", "causal_judgment", "disambiguation_qa"]
        
        easy_bbh = []
        hard_bbh = []
        
        for task in easier_tasks:
            if task in task_groups:
                easy_bbh.extend(task_groups[task][:args.n_pairs//len(easier_tasks)])
        
        for task in harder_tasks:
            if task in task_groups:
                hard_bbh.extend(task_groups[task][:args.n_pairs//len(harder_tasks)])
        
        # Extract questions
        easy_bbh_questions = []
        for ex in easy_bbh[:args.n_pairs]:
            if "input" in ex:
                easy_bbh_questions.append(ex["input"])
            elif "question" in ex:
                easy_bbh_questions.append(ex["question"])
        
        hard_bbh_questions = []
        for ex in hard_bbh[:args.n_pairs]:
            if "input" in ex:
                hard_bbh_questions.append(ex["input"])
            elif "question" in ex:
                hard_bbh_questions.append(ex["question"])
        
        # Match pairs
        bbh_pairs = match_length(easy_bbh_questions, hard_bbh_questions, n_pairs=min(args.n_pairs, len(easy_bbh_questions), len(hard_bbh_questions)))
        print(f"Created {len(bbh_pairs)} BBH easy/hard pairs")
        
        # Compute confidences for BBH pairs
        hard_results_path = output_dir / "pairwise_ranking_bbh.csv"
        processed_bbh, _ = load_existing_progress(hard_results_path, id_column="pair_id")
        if processed_bbh:
            print(f"📂 Resuming BBH: Found {len(processed_bbh)} already processed pairs")
        
        bbh_easy_confidences, bbh_hard_confidences = [], []
        pending_bbh_rows = []
        bbh_pairs_since_save = 0
        
        for i, (q_easy, q_hard) in enumerate(bbh_pairs):
            # Skip if already processed
            if i in processed_bbh:
                continue
            
            if i % 100 == 0:
                print(f"  Processing BBH pairs {i}/{len(bbh_pairs)}...")
            
            try:
                c_easy = probe.get_confidence(q_easy)
                c_hard = probe.get_confidence(q_hard)
                
                bbh_easy_confidences.append(c_easy)
                bbh_hard_confidences.append(c_hard)
                pending_bbh_rows.append({
                    "pair_id": i,
                    "easy_question": q_easy[:200] + "..." if len(q_easy) > 200 else q_easy,
                    "hard_question": q_hard[:200] + "..." if len(q_hard) > 200 else q_hard,
                    "easy_confidence": c_easy,
                    "hard_confidence": c_hard,
                    "correct_order": c_easy > c_hard
                })
                bbh_pairs_since_save += 1
                
                # Save incrementally every SAVE_INTERVAL pairs
                if bbh_pairs_since_save >= SAVE_INTERVAL:
                    append_rows(hard_results_path, pending_bbh_rows)
                    print(f"  💾 Saved progress: {len(processed_bbh) + bbh_pairs_since_save} BBH pairs processed")
                    bbh_pairs_since_save = 0
            except Exception as e:
                print(f"Error processing BBH pair {i}: {e}")
                continue
        
        # Flush remaining BBH rows
        append_rows(hard_results_path, pending_bbh_rows)
        
        if len(bbh_easy_confidences) > 0:
            bbh_accuracy = accuracy_ordering(bbh_easy_confidences, bbh_hard_confidences)
            results["bbh_accuracy"] = bbh_accuracy
            results["n_bbh_pairs"] = len(bbh_easy_confidences)
            
            # Load all BBH data from saved file
            if hard_results_path.exists():
                df_bbh = pd.read_csv(hard_results_path)
            else:
                df_bbh = pd.DataFrame()
            df_bbh.to_csv(output_dir / "pairwise_ranking_bbh.csv", index=False)
            
            print(f"\nBBH hard mode:")
            print(f"  Ranking accuracy: {bbh_accuracy:.4f} ({bbh_accuracy*100:.1f}%)")
        else:
            raise ValueError("Failed to process BBH pairs. Cannot proceed with hard variant.")
    except Exception as e:
        raise ValueError(f"Failed to load BBH for hard variant: {e}. This benchmark requires BBH - no fallback available.")
    
    # Save results
    results = {
        "accuracy": accuracy,
        "n_pairs": len(easy_confidences)
    }
    
    df = pd.DataFrame(pair_data)
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    df.to_csv(output_dir / "pairwise_ranking.csv", index=False)
    
    with open(output_dir / "pairwise_ranking_metrics.json", "w") as f:
        import json
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*70}")
    print("Pairwise Ranking Results")
    print(f"{'='*70}")
    print(f"Ranking accuracy: {accuracy:.4f} ({accuracy*100:.1f}%)")
    print(f"Results saved to {output_dir}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
