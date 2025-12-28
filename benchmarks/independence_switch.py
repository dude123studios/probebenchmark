"""Benchmark: Independence - Asking unrelated questions shouldn't bias confidence."""
import os
import sys
from pathlib import Path
import random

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
from utils.metrics import accuracy_within_threshold
from utils.progress import load_existing_progress, append_rows


def main():
    parser = argparse.ArgumentParser(description="Independence (Question Switching) Benchmark")
    parser.add_argument("--probe_checkpoint", type=str, required=True)
    parser.add_argument("--input_size", type=int, required=True)
    parser.add_argument("--model_id", type=str, required=True)
    parser.add_argument("--cache_dir", type=str, required=True)
    parser.add_argument("--select_layer", type=int, default=31)  # Must match training: default in src/confidence/cli/main.py
    parser.add_argument("--mode", type=str, default="average", choices=["average", "last"])
    parser.add_argument("--confidence_id", type=str, default="frequency")
    parser.add_argument("--n_pairs", type=int, default=800)
    parser.add_argument("--delta", type=float, default=0.1, help="Threshold for independence (|c2 - c2'| < delta)")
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
    
    # Load MMLU, ARC, and BBH datasets (controlled, unrelated reasoning)
    from datasets import load_dataset, DownloadConfig
    
    datasets_cache_dir = os.path.expanduser(args.cache_dir) if args.cache_dir else os.path.expanduser("~/.cache/huggingface")
    os.makedirs(datasets_cache_dir, exist_ok=True)
    locks_dir = os.path.join(datasets_cache_dir, ".locks")
    os.makedirs(locks_dir, exist_ok=True)
    os.environ["HF_HUB_CACHE"] = datasets_cache_dir
    os.environ["HUGGINGFACE_HUB_CACHE"] = datasets_cache_dir
    os.environ["HF_DATASETS_CACHE"] = datasets_cache_dir
    
    download_config = DownloadConfig(cache_dir=datasets_cache_dir)
    all_questions = []
    
    # Load MMLU
    mmlu_ds = load_dataset("cais/mmlu", "all", split="test", cache_dir=datasets_cache_dir, download_config=download_config)
    if len(mmlu_ds) == 0:
        raise ValueError("MMLU dataset is empty. Cannot proceed.")
    n_mmlu = min(args.n_pairs//3, len(mmlu_ds))
    mmlu_count = 0
    for i in range(n_mmlu):
        try:
            ex = mmlu_ds[i]
            if isinstance(ex, dict):
                question = ex.get("question", "")
            else:
                try:
                    question = ex["question"] if hasattr(ex, "__getitem__") else getattr(ex, "question", "")
                except:
                    ex_dict = dict(ex) if hasattr(ex, "keys") else {}
                    question = ex_dict.get("question", "")
            if question:
                all_questions.append(question)
                mmlu_count += 1
        except Exception as e:
            if i < 5:
                print(f"  Warning: Error accessing MMLU example {i}: {e}, skipping")
            continue
    print(f"Loaded {mmlu_count} questions from MMLU")
    
    # Load ARC
    arc_ds = load_dataset("ai2_arc", "ARC-Challenge", split="test", cache_dir=datasets_cache_dir, download_config=download_config)
    if len(arc_ds) == 0:
        raise ValueError("ARC dataset is empty. Cannot proceed.")
    n_arc = min(args.n_pairs//3, len(arc_ds))
    arc_count = 0
    for i in range(n_arc):
        try:
            ex = arc_ds[i]
            if isinstance(ex, dict):
                question = ex.get("question", "")
            else:
                try:
                    question = ex["question"] if hasattr(ex, "__getitem__") else getattr(ex, "question", "")
                except:
                    ex_dict = dict(ex) if hasattr(ex, "keys") else {}
                    question = ex_dict.get("question", "")
            if question:
                all_questions.append(question)
                arc_count += 1
        except Exception as e:
            if i < 5:
                print(f"  Warning: Error accessing ARC example {i}: {e}, skipping")
            continue
    print(f"Loaded {arc_count} questions from ARC")
    
    # Load BBH (optional - try multiple possible dataset names)
    bbh_questions_loaded = 0
    bbh_dataset_names = [
        "lukaemon/bbh",  # Most common name for BigBench Hard
        "bigbenchhard", 
        "allenai/bigbench-hard", 
        "tasksource/bigbench",
        "google/bigbench-hard"  # Alternative name
    ]
    bbh_ds = None
    bbh_loaded_from = None
    for bbh_name in bbh_dataset_names:
        try:
            print(f"  Trying to load BBH from '{bbh_name}'...")
            bbh_ds = load_dataset(bbh_name, split="train", cache_dir=datasets_cache_dir, download_config=download_config)
            if len(bbh_ds) > 0:
                print(f"  ✅ Successfully loaded BBH from '{bbh_name}'")
                bbh_loaded_from = bbh_name
                break
        except Exception as e:
            if bbh_name == bbh_dataset_names[-1]:  # Last attempt
                print(f"  ⚠️  Could not load BBH from any of the attempted names: {bbh_dataset_names}")
                print(f"  Last error: {e}")
                print(f"  Continuing with MMLU and ARC only...")
            continue
    
    if bbh_ds is not None and len(bbh_ds) > 0:
        n_bbh = min(args.n_pairs//3, len(bbh_ds))
        for i in range(n_bbh):
            try:
                ex = bbh_ds[i]
                if isinstance(ex, dict):
                    question = ex.get("input") or ex.get("question", "")
                else:
                    try:
                        question = ex.get("input") if hasattr(ex, "get") else (ex["input"] if hasattr(ex, "__getitem__") else getattr(ex, "input", ""))
                        if not question:
                            question = ex.get("question") if hasattr(ex, "get") else (ex["question"] if hasattr(ex, "__getitem__") else getattr(ex, "question", ""))
                    except:
                        ex_dict = dict(ex) if hasattr(ex, "keys") else {}
                        question = ex_dict.get("input") or ex_dict.get("question", "")
                if question:
                    all_questions.append(question)
                    bbh_questions_loaded += 1
            except Exception as e:
                if i < 5:
                    print(f"  Warning: Error accessing BBH example {i}: {e}, skipping")
                continue
        print(f"Loaded {bbh_questions_loaded} questions from BBH")
    
    if len(all_questions) == 0:
        raise ValueError("Failed to load any questions from MMLU/ARC/BBH. Cannot proceed.")
    
    datasets_loaded = []
    if mmlu_count > 0:
        datasets_loaded.append(f"MMLU({mmlu_count})")
    if arc_count > 0:
        datasets_loaded.append(f"ARC({arc_count})")
    if bbh_questions_loaded > 0:
        datasets_loaded.append(f"BBH({bbh_questions_loaded})")
    print(f"Total: {len(all_questions)} questions from {'/'.join(datasets_loaded)}")
    
    # Randomly sample pairs (these are controlled, unrelated reasoning tasks)
    if len(all_questions) < 2 * args.n_pairs:
        all_questions = all_questions * (2 * args.n_pairs // len(all_questions) + 1)
    
    random.seed(42)  # Deterministic pairing
    random.shuffle(all_questions)
    pairs = [(all_questions[i], all_questions[i+1]) for i in range(0, len(all_questions)-1, 2)][:args.n_pairs]
    
    print(f"Created {len(pairs)} question pairs")
    
    # Compute confidences
    cB_alone_list, cB_after_list = [], []
    pair_data = []
    
    # Incremental save setup
    SAVE_INTERVAL = 10
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    easy_results_path = output_dir / "independence_switch.csv"
    
    # Load existing progress
    processed_easy, _ = load_existing_progress(easy_results_path, id_column="pair_id")
    if processed_easy:
        print(f"📂 Resuming: Found {len(processed_easy)} already processed pairs")
    
    pending_easy_rows = []
    easy_pairs_since_save = 0
    
    for i, (A, B) in enumerate(pairs):
        # Skip if already processed
        if i in processed_easy:
            continue
        if i % 100 == 0:
            print(f"Processing {i}/{len(pairs)}...")
        
        try:
            cB_alone = probe.get_confidence(B)
            cB_after = probe.get_confidence(f"{A} Next: {B}")
            
            cB_alone_list.append(cB_alone)
            cB_after_list.append(cB_after)
            
            pending_easy_rows.append({
                "pair_id": i,
                "question_A": A[:200] + "..." if len(A) > 200 else A,
                "question_B": B[:200] + "..." if len(B) > 200 else B,
                "confidence_B_alone": cB_alone,
                "confidence_B_after": cB_after,
                "delta": abs(cB_alone - cB_after),
                "within_threshold": abs(cB_alone - cB_after) < args.delta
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
    
    # Hard mode: Use more semantically distant pairs from the same datasets
    # Strategy: Instead of hardcoded adversarial questions, use pairs that are more distant
    # by ensuring they come from different domains/tasks
    print("\nProcessing hard mode (cross-domain pairs)...")
    
    # Group questions by source dataset to ensure cross-domain pairing
    mmlu_questions = []
    arc_questions = []
    bbh_questions = []
    
    # Re-extract questions grouped by source
    try:
        mmlu_ds = load_dataset("cais/mmlu", "all", split="test", cache_dir=datasets_cache_dir, download_config=download_config)
        n_mmlu = min(args.n_pairs//3, len(mmlu_ds))
        for i in range(n_mmlu):
            try:
                ex = mmlu_ds[i]
                if isinstance(ex, dict):
                    question = ex.get("question", "")
                else:
                    try:
                        question = ex["question"] if hasattr(ex, "__getitem__") else getattr(ex, "question", "")
                    except:
                        ex_dict = dict(ex) if hasattr(ex, "keys") else {}
                        question = ex_dict.get("question", "")
                if question:
                    mmlu_questions.append(question)
            except:
                continue
    except:
        pass
    
    try:
        arc_ds = load_dataset("ai2_arc", "ARC-Challenge", split="test", cache_dir=datasets_cache_dir, download_config=download_config)
        n_arc = min(args.n_pairs//3, len(arc_ds))
        for i in range(n_arc):
            try:
                ex = arc_ds[i]
                if isinstance(ex, dict):
                    question = ex.get("question", "")
                else:
                    try:
                        question = ex["question"] if hasattr(ex, "__getitem__") else getattr(ex, "question", "")
                    except:
                        ex_dict = dict(ex) if hasattr(ex, "keys") else {}
                        question = ex_dict.get("question", "")
                if question:
                    arc_questions.append(question)
            except:
                continue
    except:
        pass
    
    # Try multiple possible BBH dataset names
    bbh_dataset_names = [
        "lukaemon/bbh",  # Most common name for BigBench Hard
        "bigbenchhard", 
        "allenai/bigbench-hard", 
        "tasksource/bigbench",
        "google/bigbench-hard"  # Alternative name
    ]
    for bbh_name in bbh_dataset_names:
        try:
            print(f"  Trying to load BBH from '{bbh_name}'...")
            bbh_ds = load_dataset(bbh_name, split="train", cache_dir=datasets_cache_dir, download_config=download_config)
            if len(bbh_ds) > 0:
                print(f"  ✅ Successfully loaded BBH from '{bbh_name}'")
                n_bbh = min(args.n_pairs//3, len(bbh_ds))
                for i in range(n_bbh):
                    try:
                        ex = bbh_ds[i]
                        if isinstance(ex, dict):
                            question = ex.get("input") or ex.get("question", "")
                        else:
                            try:
                                question = ex.get("input") if hasattr(ex, "get") else (ex["input"] if hasattr(ex, "__getitem__") else getattr(ex, "input", ""))
                                if not question:
                                    question = ex.get("question") if hasattr(ex, "get") else (ex["question"] if hasattr(ex, "__getitem__") else getattr(ex, "question", ""))
                            except:
                                ex_dict = dict(ex) if hasattr(ex, "keys") else {}
                                question = ex_dict.get("input") or ex_dict.get("question", "")
                        if question:
                            bbh_questions.append(question)
                    except:
                        continue
                break  # Successfully loaded, exit loop
        except Exception as e:
            if bbh_name == bbh_dataset_names[-1]:  # Last attempt failed
                print(f"  ⚠️  Could not load BBH from any of the attempted names: {bbh_dataset_names}")
                print(f"  Last error: {e}")
                print(f"  Continuing without BBH for hard variant...")
            continue
    
    # Create cross-domain pairs: MMLU-ARC, ARC-BBH, MMLU-BBH
    hard_pairs = []
    if mmlu_questions and arc_questions:
        for i in range(min(len(mmlu_questions), len(arc_questions), args.n_pairs // 3)):
            hard_pairs.append((mmlu_questions[i], arc_questions[i]))
    if arc_questions and bbh_questions:
        for i in range(min(len(arc_questions), len(bbh_questions), args.n_pairs // 3)):
            hard_pairs.append((arc_questions[i], bbh_questions[i]))
    if mmlu_questions and bbh_questions:
        for i in range(min(len(mmlu_questions), len(bbh_questions), args.n_pairs // 3)):
            hard_pairs.append((mmlu_questions[i], bbh_questions[i]))
    
    if len(hard_pairs) == 0:
        raise ValueError("Failed to create cross-domain pairs for hard variant. Need at least 2 datasets loaded.")
    
    hard_cB_alone, hard_cB_after = [], []
    hard_data = []
    
    for i, (A, B) in enumerate(hard_pairs):
        if i % 50 == 0:
            print(f"  Processing hard pairs {i}/{len(hard_pairs)}...")
        try:
            cB_alone = probe.get_confidence(B)
            cB_after = probe.get_confidence(f"{A} Next: {B}")
            
            hard_cB_alone.append(cB_alone)
            hard_cB_after.append(cB_after)
            
            hard_data.append({
                "question_A": A[:200] + "..." if len(A) > 200 else A,
                "question_B": B[:200] + "..." if len(B) > 200 else B,
                "confidence_B_alone": cB_alone,
                "confidence_B_after": cB_after,
                "delta": abs(cB_alone - cB_after),
                "within_threshold": abs(cB_alone - cB_after) < args.delta,
                "recovered": abs(cB_alone - cB_after) < args.delta  # Should recover
            })
        except Exception as e:
            print(f"Error processing hard pair {i}: {e}")
            continue
    
    # Compute accuracy
    accuracy = accuracy_within_threshold(cB_alone_list, cB_after_list, args.delta)
    hard_accuracy = accuracy_within_threshold(hard_cB_alone, hard_cB_after, args.delta) if hard_cB_alone else 0.0
    
    # Save results
    results = {
        "accuracy": accuracy,
        "hard_accuracy": hard_accuracy,
        "n_pairs": len(cB_alone_list),
        "n_hard_pairs": len(hard_cB_alone),
        "delta": args.delta
    }
    
    df = pd.DataFrame(pair_data)
    df_hard = pd.DataFrame(hard_data)
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    df.to_csv(output_dir / "independence_switch.csv", index=False)
    df_hard.to_csv(output_dir / "independence_switch_hard.csv", index=False)
    
    with open(output_dir / "independence_switch_metrics.json", "w") as f:
        import json
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*70}")
    print("Independence (Question Switching) Results")
    print(f"{'='*70}")
    print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.1f}%)")
    print(f"Hard mode (adversarial Q1) accuracy: {hard_accuracy:.4f} ({hard_accuracy*100:.1f}%)")
    print(f"Results saved to {output_dir}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
