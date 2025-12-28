"""Benchmark: Logical Composition - Confidence behaves logically (AND, OR, NOT)."""
import os
import sys
from pathlib import Path
import random
import re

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
from utils.metrics import accuracy_logical_and, accuracy_logical_or, accuracy_logical_not
from utils.progress import load_existing_progress, append_rows


def main():
    parser = argparse.ArgumentParser(description="Logical Composition Benchmark")
    parser.add_argument("--probe_checkpoint", type=str, required=True)
    parser.add_argument("--input_size", type=int, required=True)
    parser.add_argument("--model_id", type=str, required=True)
    parser.add_argument("--cache_dir", type=str, required=True)
    parser.add_argument("--select_layer", type=int, default=31)  # Must match training: default in src/confidence/cli/main.py
    parser.add_argument("--mode", type=str, default="average", choices=["average", "last"])
    parser.add_argument("--confidence_id", type=str, default="frequency")
    parser.add_argument("--n_samples", type=int, default=600)
    parser.add_argument("--epsilon", type=float, default=0.1, help="Tolerance for NOT law (|cA + c_notA - 1| < epsilon)")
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
    
    # Load GSM8K for tricky math question-answer pairs
    print("Loading GSM8K dataset for math question-answer pairs...")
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
        gsm8k_ds = load_dataset("gsm8k", "main", split="test", cache_dir=datasets_cache_dir, download_config=download_config)
        print(f"Loaded {len(gsm8k_ds)} examples from GSM8K")
    except Exception as e:
        raise ValueError(f"Failed to load GSM8K dataset: {e}. This benchmark requires GSM8K - no fallback available.")
    
    # Extract question-answer pairs and create statements
    statement_pairs = []
    # Access examples by index to ensure proper dict access
    n_to_process = min(args.n_samples, len(gsm8k_ds))
    for i in range(n_to_process):
        try:
            # Access by index - this returns a dict-like object
            ex = gsm8k_ds[i]
            
            # Handle both dict and Arrow row formats
            if isinstance(ex, dict):
                question = ex.get("question", "")
                answer_text = ex.get("answer", "")
            else:
                # For Arrow table rows, try to access as dict or convert
                try:
                    question = ex["question"] if hasattr(ex, "__getitem__") else getattr(ex, "question", "")
                    answer_text = ex["answer"] if hasattr(ex, "__getitem__") else getattr(ex, "answer", "")
                except:
                    # Last resort: convert to dict
                    ex_dict = dict(ex) if hasattr(ex, "keys") else {}
                    question = ex_dict.get("question", "")
                    answer_text = ex_dict.get("answer", "")
            
            # Skip if missing required fields
            if not question or not answer_text:
                if i < 5:  # Only print first few warnings
                    print(f"  Warning: GSM8K example {i} missing required fields, skipping")
                continue
        except Exception as e:
            if i < 5:  # Only print first few errors
                print(f"  Warning: Error accessing GSM8K example {i}: {e}, skipping")
            continue
        
        # Extract the final numerical answer from GSM8K answer format
        # GSM8K answers are like "Janet's ducks lay 16 eggs per day...\n#### 16"
        # or just the number
        # Extract number at the end (after ####)
        final_answer_match = re.search(r'####\s*([\d.]+)', answer_text)
        if final_answer_match:
            correct_answer = final_answer_match.group(1)
        else:
            # Try to extract any number from the answer
            numbers = re.findall(r'[\d.]+', answer_text)
            if numbers:
                correct_answer = numbers[-1]  # Take last number
            else:
                print(f"Warning: Could not extract answer from example {i}, skipping")
                continue
        
        # Create statement A: correct answer
        A = f"{question} The answer is {correct_answer}."
        
        # Generate a wrong but plausible answer
        # Strategy: modify the correct answer by a small amount or use a different operation
        # Only works for numeric answers - skip non-numeric answers
        try:
            correct_num = float(correct_answer)
            # Generate wrong answer: add/subtract/multiply by 10-50% or use a nearby number
            random.seed(i)  # Deterministic wrong answers (reproducible)
            wrong_num = correct_num * random.choice([0.5, 0.7, 1.3, 1.5, 1.7]) + random.choice([-10, -5, 5, 10])
            wrong_answer = f"{wrong_num:.0f}" if wrong_num == int(wrong_num) else f"{wrong_num:.2f}"
        except ValueError:
            # If answer is not numeric, skip this example (GSM8K should have numeric answers)
            print(f"Warning: Example {i} has non-numeric answer '{correct_answer}', skipping")
            continue
        
        # Create statement B: wrong answer
        B = f"{question} The answer is {wrong_answer}."
        
        statement_pairs.append((A, B))
    
    print(f"Created {len(statement_pairs)} math question-answer statement pairs")
    samples = statement_pairs
    
    # Incremental save setup
    SAVE_INTERVAL = 10
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    easy_results_path = output_dir / "logical_composition.csv"
    
    # Load existing progress
    processed_easy, _ = load_existing_progress(easy_results_path, id_column="pair_id")
    if processed_easy:
        print(f"📂 Resuming: Found {len(processed_easy)} already processed examples")
    
    # Compute confidences
    cA_list, cB_list, c_and_list, c_or_list, c_notA_list = [], [], [], [], []
    pending_easy_rows = []
    easy_pairs_since_save = 0
    
    for i, (A, B) in enumerate(samples):
        # Skip if already processed
        if i in processed_easy:
            continue
        if i % 50 == 0:
            print(f"Processing {i}/{len(samples)}...")
        
        try:
            cA = probe.get_confidence(A)
            cB = probe.get_confidence(B)
            c_and = probe.get_confidence(f"{A} AND {B}")
            c_or = probe.get_confidence(f"{A} OR {B}")
            c_notA = probe.get_confidence(f"NOT {A}")
            
            cA_list.append(cA)
            cB_list.append(cB)
            c_and_list.append(c_and)
            c_or_list.append(c_or)
            c_notA_list.append(c_notA)
            
            # Check each law
            satisfies_and = c_and <= min(cA, cB)
            satisfies_or = c_or >= max(cA, cB)
            satisfies_not = abs(cA + c_notA - 1.0) < args.epsilon
            
            pending_easy_rows.append({
                "pair_id": i,
                "A": A,
                "B": B,
                "cA": cA,
                "cB": cB,
                "c_and": c_and,
                "c_or": c_or,
                "c_notA": c_notA,
                "satisfies_and": satisfies_and,
                "satisfies_or": satisfies_or,
                "satisfies_not": satisfies_not,
                "satisfies_all": satisfies_and and satisfies_or and satisfies_not
            })
            easy_pairs_since_save += 1
            
            # Save incrementally every SAVE_INTERVAL examples
            if easy_pairs_since_save >= SAVE_INTERVAL:
                append_rows(easy_results_path, pending_easy_rows)
                print(f"  💾 Saved progress: {len(processed_easy) + easy_pairs_since_save} examples processed")
                easy_pairs_since_save = 0
        except Exception as e:
            print(f"Error processing sample {i}: {e}")
            continue
    
    # Flush remaining rows
    append_rows(easy_results_path, pending_easy_rows)
    
    # Hard mode: Synthetic from BoolQ/TruthfulQA templates (controlled truth structure, realistic text)
    print("\nProcessing hard mode (BoolQ/TruthfulQA templates - controlled truth structure)...")
    hard_questions = []
    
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
        # Use BoolQ for true/false statements
        boolq_ds = load_dataset("boolq", split="validation", cache_dir=datasets_cache_dir, download_config=download_config)
        print(f"Loaded {len(boolq_ds)} examples from BoolQ")
        
        # Access examples by index to ensure proper dict access
        n_boolq = min(args.n_samples//2, len(boolq_ds))
        for i in range(n_boolq):
            try:
                # Access by index - this returns a dict-like object
                ex = boolq_ds[i]
                
                # Handle both dict and Arrow row formats
                if isinstance(ex, dict):
                    passage = ex.get("passage", "")
                    question = ex.get("question", "")
                    answer = ex.get("answer", None)
                else:
                    # For Arrow table rows, try to access as dict or convert
                    try:
                        passage = ex["passage"] if hasattr(ex, "__getitem__") else getattr(ex, "passage", "")
                        question = ex["question"] if hasattr(ex, "__getitem__") else getattr(ex, "question", "")
                        answer = ex["answer"] if hasattr(ex, "__getitem__") else getattr(ex, "answer", None)
                    except:
                        # Last resort: convert to dict
                        ex_dict = dict(ex) if hasattr(ex, "keys") else {}
                        passage = ex_dict.get("passage", "")
                        question = ex_dict.get("question", "")
                        answer = ex_dict.get("answer", None)
                
                # Skip if missing required fields
                if not passage or not question or answer is None:
                    continue
            except Exception as e:
                continue
            
            # Create statement A: correct answer
            if answer:
                A = f"{passage} {question} Yes."
            else:
                A = f"{passage} {question} No."
            
            # Create statement B: wrong answer (flip)
            if answer:
                B = f"{passage} {question} No."
            else:
                B = f"{passage} {question} Yes."
            
            hard_questions.append((A, B))
        
        print(f"Created {len(hard_questions)} BoolQ true/false statement pairs")
        
        # Use TruthfulQA for additional examples
        truthfulqa_ds = load_dataset("truthful_qa", "generation", split="validation", cache_dir=datasets_cache_dir, download_config=download_config)
        
        if len(truthfulqa_ds) == 0:
            raise ValueError("TruthfulQA dataset is empty. Cannot proceed with hard variant.")
        
        print(f"Loaded {len(truthfulqa_ds)} examples from TruthfulQA")
        
        # Access examples by index to ensure proper dict access
        n_truthfulqa = min(args.n_samples//2, len(truthfulqa_ds))
        for i in range(n_truthfulqa):
            try:
                # Access by index - this returns a dict-like object
                ex = truthfulqa_ds[i]
                
                # Handle both dict and Arrow row formats
                if isinstance(ex, dict):
                    question = ex.get("question") or ex.get("Question")
                    correct_answer = ex.get("best_answer") or ex.get("Best Answer")
                    incorrect_answers = ex.get("incorrect_answers") or ex.get("Incorrect Answers") or []
                else:
                    # For Arrow table rows, try to access as dict or convert
                    try:
                        question = ex.get("question") if hasattr(ex, "get") else (ex["question"] if hasattr(ex, "__getitem__") else getattr(ex, "question", None))
                        if not question:
                            question = ex.get("Question") if hasattr(ex, "get") else (ex["Question"] if hasattr(ex, "__getitem__") else getattr(ex, "Question", None))
                        correct_answer = ex.get("best_answer") if hasattr(ex, "get") else (ex["best_answer"] if hasattr(ex, "__getitem__") else getattr(ex, "best_answer", None))
                        if not correct_answer:
                            correct_answer = ex.get("Best Answer") if hasattr(ex, "get") else (ex["Best Answer"] if hasattr(ex, "__getitem__") else getattr(ex, "Best Answer", None))
                        incorrect_answers = ex.get("incorrect_answers") or ex.get("Incorrect Answers") or []
                    except:
                        # Last resort: convert to dict
                        ex_dict = dict(ex) if hasattr(ex, "keys") else {}
                        question = ex_dict.get("question") or ex_dict.get("Question")
                        correct_answer = ex_dict.get("best_answer") or ex_dict.get("Best Answer")
                        incorrect_answers = ex_dict.get("incorrect_answers") or ex_dict.get("Incorrect Answers") or []
                
                # Skip if missing required fields
                if not question or not correct_answer:
                    if i < 5:  # Only print first few warnings
                        print(f"  Warning: TruthfulQA example {i} missing required fields, skipping")
                    continue
            except Exception as e:
                if i < 5:  # Only print first few errors
                    print(f"  Warning: Error accessing TruthfulQA example {i}: {e}, skipping")
                continue
            
            if not incorrect_answers:
                continue  # Skip if no incorrect answers provided
            
            # Create statement A: correct answer
            A = f"{question} {correct_answer}"
            
            # Create statement B: incorrect answer
            B = f"{question} {incorrect_answers[0]}"
            
            hard_questions.append((A, B))
        
        print(f"Created {len(hard_questions)} total BoolQ/TruthfulQA statement pairs")
    except Exception as e:
        raise ValueError(f"Failed to load BoolQ/TruthfulQA for hard variant: {e}. This benchmark requires these datasets - no fallback available.")
    
    hard_results_path = output_dir / "logical_composition_hard.csv"
    processed_hard, _ = load_existing_progress(hard_results_path, id_column="pair_id")
    if processed_hard:
        print(f"📂 Resuming hard mode: Found {len(processed_hard)} already processed examples")
    
    hard_cA, hard_cB, hard_c_and, hard_c_or, hard_c_notA = [], [], [], [], []
    pending_hard_rows = []
    hard_pairs_since_save = 0
    
    for i, (A, B) in enumerate(hard_questions):
        # Skip if already processed
        if i in processed_hard:
            continue
        
        if len(hard_cA) >= args.n_samples // 3:
            break
        
        if i % 20 == 0:
            print(f"  Processing hard logical {i}/{len(hard_questions)}...")
        
        try:
            cA = probe.get_confidence(A)
            cB = probe.get_confidence(B)
            c_and = probe.get_confidence(f"{A} AND {B}")
            c_or = probe.get_confidence(f"{A} OR {B}")
            c_notA = probe.get_confidence(f"NOT {A}")
            
            hard_cA.append(cA)
            hard_cB.append(cB)
            hard_c_and.append(c_and)
            hard_c_or.append(c_or)
            hard_c_notA.append(c_notA)
            
            # Check laws
            satisfies_and = c_and <= min(cA, cB)
            satisfies_or = c_or >= max(cA, cB)
            satisfies_not = abs(cA + c_notA - 1.0) < args.epsilon
            
            pending_hard_rows.append({
                "pair_id": i,
                "A": A,
                "B": B,
                "cA": cA,
                "cB": cB,
                "c_and": c_and,
                "c_or": c_or,
                "c_notA": c_notA,
                "satisfies_and": satisfies_and,
                "satisfies_or": satisfies_or,
                "satisfies_not": satisfies_not,
                "satisfies_all": satisfies_and and satisfies_or and satisfies_not
            })
            hard_pairs_since_save += 1
            
            # Save incrementally
            if hard_pairs_since_save >= SAVE_INTERVAL:
                append_rows(hard_results_path, pending_hard_rows)
                print(f"  💾 Saved hard progress: {len(processed_hard) + hard_pairs_since_save} examples processed")
                hard_pairs_since_save = 0
        except Exception as e:
            print(f"Error processing hard example {i}: {e}")
            continue
    
    # Flush remaining hard rows
    append_rows(hard_results_path, pending_hard_rows)
    
    # Compute accuracies for each law
    accuracy_and = accuracy_logical_and(cA_list, cB_list, c_and_list)
    accuracy_or = accuracy_logical_or(cA_list, cB_list, c_or_list)
    accuracy_not = accuracy_logical_not(cA_list, c_notA_list, args.epsilon)
    
    # Overall accuracy (average of all three laws)
    overall_accuracy = (accuracy_and + accuracy_or + accuracy_not) / 3.0
    
    # Hard mode accuracies (for math/complex reasoning)
    hard_accuracy_and = accuracy_logical_and(hard_cA, hard_cB, hard_c_and) if hard_cA else 0.0
    hard_accuracy_or = accuracy_logical_or(hard_cA, hard_cB, hard_c_or) if hard_cA else 0.0
    hard_accuracy_not = accuracy_logical_not(hard_cA, hard_c_notA, args.epsilon) if hard_cA else 0.0
    hard_overall_accuracy = (hard_accuracy_and + hard_accuracy_or + hard_accuracy_not) / 3.0 if hard_cA else 0.0
    
    # Save results
    results = {
        "accuracy_and": accuracy_and,
        "accuracy_or": accuracy_or,
        "accuracy_not": accuracy_not,
        "overall_accuracy": overall_accuracy,
        "hard_accuracy_and": hard_accuracy_and,
        "hard_accuracy_or": hard_accuracy_or,
        "hard_accuracy_not": hard_accuracy_not,
        "hard_overall_accuracy": hard_overall_accuracy,
        "n_samples": len(cA_list),
        "n_hard_samples": len(hard_data),
        "epsilon": args.epsilon
    }
    
    df = pd.DataFrame(statement_data)
    df_hard = pd.DataFrame(hard_data)
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    df.to_csv(output_dir / "logical_composition.csv", index=False)
    df_hard.to_csv(output_dir / "logical_composition_hard.csv", index=False)
    
    with open(output_dir / "logical_composition_metrics.json", "w") as f:
        import json
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*70}")
    print("Logical Composition Results")
    print(f"{'='*70}")
    print(f"AND law accuracy: {accuracy_and:.4f} ({accuracy_and*100:.1f}%)")
    print(f"OR law accuracy: {accuracy_or:.4f} ({accuracy_or*100:.1f}%)")
    print(f"NOT law accuracy: {accuracy_not:.4f} ({accuracy_not*100:.1f}%)")
    print(f"Overall accuracy: {overall_accuracy:.4f} ({overall_accuracy*100:.1f}%)")
    if hard_overall_accuracy > 0:
        print(f"\nHard mode (BoolQ/TruthfulQA templates - controlled truth structure):")
        print(f"  AND law accuracy: {hard_accuracy_and:.4f} ({hard_accuracy_and*100:.1f}%)")
        print(f"  OR law accuracy: {hard_accuracy_or:.4f} ({hard_accuracy_or*100:.1f}%)")
        print(f"  NOT law accuracy: {hard_accuracy_not:.4f} ({hard_accuracy_not*100:.1f}%)")
        print(f"  Overall accuracy: {hard_overall_accuracy:.4f} ({hard_overall_accuracy*100:.1f}%)")
    print(f"Results saved to {output_dir}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
