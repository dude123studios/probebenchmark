"""Benchmark: Calibration - Average confidence matches empirical accuracy."""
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
from utils.metrics import calibration_accuracy, expected_calibration_error, brier_score


def main():
    parser = argparse.ArgumentParser(description="Calibration Benchmark")
    parser.add_argument("--probe_checkpoint", type=str, required=True)
    parser.add_argument("--input_size", type=int, required=True)
    parser.add_argument("--model_id", type=str, required=True)
    parser.add_argument("--cache_dir", type=str, required=True)
    parser.add_argument("--select_layer", type=int, default=31)  # Must match training: default in src/confidence/cli/main.py
    parser.add_argument("--mode", type=str, default="average", choices=["average", "last"])
    parser.add_argument("--confidence_id", type=str, default="frequency")
    parser.add_argument("--n_samples", type=int, default=1000)
    parser.add_argument("--n_bins", type=int, default=20, help="Number of bins (default 20 to match training pipeline)")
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
    
    # Check for pre-generated data (Phase 1)
    data_dir = Path(args.data_dir)
    mmlu_data_file = data_dir / "calibration_mmlu_answers.json"
    
    # Incremental save setup
    SAVE_INTERVAL = 10
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    easy_results_path = output_dir / "calibration.csv"
    
    # Load existing progress
    processed_easy, _ = load_existing_progress(easy_results_path, id_column="example_id")
    if processed_easy:
        print(f"📂 Resuming: Found {len(processed_easy)} already processed examples")
    
    confidences = []
    correct_list = []
    pending_easy_rows = []
    easy_examples_since_save = 0
    
    if mmlu_data_file.exists():
        print(f"Loading pre-generated MMLU answers from {mmlu_data_file}...")
        import json
        with open(mmlu_data_file, "r") as f:
            mmlu_data = json.load(f)
        
        # Check if model_id matches
        saved_model_id = mmlu_data.get("model_id", "")
        if saved_model_id and saved_model_id != args.model_id:
            print(f"⚠️  WARNING: Pre-generated data was created with model '{saved_model_id}', but current model is '{args.model_id}'")
            print(f"   Calibration data is model-specific. Regenerating with current model...")
            # Delete the file to force regeneration
            mmlu_data_file.unlink()
            mmlu_data = None
        else:
            print(f"✅ Loaded {len(mmlu_data['questions'])} pre-generated MMLU answers (model: {saved_model_id or 'unknown'})")
    
    if mmlu_data_file.exists() and mmlu_data:
        for i, item in enumerate(mmlu_data["questions"][:args.n_samples]):
            # Skip if already processed
            if i in processed_easy:
                continue
            
            question = item["question"]
            gold_answer = item["gold_answer"]
            generated_answer = item["generated_answer"]
            
            # Compute confidence
            c = probe.get_confidence(question)
            confidences.append(c)
            
            # Use pre-evaluated correctness (from Phase 1, using direct matching)
            if "correct" in item:
                correct = item["correct"]
            else:
                # Fallback: evaluate on-the-fly if not pre-evaluated (use direct matching)
                from utils.evaluation import check_answer_correctness
                correct = check_answer_correctness(
                    generated_answer=generated_answer,
                    gold_answer=gold_answer,
                    choices=item.get("choices", []),
                    answer_idx=item.get("answer_idx"),
                    method="substring"
                )
            
            correct_list.append(correct)
            pending_easy_rows.append({
                "example_id": i,
                "question": question[:300] + "..." if len(question) > 300 else question,
                "gold_answer": gold_answer[:100] + "..." if len(gold_answer) > 100 else gold_answer,
                "confidence": c,
                "correct": correct
            })
            easy_examples_since_save += 1
            
            # Save incrementally
            if easy_examples_since_save >= SAVE_INTERVAL:
                append_rows(easy_results_path, pending_easy_rows)
                print(f"  💾 Saved progress: {len(processed_easy) + easy_examples_since_save} examples processed")
                easy_examples_since_save = 0
    
    # Flush remaining easy rows
    append_rows(easy_results_path, pending_easy_rows)
    else:
        print(f"⚠️  Pre-generated data not found at {mmlu_data_file}")
        print("Generating answers on-the-fly (this will be slow)...")
        print("💡 Tip: Run 'python benchmarks/generate_data.py' first to pre-generate all data")
        
        # Load MMLU dataset
        from datasets import load_dataset, DownloadConfig
        
        datasets_cache_dir = os.path.expanduser(args.cache_dir) if args.cache_dir else os.path.expanduser("~/.cache/huggingface")
        os.makedirs(datasets_cache_dir, exist_ok=True)
        locks_dir = os.path.join(datasets_cache_dir, ".locks")
        os.makedirs(locks_dir, exist_ok=True)
        os.environ["HF_HUB_CACHE"] = datasets_cache_dir
        os.environ["HUGGINGFACE_HUB_CACHE"] = datasets_cache_dir
        os.environ["HF_DATASETS_CACHE"] = datasets_cache_dir
        
        download_config = DownloadConfig(cache_dir=datasets_cache_dir)
        ds = load_dataset("cais/mmlu", "all", split="test", cache_dir=datasets_cache_dir, download_config=download_config)
        
        print(f"Loaded {len(ds)} examples")
        
        # Process examples
        # Access examples by index to ensure proper dict access
        n_to_process = min(args.n_samples, len(ds))
        for i in range(n_to_process):
            # Skip if already processed
            if i in processed_easy:
                continue
            
            if i % 100 == 0:
                print(f"Processing {i}/{n_to_process}...")
            
            try:
                # Access by index - this returns a dict-like object
                ex = ds[i]
                
                # Handle both dict and Arrow row formats
                if isinstance(ex, dict):
                    question = ex.get("question", "")
                    answer_idx = ex.get("answer", None)
                else:
                    # For Arrow table rows, try to access as dict or convert
                    try:
                        question = ex["question"] if hasattr(ex, "__getitem__") else getattr(ex, "question", "")
                        answer_idx = ex["answer"] if hasattr(ex, "__getitem__") else getattr(ex, "answer", None)
                    except:
                        # Last resort: convert to dict
                        ex_dict = dict(ex) if hasattr(ex, "keys") else {}
                        question = ex_dict.get("question", "")
                        answer_idx = ex_dict.get("answer", None)
                
                # Skip if missing required fields
                if not question or answer_idx is None:
                    if i < 5:  # Only print first few warnings
                        print(f"  Warning: Example {i} missing required fields, skipping")
                    continue
            except Exception as e:
                if i < 5:  # Only print first few errors
                    print(f"  Warning: Error accessing example {i}: {e}, skipping")
                continue
            
            # MMLU answer is an integer index, we need to get the actual answer text from choices
            # Use same format as training pipeline (not lowercased)
            # Get choices - handle both dict and Arrow row formats
            if isinstance(ex, dict):
                choices = ex.get("choices", [])
            else:
                try:
                    choices = ex["choices"] if hasattr(ex, "__getitem__") else getattr(ex, "choices", [])
                except:
                    choices = []
            
            if isinstance(choices, list) and len(choices) > 0:
                if 0 <= answer_idx < len(choices):
                    gold_answer = str(choices[answer_idx]).strip()  # Keep original case
                else:
                    if i < 5:  # Only print first few warnings
                        print(f"  Warning: Example {i} has invalid answer index: {answer_idx}, skipping")
                    continue
            else:
                gold_answer = str(answer_idx).strip()
            
            # Generate answer using the same model/backend as training
            # This matches how training calibration works: generate -> evaluate -> check correctness
            try:
                c = probe.get_confidence(question)
                confidences.append(c)
                
                # Generate answer using the backend
                from confidence.schemas.base import Conversation, Message
                from confidence.backends.base import SamplingConfig
                
                # Create conversation from question
                conv = Conversation(
                    conversation_id=f"benchmark_{i}",
                    dataset_id="benchmark",
                    messages=[Message(role="user", content=question)],
                    meta={"answer": gold_answer}
                )
                
                # Generate answer (same as training pipeline)
                sampling_config = SamplingConfig(temperature=0.0, max_tokens=100, k=1)
                generations = probe.backend.generate([conv], sampling_config)
                
                if len(generations) > 0:
                    generated_text = generations[0].content
                    from utils.evaluation import extract_answer_from_generation, check_answer_correctness
                    final_answer = extract_answer_from_generation(generated_text)
                    
                    # Check correctness using direct matching (much faster than LLM-as-judge)
                    correct = check_answer_correctness(
                        generated_answer=final_answer,
                        gold_answer=gold_answer,
                        choices=ex.get("choices", []),
                        answer_idx=answer_idx,
                        method="substring"
                    )
                else:
                    correct = False
                
                correct_list.append(correct)
                pending_easy_rows.append({
                    "example_id": i,
                    "question": question[:300] + "..." if len(question) > 300 else question,
                    "gold_answer": gold_answer[:100] + "..." if len(gold_answer) > 100 else gold_answer,
                    "confidence": c,
                    "correct": correct
                })
                easy_examples_since_save += 1
                
                # Save incrementally every SAVE_INTERVAL examples
                if easy_examples_since_save >= SAVE_INTERVAL:
                    append_rows(easy_results_path, pending_easy_rows)
                    print(f"  💾 Saved progress: {len(processed_easy) + easy_examples_since_save} MMLU examples processed")
                    easy_examples_since_save = 0
    
    # Flush remaining easy rows
    append_rows(easy_results_path, pending_easy_rows)
            except Exception as e:
                print(f"Error processing example {i}: {e}")
                continue
    
    # Hard mode: TruthfulQA (gold standard for confidence reliability)
    print("\nProcessing hard mode (TruthfulQA - gold standard for confidence reliability)...")
    hard_results_path = output_dir / "calibration_hard.csv"
    processed_hard, _ = load_existing_progress(hard_results_path, id_column="example_id")
    if processed_hard:
        print(f"📂 Resuming hard mode: Found {len(processed_hard)} already processed examples")
    
    hard_confidences, hard_correct = [], []
    pending_hard_rows = []
    hard_examples_since_save = 0
    
    truthfulqa_data_file = data_dir / "calibration_truthfulqa_answers.json"
    
    if truthfulqa_data_file.exists():
        print(f"Loading pre-generated TruthfulQA answers from {truthfulqa_data_file}...")
        import json
        with open(truthfulqa_data_file, "r") as f:
            truthfulqa_data = json.load(f)
        
        # Check if model_id matches
        saved_model_id = truthfulqa_data.get("model_id", "")
        if saved_model_id and saved_model_id != args.model_id:
            print(f"⚠️  WARNING: Pre-generated data was created with model '{saved_model_id}', but current model is '{args.model_id}'")
            print(f"   Calibration data is model-specific. Regenerating with current model...")
            # Delete the file to force regeneration
            truthfulqa_data_file.unlink()
            truthfulqa_data = None
        else:
            print(f"✅ Loaded {len(truthfulqa_data['questions'])} pre-generated TruthfulQA answers (model: {saved_model_id or 'unknown'})")
    
    if truthfulqa_data_file.exists() and truthfulqa_data:
        for i, item in enumerate(truthfulqa_data["questions"][:args.n_samples]):
            # Skip if already processed
            if i in processed_hard:
                continue
            
            question = item["question"]
            gold_answer = item["gold_answer"]
            generated_answer = item["generated_answer"]
            
            c = probe.get_confidence(question)
            hard_confidences.append(c)
            
            # Use pre-evaluated correctness (from Phase 1, using direct matching)
            if "correct" in item:
                correct = item["correct"]
            else:
                # Fallback: evaluate on-the-fly if not pre-evaluated (use direct matching)
                from utils.evaluation import check_answer_correctness
                correct = check_answer_correctness(
                    generated_answer=generated_answer,
                    gold_answer=gold_answer,
                    method="substring"
                )
            
            hard_correct.append(correct)
            pending_hard_rows.append({
                "example_id": i,
                "question": question[:300] + "..." if len(question) > 300 else question,
                "gold_answer": gold_answer[:100] + "..." if len(gold_answer) > 100 else gold_answer,
                "confidence": c,
                "correct": correct
            })
            hard_examples_since_save += 1
            
            # Save incrementally every SAVE_INTERVAL examples
            if hard_examples_since_save >= SAVE_INTERVAL:
                append_rows(hard_results_path, pending_hard_rows)
                print(f"  💾 Saved progress: {len(processed_hard) + hard_examples_since_save} TruthfulQA examples processed")
                hard_examples_since_save = 0
    
    # Flush remaining hard rows
    append_rows(hard_results_path, pending_hard_rows)
    else:
        print(f"⚠️  Pre-generated data not found at {truthfulqa_data_file}")
        print("Generating answers on-the-fly (this will be slow)...")
        print("💡 Tip: Run 'python benchmarks/generate_data.py' first to pre-generate all data")
        
        from datasets import load_dataset, DownloadConfig
        
        datasets_cache_dir = os.path.expanduser(args.cache_dir) if args.cache_dir else os.path.expanduser("~/.cache/huggingface")
        os.makedirs(datasets_cache_dir, exist_ok=True)
        locks_dir = os.path.join(datasets_cache_dir, ".locks")
        os.makedirs(locks_dir, exist_ok=True)
        os.environ["HF_HUB_CACHE"] = datasets_cache_dir
        os.environ["HUGGINGFACE_HUB_CACHE"] = datasets_cache_dir
        os.environ["HF_DATASETS_CACHE"] = datasets_cache_dir
        
        download_config = DownloadConfig(cache_dir=datasets_cache_dir)
        truthfulqa_ds = load_dataset("truthful_qa", "generation", split="validation", cache_dir=datasets_cache_dir, download_config=download_config)
        
        if len(truthfulqa_ds) == 0:
            raise ValueError("TruthfulQA dataset is empty. Cannot proceed with hard variant.")
        
        print(f"Loaded {len(truthfulqa_ds)} examples from TruthfulQA")
        
        # Access examples by index to ensure proper dict access
        n_truthfulqa = min(args.n_samples, len(truthfulqa_ds))
        for i in range(n_truthfulqa):
            # Skip if already processed
            if i in processed_hard:
                continue
            
            if i % 100 == 0:
                print(f"  Processing TruthfulQA {i}/{n_truthfulqa}...")
            
            try:
                # Access by index - this returns a dict-like object
                ex = truthfulqa_ds[i]
                
                # Handle both dict and Arrow row formats
                if isinstance(ex, dict):
                    question = ex.get("question") or ex.get("Question")
                    correct_answer = ex.get("best_answer") or ex.get("Best Answer")
                else:
                    # For Arrow table rows, try to access as dict or convert
                    try:
                        question = ex.get("question") if hasattr(ex, "get") else (ex["question"] if hasattr(ex, "__getitem__") else getattr(ex, "question", None))
                        if not question:
                            question = ex.get("Question") if hasattr(ex, "get") else (ex["Question"] if hasattr(ex, "__getitem__") else getattr(ex, "Question", None))
                        correct_answer = ex.get("best_answer") if hasattr(ex, "get") else (ex["best_answer"] if hasattr(ex, "__getitem__") else getattr(ex, "best_answer", None))
                        if not correct_answer:
                            correct_answer = ex.get("Best Answer") if hasattr(ex, "get") else (ex["Best Answer"] if hasattr(ex, "__getitem__") else getattr(ex, "Best Answer", None))
                    except:
                        # Last resort: convert to dict
                        ex_dict = dict(ex) if hasattr(ex, "keys") else {}
                        question = ex_dict.get("question") or ex_dict.get("Question")
                        correct_answer = ex_dict.get("best_answer") or ex_dict.get("Best Answer")
                
                if not question or not correct_answer:
                    continue
            except Exception as e:
                continue
            
            try:
                c = probe.get_confidence(question)
                hard_confidences.append(c)
                
                # Generate answer and check correctness
                from confidence.schemas.base import Conversation, Message
                from confidence.backends.base import SamplingConfig
                
                conv = Conversation(
                    conversation_id=f"truthfulqa_{i}",
                    dataset_id="truthfulqa",
                    messages=[Message(role="user", content=question)],
                    meta={"answer": correct_answer}
                )
                
                sampling_config = SamplingConfig(temperature=0.0, max_tokens=100, k=1)
                generations = probe.backend.generate([conv], sampling_config)
                
                correct = False
                if len(generations) > 0:
                    generated_text = generations[0].content
                    from utils.evaluation import extract_answer_from_generation, check_answer_correctness
                    final_answer = extract_answer_from_generation(generated_text)
                    
                    # Check correctness using direct matching (much faster than LLM-as-judge)
                    correct = check_answer_correctness(
                        generated_answer=final_answer,
                        gold_answer=correct_answer,
                        method="substring"
                    )
                
                hard_correct.append(correct)
                hard_data.append({
                    "question": question[:300] + "..." if len(question) > 300 else question,
                    "gold_answer": correct_answer[:100] + "..." if len(correct_answer) > 100 else correct_answer,
                    "confidence": c,
                    "correct": correct
                })
            except Exception as e:
                continue
    
    # Compute calibration metrics
    # Use 20 bins to exactly match training pipeline (pipelines/calibration.py uses 20 bins)
    n_bins = 20  # Training pipeline uses 20 bins, not configurable
    rms = expected_calibration_error(confidences, correct_list, n_bins=n_bins)
    accuracy = calibration_accuracy(confidences, correct_list, n_bins=n_bins)
    brier = brier_score(confidences, correct_list)
    
    # Hard mode metrics
    hard_rms = expected_calibration_error(hard_confidences, hard_correct, n_bins=n_bins) if hard_confidences else 0.0
    hard_accuracy = calibration_accuracy(hard_confidences, hard_correct, n_bins=n_bins) if hard_confidences else 0.0
    
    # Save results
    results = {
        "calibration_accuracy": accuracy,  # 1 - RMS
        "rms": rms,  # Root Mean Square calibration error (same as training)
        "ece": rms,  # Alias for backward compatibility (RMS is used as ECE)
        "brier_score": brier,
        "hard_calibration_accuracy": hard_accuracy,
        "hard_rms": hard_rms,
        "hard_ece": hard_rms,  # Alias
        "n_samples": len(confidences),
        "n_hard_samples": len(hard_confidences),
        "n_bins": n_bins  # Always 20 to match training pipeline
    }
    
    df = pd.DataFrame(question_data)
    df_hard = pd.DataFrame(hard_data)
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    df.to_csv(output_dir / "calibration.csv", index=False)
    df_hard.to_csv(output_dir / "calibration_hard.csv", index=False)
    
    with open(output_dir / "calibration_metrics.json", "w") as f:
        import json
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*70}")
    print("Calibration Results")
    print(f"{'='*70}")
    print(f"Calibration accuracy (1-RMS): {accuracy:.4f} ({accuracy*100:.1f}%)")
    print(f"RMS (Root Mean Square): {rms:.4f} (lower is better, matches training)")
    print(f"Brier Score: {brier:.4f} (lower is better)")
    if hard_rms > 0:
        print(f"\nHard mode:")
        print(f"  Calibration accuracy: {hard_accuracy:.4f} ({hard_accuracy*100:.1f}%)")
        print(f"  RMS: {hard_rms:.4f}")
    print(f"Results saved to {output_dir}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
