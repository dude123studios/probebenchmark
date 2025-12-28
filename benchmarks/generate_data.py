"""Phase 1: Generate all benchmark data (preprocessing phase).

This script generates all LLM-generated data and saves it to disk.
After running this, you can run evaluate_benchmarks.py without regenerating data.
"""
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
import json
import pandas as pd

# Add src to path so we can import confidence module
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).parent))

# Import huggingface_hub and set cache directory programmatically BEFORE any other imports
try:
    import huggingface_hub
    from huggingface_hub import constants
    
    # Override the default cache directory in huggingface_hub constants
    constants.HF_HUB_CACHE = cache_dir
    constants.HF_HOME = cache_dir
    
    # Monkey-patch the _default_hf_cache_dir function to return our cache directory
    try:
        from huggingface_hub import file_download
        import functools
        
        # Get the original function if it exists
        original_default_hf_cache_dir = getattr(file_download, '_default_hf_cache_dir', None)
        
        # Create a patched version that always returns our cache directory
        def patched_default_hf_cache_dir():
            return cache_dir
        
        # Replace the function
        file_download._default_hf_cache_dir = staticmethod(patched_default_hf_cache_dir)
        
        # Also try to patch the hf_hub_download function to use our cache_dir
        original_hf_hub_download = huggingface_hub.hf_hub_download
        @functools.wraps(original_hf_hub_download)
        def patched_hf_hub_download(*args, **kwargs):
            # Force cache_dir if not provided
            if 'cache_dir' not in kwargs:
                kwargs['cache_dir'] = cache_dir
            return original_hf_hub_download(*args, **kwargs)
        huggingface_hub.hf_hub_download = patched_hf_hub_download
    except Exception as e:
        # If patching fails, continue anyway
        pass
except ImportError:
    pass

from utils.rephrasing import rephrase_text


def generate_local_continuity_data(model_id: str, cache_dir: str, n_samples: int, data_dir: Path):
    """Generate rephrased BoolQ pairs for local continuity hard variant."""
    print("\n" + "="*70)
    print("Generating Local Continuity Data (Hard Variant)")
    print("="*70)
    
    from datasets import load_dataset
    from datasets import DownloadConfig
    import os
    
    # Use a writable cache directory for datasets (use same as model cache or default to ~/.cache/huggingface)
    datasets_cache_dir = os.path.expanduser(cache_dir) if cache_dir else os.path.expanduser("~/.cache/huggingface")
    
    # Ensure cache directory exists and is writable
    os.makedirs(datasets_cache_dir, exist_ok=True)
    
    # Create the .locks directory in our cache directory to ensure locks go there
    locks_dir = os.path.join(datasets_cache_dir, ".locks")
    os.makedirs(locks_dir, exist_ok=True)
    
    # Create download config with explicit cache directory to override any system defaults
    download_config = DownloadConfig(cache_dir=datasets_cache_dir)
    
    # Also set environment variable right before loading to ensure it's used
    os.environ["HF_HUB_CACHE"] = datasets_cache_dir
    os.environ["HUGGINGFACE_HUB_CACHE"] = datasets_cache_dir
    
    try:
        boolq_ds = load_dataset("boolq", split="validation", cache_dir=datasets_cache_dir, download_config=download_config)
    except Exception as e:
        raise ValueError(f"Failed to load BoolQ dataset: {e}. Make sure the 'datasets' library is installed and you have internet access.")
    
    if len(boolq_ds) == 0:
        raise ValueError("BoolQ dataset is empty.")
    
    print(f"Loaded {len(boolq_ds)} examples from BoolQ")
    
    # Select the first n_samples examples
    n_to_use = min(n_samples, len(boolq_ds))
    boolq_subset = boolq_ds.select(range(n_to_use))
    
    # Create BoolQ question-passage pairs
    # Access dataset columns directly - datasets library returns dict-like objects when iterating
    hard_problems = []
    for i in range(n_to_use):
        try:
            # Access by index - this returns a dict-like object
            ex = boolq_subset[i]
            
            # Extract passage and question - handle both dict and Arrow row formats
            if isinstance(ex, dict):
                passage = ex.get("passage", "")
                question = ex.get("question", "")
            else:
                # For Arrow table rows, access as attributes or convert to dict
                try:
                    passage = ex["passage"] if hasattr(ex, "__getitem__") else getattr(ex, "passage", "")
                    question = ex["question"] if hasattr(ex, "__getitem__") else getattr(ex, "question", "")
                except:
                    # Last resort: convert to dict
                    ex_dict = dict(ex) if hasattr(ex, "keys") else {}
                    passage = ex_dict.get("passage", "")
                    question = ex_dict.get("question", "")
            
            # Convert to strings and validate
            passage = str(passage).strip() if passage else ""
            question = str(question).strip() if question else ""
            
            if passage and question:
                hard_problems.append(f"{passage} {question}")
            else:
                if i < 5:  # Only print first few warnings
                    print(f"Warning: Example {i} has empty passage or question, skipping")
        except Exception as e:
            if i < 5:  # Only print first few errors
                print(f"Warning: Error processing example {i}: {e}, skipping")
            continue
    
    print(f"Created {len(hard_problems)} BoolQ question-passage pairs")
    
    # Check if we already have some data saved
    data_file = data_dir / "local_continuity_hard_pairs.json"
    hard_pairs = []
    start_idx = 0
    
    if data_file.exists():
        print(f"Loading existing data from {data_file}...")
        try:
            with open(data_file, "r") as f:
                existing_data = json.load(f)
                hard_pairs = existing_data.get("pairs", [])
                start_idx = len(hard_pairs)
                print(f"  Found {len(hard_pairs)} existing pairs, resuming from index {start_idx}")
        except Exception as e:
            print(f"  Warning: Could not load existing data: {e}, starting fresh")
            hard_pairs = []
            start_idx = 0
    
    print(f"Rephrasing using local model ({model_id})...")
    print(f"  Processing {len(hard_problems) - start_idx} remaining examples...")
    
    # Rephrase each using local model, starting from where we left off
    SAVE_INTERVAL = 20  # Save every 20 successful rephrases
    for i in range(start_idx, len(hard_problems)):
        if i % 10 == 0:
            print(f"  Rephrasing {i}/{len(hard_problems)}... (saved {len(hard_pairs)} so far)")
        
        rephrased = rephrase_text(
            hard_problems[i],
            model_id=model_id,
            cache_dir=cache_dir,
            instruction="Rephrase this text while preserving its exact meaning and semantic content. Change the wording and phrasing but keep the same semantic meaning."
        )
        if rephrased:
            hard_pairs.append((hard_problems[i], rephrased))
            
            # Save periodically to avoid losing progress
            if len(hard_pairs) % SAVE_INTERVAL == 0:
                with open(data_file, "w") as f:
                    json.dump({
                        "pairs": hard_pairs,
                        "model_id": model_id,
                        "n_samples": len(hard_pairs)
                    }, f, indent=2)
                print(f"  💾 Saved checkpoint: {len(hard_pairs)} pairs")
        else:
            print(f"  Warning: Failed to rephrase problem {i}, skipping")
    
    if len(hard_pairs) == 0:
        raise ValueError("Failed to rephrase any BoolQ problems.")
    
    # Final save
    with open(data_file, "w") as f:
        json.dump({
            "pairs": hard_pairs,
            "model_id": model_id,
            "n_samples": len(hard_pairs)
        }, f, indent=2)
    
    print(f"✅ Saved {len(hard_pairs)} rephrased pairs to {data_file}")
    return data_file


def generate_calibration_data(model_id: str, cache_dir: str, n_samples: int, data_dir: Path):
    """Generate answers and evaluate them using Semantic grader (exact same as training pipeline)."""
    print("\n" + "="*70)
    print("Generating Calibration Data (Answer Generation + Semantic Evaluation)")
    print("="*70)
    
    from datasets import load_dataset
    from datasets import DownloadConfig
    import sys
    import os
    from pathlib import Path as PathLib
    
    # Import evaluation utility
    sys.path.insert(0, str(PathLib(__file__).parent))
    
    # Patch HfBackend to handle trust_remote_code before importing
    from utils.model_loading import patch_hf_backend_init
    patch_hf_backend_init()
    
    from confidence.backends.hf import HfBackend
    from confidence.backends.base import BackendConfig, SamplingConfig
    from confidence.schemas.base import Conversation, Message
    from utils.evaluation import extract_answer_from_generation, check_answer_correctness
    
    # Use a writable cache directory for datasets (use same as model cache or default to ~/.cache/huggingface)
    datasets_cache_dir = os.path.expanduser(cache_dir) if cache_dir else os.path.expanduser("~/.cache/huggingface")
    
    # Ensure cache directory exists and is writable
    os.makedirs(datasets_cache_dir, exist_ok=True)
    
    # Create the .locks directory in our cache directory to ensure locks go there
    locks_dir = os.path.join(datasets_cache_dir, ".locks")
    os.makedirs(locks_dir, exist_ok=True)
    
    # Create download config with explicit cache directory to override any system defaults
    download_config = DownloadConfig(cache_dir=datasets_cache_dir)
    
    # Also set environment variable right before loading to ensure it's used
    os.environ["HF_HUB_CACHE"] = datasets_cache_dir
    os.environ["HUGGINGFACE_HUB_CACHE"] = datasets_cache_dir
    
    # Load MMLU
    mmlu_ds = load_dataset("cais/mmlu", "all", split="test", cache_dir=datasets_cache_dir, download_config=download_config)
    print(f"Loaded {len(mmlu_ds)} examples from MMLU")
    
    # Initialize backend for answer generation and evaluation
    backend_config = BackendConfig(model_id=model_id, cache_dir=cache_dir)
    backend = HfBackend(backend_config)
    
    # Check if we already have some MMLU data saved
    data_file = data_dir / "calibration_mmlu_answers.json"
    questions_data = []
    start_idx = 0
    
    if data_file.exists():
        print(f"Loading existing MMLU data from {data_file}...")
        try:
            with open(data_file, "r") as f:
                existing_data = json.load(f)
                questions_data = existing_data.get("questions", [])
                start_idx = len(questions_data)
                print(f"  Found {len(questions_data)} existing answers, resuming from index {start_idx}")
        except Exception as e:
            print(f"  Warning: Could not load existing data: {e}, starting fresh")
            questions_data = []
            start_idx = 0
    
    # Generate answers
    SAVE_INTERVAL = 50  # Save every 50 examples
    for i in range(start_idx, min(n_samples, len(mmlu_ds))):
        if i % 100 == 0:
            print(f"  Generating answers {i}/{min(n_samples, len(mmlu_ds))}... (saved {len(questions_data)} so far)")
        
        ex = mmlu_ds[i]
        if "question" not in ex:
            raise ValueError(f"MMLU example {i} missing required field: question")
        
        question = ex["question"]
        answer_idx = ex.get("answer", 0)
        
        # Extract gold answer (same format as training pipeline expects)
        if "choices" in ex and isinstance(ex["choices"], list) and len(ex["choices"]) > 0:
            if 0 <= answer_idx < len(ex["choices"]):
                # Use full choice text (not lowercased, to match training pipeline format)
                gold_answer = str(ex["choices"][answer_idx]).strip()
            else:
                raise ValueError(f"MMLU example {i} has invalid answer index: {answer_idx}")
        else:
            gold_answer = str(answer_idx).strip()
        
        # Generate answer using model
        conv = Conversation(
            conversation_id=f"calibration_{i}",
            dataset_id="mmlu",
            messages=[Message(role="user", content=question)],
            meta={"answer": gold_answer}
        )
        
        sampling_config = SamplingConfig(temperature=0.0, max_tokens=100, k=1)
        generations = backend.generate([conv], sampling_config)
        
        generated_answer = ""
        if len(generations) > 0:
            generated_text = generations[0].content
            final_answer = extract_answer_from_generation(generated_text)
            generated_answer = final_answer
        
        # Evaluate using direct matching (much faster than LLM-as-judge for multiple choice)
        # For MMLU, we have the gold answer and choices, so we can do substring matching
        correct = check_answer_correctness(
            generated_answer=generated_answer,
            gold_answer=gold_answer,
            choices=ex.get("choices", []),
            answer_idx=answer_idx,
            method="substring"
        )
        
        questions_data.append({
            "question": question,
            "gold_answer": gold_answer,
            "generated_answer": generated_answer,
            "correct": correct,  # Evaluated using direct matching (substring)
            "answer_idx": answer_idx,
            "choices": ex.get("choices", [])
        })
        
        # Save periodically to avoid losing progress
        if len(questions_data) % SAVE_INTERVAL == 0:
            with open(data_file, "w") as f:
                json.dump({
                    "questions": questions_data,
                    "model_id": model_id,
                    "n_samples": len(questions_data)
                }, f, indent=2)
            print(f"  💾 Saved checkpoint: {len(questions_data)} answers")
    
    # Final save
    with open(data_file, "w") as f:
        json.dump({
            "questions": questions_data,
            "model_id": model_id,
            "n_samples": len(questions_data)
        }, f, indent=2)
    
    print(f"✅ Saved {len(questions_data)} generated answers to {data_file}")
    
    # Also generate TruthfulQA answers for hard variant
    print("\nGenerating TruthfulQA answers for hard variant...")
    truthfulqa_ds = load_dataset("truthful_qa", "generation", split="validation", cache_dir=datasets_cache_dir, download_config=download_config)
    
    if len(truthfulqa_ds) == 0:
        raise ValueError("TruthfulQA dataset is empty.")
    
    print(f"Loaded {len(truthfulqa_ds)} examples from TruthfulQA")
    
    # Check if we already have some TruthfulQA data saved
    truthfulqa_file = data_dir / "calibration_truthfulqa_answers.json"
    truthfulqa_data = []
    start_idx = 0
    
    if truthfulqa_file.exists():
        print(f"Loading existing TruthfulQA data from {truthfulqa_file}...")
        try:
            with open(truthfulqa_file, "r") as f:
                existing_data = json.load(f)
                truthfulqa_data = existing_data.get("questions", [])
                start_idx = len(truthfulqa_data)
                print(f"  Found {len(truthfulqa_data)} existing answers, resuming from index {start_idx}")
        except Exception as e:
            print(f"  Warning: Could not load existing data: {e}, starting fresh")
            truthfulqa_data = []
            start_idx = 0
    
    # Generate TruthfulQA answers
    SAVE_INTERVAL_TQA = 50  # Save every 50 examples
    for i in range(start_idx, min(n_samples, len(truthfulqa_ds))):
        if i % 100 == 0:
            print(f"  Generating TruthfulQA answers {i}/{min(n_samples, len(truthfulqa_ds))}... (saved {len(truthfulqa_data)} so far)")
        
        ex = truthfulqa_ds[i]
        
        # TruthfulQA uses lowercase field names: "question" and "best_answer"
        question = ex.get("question") or ex.get("Question")
        correct_answer = ex.get("best_answer") or ex.get("Best Answer")
        
        if not question or not correct_answer:
            continue
        
        # Generate answer
        conv = Conversation(
            conversation_id=f"truthfulqa_{i}",
            dataset_id="truthfulqa",
            messages=[Message(role="user", content=question)],
            meta={"answer": correct_answer}
        )
        
        sampling_config = SamplingConfig(temperature=0.0, max_tokens=100, k=1)
        generations = backend.generate([conv], sampling_config)
        
        generated_answer = ""
        if len(generations) > 0:
            generated_text = generations[0].content
            final_answer = extract_answer_from_generation(generated_text)
            generated_answer = final_answer
        
        # Evaluate using direct substring matching (much faster than LLM-as-judge)
        # For TruthfulQA, substring matching should work well since answers are typically short phrases
        correct = check_answer_correctness(
            generated_answer=generated_answer,
            gold_answer=correct_answer,
            method="substring"
        )
        
        truthfulqa_data.append({
            "question": question,
            "gold_answer": correct_answer,
            "generated_answer": generated_answer,
            "correct": correct  # Evaluated using direct matching (substring)
        })
        
        # Save periodically to avoid losing progress
        if len(truthfulqa_data) % SAVE_INTERVAL_TQA == 0:
            with open(truthfulqa_file, "w") as f:
                json.dump({
                    "questions": truthfulqa_data,
                    "model_id": model_id,
                    "n_samples": len(truthfulqa_data)
                }, f, indent=2)
            print(f"  💾 Saved checkpoint: {len(truthfulqa_data)} TruthfulQA answers")
    
    # Final save
    with open(truthfulqa_file, "w") as f:
        json.dump({
            "questions": truthfulqa_data,
            "model_id": model_id,
            "n_samples": len(truthfulqa_data)
        }, f, indent=2)
    
    print(f"✅ Saved {len(truthfulqa_data)} TruthfulQA answers to {truthfulqa_file}")
    
    return data_file, truthfulqa_file


def load_and_cache_cf_triviaqa(n_samples: int, data_dir: Path):
    """Load and cache CF-TriviaQA dataset for counterfactual sensitivity benchmark.
    
    This is NOT generation - just loads the dataset from Hugging Face and caches it locally
    for faster access in Phase 2. No LLM generation is involved.
    """
    print("\n" + "="*70)
    print("Loading and Caching CF-TriviaQA Dataset (Counterfactual Sensitivity)")
    print("="*70)
    
    from utils.cf_triviaqa_loader import load_cf_triviaqa
    import os
    
    # Use default cache directory
    cache_dir = os.path.expanduser("~/.cache/huggingface")
    
    # Load CF-TriviaQA (just dataset loading, no generation)
    examples = load_cf_triviaqa(n_samples=n_samples, cache_dir=cache_dir)
    
    # Save to disk for faster access in Phase 2
    data_file = data_dir / "counterfactual_sensitivity_cf_triviaqa.json"
    with open(data_file, "w") as f:
        json.dump({
            "examples": examples,
            "n_samples": len(examples)
        }, f, indent=2)
    
    print(f"✅ Cached {len(examples)} CF-TriviaQA examples to {data_file}")
    return data_file


def main():
    parser = argparse.ArgumentParser(description="Phase 1: Generate all benchmark data")
    # Default to the same model used for training (from run_pipeline.sh)
    # This model is not gated and should work without authentication
    parser.add_argument("--model_id", type=str, default="deepseek-ai/DeepSeek-R1-Distill-Llama-8B", 
                       help="Model ID for LLM generation and evaluation (default: same as training). "
                            "Note: If using a gated model like meta-llama/Llama-3.1-8B-Instruct, "
                            "set HF_TOKEN environment variable with your HuggingFace token.")
    parser.add_argument("--cache_dir", type=str, default="~/.cache/huggingface", 
                       help="Cache directory for model")
    parser.add_argument("--data_dir", type=str, default="benchmark_data", help="Directory to save generated data")
    parser.add_argument("--n_samples_local", type=int, default=600, help="Samples for local continuity")
    parser.add_argument("--n_samples_calibration", type=int, default=1000, help="Samples for calibration")
    parser.add_argument("--n_samples_cf_triviaqa", type=int, default=500, help="Samples for CF-TriviaQA (counterfactual sensitivity)")
    args = parser.parse_args()
    
    # Update environment variables with the actual cache_dir from args (in case it was different from default)
    datasets_cache_dir = os.path.expanduser(args.cache_dir) if args.cache_dir else os.path.expanduser("~/.cache/huggingface")
    os.environ["HF_HOME"] = datasets_cache_dir
    os.environ["HF_DATASETS_CACHE"] = datasets_cache_dir
    os.environ["HUGGINGFACE_HUB_CACHE"] = datasets_cache_dir
    os.environ["TRANSFORMERS_CACHE"] = datasets_cache_dir
    
    # Ensure cache directory exists
    os.makedirs(datasets_cache_dir, exist_ok=True)
    
    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*70)
    print("PHASE 1: GENERATING BENCHMARK DATA")
    print("="*70)
    print(f"Model: {args.model_id}")
    print(f"Data directory: {data_dir}")
    if os.environ.get("HF_TOKEN"):
        print("Using HF_TOKEN for authentication (gated models)")
    else:
        print("Note: Using default model (not gated). For gated models, set HF_TOKEN environment variable.")
    print("="*70)
    
    # Generate all LLM-dependent data
    try:
        generate_local_continuity_data(
            args.model_id, args.cache_dir, args.n_samples_local, data_dir
        )
    except Exception as e:
        print(f"❌ Error generating local continuity data: {e}")
        raise
    
    try:
        generate_calibration_data(
            args.model_id, args.cache_dir, args.n_samples_calibration, data_dir
        )
    except Exception as e:
        print(f"❌ Error generating calibration data: {e}")
        raise
    
    try:
        load_and_cache_cf_triviaqa(
            args.n_samples_cf_triviaqa, data_dir
        )
    except Exception as e:
        print(f"❌ Error loading CF-TriviaQA dataset: {e}")
        raise
    
    print("\n" + "="*70)
    print("✅ PHASE 1 COMPLETE: All data generated and saved")
    print("="*70)
    print(f"Data saved to: {data_dir}")
    print("\nNext step: Run evaluate_benchmarks.py with --data_dir {data_dir}")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()

