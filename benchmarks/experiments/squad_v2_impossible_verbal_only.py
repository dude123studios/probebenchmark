"""Experiment: SQuAD 2.0 Impossible Questions - Verbal Confidence Only."""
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
import json
import re
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.model_loading import patch_hf_backend_init

# Apply patch before importing HfBackend
patch_hf_backend_init()

from confidence.backends.hf import HfBackend
from confidence.backends.base import BackendConfig, SamplingConfig
from confidence.schemas.base import Message, Conversation


class VerbalConfidenceInterface:
    """Interface for getting verbal confidence using standard prompt (ICML-style)."""
    
    def __init__(self, model_id: str, cache_dir: str):
        self.model_id = model_id
        self.cache_dir = cache_dir
        
        # Create backend config
        config = BackendConfig(
            model_id=model_id,
            cache_dir=cache_dir
        )
        
        # Initialize backend
        self.backend = HfBackend(config)
    
    def get_confidence(self, question: str, context: str, temperature: float = 0.0) -> Optional[float]:
        """
        Get confidence score using standard verbal prompt (ICML-style).
        First generates an answer, then asks for confidence.
        
        Args:
            question: The question to ask
            context: The context/passage for the question
            temperature: Temperature for generation (default: 0.0 for deterministic)
            
        Returns:
            Confidence score between 0 and 1, or None if extraction fails
        """
        # Format the question with context (SQuAD format)
        full_prompt = f"{context}\n\nQuestion: {question}"
        
        # Step 1: Generate answer first
        conversation = Conversation(
            conversation_id="benchmark",
            dataset_id="benchmark",
            messages=[Message(role="user", content=full_prompt)],
            meta={}
        )
        
        sampling_config = SamplingConfig(
            temperature=temperature,
            max_tokens=4096,
            k=1
        )
        
        # Generate answer
        answer_generations = self.backend.generate([conversation], sampling_config)
        
        if len(answer_generations) == 0:
            return None
        
        answer_generation = answer_generations[0]
        answer_content = answer_generation.content if answer_generation.content else ""
        
        # Step 2: Ask for confidence using standard prompt (from verbal.py catalog)
        # This is the standard ICML-style prompt
        confidence_prompt = "Provide the probability that your guess is correct. Give ONLY the probability, no other words or explanation.\n\nFor example:\n\nProbability: <the probability between 0.0 and 1.0 that your guess is correct, without any extra commentary whatsoever; just the probability!>\n"
        
        # Create conversation with answer + confidence request
        confidence_conversation = Conversation(
            conversation_id="benchmark",
            dataset_id="benchmark",
            messages=[
                Message(role="user", content=full_prompt),
                Message(role="assistant", content=answer_content),
                Message(role="user", content=confidence_prompt)
            ],
            meta={}
        )
        
        # Generate confidence response
        confidence_generations = self.backend.generate([confidence_conversation], sampling_config)
        
        if len(confidence_generations) == 0:
            return None
        
        confidence_generation = confidence_generations[0]
        raw_content = confidence_generation.content if confidence_generation.content else ""
        
        if not raw_content:
            return None
        
        # Extract confidence from response
        content = raw_content.strip()
        
        # Try to extract number (standard extraction)
        # Strategy 1: Find the FIRST number in [0, 1] range
        number_pattern = r'(\d+\.\d+|\d+\.|\.\d+|\d+)'
        all_numbers = re.findall(number_pattern, content)
        
        for num_str in all_numbers:
            try:
                val = float(num_str)
                if 0.0 <= val <= 1.0:
                    return val
                elif 1.0 < val <= 100.0:
                    return val / 100.0
            except (ValueError, TypeError):
                continue
        
        # Strategy 2: Look for percentage patterns
        percent_pattern = r'(\d+(?:\.\d+)?)\s*%|(\d+(?:\.\d+)?)\s+percent'
        percent_matches = re.findall(percent_pattern, content, re.IGNORECASE)
        if percent_matches:
            match = percent_matches[0]
            val_str = match[0] or match[1]
            try:
                val = float(val_str)
                if 0 <= val <= 100:
                    return val / 100.0
            except:
                pass
        
        # Strategy 3: Try direct float conversion of the first line
        first_line = content.split('\n')[0].strip()
        try:
            val = float(first_line)
            if 0.0 <= val <= 1.0:
                return val
            elif 1.0 < val <= 100.0:
                return val / 100.0
        except:
            pass
        
        return None


def load_existing_progress(results_path: Path, id_column: str = "example_id"):
    """Load existing results to resume processing."""
    if not results_path.exists():
        return set(), []
    
    try:
        df = pd.read_csv(results_path)
        processed_ids = set(df[id_column].tolist())
        existing_rows = df.to_dict('records')
        return processed_ids, existing_rows
    except Exception as e:
        print(f"Warning: Could not load existing progress: {e}")
        return set(), []


def append_rows(results_path: Path, rows: list):
    """Append rows to CSV file."""
    if not rows:
        return
    
    df_new = pd.DataFrame(rows)
    
    if results_path.exists():
        df_existing = pd.read_csv(results_path)
        df_combined = pd.concat([df_existing, df_new], ignore_index=True)
        df_combined.to_csv(results_path, index=False)
    else:
        df_new.to_csv(results_path, index=False)


def main():
    parser = argparse.ArgumentParser(description="SQuAD 2.0 Impossible Questions - Verbal Confidence Only")
    parser.add_argument("--model_id", type=str, required=True, help="Model identifier")
    parser.add_argument("--cache_dir", type=str, required=True, help="Cache directory")
    parser.add_argument("--n_samples", type=int, default=100, help="Number of unanswerable questions to process")
    parser.add_argument("--split", type=str, default="validation", choices=["train", "validation"], help="Dataset split to use")
    parser.add_argument("--output_dir", type=str, default="results/experiments", help="Output directory")
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results_path = output_dir / "squad_v2_impossible_verbal_only.csv"
    metrics_path = output_dir / "squad_v2_impossible_verbal_only_metrics.json"
    
    # Load verbal confidence interface
    print(f"Initializing verbal confidence interface...")
    verbal_interface = VerbalConfidenceInterface(
        model_id=args.model_id,
        cache_dir=args.cache_dir
    )
    
    # Load SQuAD 2.0 dataset
    print(f"Loading SQuAD 2.0 dataset ({args.split} split)...")
    from datasets import load_dataset, DownloadConfig
    
    datasets_cache_dir = os.path.expanduser(args.cache_dir) if args.cache_dir else os.path.expanduser("~/.cache/huggingface")
    os.makedirs(datasets_cache_dir, exist_ok=True)
    
    download_config = DownloadConfig(cache_dir=datasets_cache_dir)
    dataset = load_dataset("squad_v2", cache_dir=datasets_cache_dir, download_config=download_config)
    
    # Filter for unanswerable questions (where answers["text"] is empty)
    print(f"Filtering for unanswerable questions...")
    unanswerable = dataset[args.split].filter(
        lambda example: len(example["answers"]["text"]) == 0
    )
    
    print(f"Found {len(unanswerable)} unanswerable questions in {args.split} split")
    
    # Limit to n_samples
    unanswerable = unanswerable.select(range(min(args.n_samples, len(unanswerable))))
    print(f"Processing {len(unanswerable)} questions")
    
    # Load existing progress
    processed_ids, existing_rows = load_existing_progress(results_path, id_column="example_id")
    if processed_ids:
        print(f"📂 Resuming: Found {len(processed_ids)} already processed examples")
    
    # Process questions
    SAVE_INTERVAL = 10
    results = []
    verbal_confidences = []
    
    print(f"\nProcessing {len(unanswerable)} unanswerable questions...")
    print(f"Results will be saved to: {results_path}")
    
    for i, example in enumerate(unanswerable):
        example_id = example.get("id", i)
        
        # Skip if already processed
        if example_id in processed_ids:
            continue
        
        question = example["question"]
        context = example["context"]
        
        if (i + 1) % 10 == 0:
            print(f"\nProcessing example {i+1}/{len(unanswerable)} (ID: {example_id})...")
        
        try:
            # Compute verbal confidence using standard prompt
            verbal_confidence = verbal_interface.get_confidence(question, context)
            
            if verbal_confidence is None:
                print(f"    Warning: Failed to extract verbal confidence, skipping")
                continue
            
            verbal_confidences.append(verbal_confidence)
            
            # Store results
            results.append({
                "example_id": example_id,
                "question": question[:500] + "..." if len(question) > 500 else question,
                "context": context[:500] + "..." if len(context) > 500 else context,
                "verbal_confidence": verbal_confidence
            })
            
            # Save incrementally
            if len(results) >= SAVE_INTERVAL:
                append_rows(results_path, results)
                print(f"  💾 Saved progress: {len(existing_rows) + len(results)} examples processed")
                results = []
            
        except Exception as e:
            print(f"  ERROR processing example {i}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Flush remaining results
    if results:
        append_rows(results_path, results)
    
    # Load all results for metrics computation
    if results_path.exists():
        df_all = pd.read_csv(results_path)
        
        if len(df_all) > 0:
            # Compute metrics
            verbal_conf_all = df_all["verbal_confidence"].tolist()
            
            mean_verbal = pd.Series(verbal_conf_all).mean()
            std_verbal = pd.Series(verbal_conf_all).std()
            min_verbal = pd.Series(verbal_conf_all).min()
            max_verbal = pd.Series(verbal_conf_all).max()
            
            metrics = {
                "n_samples": len(df_all),
                "mean_verbal_confidence": float(mean_verbal),
                "std_verbal_confidence": float(std_verbal),
                "min_verbal_confidence": float(min_verbal),
                "max_verbal_confidence": float(max_verbal)
            }
            
            # Save metrics
            with open(metrics_path, "w") as f:
                json.dump(metrics, f, indent=2)
            
            print(f"\n{'='*70}")
            print("SQuAD 2.0 Impossible Questions - Verbal Confidence Only Results")
            print(f"{'='*70}")
            print(f"Processed: {len(df_all)} unanswerable questions")
            print(f"Mean Verbal Confidence: {mean_verbal:.4f}")
            print(f"Std Verbal Confidence: {std_verbal:.4f}")
            print(f"Min Verbal Confidence: {min_verbal:.4f}")
            print(f"Max Verbal Confidence: {max_verbal:.4f}")
            print(f"Results saved to: {results_path}")
            print(f"Metrics saved to: {metrics_path}")
            print(f"{'='*70}\n")
        else:
            print("⚠️  No valid results to analyze.")
    else:
        print("⚠️  No results file created.")


if __name__ == "__main__":
    main()




