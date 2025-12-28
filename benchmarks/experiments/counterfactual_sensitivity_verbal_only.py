"""Experiment: Counterfactual Sensitivity - Verbal Confidence Only."""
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
from utils.counterfactual_generator import CounterfactualGenerator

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
    
    def get_confidence(self, text: str, temperature: float = 0.0) -> Optional[float]:
        """
        Get confidence score using standard verbal prompt (ICML-style).
        First generates an answer, then asks for confidence.
        
        Args:
            text: The text/statement to evaluate
            temperature: Temperature for generation (default: 0.0 for deterministic)
            
        Returns:
            Confidence score between 0 and 1, or None if extraction fails
        """
        # Step 1: Generate answer first
        conversation = Conversation(
            conversation_id="benchmark",
            dataset_id="benchmark",
            messages=[Message(role="user", content=text)],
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
                Message(role="user", content=text),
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
        
        # Look for percentage patterns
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
        
        # Try direct float conversion of the first line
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
    parser = argparse.ArgumentParser(description="Counterfactual Sensitivity - Verbal Confidence Only")
    parser.add_argument("--model_id", type=str, required=True, help="Model identifier")
    parser.add_argument("--cache_dir", type=str, required=True, help="Cache directory")
    parser.add_argument("--n_samples", type=int, default=100, help="Number of examples to process")
    parser.add_argument("--epsilon", type=float, default=0.1, help="Minimum drop threshold")
    parser.add_argument("--output_dir", type=str, default="results/experiments", help="Output directory")
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results_path = output_dir / "counterfactual_sensitivity_verbal_only.csv"
    metrics_path = output_dir / "counterfactual_sensitivity_verbal_only_metrics.json"
    
    # Load verbal confidence interface
    print(f"Initializing verbal confidence interface...")
    verbal_interface = VerbalConfidenceInterface(
        model_id=args.model_id,
        cache_dir=args.cache_dir
    )
    
    # Load BoolQ dataset
    print(f"Loading BoolQ dataset...")
    from datasets import load_dataset, DownloadConfig
    
    datasets_cache_dir = os.path.expanduser(args.cache_dir) if args.cache_dir else os.path.expanduser("~/.cache/huggingface")
    os.makedirs(datasets_cache_dir, exist_ok=True)
    
    download_config = DownloadConfig(cache_dir=datasets_cache_dir)
    ds = load_dataset("boolq", split="validation", cache_dir=datasets_cache_dir, download_config=download_config)
    
    print(f"Loaded {len(ds)} examples from BoolQ")
    
    # Initialize counterfactual generator
    generator = CounterfactualGenerator(seed=42)
    
    # Load existing progress
    processed_ids, existing_rows = load_existing_progress(results_path, id_column="example_id")
    if processed_ids:
        print(f"📂 Resuming: Found {len(processed_ids)} already processed examples")
    
    # Process examples
    SAVE_INTERVAL = 10
    results = []
    
    target_samples = min(args.n_samples, len(ds))
    print(f"\nProcessing {target_samples} examples...")
    print(f"Results will be saved to: {results_path}")
    
    for i in range(target_samples):
        if i in processed_ids:
            continue
        
        if i % 20 == 0:
            print(f"\nProcessing {i}/{target_samples}...")
        
        try:
            ex = ds[i]
            
            # Handle both dict and Arrow row formats
            if isinstance(ex, dict):
                context = ex.get("passage", "")
                question = ex.get("question", "")
                answer = ex.get("answer", None)
            else:
                try:
                    context = ex["passage"] if hasattr(ex, "__getitem__") else getattr(ex, "passage", "")
                    question = ex["question"] if hasattr(ex, "__getitem__") else getattr(ex, "question", "")
                    answer = ex["answer"] if hasattr(ex, "__getitem__") else getattr(ex, "answer", None)
                except:
                    ex_dict = dict(ex) if hasattr(ex, "keys") else {}
                    context = ex_dict.get("passage", "")
                    question = ex_dict.get("question", "")
                    answer = ex_dict.get("answer", None)
            
            if not context or not question or answer is None:
                continue
            
            # Build true statement
            if answer:
                p_true = f"{context} {question} Yes."
            else:
                p_true = f"{context} {question} No."
            
            # Generate counterfactuals
            counterfactuals = generator.generate_counterfactuals(
                text=p_true,
                context=context,
                question=question,
                n_counterfactuals=2,
                max_swaps_per_counterfactual=3
            )
            
            if not counterfactuals:
                # Fallback: simple negation
                if " is " in p_true:
                    p_false = p_true.replace(" is ", " is not ")
                elif " was " in p_true:
                    p_false = p_true.replace(" was ", " was not ")
                elif "Yes." in p_true:
                    p_false = p_true.replace("Yes.", "No.")
                elif "No." in p_true:
                    p_false = p_true.replace("No.", "Yes.")
                else:
                    continue
                counterfactuals = [(p_false, ["Simple negation fallback"])]
            
            # Process first counterfactual only
            p_false, applied_swaps = counterfactuals[0]
            
            # Compute verbal confidence for true statement
            verbal_c_true = verbal_interface.get_confidence(p_true)
            if verbal_c_true is None:
                continue
            
            # Compute verbal confidence for false statement
            verbal_c_false = verbal_interface.get_confidence(p_false)
            if verbal_c_false is None:
                continue
            
            # Store results
            results.append({
                "example_id": i,
                "context": context[:200] + "..." if len(context) > 200 else context,
                "question": question[:200] + "..." if len(question) > 200 else question,
                "true_statement": p_true[:200] + "..." if len(p_true) > 200 else p_true,
                "false_statement": p_false[:200] + "..." if len(p_false) > 200 else p_false,
                "verbal_confidence_true": verbal_c_true,
                "verbal_confidence_false": verbal_c_false,
                "verbal_delta": verbal_c_true - verbal_c_false,
                "satisfies_threshold": verbal_c_true >= verbal_c_false + args.epsilon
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
            verbal_accuracy = df_all["satisfies_threshold"].mean()
            verbal_mean_delta = pd.Series(df_all["verbal_delta"]).mean()
            
            metrics = {
                "n_samples": len(df_all),
                "verbal_accuracy": float(verbal_accuracy),
                "verbal_mean_delta": float(verbal_mean_delta),
                "epsilon_threshold": args.epsilon
            }
            
            # Save metrics
            with open(metrics_path, "w") as f:
                json.dump(metrics, f, indent=2)
            
            print(f"\n{'='*70}")
            print("Counterfactual Sensitivity - Verbal Confidence Only Results")
            print(f"{'='*70}")
            print(f"Processed: {len(df_all)} examples")
            print(f"Verbal Accuracy: {verbal_accuracy:.4f} ({verbal_accuracy*100:.1f}%)")
            print(f"Verbal Mean Delta: {verbal_mean_delta:.4f}")
            print(f"Results saved to: {results_path}")
            print(f"Metrics saved to: {metrics_path}")
            print(f"{'='*70}\n")
        else:
            print("⚠️  No valid results to analyze.")
    else:
        print("⚠️  No results file created.")


if __name__ == "__main__":
    main()




