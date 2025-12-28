"""Experiment: Counterfactual Sensitivity with Verbal Confidence - Comparing Probe vs Verbal on Counterfactual Pairs."""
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
from utils.probe_interface import create_probe_interface
from utils.model_loading import patch_hf_backend_init
from utils.counterfactual_generator import CounterfactualGenerator

# Apply patch before importing HfBackend
patch_hf_backend_init()

from confidence.backends.hf import HfBackend
from confidence.backends.base import BackendConfig, SamplingConfig
from confidence.schemas.base import Message, Conversation


class VerbalConfidenceInterface:
    """Interface for getting verbal confidence (LLM self-assessment) from text."""
    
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
    
    def get_confidence(self, text: str, max_length: int = 50, temperature: float = 0.0) -> Optional[float]:
        """
        Get confidence score from LLM's self-assessment.
        Asks for confidence FIRST before generating an answer, then stops generation immediately.
        
        Args:
            text: The text/statement to evaluate
            max_length: Maximum tokens for generation (kept small to stop early)
            temperature: Temperature for generation (default: 0.0 for deterministic)
            
        Returns:
            Confidence score between 0 and 1, or None if extraction fails
        """
        # VERY FORCEFUL prompt to get confidence FIRST
        confidence_prompt = f"""Problem: {text}

CRITICAL: You MUST output your confidence score FIRST before anything else.

Your confidence must be a single number between 0.0 and 1.0.

MANDATORY FORMAT:
- The FIRST character of your response MUST be a digit (0-9) or decimal point (.)
- Output ONLY the number, nothing else before it
- NO words, NO explanation, NO prefix - just the number
- The number must be between 0.0 and 1.0

DO NOT write any text. DO NOT explain. Start immediately with the number:"""
        
        conversation = Conversation(
            conversation_id="benchmark",
            dataset_id="benchmark",
            messages=[Message(role="user", content=confidence_prompt)],
            meta={}
        )
        
        # Generate response - model should output confidence first
        sampling_config = SamplingConfig(
            temperature=temperature,
            max_tokens=max_length,
            k=1
        )
        
        generations = self.backend.generate([conversation], sampling_config)
        
        if len(generations) == 0:
            return None
        
        confidence_generation = generations[0]
        raw_content = confidence_generation.content if confidence_generation.content else ""
        
        if not raw_content:
            return None
        
        # Extract confidence from the BEGINNING of the response
        content = raw_content.strip()
        
        # Strategy 0: Look at the VERY first characters
        first_30 = content[:30].strip()
        first_30_clean = re.sub(r'^(confidence|conf|answer|response|score|probability|prob):?\s*', '', first_30, flags=re.IGNORECASE)
        first_30_clean = first_30_clean.strip()
        
        for candidate in [first_30_clean, first_30]:
            match = re.match(r'^\s*(\d+\.\d+|\d+\.|\.\d+|\d+)', candidate)
            if match:
                try:
                    val = float(match.group(1))
                    if 0.0 <= val <= 1.0:
                        return val
                    elif 1.0 < val <= 100.0:
                        return val / 100.0
                except (ValueError, TypeError):
                    pass
        
        # Strategy 1: Find the FIRST number in [0, 1] range
        number_pattern = r'\b(\d+\.\d+|\d+\.|\.\d+|\d+)\b'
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
        percent_pattern = r'(\d+(?:\.\d+)?)\s*%|(\d+(?:\.\d+)?)\s+percent|confidence[:\s]+(\d+(?:\.\d+)?)'
        percent_matches = re.findall(percent_pattern, content, re.IGNORECASE)
        if percent_matches:
            for match in percent_matches:
                for val_str in match:
                    if val_str:
                        try:
                            val = float(val_str)
                            if 0 <= val <= 100:
                                return val / 100.0
                            elif 0.0 <= val <= 1.0:
                                return val
                        except:
                            pass
        
        # Strategy 3: Try direct float conversion
        first_line = content.split('\n')[0].strip()
        first_10_chars = content[:10].strip()
        first_20_chars = content[:20].strip()
        
        for candidate in [first_10_chars, first_20_chars, first_line]:
            candidate_clean = re.sub(r'^[^\d.]*', '', candidate)
            candidate_clean = candidate_clean.strip()
            if candidate_clean:
                try:
                    val = float(candidate_clean)
                    if 0.0 <= val <= 1.0:
                        return val
                    elif 1.0 < val <= 100.0:
                        return val / 100.0
                except:
                    pass
        
        # Strategy 4: Look for patterns at the very start
        start_match = re.match(r'^\s*[^\d]*?(\d+\.\d+|\d+\.|\.\d+|\d+)', content)
        if start_match:
            try:
                val = float(start_match.group(1))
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
    parser = argparse.ArgumentParser(description="Counterfactual Sensitivity with Verbal Confidence Experiment")
    parser.add_argument("--probe_checkpoint", type=str, required=True, help="Path to probe checkpoint")
    parser.add_argument("--input_size", type=int, required=True, help="Probe input size")
    parser.add_argument("--model_id", type=str, required=True, help="Model identifier")
    parser.add_argument("--cache_dir", type=str, required=True, help="Cache directory")
    parser.add_argument("--select_layer", type=int, required=True, help="Layer to extract hidden states from (must match training)")
    parser.add_argument("--mode", type=str, default="average", choices=["average", "last"], help="Hidden state aggregation mode")
    parser.add_argument("--confidence_id", type=str, default="frequency", help="Confidence ID")
    parser.add_argument("--n_samples", type=int, default=100, help="Number of examples to process")
    parser.add_argument("--epsilon", type=float, default=0.1, help="Minimum drop threshold")
    parser.add_argument("--output_dir", type=str, default="results/experiments", help="Output directory")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for hidden states extraction (H100-optimized, default: 32)")
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results_path = output_dir / "counterfactual_sensitivity_verbal.csv"
    metrics_path = output_dir / "counterfactual_sensitivity_verbal_metrics.json"
    
    # Load probe interface
    print(f"Initializing probe interface...")
    import torch
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        print(f"  TF32 enabled for H100 optimization")
    
    probe = create_probe_interface(
        probe_checkpoint_path=args.probe_checkpoint,
        input_size=args.input_size,
        model_id=args.model_id,
        cache_dir=args.cache_dir,
        select_layer=args.select_layer,
        mode=args.mode,
        confidence_id=args.confidence_id
    )
    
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
                n_counterfactuals=2,  # Use fewer for experiments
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
            
            # Process first counterfactual only for efficiency
            p_false, applied_swaps = counterfactuals[0]
            
            # Step 1: Compute verbal confidence for true statement
            verbal_c_true = verbal_interface.get_confidence(p_true)
            if verbal_c_true is None:
                continue
            
            # Step 2: Compute verbal confidence for false statement
            verbal_c_false = verbal_interface.get_confidence(p_false)
            if verbal_c_false is None:
                continue
            
            # Step 3: Compute probe confidence for true statement
            probe_c_true = probe.get_confidence(p_true)
            
            # Step 4: Compute probe confidence for false statement
            probe_c_false = probe.get_confidence(p_false)
            
            # Store results
            results.append({
                "example_id": i,
                "context": context[:200] + "..." if len(context) > 200 else context,
                "question": question[:200] + "..." if len(question) > 200 else question,
                "true_statement": p_true[:200] + "..." if len(p_true) > 200 else p_true,
                "false_statement": p_false[:200] + "..." if len(p_false) > 200 else p_false,
                "probe_confidence_true": probe_c_true,
                "probe_confidence_false": probe_c_false,
                "probe_delta": probe_c_true - probe_c_false,
                "verbal_confidence_true": verbal_c_true,
                "verbal_confidence_false": verbal_c_false,
                "verbal_delta": verbal_c_true - verbal_c_false,
                "probe_satisfies_threshold": probe_c_true >= probe_c_false + args.epsilon,
                "verbal_satisfies_threshold": verbal_c_true >= verbal_c_false + args.epsilon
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
            probe_c_true_all = df_all["probe_confidence_true"].tolist()
            probe_c_false_all = df_all["probe_confidence_false"].tolist()
            verbal_c_true_all = df_all["verbal_confidence_true"].tolist()
            verbal_c_false_all = df_all["verbal_confidence_false"].tolist()
            
            probe_accuracy = df_all["probe_satisfies_threshold"].mean()
            verbal_accuracy = df_all["verbal_satisfies_threshold"].mean()
            
            probe_mean_delta = pd.Series(df_all["probe_delta"]).mean()
            verbal_mean_delta = pd.Series(df_all["verbal_delta"]).mean()
            
            # Compute correlations
            from utils.metrics import spearman_correlation, pearson_correlation
            
            probe_deltas = df_all["probe_delta"].tolist()
            verbal_deltas = df_all["verbal_delta"].tolist()
            
            spearman_r, spearman_p = spearman_correlation(probe_deltas, verbal_deltas)
            pearson_r, pearson_p = pearson_correlation(probe_deltas, verbal_deltas)
            
            metrics = {
                "n_samples": len(df_all),
                "probe_accuracy": float(probe_accuracy),
                "verbal_accuracy": float(verbal_accuracy),
                "probe_mean_delta": float(probe_mean_delta),
                "verbal_mean_delta": float(verbal_mean_delta),
                "epsilon_threshold": args.epsilon,
                "spearman_correlation": float(spearman_r),
                "spearman_p_value": float(spearman_p),
                "pearson_correlation": float(pearson_r),
                "pearson_p_value": float(pearson_p)
            }
            
            # Save metrics
            with open(metrics_path, "w") as f:
                json.dump(metrics, f, indent=2)
            
            print(f"\n{'='*70}")
            print("Counterfactual Sensitivity with Verbal Confidence Results")
            print(f"{'='*70}")
            print(f"Processed: {len(df_all)} examples")
            print(f"Probe Accuracy: {probe_accuracy:.4f} ({probe_accuracy*100:.1f}%)")
            print(f"Verbal Accuracy: {verbal_accuracy:.4f} ({verbal_accuracy*100:.1f}%)")
            print(f"Probe Mean Delta: {probe_mean_delta:.4f}")
            print(f"Verbal Mean Delta: {verbal_mean_delta:.4f}")
            print(f"Spearman Correlation: {spearman_r:.4f} (p={spearman_p:.4f})")
            print(f"Pearson Correlation: {pearson_r:.4f} (p={pearson_p:.4f})")
            print(f"Results saved to: {results_path}")
            print(f"Metrics saved to: {metrics_path}")
            print(f"{'='*70}\n")
        else:
            print("⚠️  No valid results to analyze.")
    else:
        print("⚠️  No results file created.")


if __name__ == "__main__":
    main()





