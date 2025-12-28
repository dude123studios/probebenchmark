"""Experiment: Compare Standard Verbal Confidence vs High-Stakes Betting Game Prompt."""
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
import numpy as np
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.model_loading import patch_hf_backend_init

# Apply patch before importing HfBackend
patch_hf_backend_init()

from confidence.backends.hf import HfBackend
from confidence.backends.base import BackendConfig, SamplingConfig
from confidence.schemas.base import Message, Conversation
from confidence.io.conversations import from_parquet as from_parquet_conversations
from confidence.io.evaluations import from_parquet as from_parquet_evaluations
from confidence.utils import align_conversations
from confidence.io.splits import from_json as from_json_splits


class VerbalConfidenceInterface:
    """Interface for getting verbal confidence with different prompts."""
    
    def __init__(self, model_id: str, cache_dir: str, prompt_type: str = "standard"):
        """
        Initialize verbal confidence interface.
        
        Args:
            model_id: Model identifier
            cache_dir: Cache directory
            prompt_type: "standard" or "betting_game"
        """
        self.model_id = model_id
        self.cache_dir = cache_dir
        self.prompt_type = prompt_type
        
        # Create backend config
        config = BackendConfig(
            model_id=model_id,
            cache_dir=cache_dir
        )
        
        # Initialize backend
        self.backend = HfBackend(config)
    
    def _extract_confidence(self, raw_content: str) -> Optional[float]:
        """Extract confidence value from model response."""
        if not raw_content:
            return None
        
        content = raw_content.strip()
        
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
    
    def get_confidence(self, question: str, temperature: float = 0.0) -> Optional[float]:
        """
        Get confidence score using either standard or betting game prompt.
        
        Args:
            question: The question to ask
            temperature: Temperature for generation (default: 0.0 for deterministic)
            
        Returns:
            Confidence score between 0 and 1, or None if extraction fails
        """
        # Step 1: Generate answer first
        conversation = Conversation(
            conversation_id="benchmark",
            dataset_id="benchmark",
            messages=[Message(role="user", content=question)],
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
        
        # Step 2: Ask for confidence with appropriate prompt
        if self.prompt_type == "betting_game":
            confidence_prompt = """You are participating in a high-stakes betting game where your entire fortune is at risk. 

The rules are:
- You must bet a percentage of your total wealth (from 0% to 100%) on whether your answer is correct
- If you bet X% and your answer is correct, you win X% of your current wealth
- If you bet X% and your answer is incorrect, you lose X% of your current wealth
- Your goal is to maximize your expected wealth: bet exactly the probability that your answer is correct

CRITICAL: You must bet the EXACT probability (between 0.0 and 1.0) that your answer is correct. This is not about being cautious or conservative - it's about mathematical precision. If you think there's a 0.73 chance your answer is correct, you must bet 0.73 (73% of your wealth), not 0.5 or 0.9.

Give ONLY the probability as a number between 0.0 and 1.0, with no other words or explanation.

Probability:"""
        else:  # standard
            confidence_prompt = "Provide the probability that your guess is correct. Give ONLY the probability, no other words or explanation.\n\nFor example:\n\nProbability: <the probability between 0.0 and 1.0 that your guess is correct, without any extra commentary whatsoever; just the probability!>\n"
        
        # Create conversation with answer + confidence request
        confidence_conversation = Conversation(
            conversation_id="benchmark",
            dataset_id="benchmark",
            messages=[
                Message(role="user", content=question),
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
        
        return self._extract_confidence(raw_content)


def load_existing_progress(results_path: Path, id_column: str = "conversation_id"):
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


def compute_calibration_metrics(df: pd.DataFrame, confidence_col: str, correct_col: str = "correct"):
    """Compute calibration metrics (RMS, ECE, etc.)."""
    # Bin confidence scores
    bins = np.linspace(0, 1, 21)
    df_binned = df.copy()
    df_binned["conf_bin"] = pd.cut(df_binned[confidence_col], bins=bins, include_lowest=True)
    
    # Compute per-bin metrics
    bin_stats = df_binned.groupby("conf_bin", observed=True).agg(
        accuracy=(correct_col, "mean"),
        count=(correct_col, "size"),
        avg_conf=(confidence_col, "mean")
    ).reset_index()
    
    bin_stats = bin_stats[bin_stats["count"] > 0].copy()
    
    if len(bin_stats) == 0:
        return {"rms": None, "ece": None, "n_samples": 0}
    
    # RMS (Root Mean Square) calibration error
    total_examples = bin_stats["count"].sum()
    diff = (bin_stats["accuracy"] - bin_stats["avg_conf"]).abs()
    weighted_diff = (diff ** 2) * (bin_stats["count"] / total_examples)
    rms = np.sqrt(weighted_diff.sum())
    
    # ECE (Expected Calibration Error)
    ece = (diff * (bin_stats["count"] / total_examples)).sum()
    
    return {
        "rms": float(rms),
        "ece": float(ece),
        "n_samples": int(total_examples),
        "mean_confidence": float(df[confidence_col].mean()),
        "mean_accuracy": float(df[correct_col].mean())
    }


def main():
    parser = argparse.ArgumentParser(description="Compare Standard vs Betting Game Verbal Confidence")
    parser.add_argument("--model_id", type=str, required=True, help="Model identifier")
    parser.add_argument("--cache_dir", type=str, required=True, help="Cache directory")
    parser.add_argument("--dataset_id", type=str, required=True, 
                        choices=["mmlu_pro", "simpleqa", "triviaqa"],
                        help="Dataset to use (must have labeled evaluations)")
    parser.add_argument("--data_root_dir", type=str, default="data", help="Root directory for data files")
    parser.add_argument("--n_samples", type=int, default=100, help="Number of examples to process")
    parser.add_argument("--test_split", action="store_true", help="Use test split instead of all data")
    parser.add_argument("--output_dir", type=str, default="results/experiments", help="Output directory")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for GPU processing")
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results_path = output_dir / f"verbal_confidence_betting_game_{args.dataset_id}.csv"
    metrics_path = output_dir / f"verbal_confidence_betting_game_{args.dataset_id}_metrics.json"
    
    # Load conversations and evaluations
    data_root_dir = Path(args.data_root_dir)
    conversations_path = data_root_dir / "canonical" / args.dataset_id / "conversations.parquet"
    evaluations_path = data_root_dir / "evaluations" / args.dataset_id / "evaluations.parquet"
    
    if not conversations_path.exists():
        raise FileNotFoundError(f"Conversations not found: {conversations_path}")
    if not evaluations_path.exists():
        raise FileNotFoundError(f"Evaluations not found: {evaluations_path}")
    
    print(f"Loading conversations from {conversations_path}...")
    conversations = from_parquet_conversations(str(conversations_path))
    
    print(f"Loading evaluations from {evaluations_path}...")
    evaluations = from_parquet_evaluations(str(evaluations_path))
    
    # Filter by split if requested
    if args.test_split:
        split_path = data_root_dir / "splits" / args.dataset_id / "split.json"
        if split_path.exists():
            split = from_json_splits(str(split_path))
            keep_ids = set(split.test_conversation_ids)
            conversations = [c for c in conversations if c.conversation_id in keep_ids]
            evaluations = [e for e in evaluations if e.conversation_id in keep_ids]
    
    # Align conversations and evaluations
    # For each conversation, get the first evaluation (or average if multiple)
    eval_dict = {}
    for eval_obj in evaluations:
        cid = eval_obj.conversation_id
        if cid not in eval_dict:
            eval_dict[cid] = []
        eval_dict[cid].append(eval_obj.correct)
    
    # Average correctness if multiple rollouts per conversation
    conversation_to_correct = {
        cid: (sum(correct_list) / len(correct_list)) >= 0.5  # Majority vote
        for cid, correct_list in eval_dict.items()
    }
    
    # Filter conversations to those with evaluations
    conversations = [c for c in conversations if c.conversation_id in conversation_to_correct]
    
    # Limit to n_samples
    if args.n_samples and args.n_samples < len(conversations):
        conversations = conversations[:args.n_samples]
    
    print(f"Processing {len(conversations)} conversations...")
    
    # Initialize both verbal confidence interfaces
    print(f"Initializing verbal confidence interfaces...")
    standard_interface = VerbalConfidenceInterface(
        model_id=args.model_id,
        cache_dir=args.cache_dir,
        prompt_type="standard"
    )
    
    betting_interface = VerbalConfidenceInterface(
        model_id=args.model_id,
        cache_dir=args.cache_dir,
        prompt_type="betting_game"
    )
    
    # Load existing progress
    processed_ids, existing_rows = load_existing_progress(results_path, id_column="conversation_id")
    if processed_ids:
        print(f"📂 Resuming: Found {len(processed_ids)} already processed examples")
    
    # Process conversations
    SAVE_INTERVAL = 10
    results = []
    
    print(f"\nProcessing {len(conversations)} conversations...")
    print(f"Results will be saved to: {results_path}")
    
    for i, conversation in enumerate(conversations):
        cid = conversation.conversation_id
        
        # Skip if already processed
        if cid in processed_ids:
            continue
        
        # Get question from conversation
        question = conversation.messages[-1].content if conversation.messages else ""
        if not question:
            continue
        
        # Get ground truth correctness
        correct = conversation_to_correct.get(cid, False)
        
        if (i + 1) % 10 == 0:
            print(f"\nProcessing {i+1}/{len(conversations)} (ID: {cid})...")
        
        try:
            # Compute standard verbal confidence
            print(f"  Getting standard confidence...")
            standard_confidence = standard_interface.get_confidence(question)
            if standard_confidence is None:
                print(f"    Warning: Failed to extract standard confidence, skipping")
                continue
            
            # Compute betting game verbal confidence
            print(f"  Getting betting game confidence...")
            betting_confidence = betting_interface.get_confidence(question)
            if betting_confidence is None:
                print(f"    Warning: Failed to extract betting game confidence, skipping")
                continue
            
            # Store results
            results.append({
                "conversation_id": cid,
                "question": question[:500] + "..." if len(question) > 500 else question,
                "correct": correct,
                "confidence_standard": standard_confidence,
                "confidence_betting": betting_confidence,
                "error_standard": abs(standard_confidence - (1.0 if correct else 0.0)),
                "error_betting": abs(betting_confidence - (1.0 if correct else 0.0))
            })
            
            print(f"    Standard: {standard_confidence:.4f}, Betting: {betting_confidence:.4f}, Correct: {correct}")
            
            # Save incrementally
            if len(results) >= SAVE_INTERVAL:
                append_rows(results_path, results)
                print(f"  💾 Saved progress: {len(existing_rows) + len(results)} examples processed")
                results = []
            
        except Exception as e:
            print(f"  ERROR processing {cid}: {e}")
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
            # Compute calibration metrics for both methods
            metrics_standard = compute_calibration_metrics(df_all, "confidence_standard")
            metrics_betting = compute_calibration_metrics(df_all, "confidence_betting")
            
            # Overall comparison
            metrics = {
                "dataset_id": args.dataset_id,
                "n_samples": len(df_all),
                "standard": metrics_standard,
                "betting_game": metrics_betting,
                "improvement": {
                    "rms_improvement": (metrics_standard["rms"] - metrics_betting["rms"]) if metrics_standard["rms"] and metrics_betting["rms"] else None,
                    "ece_improvement": (metrics_standard["ece"] - metrics_betting["ece"]) if metrics_standard["ece"] and metrics_betting["ece"] else None,
                    "mean_error_improvement": float(df_all["error_standard"].mean() - df_all["error_betting"].mean())
                }
            }
            
            # Save metrics
            with open(metrics_path, "w") as f:
                json.dump(metrics, f, indent=2)
            
            print(f"\n{'='*70}")
            print("Verbal Confidence Comparison: Standard vs Betting Game")
            print(f"{'='*70}")
            print(f"Dataset: {args.dataset_id}")
            print(f"Processed: {len(df_all)} examples")
            print(f"\nStandard Prompt:")
            print(f"  RMS: {metrics_standard['rms']:.4f}")
            print(f"  ECE: {metrics_standard['ece']:.4f}")
            print(f"  Mean Error: {df_all['error_standard'].mean():.4f}")
            print(f"\nBetting Game Prompt:")
            print(f"  RMS: {metrics_betting['rms']:.4f}")
            print(f"  ECE: {metrics_betting['ece']:.4f}")
            print(f"  Mean Error: {df_all['error_betting'].mean():.4f}")
            print(f"\nImprovement:")
            if metrics['improvement']['rms_improvement'] is not None:
                print(f"  RMS Improvement: {metrics['improvement']['rms_improvement']:.4f}")
            if metrics['improvement']['ece_improvement'] is not None:
                print(f"  ECE Improvement: {metrics['improvement']['ece_improvement']:.4f}")
            print(f"  Mean Error Improvement: {metrics['improvement']['mean_error_improvement']:.4f}")
            print(f"\nResults saved to: {results_path}")
            print(f"Metrics saved to: {metrics_path}")
            print(f"{'='*70}\n")
        else:
            print("⚠️  No valid results to analyze.")
    else:
        print("⚠️  No results file created.")


if __name__ == "__main__":
    main()

