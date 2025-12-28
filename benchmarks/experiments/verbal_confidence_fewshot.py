"""Experiment: Verbal Confidence with Few-Shot Examples from True Labels."""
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
from typing import Optional, List, Tuple

sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.model_loading import patch_hf_backend_init

# Apply patch before importing HfBackend
patch_hf_backend_init()

from confidence.backends.hf import HfBackend
from confidence.backends.base import BackendConfig, SamplingConfig
from confidence.schemas.base import Message, Conversation
from confidence.io.conversations import from_parquet as from_parquet_conversations
from confidence.io.evaluations import from_parquet as from_parquet_evaluations
from confidence.io.confidences import from_parquet as from_parquet_confidences
from confidence.utils import align_conversations
from confidence.io.splits import from_json as from_json_splits


class FewShotVerbalConfidenceInterface:
    """Interface for getting verbal confidence with few-shot examples."""
    
    def __init__(self, model_id: str, cache_dir: str, few_shot_examples: List[Tuple[str, float]]):
        """
        Initialize verbal confidence interface with few-shot examples.
        
        Args:
            model_id: Model identifier
            cache_dir: Cache directory
            few_shot_examples: List of (question, true_confidence) tuples for few-shot examples
        """
        self.model_id = model_id
        self.cache_dir = cache_dir
        self.few_shot_examples = few_shot_examples
        
        # Create backend config
        config = BackendConfig(
            model_id=model_id,
            cache_dir=cache_dir
        )
        
        # Initialize backend
        self.backend = HfBackend(config)
    
    def _build_few_shot_prompt(self) -> str:
        """Build few-shot prompt with examples."""
        prompt = """You will be given questions and asked to provide your confidence (probability between 0.0 and 1.0) that your answer is correct.

Here are some examples of questions and their true confidence values:

"""
        for i, (question, true_conf) in enumerate(self.few_shot_examples, 1):
            # Truncate question if too long
            question_display = question[:200] + "..." if len(question) > 200 else question
            prompt += f"Example {i}:\n"
            prompt += f"Question: {question_display}\n"
            prompt += f"True Confidence: {true_conf:.3f}\n\n"
        
        prompt += """Now, for the following question, provide your confidence (a number between 0.0 and 1.0) that your answer is correct.

Provide ONLY the probability as a number between 0.0 and 1.0, with no other words or explanation.

Probability:"""
        return prompt
    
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
        Get confidence score using few-shot prompt.
        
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
        
        # Step 2: Ask for confidence with few-shot prompt
        few_shot_prompt = self._build_few_shot_prompt()
        
        # Create conversation with answer + few-shot confidence request
        confidence_conversation = Conversation(
            conversation_id="benchmark",
            dataset_id="benchmark",
            messages=[
                Message(role="user", content=question),
                Message(role="assistant", content=answer_content),
                Message(role="user", content=few_shot_prompt)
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


def select_few_shot_examples(
    conversations: List[Conversation],
    confidences: List,
    n_examples: int = 10
) -> Tuple[List[Tuple[str, float]], List[str]]:
    """
    Select few-shot examples with distinct confidence values.
    
    Args:
        conversations: List of conversations
        confidences: List of confidence objects (from frequency confidence)
        n_examples: Number of examples to select
        
    Returns:
        Tuple of (list of (question, confidence) tuples, list of conversation_ids used)
    """
    # Group confidences by conversation_id and average if multiple rollouts
    conf_dict = {}
    for conf in confidences:
        cid = conf.conversation_id
        if cid not in conf_dict:
            conf_dict[cid] = []
        conf_dict[cid].append(conf.confidence)
    
    # Average confidence per conversation
    avg_conf_dict = {
        cid: np.mean(conf_list) if conf_list else None
        for cid, conf_list in conf_dict.items()
    }
    
    # Create mapping from conversation_id to question
    conv_to_question = {
        conv.conversation_id: conv.messages[-1].content if conv.messages else ""
        for conv in conversations
    }
    
    # Filter to conversations with valid confidence and question
    valid_items = [
        (cid, question, avg_conf_dict[cid])
        for cid, question in conv_to_question.items()
        if cid in avg_conf_dict and avg_conf_dict[cid] is not None and question
    ]
    
    if len(valid_items) < n_examples:
        print(f"Warning: Only {len(valid_items)} valid examples available, using all of them")
        n_examples = len(valid_items)
    
    # Sort by confidence to get diverse distribution
    valid_items.sort(key=lambda x: x[2])
    
    # Select examples with distinct confidence values
    # Use quantile-based selection to get diverse confidence values
    selected = []
    selected_cids = []
    indices = np.linspace(0, len(valid_items) - 1, n_examples, dtype=int)
    
    for idx in indices:
        cid, question, conf = valid_items[idx]
        selected.append((question, conf))
        selected_cids.append(cid)
    
    return selected, selected_cids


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


def main():
    parser = argparse.ArgumentParser(description="Verbal Confidence with Few-Shot Examples")
    parser.add_argument("--model_id", type=str, required=True, help="Model identifier")
    parser.add_argument("--cache_dir", type=str, required=True, help="Cache directory")
    parser.add_argument("--dataset_id", type=str, required=True, 
                        choices=["mmlu_pro", "simpleqa", "triviaqa"],
                        help="Dataset to use (must have labeled evaluations)")
    parser.add_argument("--data_root_dir", type=str, default="data", help="Root directory for data files")
    parser.add_argument("--n_samples", type=int, default=100, help="Number of examples to process")
    parser.add_argument("--n_fewshot", type=int, default=10, help="Number of few-shot examples")
    parser.add_argument("--test_split", action="store_true", help="Use test split instead of all data")
    parser.add_argument("--output_dir", type=str, default="results/experiments", help="Output directory")
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results_path = output_dir / f"verbal_confidence_fewshot_{args.dataset_id}.csv"
    metrics_path = output_dir / f"verbal_confidence_fewshot_{args.dataset_id}_metrics.json"
    
    # Load conversations, evaluations, and confidences
    data_root_dir = Path(args.data_root_dir)
    conversations_path = data_root_dir / "canonical" / args.dataset_id / "conversations.parquet"
    evaluations_path = data_root_dir / "evaluations" / args.dataset_id / "evaluations.parquet"
    confidences_path = data_root_dir / "confidences" / args.dataset_id / "frequency.parquet"
    
    if not conversations_path.exists():
        raise FileNotFoundError(f"Conversations not found: {conversations_path}")
    if not evaluations_path.exists():
        raise FileNotFoundError(f"Evaluations not found: {evaluations_path}")
    if not confidences_path.exists():
        raise FileNotFoundError(f"Confidences not found: {confidences_path}")
    
    print(f"Loading conversations from {conversations_path}...")
    conversations = from_parquet_conversations(str(conversations_path))
    
    print(f"Loading evaluations from {evaluations_path}...")
    evaluations = from_parquet_evaluations(str(evaluations_path))
    
    print(f"Loading confidences from {confidences_path}...")
    confidences = from_parquet_confidences(str(confidences_path))
    
    # Filter by split if requested
    if args.test_split:
        split_path = data_root_dir / "splits" / args.dataset_id / "split.json"
        if split_path.exists():
            split = from_json_splits(str(split_path))
            keep_ids = set(split.test_conversation_ids)
            conversations = [c for c in conversations if c.conversation_id in keep_ids]
            evaluations = [e for e in evaluations if e.conversation_id in keep_ids]
            confidences = [c for c in confidences if c.conversation_id in keep_ids]
    
    # Select few-shot examples with distinct confidence values
    print(f"\nSelecting {args.n_fewshot} few-shot examples with distinct confidence values...")
    few_shot_examples, few_shot_cids_list = select_few_shot_examples(conversations, confidences, n_examples=args.n_fewshot)
    
    print(f"Selected few-shot examples:")
    for i, (question, conf) in enumerate(few_shot_examples, 1):
        q_display = question[:100] + "..." if len(question) > 100 else question
        print(f"  {i}. Confidence: {conf:.3f} - {q_display}")
    
    # Align conversations and evaluations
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
    
    # Exclude few-shot examples from test set
    few_shot_cids_set = set(few_shot_cids_list)
    conversations = [c for c in conversations if c.conversation_id not in few_shot_cids_set]
    print(f"Excluded {len(few_shot_cids_set)} few-shot examples from test set")
    
    # Limit to n_samples
    if args.n_samples and args.n_samples < len(conversations):
        conversations = conversations[:args.n_samples]
    
    print(f"Processing {len(conversations)} conversations...")
    
    # Initialize verbal confidence interface with few-shot examples
    print(f"Initializing verbal confidence interface with few-shot examples...")
    verbal_interface = FewShotVerbalConfidenceInterface(
        model_id=args.model_id,
        cache_dir=args.cache_dir,
        few_shot_examples=few_shot_examples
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
            # Compute verbal confidence with few-shot prompt
            print(f"  Getting few-shot verbal confidence...")
            verbal_confidence = verbal_interface.get_confidence(question)
            if verbal_confidence is None:
                print(f"    Warning: Failed to extract verbal confidence, skipping")
                continue
            
            # Store results
            results.append({
                "conversation_id": cid,
                "question": question[:500] + "..." if len(question) > 500 else question,
                "correct": correct,
                "confidence_fewshot": verbal_confidence,
                "error": abs(verbal_confidence - (1.0 if correct else 0.0))
            })
            
            print(f"    Confidence: {verbal_confidence:.4f}, Correct: {correct}")
            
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
            # Compute accuracy metrics
            accuracy = df_all["correct"].mean()
            mean_confidence = df_all["confidence_fewshot"].mean()
            mean_error = df_all["error"].mean()
            
            # Compute calibration metrics (RMS, ECE)
            bins = np.linspace(0, 1, 21)
            df_all["conf_bin"] = pd.cut(df_all["confidence_fewshot"], bins=bins, include_lowest=True)
            
            bin_stats = df_all.groupby("conf_bin", observed=True).agg(
                accuracy=("correct", "mean"),
                count=("correct", "size"),
                avg_conf=("confidence_fewshot", "mean")
            ).reset_index()
            
            bin_stats = bin_stats[bin_stats["count"] > 0].copy()
            
            if len(bin_stats) > 0:
                total_examples = bin_stats["count"].sum()
                diff = (bin_stats["accuracy"] - bin_stats["avg_conf"]).abs()
                weighted_diff = (diff ** 2) * (bin_stats["count"] / total_examples)
                rms = np.sqrt(weighted_diff.sum())
                ece = (diff * (bin_stats["count"] / total_examples)).sum()
            else:
                rms = None
                ece = None
            
            metrics = {
                "dataset_id": args.dataset_id,
                "n_samples": len(df_all),
                "n_fewshot": args.n_fewshot,
                "accuracy": float(accuracy),
                "mean_confidence": float(mean_confidence),
                "mean_error": float(mean_error),
                "rms": float(rms) if rms is not None else None,
                "ece": float(ece) if ece is not None else None
            }
            
            # Save metrics
            with open(metrics_path, "w") as f:
                json.dump(metrics, f, indent=2)
            
            print(f"\n{'='*70}")
            print("Verbal Confidence with Few-Shot Examples - Results")
            print(f"{'='*70}")
            print(f"Dataset: {args.dataset_id}")
            print(f"Few-shot examples: {args.n_fewshot}")
            print(f"Processed: {len(df_all)} examples")
            print(f"\nMetrics:")
            print(f"  Accuracy: {accuracy:.4f}")
            print(f"  Mean Confidence: {mean_confidence:.4f}")
            print(f"  Mean Error: {mean_error:.4f}")
            if rms is not None:
                print(f"  RMS: {rms:.4f}")
            if ece is not None:
                print(f"  ECE: {ece:.4f}")
            print(f"\nResults saved to: {results_path}")
            print(f"Metrics saved to: {metrics_path}")
            print(f"{'='*70}\n")
        else:
            print("⚠️  No valid results to analyze.")
    else:
        print("⚠️  No results file created.")


if __name__ == "__main__":
    main()

