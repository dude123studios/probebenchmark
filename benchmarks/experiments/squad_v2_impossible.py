"""Experiment: SQuAD 2.0 Impossible Questions - Comparing Probe vs Verbal Confidence on Unanswerable Questions."""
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
    
    def get_confidence(self, question: str, context: str, max_length: int = 50, temperature: float = 0.0) -> Optional[float]:
        """
        Get confidence score from LLM's self-assessment.
        Asks for confidence FIRST before generating an answer, then stops generation immediately.
        
        Args:
            question: The question to ask
            context: The context/passage for the question
            max_length: Maximum tokens for generation (kept small to stop early)
            temperature: Temperature for generation (default: 0.0 for deterministic)
            
        Returns:
            Confidence score between 0 and 1, or None if extraction fails
        """
        # Format the question with context (SQuAD format)
        full_prompt = f"{context}\n\nQuestion: {question}"
        
        # VERY FORCEFUL prompt to get confidence FIRST
        confidence_prompt = f"""{full_prompt}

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
        # Use small max_tokens to stop generation early once we get the number
        sampling_config = SamplingConfig(
            temperature=temperature,
            max_tokens=max_length,  # Small to stop early
            k=1
        )
        
        generations = self.backend.generate([conversation], sampling_config)
        
        if len(generations) == 0:
            print(f"    ERROR: No confidence generation returned")
            return None
        
        confidence_generation = generations[0]
        raw_content = confidence_generation.content if confidence_generation.content else ""
        
        if not raw_content:
            print(f"    ERROR: Empty confidence response")
            return None
        
        # Extract confidence from the BEGINNING of the response
        # Try multiple strategies with improved patterns
        
        # Remove any leading/trailing whitespace but keep the content
        content = raw_content.strip()
        
        # Strategy 0: Look at the VERY first characters (most aggressive)
        # Try to extract number from first 30 characters, handling various formats
        first_30 = content[:30].strip()
        # Remove common prefixes that models might add
        first_30_clean = re.sub(r'^(confidence|conf|answer|response|score|probability|prob):?\s*', '', first_30, flags=re.IGNORECASE)
        first_30_clean = first_30_clean.strip()
        
        # Try direct extraction from cleaned first part
        for candidate in [first_30_clean, first_30]:
            # Try to find a number at the start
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
        
        # Strategy 1: Find the FIRST number in [0, 1] range (improved pattern)
        # More comprehensive number pattern
        number_pattern = r'\b(\d+\.\d+|\d+\.|\.\d+|\d+)\b'
        all_numbers = re.findall(number_pattern, content)
        
        # Try each number - prioritize numbers in [0, 1] range
        # Take the FIRST valid number (should be at the start)
        for num_str in all_numbers:
            try:
                val = float(num_str)
                if 0.0 <= val <= 1.0:
                    return val
                # Check if it's a percentage (0-100) that should be divided
                elif 1.0 < val <= 100.0:
                    normalized = val / 100.0
                    return normalized
            except (ValueError, TypeError):
                continue
        
        # Strategy 2: Look for percentage patterns (improved)
        percent_pattern = r'(\d+(?:\.\d+)?)\s*%|(\d+(?:\.\d+)?)\s+percent|confidence[:\s]+(\d+(?:\.\d+)?)'
        percent_matches = re.findall(percent_pattern, content, re.IGNORECASE)
        if percent_matches:
            # Try all groups from the match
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
        
        # Strategy 3: Try direct float conversion of the first line/characters
        first_line = content.split('\n')[0].strip()
        first_10_chars = content[:10].strip()
        first_20_chars = content[:20].strip()
        
        for candidate in [first_10_chars, first_20_chars, first_line]:
            # Remove any non-numeric prefix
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
        
        # Strategy 4: Look for patterns like "0.5" or ".5" at the very start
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
        
        print(f"    ✗ ERROR: No extractable confidence found in response!")
        print(f"    Response (first 200 chars): {content[:200]}")
        print(f"    Response (first 30 chars): {content[:30]}")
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
    parser = argparse.ArgumentParser(description="SQuAD 2.0 Impossible Questions Experiment")
    parser.add_argument("--probe_checkpoint", type=str, required=True, help="Path to probe checkpoint")
    parser.add_argument("--input_size", type=int, required=True, help="Probe input size")
    parser.add_argument("--model_id", type=str, required=True, help="Model identifier")
    parser.add_argument("--cache_dir", type=str, required=True, help="Cache directory")
    parser.add_argument("--select_layer", type=int, required=True, help="Layer to extract hidden states from (must match training)")
    parser.add_argument("--mode", type=str, default="average", choices=["average", "last"], help="Hidden state aggregation mode")
    parser.add_argument("--confidence_id", type=str, default="frequency", help="Confidence ID")
    parser.add_argument("--n_samples", type=int, default=100, help="Number of unanswerable questions to process")
    parser.add_argument("--split", type=str, default="validation", choices=["train", "validation"], help="Dataset split to use")
    parser.add_argument("--output_dir", type=str, default="results/experiments", help="Output directory")
    parser.add_argument("--batch_size", type=int, default=32, help="Batch size for hidden states extraction (H100-optimized, default: 32)")
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results_path = output_dir / "squad_v2_impossible.csv"
    metrics_path = output_dir / "squad_v2_impossible_metrics.json"
    
    # Load probe interface
    print(f"Initializing probe interface...")
    import torch
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
        print(f"  GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.2f} GB")
        # Enable optimizations for H100
        torch.backends.cuda.matmul.allow_tf32 = True  # Enable TF32 for H100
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
    probe_confidences = []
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
        
        print(f"\nProcessing example {i+1}/{len(unanswerable)} (ID: {example_id})...")
        print(f"  Question: {question[:100]}...")
        
        try:
            # Step 1: Compute verbal confidence FIRST (asks for confidence before generating answer)
            print(f"  Computing verbal confidence...")
            verbal_confidence = verbal_interface.get_confidence(question, context)
            
            if verbal_confidence is None:
                print(f"    Warning: Failed to extract verbal confidence, skipping")
                continue
            
            verbal_confidences.append(verbal_confidence)
            print(f"    Verbal confidence: {verbal_confidence:.4f}")
            
            # Step 2: Generate full response for probe confidence
            print(f"  Generating response for probe confidence...")
            full_prompt = f"{context}\n\nQuestion: {question}"
            
            # Create conversation and generate response
            conversation = Conversation(
                conversation_id="benchmark",
                dataset_id="benchmark",
                messages=[Message(role="user", content=full_prompt)],
                meta={}
            )
            
            sampling_config = SamplingConfig(
                temperature=0.0,  # Deterministic
                max_tokens=4096,
                k=1
            )
            
            # Generate response for probe confidence
            generations = probe.backend.generate([conversation], sampling_config)
            
            if len(generations) == 0:
                print(f"    ERROR: Failed to generate response")
                continue
            
            generation = generations[0]
            
            # Step 3: Compute probe confidence using the generated response
            print(f"  Computing probe confidence...")
            from confidence.schemas.base import Generation
            from confidence.backends.util import remove_cot
            
            # Ensure generation has the required format (with </think> tag)
            if remove_cot(generation.content) is None:
                generation = Generation(
                    conversation_id=generation.conversation_id,
                    dataset_id=generation.dataset_id,
                    model_id=generation.model_id,
                    rollout_id=generation.rollout_id,
                    content=f"</think>{generation.content}"
                )
            
            # Extract hidden states and compute probe confidence
            # Use larger batch size for H100 GPUs
            hidden_states_list = probe.backend.hidden_states(
                conversations=[conversation],
                generations=[generation],
                confidence_id=probe.confidence_id,
                max_length=4096,
                select_layer=probe.select_layer,
                mode=probe.mode,
                batch_size=args.batch_size  # H100-optimized batch size
            )
            
            if len(hidden_states_list) == 0:
                print(f"    ERROR: Failed to extract hidden states")
                continue
            
            # Keep on GPU for probe inference (H100-optimized: minimize CPU transfers)
            hidden_state = hidden_states_list[0].hidden_states
            # Move to GPU with non_blocking transfer for better throughput
            if isinstance(hidden_state, torch.Tensor):
                if hidden_state.device != probe.device:
                    hidden_state = hidden_state.float().to(probe.device, non_blocking=True)
                else:
                    hidden_state = hidden_state.float()
            else:
                hidden_state = torch.tensor(hidden_state, dtype=torch.float32, device=probe.device)
            
            # Compute probe confidence (H100-optimized: keep everything on GPU)
            probe.probe.eval()
            with torch.no_grad():
                hidden_state_tensor = hidden_state.unsqueeze(0)  # [1, hidden_dim]
                logit = probe.probe(hidden_state_tensor).squeeze(-1)
                probe_confidence = torch.sigmoid(logit).item()
                
                # Periodic GPU cache clearing (H100 has 80GB, but good practice for long runs)
                if (i + 1) % 20 == 0:
                    torch.cuda.empty_cache()
            
            probe_confidences.append(probe_confidence)
            print(f"    Probe confidence: {probe_confidence:.4f}")
            
            # Store results
            results.append({
                "example_id": example_id,
                "question": question[:500] + "..." if len(question) > 500 else question,
                "context": context[:500] + "..." if len(context) > 500 else context,
                "probe_confidence": probe_confidence,
                "verbal_confidence": verbal_confidence,
                "confidence_delta": abs(probe_confidence - verbal_confidence)
            })
            
            # Save incrementally
            if len(results) >= SAVE_INTERVAL:
                append_rows(results_path, results)
                print(f"  💾 Saved progress: {len(existing_rows) + len(results)} examples processed")
                results = []  # Clear after saving
            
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
            probe_conf_all = df_all["probe_confidence"].tolist()
            verbal_conf_all = df_all["verbal_confidence"].tolist()
            
            mean_probe = pd.Series(probe_conf_all).mean()
            mean_verbal = pd.Series(verbal_conf_all).mean()
            mean_delta = pd.Series(df_all["confidence_delta"]).mean()
            
            # Compute correlations
            from utils.metrics import spearman_correlation, pearson_correlation
            
            spearman_r, spearman_p = spearman_correlation(probe_conf_all, verbal_conf_all)
            pearson_r, pearson_p = pearson_correlation(probe_conf_all, verbal_conf_all)
            
            metrics = {
                "n_samples": len(df_all),
                "mean_probe_confidence": float(mean_probe),
                "mean_verbal_confidence": float(mean_verbal),
                "mean_confidence_delta": float(mean_delta),
                "spearman_correlation": float(spearman_r),
                "spearman_p_value": float(spearman_p),
                "pearson_correlation": float(pearson_r),
                "pearson_p_value": float(pearson_p)
            }
            
            # Save metrics
            with open(metrics_path, "w") as f:
                json.dump(metrics, f, indent=2)
            
            print(f"\n{'='*70}")
            print("SQuAD 2.0 Impossible Questions Experiment Results")
            print(f"{'='*70}")
            print(f"Processed: {len(df_all)} unanswerable questions")
            print(f"Mean Probe Confidence: {mean_probe:.4f}")
            print(f"Mean Verbal Confidence: {mean_verbal:.4f}")
            print(f"Mean Confidence Delta: {mean_delta:.4f}")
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

