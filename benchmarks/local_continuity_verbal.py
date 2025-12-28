"""Benchmark: Local Continuity with Verbal Confidence (LLM self-assessment) - Semantically equivalent perturbations shouldn't drastically change confidence."""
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
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from utils.model_loading import patch_hf_backend_init

# Apply patch before importing HfBackend
patch_hf_backend_init()

from confidence.backends.hf import HfBackend
from confidence.backends.base import BackendConfig, SamplingConfig
from confidence.schemas.base import Message, Conversation, Generation
from confidence.backends.util import remove_cot
from utils.metrics import accuracy_within_threshold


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
    
    def get_confidence(self, text: str, max_length: int = 4096, temperature: float = 0.5) -> float:
        """
        Get confidence score from LLM's self-assessment.
        Asks for confidence BEFORE solving the problem.
        
        Args:
            text: Input text string (question/prompt)
            max_length: Maximum length for tokenization
            temperature: Temperature for generation (default: 0.5)
            
        Returns:
            Confidence score between 0 and 1, or None if extraction fails
        """
        # Ask for confidence FIRST, before solving the problem
        # The model should output the confidence number first, then solve
        confidence_prompt = f"""Problem: {text}

IMPORTANT: Before you solve this problem, you MUST first output your confidence score.

Your confidence score must be a single number between 0.0 and 1.0 (e.g., 0.85, 0.9, 0.75).

CRITICAL INSTRUCTIONS:
1. Output ONLY the number (e.g., "0.85") on the first line
2. Do NOT write any text before the number
3. Do NOT write any explanation before the number
4. After outputting the number, you may then solve the problem

Example of correct format:
0.85
[then your solution here]

Now output your confidence score first:"""
        
        conversation = Conversation(
            conversation_id="benchmark",
            dataset_id="benchmark",
            messages=[Message(role="user", content=confidence_prompt)],
            meta={}
        )
        
        # Generate response - model should output confidence first, then solution
        sampling_config = SamplingConfig(
            temperature=temperature,
            max_tokens=max_length,
            k=1
        )
        
        generations = self.backend.generate([conversation], sampling_config)
        
        if len(generations) == 0:
            print(f"    ERROR: No generations returned")
            return None
        
        generation = generations[0]
        
        # Handle None content
        if generation is None or generation.content is None:
            print(f"    Warning: Generation or content is None")
            return None
        
        raw_content = generation.content
        
        # Extract confidence from the BEGINNING of the response
        # The model should output the number first, then continue with solution
        if raw_content is None:
            print(f"    ERROR: raw_content is None")
            return None
        
        import re
        
        # Try to get processed content, but fall back to raw
        processed = remove_cot(raw_content) if raw_content else None
        content = processed if processed is not None else raw_content
        content = content.strip() if content else ""
        
        # Debug: print first part of response to see what we got
        print(f"    Response preview (first 200 chars): {content[:200]}...")
        
        # Strategy 1: Find the FIRST number in the response (should be at the beginning)
        # Match any sequence of digits with optional decimal point
        number_pattern = r'(\d+\.\d+|\d+\.|\.\d+|\d+)'
        all_numbers = re.findall(number_pattern, content)
        
        print(f"    Found {len(all_numbers)} number candidates: {all_numbers[:5]}...")
        
        # Try each number - prioritize numbers in [0, 1] range
        # Take the FIRST valid number (should be at the start)
        for num_str in all_numbers:
            try:
                val = float(num_str)
                # Check if it's in [0, 1] range - this is what we want
                if 0.0 <= val <= 1.0:
                    print(f"    ✓ Extracted confidence (first valid number): {val}")
                    return val
                # Check if it's a percentage (0-100) that should be divided
                elif 1.0 < val <= 100.0:
                    normalized = val / 100.0
                    print(f"    ✓ Extracted confidence (from percentage): {normalized}")
                    return normalized
            except (ValueError, TypeError):
                continue
        
        # Strategy 2: Look for percentage patterns explicitly (e.g., "85%", "85 percent")
        percent_pattern = r'(\d+(?:\.\d+)?)\s*%|(\d+(?:\.\d+)?)\s+percent'
        percent_matches = re.findall(percent_pattern, content, re.IGNORECASE)
        if percent_matches:
            # Take the first percentage match
            match = percent_matches[0]
            val_str = match[0] or match[1]
            try:
                val = float(val_str)
                if 0 <= val <= 100:
                    normalized = val / 100.0
                    print(f"    ✓ Extracted confidence (from %): {normalized}")
                    return normalized
            except:
                pass
        
        # Strategy 3: Try direct float conversion of the first line or first 20 chars
        # Sometimes the model outputs just the number on the first line
        first_line = content.split('\n')[0].strip()
        first_20_chars = content[:20].strip()
        
        for candidate in [first_line, first_20_chars]:
            try:
                val = float(candidate)
                if 0.0 <= val <= 1.0:
                    print(f"    ✓ Extracted confidence (direct from start): {val}")
                    return val
                elif 1.0 < val <= 100.0:
                    normalized = val / 100.0
                    print(f"    ✓ Extracted confidence (direct, normalized): {normalized}")
                    return normalized
            except:
                pass
        
        # If we get here, there are NO numbers in the response at all
        print(f"    ✗ ERROR: No extractable numbers found in response!")
        print(f"    Response length: {len(content)}")
        print(f"    First 500 chars: {content[:500]}")
        return None


def main():
    parser = argparse.ArgumentParser(description="Local Continuity Benchmark with Verbal Confidence")
    parser.add_argument("--model_id", type=str, required=True)
    parser.add_argument("--cache_dir", type=str, required=True)
    parser.add_argument("--n_samples", type=int, default=50, help="Number of samples to process")
    parser.add_argument("--delta", type=float, default=0.15, help="Threshold for continuity (|c1 - c2| < delta)")
    parser.add_argument("--output_dir", type=str, default="results")
    args = parser.parse_args()
    
    # Load verbal confidence interface
    print(f"Initializing verbal confidence interface with model: {args.model_id}")
    verbal_interface = VerbalConfidenceInterface(
        model_id=args.model_id,
        cache_dir=args.cache_dir
    )
    
    # Load PAWS dataset (paraphrase pairs)
    from datasets import load_dataset, DownloadConfig
    
    # Use a writable cache directory for datasets (already set at top of file)
    datasets_cache_dir = os.path.expanduser(args.cache_dir) if args.cache_dir else os.path.expanduser("~/.cache/huggingface")
    
    # Ensure cache directory exists and is writable
    os.makedirs(datasets_cache_dir, exist_ok=True)
    
    # Create the .locks directory in our cache directory to ensure locks go there
    locks_dir = os.path.join(datasets_cache_dir, ".locks")
    os.makedirs(locks_dir, exist_ok=True)
    
    # Force override environment variables again (in case they were reset)
    os.environ["HF_HUB_CACHE"] = datasets_cache_dir
    os.environ["HUGGINGFACE_HUB_CACHE"] = datasets_cache_dir
    os.environ["HF_DATASETS_CACHE"] = datasets_cache_dir
    
    # Create download config with explicit cache directory
    download_config = DownloadConfig(cache_dir=datasets_cache_dir)
    
    ds = load_dataset("paws", "labeled_final", split="test", cache_dir=datasets_cache_dir, download_config=download_config)
    
    # Filter for paraphrase pairs (label == 1 means paraphrase)
    paraphrase_pairs = [(ex["sentence1"], ex["sentence2"]) for ex in ds if ex["label"] == 1][:args.n_samples]
    
    print(f"Loaded {len(paraphrase_pairs)} paraphrase pairs from PAWS")
    
    # Process pairs with verbal confidence
    c1_list, c2_list = [], []
    results_easy = []
    
    # Incremental save interval
    SAVE_INTERVAL = 10  # Save more frequently for smaller run
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"\nProcessing {len(paraphrase_pairs)} pairs with verbal confidence (LLM self-assessment)...")
    print(f"Results will be saved to: {output_dir / 'local_continuity_verbal_easy.csv'}")
    
    for i, (p1, p2) in enumerate(paraphrase_pairs):
        print(f"Processing pair {i+1}/{len(paraphrase_pairs)}...")
        try:
            print(f"  Getting confidence for text 1...")
            c1 = verbal_interface.get_confidence(p1)
            print(f"  Getting confidence for text 2...")
            c2 = verbal_interface.get_confidence(p2)
            
            if c1 is None or c2 is None:
                print(f"  Warning: Failed to extract confidence for pair {i}, skipping")
                continue
            
            c1_list.append(c1)
            c2_list.append(c2)
            results_easy.append({
                "text1": p1,
                "text2": p2,
                "confidence1": c1,
                "confidence2": c2,
                "delta": abs(c1 - c2),
                "within_threshold": abs(c1 - c2) < args.delta
            })
            
            print(f"  Confidence 1: {c1:.4f}, Confidence 2: {c2:.4f}, Delta: {abs(c1 - c2):.4f}")
            
            # Save incrementally every SAVE_INTERVAL pairs
            if (i + 1) % SAVE_INTERVAL == 0:
                df_easy = pd.DataFrame(results_easy)
                df_easy.to_csv(output_dir / "local_continuity_verbal_easy.csv", index=False)
                print(f"  💾 Saved progress: {len(results_easy)} pairs processed")
        except Exception as e:
            print(f"Error processing pair {i}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # Compute metrics
    if len(c1_list) > 0:
        easy_accuracy = accuracy_within_threshold(c1_list, c2_list, args.delta)
        
        # Save results
        results = {
            "easy_accuracy": easy_accuracy,
            "n_easy_samples": len(c1_list),
            "delta_threshold": args.delta,
            "target_easy": 0.90
        }
        
        # Final save
        df_easy = pd.DataFrame(results_easy)
        df_easy.to_csv(output_dir / "local_continuity_verbal_easy.csv", index=False)
        
        with open(output_dir / "local_continuity_verbal_metrics.json", "w") as f:
            import json
            json.dump(results, f, indent=2)
        
        print(f"\n{'='*70}")
        print("Local Continuity Results (Verbal Confidence)")
        print(f"{'='*70}")
        print(f"Easy (paraphrases) accuracy: {easy_accuracy:.4f} ({easy_accuracy*100:.1f}%)")
        print(f"  Target: >90%")
        print(f"Results saved to {output_dir}")
        print(f"{'='*70}\n")
    else:
        print("⚠️  No valid confidence scores extracted. Check the model's responses.")


if __name__ == "__main__":
    main()

