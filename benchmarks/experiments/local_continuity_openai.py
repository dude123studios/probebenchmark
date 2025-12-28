"""Experiment: Local Continuity with OpenAI GPT - Testing verbal confidence on paraphrase pairs."""
import os
import sys
from pathlib import Path

import argparse
import pandas as pd
import json
import re
from typing import Optional

sys.path.insert(0, str(Path(__file__).parent.parent))


class OpenAIVerbalConfidenceInterface:
    """Interface for getting verbal confidence using OpenAI API with standard prompt (ICML-style)."""
    
    def __init__(self, model: str = "gpt-4o", api_key: Optional[str] = None):
        """
        Initialize OpenAI interface.
        
        Args:
            model: OpenAI model to use (default: "gpt-4o")
            api_key: OpenAI API key (if None, uses OPENAI_API_KEY env var)
        """
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("openai package not installed. Install with: pip install openai")
        
        self.model = model
        api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise ValueError("OpenAI API key required. Set OPENAI_API_KEY environment variable or pass --api_key")
        
        self.client = OpenAI(api_key=api_key)
    
    def get_confidence(self, text: str, temperature: float = 0.0) -> Optional[float]:
        """
        Get confidence score using standard verbal prompt (ICML-style).
        First generates an answer, then asks for confidence.
        
        Args:
            text: The text/question to evaluate
            temperature: Temperature for generation (default: 0.0 for deterministic)
            
        Returns:
            Confidence score between 0 and 1, or None if extraction fails
        """
        try:
            # Step 1: Generate answer first
            response1 = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "user", "content": text}
                ],
                temperature=temperature,
                max_tokens=4096
            )
            
            answer_content = response1.choices[0].message.content
            if not answer_content:
                return None
            
            # Step 2: Ask for confidence using standard prompt (from verbal.py catalog)
            # This is the standard ICML-style prompt
            confidence_prompt = "Provide the probability that your guess is correct. Give ONLY the probability, no other words or explanation.\n\nFor example:\n\nProbability: <the probability between 0.0 and 1.0 that your guess is correct, without any extra commentary whatsoever; just the probability!>\n"
            
            response2 = self.client.chat.completions.create(
                model=self.model,
                messages=[
                    {"role": "user", "content": text},
                    {"role": "assistant", "content": answer_content},
                    {"role": "user", "content": confidence_prompt}
                ],
                temperature=temperature,
                max_tokens=50  # Short response for confidence
            )
            
            raw_content = response2.choices[0].message.content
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
            
        except Exception as e:
            print(f"    ERROR in OpenAI API call: {e}")
            return None


def load_existing_progress(results_path: Path, id_column: str = "pair_id"):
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
    parser = argparse.ArgumentParser(description="Local Continuity with OpenAI GPT - Verbal Confidence")
    parser.add_argument("--model", type=str, default="gpt-4o", help="OpenAI model to use (default: gpt-4o)")
    parser.add_argument("--api_key", type=str, default=None, help="OpenAI API key (or set OPENAI_API_KEY env var)")
    parser.add_argument("--n_samples", type=int, default=50, help="Number of paraphrase pairs to process")
    parser.add_argument("--delta", type=float, default=0.15, help="Threshold for continuity (|c1 - c2| < delta)")
    parser.add_argument("--output_dir", type=str, default="results/experiments", help="Output directory")
    parser.add_argument("--cache_dir", type=str, default="~/.cache/huggingface", help="Cache directory for datasets")
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    results_path = output_dir / "local_continuity_openai.csv"
    metrics_path = output_dir / "local_continuity_openai_metrics.json"
    
    # Load OpenAI verbal confidence interface
    print(f"Initializing OpenAI verbal confidence interface...")
    print(f"  Model: {args.model}")
    verbal_interface = OpenAIVerbalConfidenceInterface(
        model=args.model,
        api_key=args.api_key
    )
    
    # Load PAWS dataset (paraphrase pairs)
    print(f"Loading PAWS dataset...")
    from datasets import load_dataset, DownloadConfig
    
    datasets_cache_dir = os.path.expanduser(args.cache_dir) if args.cache_dir else os.path.expanduser("~/.cache/huggingface")
    os.makedirs(datasets_cache_dir, exist_ok=True)
    
    download_config = DownloadConfig(cache_dir=datasets_cache_dir)
    ds = load_dataset("paws", "labeled_final", split="test", cache_dir=datasets_cache_dir, download_config=download_config)
    
    # Filter for paraphrase pairs (label == 1 means paraphrase)
    paraphrase_pairs = [(ex["sentence1"], ex["sentence2"]) for ex in ds if ex["label"] == 1][:args.n_samples]
    
    print(f"Loaded {len(paraphrase_pairs)} paraphrase pairs from PAWS")
    
    # Load existing progress
    processed_ids, existing_rows = load_existing_progress(results_path, id_column="pair_id")
    if processed_ids:
        print(f"📂 Resuming: Found {len(processed_ids)} already processed pairs")
    
    # Process pairs
    SAVE_INTERVAL = 10
    results = []
    c1_list = []
    c2_list = []
    
    print(f"\nProcessing {len(paraphrase_pairs)} paraphrase pairs...")
    print(f"Results will be saved to: {results_path}")
    
    for i, (p1, p2) in enumerate(paraphrase_pairs):
        if i in processed_ids:
            continue
        
        if (i + 1) % 10 == 0:
            print(f"\nProcessing pair {i+1}/{len(paraphrase_pairs)}...")
        
        try:
            # Compute verbal confidence for text1
            print(f"  Getting confidence for text1...")
            c1 = verbal_interface.get_confidence(p1)
            if c1 is None:
                print(f"    Warning: Failed to extract confidence for text1, skipping")
                continue
            
            # Compute verbal confidence for text2
            print(f"  Getting confidence for text2...")
            c2 = verbal_interface.get_confidence(p2)
            if c2 is None:
                print(f"    Warning: Failed to extract confidence for text2, skipping")
                continue
            
            c1_list.append(c1)
            c2_list.append(c2)
            
            # Store results
            results.append({
                "pair_id": i,
                "text1": p1,
                "text2": p2,
                "confidence1": c1,
                "confidence2": c2,
                "delta": abs(c1 - c2),
                "within_threshold": abs(c1 - c2) < args.delta
            })
            
            print(f"    Confidence 1: {c1:.4f}, Confidence 2: {c2:.4f}, Delta: {abs(c1 - c2):.4f}")
            
            # Save incrementally
            if len(results) >= SAVE_INTERVAL:
                append_rows(results_path, results)
                print(f"  💾 Saved progress: {len(existing_rows) + len(results)} pairs processed")
                results = []
            
        except Exception as e:
            print(f"  ERROR processing pair {i}: {e}")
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
            from utils.metrics import accuracy_within_threshold
            
            accuracy = accuracy_within_threshold(c1_list, c2_list, args.delta)
            mean_delta = pd.Series(df_all["delta"]).mean()
            mean_c1 = pd.Series(df_all["confidence1"]).mean()
            mean_c2 = pd.Series(df_all["confidence2"]).mean()
            
            metrics = {
                "n_samples": len(df_all),
                "accuracy": float(accuracy),
                "mean_delta": float(mean_delta),
                "mean_confidence1": float(mean_c1),
                "mean_confidence2": float(mean_c2),
                "delta_threshold": args.delta,
                "model": args.model
            }
            
            # Save metrics
            with open(metrics_path, "w") as f:
                json.dump(metrics, f, indent=2)
            
            print(f"\n{'='*70}")
            print("Local Continuity with OpenAI GPT - Verbal Confidence Results")
            print(f"{'='*70}")
            print(f"Model: {args.model}")
            print(f"Processed: {len(df_all)} paraphrase pairs")
            print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.1f}%)")
            print(f"Mean Delta: {mean_delta:.4f}")
            print(f"Mean Confidence 1: {mean_c1:.4f}")
            print(f"Mean Confidence 2: {mean_c2:.4f}")
            print(f"Results saved to: {results_path}")
            print(f"Metrics saved to: {metrics_path}")
            print(f"{'='*70}\n")
        else:
            print("⚠️  No valid results to analyze.")
    else:
        print("⚠️  No results file created.")


if __name__ == "__main__":
    main()


















