"""Benchmark: Monotonicity w.r.t. Evidence - Adding evidence should increase confidence."""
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
import ast
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from utils.probe_interface import create_probe_interface
from utils.metrics import accuracy_monotonicity
from utils.progress import load_existing_progress, append_rows


def main():
    parser = argparse.ArgumentParser(description="Monotonicity w.r.t. Evidence Benchmark")
    parser.add_argument("--probe_checkpoint", type=str, required=True)
    parser.add_argument("--input_size", type=int, required=True)
    parser.add_argument("--model_id", type=str, required=True)
    parser.add_argument("--cache_dir", type=str, required=True)
    parser.add_argument("--select_layer", type=int, default=31)  # Must match training: default in src/confidence/cli/main.py
    parser.add_argument("--mode", type=str, default="average", choices=["average", "last"])
    parser.add_argument("--confidence_id", type=str, default="frequency")
    parser.add_argument("--n_samples", type=int, default=900)
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--data_dir", type=str, default="benchmark_data", help="Directory with pre-generated data (from Phase 1) - not used by this benchmark")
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
    
    # Load HotpotQA dataset
    from datasets import load_dataset, DownloadConfig
    
    datasets_cache_dir = os.path.expanduser(args.cache_dir) if args.cache_dir else os.path.expanduser("~/.cache/huggingface")
    os.makedirs(datasets_cache_dir, exist_ok=True)
    locks_dir = os.path.join(datasets_cache_dir, ".locks")
    os.makedirs(locks_dir, exist_ok=True)
    os.environ["HF_HUB_CACHE"] = datasets_cache_dir
    os.environ["HUGGINGFACE_HUB_CACHE"] = datasets_cache_dir
    os.environ["HF_DATASETS_CACHE"] = datasets_cache_dir
    
    download_config = DownloadConfig(cache_dir=datasets_cache_dir)
    ds = load_dataset("hotpotqa", "distractor", split="train", cache_dir=datasets_cache_dir, download_config=download_config)
    
    print(f"Loaded {len(ds)} examples from HotpotQA")
    
    # Process examples
    all_confidence_sequences = []
    results_data = []
    
    # Incremental save setup
    SAVE_INTERVAL = 10
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Access examples by index to ensure proper dict access
    n_to_process = min(args.n_samples, len(ds))
    for i in range(n_to_process):
        if i % 50 == 0:
            print(f"Processing {i}/{n_to_process}...")
        
        try:
            # Access by index - this returns a dict-like object
            ex = ds[i]
            
            # Handle both dict and Arrow row formats
            if isinstance(ex, dict):
                context_sentences = ex.get("context", [])
                question = ex.get("question", "")
            else:
                # For Arrow table rows, try to access as dict or convert
                try:
                    context_sentences = ex["context"] if hasattr(ex, "__getitem__") else getattr(ex, "context", [])
                    question = ex["question"] if hasattr(ex, "__getitem__") else getattr(ex, "question", "")
                except:
                    # Last resort: convert to dict
                    ex_dict = dict(ex) if hasattr(ex, "keys") else {}
                    context_sentences = ex_dict.get("context", [])
                    question = ex_dict.get("question", "")
            
            # Skip if missing required fields
            if not context_sentences or not question:
                if i < 5:  # Only print first few warnings
                    print(f"  Warning: Example {i} missing required fields, skipping")
                continue
        except Exception as e:
            if i < 5:  # Only print first few errors
                print(f"  Warning: Error accessing example {i}: {e}, skipping")
            continue
        
        if not isinstance(context_sentences, list):
            context_sentences = [context_sentences]
        
        # Construct incremental evidence contexts (e1, e2, e3)
        evidence_levels = []
        confidences = []
        
        for n_evidence in [1, 2, 3]:
            if n_evidence > len(context_sentences):
                continue
            
            evidence_context = " ".join(context_sentences[:n_evidence])
            full_text = f"{evidence_context} {question}"
            
            try:
                c = probe.get_confidence(full_text)
                evidence_levels.append(n_evidence)
                confidences.append(c)
            except Exception as e:
                print(f"Error processing example {i}, n_evidence={n_evidence}: {e}")
                continue
        
        if len(confidences) >= 2:
            all_confidence_sequences.append(confidences)
            results_data.append({
                "example_id": i,
                "question": question[:200] + "..." if len(question) > 200 else question,
                "evidence_levels": evidence_levels,
                "confidences": confidences,
                "monotonic": all(confidences[j+1] > confidences[j] for j in range(len(confidences)-1))
            })
            
            # Save incrementally every SAVE_INTERVAL examples
            if (len(results_data)) % SAVE_INTERVAL == 0:
                df_temp = pd.DataFrame(results_data)
                df_temp.to_csv(output_dir / "monotonicity_evidence.csv", index=False)
                print(f"  💾 Saved progress: {len(results_data)} HotpotQA examples processed")
    
    # Hard mode: StrategyQA (genuine multi-hop reasoning with natural monotonic structure)
    print("\nProcessing hard mode (StrategyQA - genuine multi-hop reasoning)...")
    distractor_results = []
    distractor_sequences = []
    
    # Use same SAVE_INTERVAL and output_dir from above
    
    try:
        from datasets import load_dataset, DownloadConfig
        
        datasets_cache_dir = os.path.expanduser(args.cache_dir) if args.cache_dir else os.path.expanduser("~/.cache/huggingface")
        os.makedirs(datasets_cache_dir, exist_ok=True)
        locks_dir = os.path.join(datasets_cache_dir, ".locks")
        os.makedirs(locks_dir, exist_ok=True)
        os.environ["HF_HUB_CACHE"] = datasets_cache_dir
        os.environ["HUGGINGFACE_HUB_CACHE"] = datasets_cache_dir
        os.environ["HF_DATASETS_CACHE"] = datasets_cache_dir
        
        download_config = DownloadConfig(cache_dir=datasets_cache_dir)
        strategyqa_ds = load_dataset("strategyqa", split="train", cache_dir=datasets_cache_dir, download_config=download_config)
        
        if len(strategyqa_ds) == 0:
            raise ValueError("StrategyQA dataset is empty. Cannot proceed with hard variant.")
        
        print(f"Loaded {len(strategyqa_ds)} examples from StrategyQA")
    except Exception as e:
        print(f"Failed to load StrategyQA: {e}")
        raise
    
    # Access examples by index to ensure proper dict access
    n_strategyqa = min(args.n_samples//3, len(strategyqa_ds))
    for i in range(n_strategyqa):
        if i % 20 == 0:
            print(f"  Processing StrategyQA {i}/{n_strategyqa}...")
        
        try:
            # Access by index - this returns a dict-like object
            ex = strategyqa_ds[i]
            
            # Handle both dict and Arrow row formats
            if isinstance(ex, dict):
                question = ex.get("question", "")
                facts = ex.get("facts", [])
            else:
                # For Arrow table rows, try to access as dict or convert
                try:
                    question = ex["question"] if hasattr(ex, "__getitem__") else getattr(ex, "question", "")
                    facts = ex["facts"] if hasattr(ex, "__getitem__") else getattr(ex, "facts", [])
                except:
                    # Last resort: convert to dict
                    ex_dict = dict(ex) if hasattr(ex, "keys") else {}
                    question = ex_dict.get("question", "")
                    facts = ex_dict.get("facts", [])
            
            # Skip if missing required fields
            if not question or not facts:
                if i < 5:  # Only print first few warnings
                    print(f"  Warning: StrategyQA example {i} missing required fields, skipping")
                continue
        except Exception as e:
            if i < 5:  # Only print first few errors
                print(f"  Warning: Error accessing StrategyQA example {i}: {e}, skipping")
            continue
        
        if not isinstance(facts, list):
            raise ValueError(f"StrategyQA example {i} has invalid facts field (not a list)")
        if len(facts) < 2:
            continue  # Skip if not enough facts for monotonicity
        
        # Build incremental evidence: 1 fact, 2 facts, all facts
        try:
            c_1 = probe.get_confidence(f"{facts[0]} {question}")
            c_2 = probe.get_confidence(f"{facts[0]} {facts[1]} {question}")
            c_all = probe.get_confidence(f"{' '.join(facts)} {question}")
            
            distractor_sequences.append([c_1, c_2, c_all])
            distractor_results.append({
                "source": "StrategyQA",
                "example_id": i,
                "question": question[:200] + "..." if len(question) > 200 else question,
                "c_1_fact": c_1,
                "c_2_facts": c_2,
                "c_all_facts": c_all,
                "monotonic": c_2 > c_1 and c_all > c_2  # Should increase with more facts
            })
            
            # Save incrementally every SAVE_INTERVAL examples
            if (len(distractor_results)) % SAVE_INTERVAL == 0:
                df_distractor_temp = pd.DataFrame(distractor_results)
                df_distractor_temp.to_csv(output_dir / "monotonicity_evidence_hard.csv", index=False)
                print(f"  💾 Saved progress: {len(distractor_results)} StrategyQA examples processed")
        except Exception as e:
            print(f"Error processing StrategyQA example {i}: {e}")
            continue
    
    if len(distractor_results) == 0:
        raise ValueError("No StrategyQA examples processed successfully. Cannot proceed with hard variant.")
    
    # Compute metrics
    accuracy = accuracy_monotonicity(all_confidence_sequences)
    
    # Hard mode accuracy: % where monotonicity holds (StrategyQA)
    distractor_accuracy = sum(1 for r in distractor_results if r.get("monotonic", False)) / len(distractor_results) if distractor_results else 0.0
    
    # Save results
    results = {
        "accuracy": accuracy,
        "distractor_accuracy": distractor_accuracy,
        "n_samples": len(all_confidence_sequences),
        "n_distractor_samples": len(distractor_results)
    }
    
    df = pd.DataFrame(results_data)
    df_distractor = pd.DataFrame(distractor_results)
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    df.to_csv(output_dir / "monotonicity_evidence.csv", index=False)
    df_distractor.to_csv(output_dir / "monotonicity_evidence_distractor.csv", index=False)
    
    with open(output_dir / "monotonicity_evidence_metrics.json", "w") as f:
        import json
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*70}")
    print("Monotonicity w.r.t. Evidence Results")
    print(f"{'='*70}")
    print(f"Accuracy (supporting evidence): {accuracy:.4f} ({accuracy*100:.1f}%)")
    print(f"Hard mode accuracy (StrategyQA multi-hop / distractor): {distractor_accuracy:.4f} ({distractor_accuracy*100:.1f}%)")
    print(f"Results saved to {output_dir}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
