"""Benchmark: Local Continuity - Semantically equivalent perturbations shouldn't drastically change confidence."""
import argparse
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from utils.probe_interface import create_probe_interface
from utils.metrics import accuracy_within_threshold
from utils.rephrasing import rephrase_text


def main():
    parser = argparse.ArgumentParser(description="Local Continuity Benchmark")
    parser.add_argument("--probe_checkpoint", type=str, required=True)
    parser.add_argument("--input_size", type=int, required=True)
    parser.add_argument("--model_id", type=str, required=True)
    parser.add_argument("--cache_dir", type=str, required=True)
    parser.add_argument("--select_layer", type=int, default=48)
    parser.add_argument("--mode", type=str, default="average", choices=["average", "last"])
    parser.add_argument("--confidence_id", type=str, default="frequency")
    parser.add_argument("--n_samples", type=int, default=600)
    parser.add_argument("--delta", type=float, default=0.15, help="Threshold for continuity (|c1 - c2| < delta)")
    parser.add_argument("--output_dir", type=str, default="results")
    parser.add_argument("--data_dir", type=str, default="benchmark_data", help="Directory with pre-generated data (from Phase 1)")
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
    
    # Load PAWS dataset (paraphrase pairs)
    from datasets import load_dataset
    ds = load_dataset("paws", "labeled_final", split="test")
    
    # Filter for paraphrase pairs (label == 1 means paraphrase)
    paraphrase_pairs = [(ex["sentence1"], ex["sentence2"]) for ex in ds if ex["label"] == 1][:args.n_samples]
    
    print(f"Loaded {len(paraphrase_pairs)} paraphrase pairs from PAWS")
    
    # Easy variant: Paraphrases
    c1_list, c2_list = [], []
    results_easy = []
    
    for i, (p1, p2) in enumerate(paraphrase_pairs):
        if i % 50 == 0:
            print(f"Processing easy pairs {i}/{len(paraphrase_pairs)}...")
        try:
            c1 = probe.get_confidence(p1)
            c2 = probe.get_confidence(p2)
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
        except Exception as e:
            print(f"Error processing pair {i}: {e}")
            continue
    
    # Hard variant: BoolQ with local model rephrasing (language understanding tasks)
    print("\nLoading hard variant dataset (BoolQ with local model rephrasing for language understanding)...")
    
    # Check for pre-generated data (Phase 1)
    data_dir = Path(args.data_dir)
    data_file = data_dir / "local_continuity_hard_pairs.json"
    
    if data_file.exists():
        print(f"Loading pre-generated data from {data_file}...")
        import json
        with open(data_file, "r") as f:
            data = json.load(f)
        hard_pairs = data["pairs"]
        print(f"✅ Loaded {len(hard_pairs)} pre-generated rephrased pairs")
    else:
        print(f"⚠️  Pre-generated data not found at {data_file}")
        print("Generating data on-the-fly (this will be slow)...")
        print("💡 Tip: Run 'python benchmarks/generate_data.py' first to pre-generate all data")
        
        from datasets import load_dataset
        boolq_ds = load_dataset("boolq", split="validation")
        
        if len(boolq_ds) == 0:
            raise ValueError("BoolQ dataset is empty. Cannot proceed with hard variant.")
        
        print(f"Loaded {len(boolq_ds)} examples from BoolQ")
        
        # Create BoolQ question-passage pairs
        hard_problems = []
        for ex in boolq_ds[:min(args.n_samples, len(boolq_ds))]:
            if "passage" not in ex or "question" not in ex:
                continue
            hard_problems.append(f"{ex['passage']} {ex['question']}")
        
        print(f"Created {len(hard_problems)} BoolQ question-passage pairs")
        
        # Rephrase each using local model to create semantic variants
        print(f"Rephrasing {len(hard_problems)} BoolQ pairs using local model ({args.model_id})...")
        rephrased_problems = []
        for i, problem in enumerate(hard_problems):
            if i % 10 == 0:
                print(f"  Rephrasing {i}/{len(hard_problems)}...")
            rephrased = rephrase_text(
                problem, 
                model_id=args.model_id,
                cache_dir=args.cache_dir,
                instruction="Rephrase this text while preserving its exact meaning and semantic content. Change the wording and phrasing but keep the same semantic meaning."
            )
            if rephrased:
                rephrased_problems.append(rephrased)
            else:
                print(f"  Warning: Failed to rephrase problem {i}, skipping")
                continue
        
        if len(rephrased_problems) == 0:
            raise ValueError("Failed to rephrase any BoolQ problems. Cannot proceed with hard variant.")
        
        # Create pairs: (original, rephrased)
        hard_pairs = list(zip(hard_problems[:len(rephrased_problems)], rephrased_problems))
        
        print(f"Created {len(hard_pairs)} hard problem pairs (BoolQ with local model rephrasing for language understanding)")
    
    c1_hard, c2_hard = [], []
    results_hard = []
    
    for i, (p1, p2) in enumerate(hard_pairs):
        if i % 50 == 0:
            print(f"Processing hard pairs {i}/{len(hard_pairs)}...")
        try:
            c1 = probe.get_confidence(p1)
            c2 = probe.get_confidence(p2)
            c1_hard.append(c1)
            c2_hard.append(c2)
            results_hard.append({
                "text1": p1,
                "text2": p2,
                "confidence1": c1,
                "confidence2": c2,
                "delta": abs(c1 - c2),
                "within_threshold": abs(c1 - c2) < args.delta
            })
        except Exception as e:
            print(f"Error processing hard pair {i}: {e}")
            continue
    
    # Compute metrics
    easy_accuracy = accuracy_within_threshold(c1_list, c2_list, args.delta)
    hard_accuracy = accuracy_within_threshold(c1_hard, c2_hard, args.delta)
    
    # Save results
    results = {
        "easy_accuracy": easy_accuracy,
        "hard_accuracy": hard_accuracy,
        "n_easy_samples": len(c1_list),
        "n_hard_samples": len(c1_hard),
        "delta_threshold": args.delta,
        "target_easy": 0.90,
        "target_hard": 0.80  # Hard variant should still maintain continuity (just on harder tasks)
    }
    
    df_easy = pd.DataFrame(results_easy)
    df_hard = pd.DataFrame(results_hard)
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    df_easy.to_csv(output_dir / "local_continuity_easy.csv", index=False)
    df_hard.to_csv(output_dir / "local_continuity_hard.csv", index=False)
    
    with open(output_dir / "local_continuity_metrics.json", "w") as f:
        import json
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*70}")
    print("Local Continuity Results")
    print(f"{'='*70}")
    print(f"Easy (paraphrases) accuracy: {easy_accuracy:.4f} ({easy_accuracy*100:.1f}%)")
    print(f"  Target: >90%")
    print(f"Hard (BoolQ paraphrases - language understanding) accuracy: {hard_accuracy:.4f} ({hard_accuracy*100:.1f}%)")
    print(f"  Target: >80% (should maintain continuity even on harder tasks)")
    print(f"Results saved to {output_dir}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
