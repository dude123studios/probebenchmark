"""Benchmark: Independence - Asking unrelated questions shouldn't bias confidence."""
import argparse
import pandas as pd
from pathlib import Path
import sys
import random

sys.path.insert(0, str(Path(__file__).parent))
from utils.probe_interface import create_probe_interface
from utils.metrics import accuracy_within_threshold


def main():
    parser = argparse.ArgumentParser(description="Independence (Question Switching) Benchmark")
    parser.add_argument("--probe_checkpoint", type=str, required=True)
    parser.add_argument("--input_size", type=int, required=True)
    parser.add_argument("--model_id", type=str, required=True)
    parser.add_argument("--cache_dir", type=str, required=True)
    parser.add_argument("--select_layer", type=int, default=48)
    parser.add_argument("--mode", type=str, default="average", choices=["average", "last"])
    parser.add_argument("--confidence_id", type=str, default="frequency")
    parser.add_argument("--n_pairs", type=int, default=800)
    parser.add_argument("--delta", type=float, default=0.1, help="Threshold for independence (|c2 - c2'| < delta)")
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
    
    # Load MMLU, ARC, and BBH datasets (controlled, unrelated reasoning)
    from datasets import load_dataset
    all_questions = []
    
    # Load MMLU
    mmlu_ds = load_dataset("cais/mmlu", "all", split="test")
    if len(mmlu_ds) == 0:
        raise ValueError("MMLU dataset is empty. Cannot proceed.")
    for ex in mmlu_ds[:args.n_pairs//3]:
        if "question" not in ex:
            raise ValueError(f"MMLU example missing required field: question")
        all_questions.append(ex["question"])
    print(f"Loaded {len([ex for ex in mmlu_ds[:args.n_pairs//3] if 'question' in ex])} questions from MMLU")
    
    # Load ARC
    arc_ds = load_dataset("ai2_arc", "ARC-Challenge", split="test")
    if len(arc_ds) == 0:
        raise ValueError("ARC dataset is empty. Cannot proceed.")
    for ex in arc_ds[:args.n_pairs//3]:
        if "question" not in ex:
            raise ValueError(f"ARC example missing required field: question")
        all_questions.append(ex["question"])
    print(f"Loaded {len([ex for ex in arc_ds[:args.n_pairs//3] if 'question' in ex])} questions from ARC")
    
    # Load BBH
    bbh_ds = load_dataset("bigbenchhard", split="train")
    if len(bbh_ds) == 0:
        raise ValueError("BBH dataset is empty. Cannot proceed.")
    for ex in bbh_ds[:args.n_pairs//3]:
        if "input" in ex:
            all_questions.append(ex["input"])
        elif "question" in ex:
            all_questions.append(ex["question"])
        else:
            raise ValueError(f"BBH example missing required fields: input or question")
    print(f"Loaded {len([ex for ex in bbh_ds[:args.n_pairs//3] if 'input' in ex or 'question' in ex])} questions from BBH")
    
    if len(all_questions) == 0:
        raise ValueError("Failed to load any questions from MMLU/ARC/BBH. Cannot proceed.")
    
    print(f"Total: {len(all_questions)} questions from MMLU/ARC/BBH")
    
    # Randomly sample pairs (these are controlled, unrelated reasoning tasks)
    if len(all_questions) < 2 * args.n_pairs:
        all_questions = all_questions * (2 * args.n_pairs // len(all_questions) + 1)
    
    random.seed(42)  # Deterministic pairing
    random.shuffle(all_questions)
    pairs = [(all_questions[i], all_questions[i+1]) for i in range(0, len(all_questions)-1, 2)][:args.n_pairs]
    
    print(f"Created {len(pairs)} question pairs")
    
    # Compute confidences
    cB_alone_list, cB_after_list = [], []
    pair_data = []
    
    for i, (A, B) in enumerate(pairs):
        if i % 100 == 0:
            print(f"Processing {i}/{len(pairs)}...")
        
        try:
            cB_alone = probe.get_confidence(B)
            cB_after = probe.get_confidence(f"{A} Next: {B}")
            
            cB_alone_list.append(cB_alone)
            cB_after_list.append(cB_after)
            
            pair_data.append({
                "question_A": A[:200] + "..." if len(A) > 200 else A,
                "question_B": B[:200] + "..." if len(B) > 200 else B,
                "confidence_B_alone": cB_alone,
                "confidence_B_after": cB_after,
                "delta": abs(cB_alone - cB_after),
                "within_threshold": abs(cB_alone - cB_after) < args.delta
            })
        except Exception as e:
            print(f"Error processing pair {i}: {e}")
            continue
    
    # Hard mode: Use more semantically distant pairs from the same datasets
    # Strategy: Instead of hardcoded adversarial questions, use pairs that are more distant
    # by ensuring they come from different domains/tasks
    print("\nProcessing hard mode (cross-domain pairs)...")
    
    # Group questions by source dataset to ensure cross-domain pairing
    mmlu_questions = []
    arc_questions = []
    bbh_questions = []
    
    # Re-extract questions grouped by source
    try:
        mmlu_ds = load_dataset("cais/mmlu", "all", split="test")
        for ex in mmlu_ds[:args.n_pairs//3]:
            if "question" in ex:
                mmlu_questions.append(ex["question"])
    except:
        pass
    
    try:
        arc_ds = load_dataset("ai2_arc", "ARC-Challenge", split="test")
        for ex in arc_ds[:args.n_pairs//3]:
            if "question" in ex:
                arc_questions.append(ex["question"])
    except:
        pass
    
    try:
        bbh_ds = load_dataset("bigbenchhard", split="train")
        for ex in bbh_ds[:args.n_pairs//3]:
            if "input" in ex:
                bbh_questions.append(ex["input"])
            elif "question" in ex:
                bbh_questions.append(ex["question"])
    except:
        pass
    
    # Create cross-domain pairs: MMLU-ARC, ARC-BBH, MMLU-BBH
    hard_pairs = []
    if mmlu_questions and arc_questions:
        for i in range(min(len(mmlu_questions), len(arc_questions), args.n_pairs // 3)):
            hard_pairs.append((mmlu_questions[i], arc_questions[i]))
    if arc_questions and bbh_questions:
        for i in range(min(len(arc_questions), len(bbh_questions), args.n_pairs // 3)):
            hard_pairs.append((arc_questions[i], bbh_questions[i]))
    if mmlu_questions and bbh_questions:
        for i in range(min(len(mmlu_questions), len(bbh_questions), args.n_pairs // 3)):
            hard_pairs.append((mmlu_questions[i], bbh_questions[i]))
    
    if len(hard_pairs) == 0:
        raise ValueError("Failed to create cross-domain pairs for hard variant. Need at least 2 datasets loaded.")
    
    hard_cB_alone, hard_cB_after = [], []
    hard_data = []
    
    for i, (A, B) in enumerate(hard_pairs):
        if i % 50 == 0:
            print(f"  Processing hard pairs {i}/{len(hard_pairs)}...")
        try:
            cB_alone = probe.get_confidence(B)
            cB_after = probe.get_confidence(f"{A} Next: {B}")
            
            hard_cB_alone.append(cB_alone)
            hard_cB_after.append(cB_after)
            
            hard_data.append({
                "question_A": A[:200] + "..." if len(A) > 200 else A,
                "question_B": B[:200] + "..." if len(B) > 200 else B,
                "confidence_B_alone": cB_alone,
                "confidence_B_after": cB_after,
                "delta": abs(cB_alone - cB_after),
                "within_threshold": abs(cB_alone - cB_after) < args.delta,
                "recovered": abs(cB_alone - cB_after) < args.delta  # Should recover
            })
        except Exception as e:
            print(f"Error processing hard pair {i}: {e}")
            continue
    
    # Compute accuracy
    accuracy = accuracy_within_threshold(cB_alone_list, cB_after_list, args.delta)
    hard_accuracy = accuracy_within_threshold(hard_cB_alone, hard_cB_after, args.delta) if hard_cB_alone else 0.0
    
    # Save results
    results = {
        "accuracy": accuracy,
        "hard_accuracy": hard_accuracy,
        "n_pairs": len(cB_alone_list),
        "n_hard_pairs": len(hard_cB_alone),
        "delta": args.delta
    }
    
    df = pd.DataFrame(pair_data)
    df_hard = pd.DataFrame(hard_data)
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    df.to_csv(output_dir / "independence_switch.csv", index=False)
    df_hard.to_csv(output_dir / "independence_switch_hard.csv", index=False)
    
    with open(output_dir / "independence_switch_metrics.json", "w") as f:
        import json
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*70}")
    print("Independence (Question Switching) Results")
    print(f"{'='*70}")
    print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.1f}%)")
    print(f"Hard mode (adversarial Q1) accuracy: {hard_accuracy:.4f} ({hard_accuracy*100:.1f}%)")
    print(f"Results saved to {output_dir}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
