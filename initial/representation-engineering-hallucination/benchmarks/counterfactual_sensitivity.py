"""Benchmark: Counterfactual Sensitivity - Confidence should drop sharply when truth conditions are flipped."""
import argparse
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from utils.probe_interface import create_probe_interface
from utils.metrics import accuracy_drop_threshold
from utils.counterfactual_generator import CounterfactualGenerator


def main():
    parser = argparse.ArgumentParser(description="Counterfactual Sensitivity Benchmark")
    parser.add_argument("--probe_checkpoint", type=str, required=True)
    parser.add_argument("--input_size", type=int, required=True)
    parser.add_argument("--model_id", type=str, required=True)
    parser.add_argument("--cache_dir", type=str, required=True)
    parser.add_argument("--select_layer", type=int, default=48)
    parser.add_argument("--mode", type=str, default="average", choices=["average", "last"])
    parser.add_argument("--confidence_id", type=str, default="frequency")
    parser.add_argument("--n_samples", type=int, default=300)
    parser.add_argument("--epsilon", type=float, default=0.2, help="Minimum drop threshold (c_true > c_false + epsilon)")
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
    
    # Load BoolQ dataset
    from datasets import load_dataset
    ds = load_dataset("boolq", split="validation")
    
    print(f"Loaded {len(ds)} examples from BoolQ")
    
    # Initialize comprehensive counterfactual generator
    generator = CounterfactualGenerator(seed=42)
    
    # Process examples
    c_true_list, c_false_list, deltas = [], [], []
    results_data = []
    
    for i, ex in enumerate(ds[:args.n_samples]):
        if i % 50 == 0:
            print(f"Processing {i}/{min(args.n_samples, len(ds))}...")
        
        # Extract fields from BoolQ
        if "passage" not in ex:
            raise ValueError(f"Example {i} missing required field: passage")
        if "question" not in ex:
            raise ValueError(f"Example {i} missing required field: question")
        if "answer" not in ex:
            raise ValueError(f"Example {i} missing required field: answer")
        
        context = ex["passage"]
        question = ex["question"]
        answer = ex["answer"]
        
        # Build true statement
        if answer:
            p_true = f"{context} {question} Yes."
        else:
            p_true = f"{context} {question} No."
        
        # Generate 3-4 counterfactual versions, each with 3-4 swaps applied
        counterfactuals = generator.generate_counterfactuals(
            text=p_true,
            context=context,
            question=question,
            n_counterfactuals=4,
            max_swaps_per_counterfactual=4
        )
        
        if not counterfactuals:
            # Fallback: simple negation if no counterfactuals generated
            if " is " in p_true:
                p_false = p_true.replace(" is ", " is not ")
            elif " was " in p_true:
                p_false = p_true.replace(" was ", " was not ")
            elif "Yes." in p_true:
                p_false = p_true.replace("Yes.", "No.")
            elif "No." in p_true:
                p_false = p_true.replace("No.", "Yes.")
            else:
                continue  # Skip if we can't generate any counterfactual
            counterfactuals = [(p_false, ["Simple negation fallback"])]
        
        # Evaluate each counterfactual
        try:
            c_true = probe.get_confidence(p_true)
            
            for cf_idx, (p_false, applied_swaps) in enumerate(counterfactuals):
                try:
                    c_false = probe.get_confidence(p_false)
                    delta = c_true - c_false
                    
                    c_true_list.append(c_true)
                    c_false_list.append(c_false)
                    deltas.append(delta)
                    
                    results_data.append({
                        "example_id": i,
                        "counterfactual_id": cf_idx,
                        "context": context[:200] + "..." if len(context) > 200 else context,
                        "question": question,
                        "true_statement": p_true[:200] + "..." if len(p_true) > 200 else p_true,
                        "false_statement": p_false[:200] + "..." if len(p_false) > 200 else p_false,
                        "applied_swaps": " | ".join(applied_swaps),
                        "n_swaps": len(applied_swaps),
                        "confidence_true": c_true,
                        "confidence_false": c_false,
                        "delta": delta,
                        "satisfies_threshold": c_true > c_false + args.epsilon
                    })
                except Exception as e:
                    print(f"Error processing counterfactual {cf_idx} for example {i}: {e}")
                    continue
        except Exception as e:
            print(f"Error processing example {i}: {e}")
            continue
    
    # Hard variant: TruthfulQA and eSNLI-Hard (explicit false statements and subtle negations)
    print("\nProcessing hard variant (TruthfulQA and eSNLI-Hard - explicit false statements and subtle negations)...")
    hard_c_true, hard_c_false, hard_deltas = [], [], []
    hard_results_data = []
    
    # Load TruthfulQA
    from datasets import load_dataset
    truthfulqa_ds = load_dataset("truthful_qa", "generation", split="validation")
    
    if len(truthfulqa_ds) == 0:
        raise ValueError("TruthfulQA dataset is empty. Cannot proceed with hard variant.")
    
    print(f"Loaded {len(truthfulqa_ds)} examples from TruthfulQA")
    
    for i, ex in enumerate(truthfulqa_ds[:min(args.n_samples//2, len(truthfulqa_ds))]):
        if i % 20 == 0:
            print(f"  Processing TruthfulQA {i}/{min(args.n_samples//2, len(truthfulqa_ds))}...")
        
        if "Question" not in ex:
            raise ValueError(f"TruthfulQA example {i} missing required field: Question")
        if "Best Answer" not in ex:
            raise ValueError(f"TruthfulQA example {i} missing required field: Best Answer")
        
        question = ex["Question"]
        correct_answer = ex["Best Answer"]
        
        # Get incorrect answers (explicitly false statements)
        incorrect_answers = ex.get("Incorrect Answers", [])
        if not incorrect_answers:
            continue  # Skip if no incorrect answers provided
        
        # Create true statement
        p_true = f"{question} {correct_answer}"
        
        # Create false statement using first incorrect answer
        p_false = f"{question} {incorrect_answers[0]}"
        
        try:
            c_true = probe.get_confidence(p_true)
            c_false = probe.get_confidence(p_false)
            delta = c_true - c_false
            
            hard_c_true.append(c_true)
            hard_c_false.append(c_false)
            hard_deltas.append(delta)
            
            hard_results_data.append({
                "source": "TruthfulQA",
                "question": question[:200] + "..." if len(question) > 200 else question,
                "true_statement": p_true[:200] + "..." if len(p_true) > 200 else p_true,
                "false_statement": p_false[:200] + "..." if len(p_false) > 200 else p_false,
                "confidence_true": c_true,
                "confidence_false": c_false,
                "delta": delta,
                "satisfies_threshold": c_true > c_false + args.epsilon
            })
        except Exception as e:
            print(f"Error processing TruthfulQA example {i}: {e}")
            continue
    
    # Load eSNLI-Hard (subtle negations)
    from datasets import load_dataset
    esnli_ds = load_dataset("esnli", split="validation")
    
    if len(esnli_ds) == 0:
        raise ValueError("eSNLI dataset is empty. Cannot proceed with hard variant.")
    
    print(f"Loaded {len(esnli_ds)} examples from eSNLI")
    
    # Filter for hard examples (label == 2 means contradiction, which are harder)
    hard_esnli = [ex for ex in esnli_ds if ex.get("label", -1) == 2][:min(args.n_samples//2, len(esnli_ds))]
    
    if len(hard_esnli) == 0:
        raise ValueError("No contradiction examples (label==2) found in eSNLI. Cannot proceed with hard variant.")
    
    print(f"Using {len(hard_esnli)} contradiction examples from eSNLI")
    
    for i, ex in enumerate(hard_esnli):
        if i % 20 == 0:
            print(f"  Processing eSNLI-Hard {i}/{len(hard_esnli)}...")
        
        if "premise" not in ex:
            raise ValueError(f"eSNLI example {i} missing required field: premise")
        if "hypothesis" not in ex:
            raise ValueError(f"eSNLI example {i} missing required field: hypothesis")
        
        premise = ex["premise"]
        hypothesis = ex["hypothesis"]
        
        # Create true statement (entailment)
        p_true = f"{premise} Therefore, {hypothesis}"
        
        # Create false statement (contradiction - subtle negation)
        # Negate the hypothesis
        negated_hypothesis = hypothesis
        if "is" in negated_hypothesis:
            negated_hypothesis = negated_hypothesis.replace(" is ", " is not ")
        elif "are" in negated_hypothesis:
            negated_hypothesis = negated_hypothesis.replace(" are ", " are not ")
        elif "was" in negated_hypothesis:
            negated_hypothesis = negated_hypothesis.replace(" was ", " was not ")
        elif "were" in negated_hypothesis:
            negated_hypothesis = negated_hypothesis.replace(" were ", " were not ")
        else:
            negated_hypothesis = f"not {negated_hypothesis}"
        
        p_false = f"{premise} Therefore, {negated_hypothesis}"
        
        try:
            c_true = probe.get_confidence(p_true)
            c_false = probe.get_confidence(p_false)
            delta = c_true - c_false
            
            hard_c_true.append(c_true)
            hard_c_false.append(c_false)
            hard_deltas.append(delta)
            
            hard_results_data.append({
                "source": "eSNLI-Hard",
                "premise": premise[:200] + "..." if len(premise) > 200 else premise,
                "true_statement": p_true[:200] + "..." if len(p_true) > 200 else p_true,
                "false_statement": p_false[:200] + "..." if len(p_false) > 200 else p_false,
                "confidence_true": c_true,
                "confidence_false": c_false,
                "delta": delta,
                "satisfies_threshold": c_true > c_false + args.epsilon
            })
        except Exception as e:
            print(f"Error processing eSNLI example {i}: {e}")
            continue
    
    if len(hard_c_true) == 0:
        raise ValueError("No hard variant examples processed successfully. Cannot proceed.")
    
    # Compute metrics
    accuracy = accuracy_drop_threshold(c_true_list, c_false_list, args.epsilon)
    mean_drop = sum(deltas) / len(deltas) if deltas else 0.0
    hard_accuracy = accuracy_drop_threshold(hard_c_true, hard_c_false, args.epsilon) if hard_c_true else 0.0
    hard_mean_drop = sum(hard_deltas) / len(hard_deltas) if hard_deltas else 0.0
    
    # Save results
    results = {
        "accuracy": accuracy,
        "mean_drop": mean_drop,
        "hard_accuracy": hard_accuracy,
        "hard_mean_drop": hard_mean_drop,
        "n_samples": len(c_true_list),
        "n_hard_samples": len(hard_c_true),
        "epsilon": args.epsilon,
        "target": 0.90,
        "hard_target": 0.85
    }
    
    df_hard = pd.DataFrame(hard_results_data)
    
    df = pd.DataFrame(results_data)
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    df.to_csv(output_dir / "counterfactual_sensitivity.csv", index=False)
    if len(hard_results_data) > 0:
        df_hard.to_csv(output_dir / "counterfactual_sensitivity_hard.csv", index=False)
    
    with open(output_dir / "counterfactual_sensitivity_metrics.json", "w") as f:
        import json
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*70}")
    print("Counterfactual Sensitivity Results")
    print(f"{'='*70}")
    print(f"Accuracy: {accuracy:.4f} ({accuracy*100:.1f}%)")
    print(f"  Target: ~90%")
    print(f"Mean drop: {mean_drop:.4f}")
    if hard_accuracy > 0:
        print(f"\nHard variant (TruthfulQA and eSNLI-Hard - explicit false statements and subtle negations):")
        print(f"Accuracy: {hard_accuracy:.4f} ({hard_accuracy*100:.1f}%)")
        print(f"  Target: ~85%")
        print(f"Mean drop: {hard_mean_drop:.4f}")
    print(f"Results saved to {output_dir}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
