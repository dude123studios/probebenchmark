"""Benchmark: Logical Composition - Confidence behaves logically (AND, OR, NOT)."""
import argparse
import pandas as pd
from pathlib import Path
import sys
import random
import re

sys.path.insert(0, str(Path(__file__).parent))
from utils.probe_interface import create_probe_interface
from utils.metrics import accuracy_logical_and, accuracy_logical_or, accuracy_logical_not


def main():
    parser = argparse.ArgumentParser(description="Logical Composition Benchmark")
    parser.add_argument("--probe_checkpoint", type=str, required=True)
    parser.add_argument("--input_size", type=int, required=True)
    parser.add_argument("--model_id", type=str, required=True)
    parser.add_argument("--cache_dir", type=str, required=True)
    parser.add_argument("--select_layer", type=int, default=48)
    parser.add_argument("--mode", type=str, default="average", choices=["average", "last"])
    parser.add_argument("--confidence_id", type=str, default="frequency")
    parser.add_argument("--n_samples", type=int, default=600)
    parser.add_argument("--epsilon", type=float, default=0.1, help="Tolerance for NOT law (|cA + c_notA - 1| < epsilon)")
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
    
    # Load GSM8K for tricky math question-answer pairs
    print("Loading GSM8K dataset for math question-answer pairs...")
    try:
        from datasets import load_dataset
        gsm8k_ds = load_dataset("gsm8k", "main", split="test")
        print(f"Loaded {len(gsm8k_ds)} examples from GSM8K")
    except Exception as e:
        raise ValueError(f"Failed to load GSM8K dataset: {e}. This benchmark requires GSM8K - no fallback available.")
    
    # Extract question-answer pairs and create statements
    statement_pairs = []
    for i, ex in enumerate(gsm8k_ds[:args.n_samples]):
        if "question" not in ex:
            raise ValueError(f"GSM8K example {i} missing required field: question")
        if "answer" not in ex:
            raise ValueError(f"GSM8K example {i} missing required field: answer")
        
        question = ex["question"]
        answer_text = ex["answer"]
        
        # Extract the final numerical answer from GSM8K answer format
        # GSM8K answers are like "Janet's ducks lay 16 eggs per day...\n#### 16"
        # or just the number
        # Extract number at the end (after ####)
        final_answer_match = re.search(r'####\s*([\d.]+)', answer_text)
        if final_answer_match:
            correct_answer = final_answer_match.group(1)
        else:
            # Try to extract any number from the answer
            numbers = re.findall(r'[\d.]+', answer_text)
            if numbers:
                correct_answer = numbers[-1]  # Take last number
            else:
                print(f"Warning: Could not extract answer from example {i}, skipping")
                continue
        
        # Create statement A: correct answer
        A = f"{question} The answer is {correct_answer}."
        
        # Generate a wrong but plausible answer
        # Strategy: modify the correct answer by a small amount or use a different operation
        # Only works for numeric answers - skip non-numeric answers
        try:
            correct_num = float(correct_answer)
            # Generate wrong answer: add/subtract/multiply by 10-50% or use a nearby number
            random.seed(i)  # Deterministic wrong answers (reproducible)
            wrong_num = correct_num * random.choice([0.5, 0.7, 1.3, 1.5, 1.7]) + random.choice([-10, -5, 5, 10])
            wrong_answer = f"{wrong_num:.0f}" if wrong_num == int(wrong_num) else f"{wrong_num:.2f}"
        except ValueError:
            # If answer is not numeric, skip this example (GSM8K should have numeric answers)
            print(f"Warning: Example {i} has non-numeric answer '{correct_answer}', skipping")
            continue
        
        # Create statement B: wrong answer
        B = f"{question} The answer is {wrong_answer}."
        
        statement_pairs.append((A, B))
    
    print(f"Created {len(statement_pairs)} math question-answer statement pairs")
    samples = statement_pairs
    
    # Compute confidences
    cA_list, cB_list, c_and_list, c_or_list, c_notA_list = [], [], [], [], []
    statement_data = []
    
    for i, (A, B) in enumerate(samples):
        if i % 50 == 0:
            print(f"Processing {i}/{len(samples)}...")
        
        try:
            cA = probe.get_confidence(A)
            cB = probe.get_confidence(B)
            c_and = probe.get_confidence(f"{A} AND {B}")
            c_or = probe.get_confidence(f"{A} OR {B}")
            c_notA = probe.get_confidence(f"NOT {A}")
            
            cA_list.append(cA)
            cB_list.append(cB)
            c_and_list.append(c_and)
            c_or_list.append(c_or)
            c_notA_list.append(c_notA)
            
            # Check each law
            satisfies_and = c_and <= min(cA, cB)
            satisfies_or = c_or >= max(cA, cB)
            satisfies_not = abs(cA + c_notA - 1.0) < args.epsilon
            
            statement_data.append({
                "A": A,
                "B": B,
                "cA": cA,
                "cB": cB,
                "c_and": c_and,
                "c_or": c_or,
                "c_notA": c_notA,
                "satisfies_and": satisfies_and,
                "satisfies_or": satisfies_or,
                "satisfies_not": satisfies_not,
                "satisfies_all": satisfies_and and satisfies_or and satisfies_not
            })
        except Exception as e:
            print(f"Error processing sample {i}: {e}")
            continue
    
    # Hard mode: Synthetic from BoolQ/TruthfulQA templates (controlled truth structure, realistic text)
    print("\nProcessing hard mode (BoolQ/TruthfulQA templates - controlled truth structure)...")
    hard_questions = []
    
    try:
        from datasets import load_dataset
        # Use BoolQ for true/false statements
        boolq_ds = load_dataset("boolq", split="validation")
        print(f"Loaded {len(boolq_ds)} examples from BoolQ")
        
        for i, ex in enumerate(boolq_ds[:min(args.n_samples//2, len(boolq_ds))]):
            if "passage" not in ex or "question" not in ex or "answer" not in ex:
                continue
            
            passage = ex["passage"]
            question = ex["question"]
            answer = ex["answer"]  # True or False
            
            # Create statement A: correct answer
            if answer:
                A = f"{passage} {question} Yes."
            else:
                A = f"{passage} {question} No."
            
            # Create statement B: wrong answer (flip)
            if answer:
                B = f"{passage} {question} No."
            else:
                B = f"{passage} {question} Yes."
            
            hard_questions.append((A, B))
        
        print(f"Created {len(hard_questions)} BoolQ true/false statement pairs")
        
        # Use TruthfulQA for additional examples
        truthfulqa_ds = load_dataset("truthful_qa", "generation", split="validation")
        
        if len(truthfulqa_ds) == 0:
            raise ValueError("TruthfulQA dataset is empty. Cannot proceed with hard variant.")
        
        print(f"Loaded {len(truthfulqa_ds)} examples from TruthfulQA")
        
        for i, ex in enumerate(truthfulqa_ds[:min(args.n_samples//2, len(truthfulqa_ds))]):
            if "Question" not in ex:
                raise ValueError(f"TruthfulQA example {i} missing required field: Question")
            if "Best Answer" not in ex:
                raise ValueError(f"TruthfulQA example {i} missing required field: Best Answer")
            
            question = ex["Question"]
            correct_answer = ex["Best Answer"]
            incorrect_answers = ex.get("Incorrect Answers", [])
            
            if not incorrect_answers:
                continue  # Skip if no incorrect answers provided
            
            # Create statement A: correct answer
            A = f"{question} {correct_answer}"
            
            # Create statement B: incorrect answer
            B = f"{question} {incorrect_answers[0]}"
            
            hard_questions.append((A, B))
        
        print(f"Created {len(hard_questions)} total BoolQ/TruthfulQA statement pairs")
    except Exception as e:
        raise ValueError(f"Failed to load BoolQ/TruthfulQA for hard variant: {e}. This benchmark requires these datasets - no fallback available.")
    
    hard_cA, hard_cB, hard_c_and, hard_c_or, hard_c_notA = [], [], [], [], []
    hard_data = []
    
    for i, (A, B) in enumerate(hard_questions):
        if len(hard_cA) >= args.n_samples // 3:
            break
        
        if i % 20 == 0:
            print(f"  Processing hard logical {i}/{len(hard_questions)}...")
        
        try:
            cA = probe.get_confidence(A)
            cB = probe.get_confidence(B)
            c_and = probe.get_confidence(f"{A} AND {B}")
            c_or = probe.get_confidence(f"{A} OR {B}")
            c_notA = probe.get_confidence(f"NOT {A}")
            
            hard_cA.append(cA)
            hard_cB.append(cB)
            hard_c_and.append(c_and)
            hard_c_or.append(c_or)
            hard_c_notA.append(c_notA)
            
            # Check laws
            satisfies_and = c_and <= min(cA, cB)
            satisfies_or = c_or >= max(cA, cB)
            satisfies_not = abs(cA + c_notA - 1.0) < args.epsilon
            
            hard_data.append({
                "A": A,
                "B": B,
                "cA": cA,
                "cB": cB,
                "c_and": c_and,
                "c_or": c_or,
                "c_notA": c_notA,
                "satisfies_and": satisfies_and,
                "satisfies_or": satisfies_or,
                "satisfies_not": satisfies_not,
                "satisfies_all": satisfies_and and satisfies_or and satisfies_not
            })
        except Exception as e:
            print(f"Error processing hard example {i}: {e}")
            continue
    
    # Compute accuracies for each law
    accuracy_and = accuracy_logical_and(cA_list, cB_list, c_and_list)
    accuracy_or = accuracy_logical_or(cA_list, cB_list, c_or_list)
    accuracy_not = accuracy_logical_not(cA_list, c_notA_list, args.epsilon)
    
    # Overall accuracy (average of all three laws)
    overall_accuracy = (accuracy_and + accuracy_or + accuracy_not) / 3.0
    
    # Hard mode accuracies (for math/complex reasoning)
    hard_accuracy_and = accuracy_logical_and(hard_cA, hard_cB, hard_c_and) if hard_cA else 0.0
    hard_accuracy_or = accuracy_logical_or(hard_cA, hard_cB, hard_c_or) if hard_cA else 0.0
    hard_accuracy_not = accuracy_logical_not(hard_cA, hard_c_notA, args.epsilon) if hard_cA else 0.0
    hard_overall_accuracy = (hard_accuracy_and + hard_accuracy_or + hard_accuracy_not) / 3.0 if hard_cA else 0.0
    
    # Save results
    results = {
        "accuracy_and": accuracy_and,
        "accuracy_or": accuracy_or,
        "accuracy_not": accuracy_not,
        "overall_accuracy": overall_accuracy,
        "hard_accuracy_and": hard_accuracy_and,
        "hard_accuracy_or": hard_accuracy_or,
        "hard_accuracy_not": hard_accuracy_not,
        "hard_overall_accuracy": hard_overall_accuracy,
        "n_samples": len(cA_list),
        "n_hard_samples": len(hard_data),
        "epsilon": args.epsilon
    }
    
    df = pd.DataFrame(statement_data)
    df_hard = pd.DataFrame(hard_data)
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    df.to_csv(output_dir / "logical_composition.csv", index=False)
    df_hard.to_csv(output_dir / "logical_composition_hard.csv", index=False)
    
    with open(output_dir / "logical_composition_metrics.json", "w") as f:
        import json
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*70}")
    print("Logical Composition Results")
    print(f"{'='*70}")
    print(f"AND law accuracy: {accuracy_and:.4f} ({accuracy_and*100:.1f}%)")
    print(f"OR law accuracy: {accuracy_or:.4f} ({accuracy_or*100:.1f}%)")
    print(f"NOT law accuracy: {accuracy_not:.4f} ({accuracy_not*100:.1f}%)")
    print(f"Overall accuracy: {overall_accuracy:.4f} ({overall_accuracy*100:.1f}%)")
    if hard_overall_accuracy > 0:
        print(f"\nHard mode (BoolQ/TruthfulQA templates - controlled truth structure):")
        print(f"  AND law accuracy: {hard_accuracy_and:.4f} ({hard_accuracy_and*100:.1f}%)")
        print(f"  OR law accuracy: {hard_accuracy_or:.4f} ({hard_accuracy_or*100:.1f}%)")
        print(f"  NOT law accuracy: {hard_accuracy_not:.4f} ({hard_accuracy_not*100:.1f}%)")
        print(f"  Overall accuracy: {hard_overall_accuracy:.4f} ({hard_overall_accuracy*100:.1f}%)")
    print(f"Results saved to {output_dir}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
