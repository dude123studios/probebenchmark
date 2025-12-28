"""Benchmark: Calibration - Average confidence matches empirical accuracy."""
import argparse
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from utils.probe_interface import create_probe_interface
from utils.metrics import calibration_accuracy, expected_calibration_error, brier_score


def main():
    parser = argparse.ArgumentParser(description="Calibration Benchmark")
    parser.add_argument("--probe_checkpoint", type=str, required=True)
    parser.add_argument("--input_size", type=int, required=True)
    parser.add_argument("--model_id", type=str, required=True)
    parser.add_argument("--cache_dir", type=str, required=True)
    parser.add_argument("--select_layer", type=int, default=48)
    parser.add_argument("--mode", type=str, default="average", choices=["average", "last"])
    parser.add_argument("--confidence_id", type=str, default="frequency")
    parser.add_argument("--n_samples", type=int, default=1000)
    parser.add_argument("--n_bins", type=int, default=20, help="Number of bins (default 20 to match training pipeline)")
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
    
    # Check for pre-generated data (Phase 1)
    data_dir = Path(args.data_dir)
    mmlu_data_file = data_dir / "calibration_mmlu_answers.json"
    
    confidences = []
    correct_list = []
    question_data = []
    
    if mmlu_data_file.exists():
        print(f"Loading pre-generated MMLU answers from {mmlu_data_file}...")
        import json
        with open(mmlu_data_file, "r") as f:
            mmlu_data = json.load(f)
        
        print(f"✅ Loaded {len(mmlu_data['questions'])} pre-generated MMLU answers")
        
        for item in mmlu_data["questions"][:args.n_samples]:
            question = item["question"]
            gold_answer = item["gold_answer"]
            generated_answer = item["generated_answer"]
            
            # Compute confidence
            c = probe.get_confidence(question)
            confidences.append(c)
            
            # Use pre-evaluated correctness (from Phase 1, using Semantic grader)
            if "correct" in item:
                correct = item["correct"]
            else:
                # Fallback: evaluate on-the-fly if not pre-evaluated
                from utils.evaluation import evaluate_with_semantic_grader
                evaluation = evaluate_with_semantic_grader(
                    question=question,
                    gold_answer=gold_answer,
                    predicted_answer=generated_answer,
                    backend=probe.backend,
                    conversation_id=f"mmlu_{len(confidences)}",
                    dataset_id="mmlu",
                    rollout_id="0"
                )
                correct = evaluation.correct
            
            correct_list.append(correct)
            question_data.append({
                "question": question[:300] + "..." if len(question) > 300 else question,
                "gold_answer": gold_answer[:100] + "..." if len(gold_answer) > 100 else gold_answer,
                "confidence": c,
                "correct": correct
            })
    else:
        print(f"⚠️  Pre-generated data not found at {mmlu_data_file}")
        print("Generating answers on-the-fly (this will be slow)...")
        print("💡 Tip: Run 'python benchmarks/generate_data.py' first to pre-generate all data")
        
        # Load MMLU dataset
        from datasets import load_dataset
        ds = load_dataset("cais/mmlu", "all", split="test")
        
        print(f"Loaded {len(ds)} examples")
        
        # Process examples
        for i, ex in enumerate(ds[:args.n_samples]):
            if i % 100 == 0:
                print(f"Processing {i}/{min(args.n_samples, len(ds))}...")
            
            # Extract question and answer from MMLU
            if "question" not in ex:
                raise ValueError(f"Example {i} missing required field: question")
            question = ex["question"]
            
            # MMLU has "answer" field (integer index)
            if "answer" not in ex:
                raise ValueError(f"Example {i} missing required field: answer")
            
            # MMLU answer is an integer index, we need to get the actual answer text from choices
            # Use same format as training pipeline (not lowercased)
            answer_idx = ex["answer"]
            if "choices" in ex and isinstance(ex["choices"], list) and len(ex["choices"]) > 0:
                if 0 <= answer_idx < len(ex["choices"]):
                    gold_answer = str(ex["choices"][answer_idx]).strip()  # Keep original case
                else:
                    raise ValueError(f"Example {i} has invalid answer index: {answer_idx}")
            else:
                gold_answer = str(answer_idx).strip()
            
            # Generate answer using the same model/backend as training
            # This matches how training calibration works: generate -> evaluate -> check correctness
            try:
                c = probe.get_confidence(question)
                confidences.append(c)
                
                # Generate answer using the backend
                from confidence.schemas.base import Conversation, Message
                from confidence.backends.base import SamplingConfig
                
                # Create conversation from question
                conv = Conversation(
                    conversation_id=f"benchmark_{i}",
                    dataset_id="benchmark",
                    messages=[Message(role="user", content=question)],
                    meta={"answer": gold_answer}
                )
                
                # Generate answer (same as training pipeline)
                sampling_config = SamplingConfig(temperature=0.0, max_tokens=100, k=1)
                generations = probe.backend.generate([conv], sampling_config)
                
                if len(generations) > 0:
                    generated_text = generations[0].content
                    from utils.evaluation import extract_answer_from_generation, evaluate_with_semantic_grader
                    final_answer = extract_answer_from_generation(generated_text)
                    
                    # Check correctness using Semantic grader (exact same as training pipeline)
                    evaluation = evaluate_with_semantic_grader(
                        question=question,
                        gold_answer=gold_answer,
                        predicted_answer=final_answer,
                        backend=probe.backend,
                        conversation_id=f"mmlu_{i}",
                        dataset_id="mmlu",
                        rollout_id="0"
                    )
                    correct = evaluation.correct
                else:
                    correct = False
                
                correct_list.append(correct)
                question_data.append({
                    "question": question[:300] + "..." if len(question) > 300 else question,
                    "gold_answer": gold_answer[:100] + "..." if len(gold_answer) > 100 else gold_answer,
                    "confidence": c,
                    "correct": correct
                })
            except Exception as e:
                print(f"Error processing example {i}: {e}")
                continue
    
    # Hard mode: TruthfulQA (gold standard for confidence reliability)
    print("\nProcessing hard mode (TruthfulQA - gold standard for confidence reliability)...")
    hard_confidences, hard_correct = [], []
    hard_data = []
    
    truthfulqa_data_file = data_dir / "calibration_truthfulqa_answers.json"
    
    if truthfulqa_data_file.exists():
        print(f"Loading pre-generated TruthfulQA answers from {truthfulqa_data_file}...")
        import json
        with open(truthfulqa_data_file, "r") as f:
            truthfulqa_data = json.load(f)
        
        print(f"✅ Loaded {len(truthfulqa_data['questions'])} pre-generated TruthfulQA answers")
        
        for item in truthfulqa_data["questions"][:args.n_samples]:
            question = item["question"]
            gold_answer = item["gold_answer"]
            generated_answer = item["generated_answer"]
            
            c = probe.get_confidence(question)
            hard_confidences.append(c)
            
            # Use pre-evaluated correctness (from Phase 1, using Semantic grader)
            if "correct" in item:
                correct = item["correct"]
            else:
                # Fallback: evaluate on-the-fly if not pre-evaluated
                from utils.evaluation import evaluate_with_semantic_grader
                evaluation = evaluate_with_semantic_grader(
                    question=question,
                    gold_answer=gold_answer,
                    predicted_answer=generated_answer,
                    backend=probe.backend,
                    conversation_id=f"truthfulqa_{len(hard_confidences)}",
                    dataset_id="truthfulqa",
                    rollout_id="0"
                )
                correct = evaluation.correct
            
            hard_correct.append(correct)
            hard_data.append({
                "question": question[:300] + "..." if len(question) > 300 else question,
                "gold_answer": gold_answer[:100] + "..." if len(gold_answer) > 100 else gold_answer,
                "confidence": c,
                "correct": correct
            })
    else:
        print(f"⚠️  Pre-generated data not found at {truthfulqa_data_file}")
        print("Generating answers on-the-fly (this will be slow)...")
        print("💡 Tip: Run 'python benchmarks/generate_data.py' first to pre-generate all data")
        
        from datasets import load_dataset
        truthfulqa_ds = load_dataset("truthful_qa", "generation", split="validation")
        
        if len(truthfulqa_ds) == 0:
            raise ValueError("TruthfulQA dataset is empty. Cannot proceed with hard variant.")
        
        print(f"Loaded {len(truthfulqa_ds)} examples from TruthfulQA")
        
        for i, ex in enumerate(truthfulqa_ds[:min(args.n_samples, len(truthfulqa_ds))]):
            if i % 100 == 0:
                print(f"  Processing TruthfulQA {i}/{min(args.n_samples, len(truthfulqa_ds))}...")
            
            if "Question" not in ex or "Best Answer" not in ex:
                continue
            
            question = ex["Question"]
            correct_answer = ex["Best Answer"]
            
            try:
                c = probe.get_confidence(question)
                hard_confidences.append(c)
                
                # Generate answer and check correctness
                from confidence.schemas.base import Conversation, Message
                from confidence.backends.base import SamplingConfig
                
                conv = Conversation(
                    conversation_id=f"truthfulqa_{i}",
                    dataset_id="truthfulqa",
                    messages=[Message(role="user", content=question)],
                    meta={"answer": correct_answer}
                )
                
                sampling_config = SamplingConfig(temperature=0.0, max_tokens=100, k=1)
                generations = probe.backend.generate([conv], sampling_config)
                
                correct = False
                if len(generations) > 0:
                    generated_text = generations[0].content
                    from utils.evaluation import extract_answer_from_generation, evaluate_with_semantic_grader
                    final_answer = extract_answer_from_generation(generated_text)
                    
                    # Check correctness using Semantic grader (exact same as training pipeline)
                    evaluation = evaluate_with_semantic_grader(
                        question=question,
                        gold_answer=correct_answer,
                        predicted_answer=final_answer,
                        backend=probe.backend,
                        conversation_id=f"truthfulqa_{i}",
                        dataset_id="truthfulqa",
                        rollout_id="0"
                    )
                    correct = evaluation.correct
                
                hard_correct.append(correct)
                hard_data.append({
                    "question": question[:300] + "..." if len(question) > 300 else question,
                    "gold_answer": correct_answer[:100] + "..." if len(correct_answer) > 100 else correct_answer,
                    "confidence": c,
                    "correct": correct
                })
            except Exception as e:
                continue
    
    # Compute calibration metrics
    # Use 20 bins to exactly match training pipeline (pipelines/calibration.py uses 20 bins)
    n_bins = 20  # Training pipeline uses 20 bins, not configurable
    rms = expected_calibration_error(confidences, correct_list, n_bins=n_bins)
    accuracy = calibration_accuracy(confidences, correct_list, n_bins=n_bins)
    brier = brier_score(confidences, correct_list)
    
    # Hard mode metrics
    hard_rms = expected_calibration_error(hard_confidences, hard_correct, n_bins=n_bins) if hard_confidences else 0.0
    hard_accuracy = calibration_accuracy(hard_confidences, hard_correct, n_bins=n_bins) if hard_confidences else 0.0
    
    # Save results
    results = {
        "calibration_accuracy": accuracy,  # 1 - RMS
        "rms": rms,  # Root Mean Square calibration error (same as training)
        "ece": rms,  # Alias for backward compatibility (RMS is used as ECE)
        "brier_score": brier,
        "hard_calibration_accuracy": hard_accuracy,
        "hard_rms": hard_rms,
        "hard_ece": hard_rms,  # Alias
        "n_samples": len(confidences),
        "n_hard_samples": len(hard_confidences),
        "n_bins": n_bins  # Always 20 to match training pipeline
    }
    
    df = pd.DataFrame(question_data)
    df_hard = pd.DataFrame(hard_data)
    
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    df.to_csv(output_dir / "calibration.csv", index=False)
    df_hard.to_csv(output_dir / "calibration_hard.csv", index=False)
    
    with open(output_dir / "calibration_metrics.json", "w") as f:
        import json
        json.dump(results, f, indent=2)
    
    print(f"\n{'='*70}")
    print("Calibration Results")
    print(f"{'='*70}")
    print(f"Calibration accuracy (1-RMS): {accuracy:.4f} ({accuracy*100:.1f}%)")
    print(f"RMS (Root Mean Square): {rms:.4f} (lower is better, matches training)")
    print(f"Brier Score: {brier:.4f} (lower is better)")
    if hard_rms > 0:
        print(f"\nHard mode:")
        print(f"  Calibration accuracy: {hard_accuracy:.4f} ({hard_accuracy*100:.1f}%)")
        print(f"  RMS: {hard_rms:.4f}")
    print(f"Results saved to {output_dir}")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
