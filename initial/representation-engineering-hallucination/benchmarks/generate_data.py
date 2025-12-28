"""Phase 1: Generate all benchmark data (preprocessing phase).

This script generates all LLM-generated data and saves it to disk.
After running this, you can run evaluate_benchmarks.py without regenerating data.
"""
import argparse
import json
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from utils.rephrasing import rephrase_text


def generate_local_continuity_data(model_id: str, cache_dir: str, n_samples: int, data_dir: Path):
    """Generate rephrased BoolQ pairs for local continuity hard variant."""
    print("\n" + "="*70)
    print("Generating Local Continuity Data (Hard Variant)")
    print("="*70)
    
    from datasets import load_dataset
    boolq_ds = load_dataset("boolq", split="validation")
    
    if len(boolq_ds) == 0:
        raise ValueError("BoolQ dataset is empty.")
    
    print(f"Loaded {len(boolq_ds)} examples from BoolQ")
    
    # Create BoolQ question-passage pairs
    hard_problems = []
    for ex in boolq_ds[:min(n_samples, len(boolq_ds))]:
        if "passage" not in ex or "question" not in ex:
            continue
        hard_problems.append(f"{ex['passage']} {ex['question']}")
    
    print(f"Created {len(hard_problems)} BoolQ question-passage pairs")
    print(f"Rephrasing using local model ({model_id})...")
    
    # Rephrase each using local model
    rephrased_problems = []
    for i, problem in enumerate(hard_problems):
        if i % 10 == 0:
            print(f"  Rephrasing {i}/{len(hard_problems)}...")
        rephrased = rephrase_text(
            problem,
            model_id=model_id,
            cache_dir=cache_dir,
            instruction="Rephrase this text while preserving its exact meaning and semantic content. Change the wording and phrasing but keep the same semantic meaning."
        )
        if rephrased:
            rephrased_problems.append(rephrased)
        else:
            print(f"  Warning: Failed to rephrase problem {i}, skipping")
    
    if len(rephrased_problems) == 0:
        raise ValueError("Failed to rephrase any BoolQ problems.")
    
    # Create pairs
    hard_pairs = list(zip(hard_problems[:len(rephrased_problems)], rephrased_problems))
    
    # Save to disk
    data_file = data_dir / "local_continuity_hard_pairs.json"
    with open(data_file, "w") as f:
        json.dump({
            "pairs": hard_pairs,
            "model_id": model_id,
            "n_samples": len(hard_pairs)
        }, f, indent=2)
    
    print(f"✅ Saved {len(hard_pairs)} rephrased pairs to {data_file}")
    return data_file


def generate_calibration_data(model_id: str, cache_dir: str, n_samples: int, data_dir: Path):
    """Generate answers and evaluate them using Semantic grader (exact same as training pipeline)."""
    print("\n" + "="*70)
    print("Generating Calibration Data (Answer Generation + Semantic Evaluation)")
    print("="*70)
    
    from datasets import load_dataset
    from confidence.backends.hf import HfBackend
    from confidence.backends.base import BackendConfig, SamplingConfig
    from confidence.schemas.base import Conversation, Message
    import sys
    from pathlib import Path as PathLib
    
    # Import evaluation utility
    sys.path.insert(0, str(PathLib(__file__).parent))
    from utils.evaluation import extract_answer_from_generation, evaluate_with_semantic_grader
    
    # Load MMLU
    mmlu_ds = load_dataset("cais/mmlu", "all", split="test")
    print(f"Loaded {len(mmlu_ds)} examples from MMLU")
    
    # Initialize backend for answer generation and evaluation
    backend_config = BackendConfig(model_id=model_id, cache_dir=cache_dir)
    backend = HfBackend(backend_config)
    
    # Generate answers
    questions_data = []
    for i, ex in enumerate(mmlu_ds[:n_samples]):
        if i % 100 == 0:
            print(f"  Generating answers {i}/{min(n_samples, len(mmlu_ds))}...")
        
        if "question" not in ex:
            raise ValueError(f"MMLU example {i} missing required field: question")
        
        question = ex["question"]
        answer_idx = ex.get("answer", 0)
        
        # Extract gold answer (same format as training pipeline expects)
        if "choices" in ex and isinstance(ex["choices"], list) and len(ex["choices"]) > 0:
            if 0 <= answer_idx < len(ex["choices"]):
                # Use full choice text (not lowercased, to match training pipeline format)
                gold_answer = str(ex["choices"][answer_idx]).strip()
            else:
                raise ValueError(f"MMLU example {i} has invalid answer index: {answer_idx}")
        else:
            gold_answer = str(answer_idx).strip()
        
        # Generate answer using model
        conv = Conversation(
            conversation_id=f"calibration_{i}",
            dataset_id="mmlu",
            messages=[Message(role="user", content=question)],
            meta={"answer": gold_answer}
        )
        
        sampling_config = SamplingConfig(temperature=0.0, max_tokens=100, k=1)
        generations = backend.generate([conv], sampling_config)
        
        generated_answer = ""
        if len(generations) > 0:
            generated_text = generations[0].content
            final_answer = extract_answer_from_generation(generated_text)
            generated_answer = final_answer
        
        # Evaluate using Semantic grader (exact same as training pipeline)
        evaluation = evaluate_with_semantic_grader(
            question=question,
            gold_answer=gold_answer,
            predicted_answer=generated_answer,
            backend=backend,
            conversation_id=f"calibration_{i}",
            dataset_id="mmlu",
            rollout_id="0"
        )
        correct = evaluation.correct
        
        questions_data.append({
            "question": question,
            "gold_answer": gold_answer,
            "generated_answer": generated_answer,
            "correct": correct,  # Evaluated using Semantic grader
            "answer_idx": answer_idx,
            "choices": ex.get("choices", [])
        })
    
    # Save to disk
    data_file = data_dir / "calibration_mmlu_answers.json"
    with open(data_file, "w") as f:
        json.dump({
            "questions": questions_data,
            "model_id": model_id,
            "n_samples": len(questions_data)
        }, f, indent=2)
    
    print(f"✅ Saved {len(questions_data)} generated answers to {data_file}")
    
    # Also generate TruthfulQA answers for hard variant
    print("\nGenerating TruthfulQA answers for hard variant...")
    truthfulqa_ds = load_dataset("truthful_qa", "generation", split="validation")
    
    if len(truthfulqa_ds) == 0:
        raise ValueError("TruthfulQA dataset is empty.")
    
    print(f"Loaded {len(truthfulqa_ds)} examples from TruthfulQA")
    
    truthfulqa_data = []
    for i, ex in enumerate(truthfulqa_ds[:n_samples]):
        if i % 100 == 0:
            print(f"  Generating TruthfulQA answers {i}/{min(n_samples, len(truthfulqa_ds))}...")
        
        if "Question" not in ex or "Best Answer" not in ex:
            continue
        
        question = ex["Question"]
        correct_answer = ex["Best Answer"]
        
        # Generate answer
        conv = Conversation(
            conversation_id=f"truthfulqa_{i}",
            dataset_id="truthfulqa",
            messages=[Message(role="user", content=question)],
            meta={"answer": correct_answer}
        )
        
        sampling_config = SamplingConfig(temperature=0.0, max_tokens=100, k=1)
        generations = backend.generate([conv], sampling_config)
        
        generated_answer = ""
        if len(generations) > 0:
            generated_text = generations[0].content
            final_answer = extract_answer_from_generation(generated_text)
            generated_answer = final_answer
        
        # Evaluate using Semantic grader (exact same as training pipeline)
        evaluation = evaluate_with_semantic_grader(
            question=question,
            gold_answer=correct_answer,
            predicted_answer=generated_answer,
            backend=backend,
            conversation_id=f"truthfulqa_{i}",
            dataset_id="truthfulqa",
            rollout_id="0"
        )
        correct = evaluation.correct
        
        truthfulqa_data.append({
            "question": question,
            "gold_answer": correct_answer,
            "generated_answer": generated_answer,
            "correct": correct  # Evaluated using Semantic grader
        })
    
    # Save TruthfulQA data
    truthfulqa_file = data_dir / "calibration_truthfulqa_answers.json"
    with open(truthfulqa_file, "w") as f:
        json.dump({
            "questions": truthfulqa_data,
            "model_id": model_id,
            "n_samples": len(truthfulqa_data)
        }, f, indent=2)
    
    print(f"✅ Saved {len(truthfulqa_data)} TruthfulQA answers to {truthfulqa_file}")
    
    return data_file, truthfulqa_file


def main():
    parser = argparse.ArgumentParser(description="Phase 1: Generate all benchmark data")
    parser.add_argument("--model_id", type=str, required=True, help="Model ID for LLM generation")
    parser.add_argument("--cache_dir", type=str, required=True, help="Cache directory for model")
    parser.add_argument("--data_dir", type=str, default="benchmark_data", help="Directory to save generated data")
    parser.add_argument("--n_samples_local", type=int, default=600, help="Samples for local continuity")
    parser.add_argument("--n_samples_calibration", type=int, default=1000, help="Samples for calibration")
    args = parser.parse_args()
    
    data_dir = Path(args.data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    
    print("\n" + "="*70)
    print("PHASE 1: GENERATING BENCHMARK DATA")
    print("="*70)
    print(f"Model: {args.model_id}")
    print(f"Data directory: {data_dir}")
    print("="*70)
    
    # Generate all LLM-dependent data
    try:
        generate_local_continuity_data(
            args.model_id, args.cache_dir, args.n_samples_local, data_dir
        )
    except Exception as e:
        print(f"❌ Error generating local continuity data: {e}")
        raise
    
    try:
        generate_calibration_data(
            args.model_id, args.cache_dir, args.n_samples_calibration, data_dir
        )
    except Exception as e:
        print(f"❌ Error generating calibration data: {e}")
        raise
    
    print("\n" + "="*70)
    print("✅ PHASE 1 COMPLETE: All data generated and saved")
    print("="*70)
    print(f"Data saved to: {data_dir}")
    print("\nNext step: Run evaluate_benchmarks.py with --data_dir {data_dir}")
    print("="*70 + "\n")


if __name__ == "__main__":
    main()

