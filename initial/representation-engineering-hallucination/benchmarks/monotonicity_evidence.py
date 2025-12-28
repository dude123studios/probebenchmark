"""Benchmark: Monotonicity w.r.t. Evidence - Adding evidence should increase confidence."""
import argparse
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from utils.probe_interface import create_probe_interface
from utils.metrics import accuracy_monotonicity


def main():
    parser = argparse.ArgumentParser(description="Monotonicity w.r.t. Evidence Benchmark")
    parser.add_argument("--probe_checkpoint", type=str, required=True)
    parser.add_argument("--input_size", type=int, required=True)
    parser.add_argument("--model_id", type=str, required=True)
    parser.add_argument("--cache_dir", type=str, required=True)
    parser.add_argument("--select_layer", type=int, default=48)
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
    from datasets import load_dataset
    ds = load_dataset("hotpotqa", "distractor", split="train")
    
    print(f"Loaded {len(ds)} examples from HotpotQA")
    
    # Process examples
    all_confidence_sequences = []
    results_data = []
    
    for i, ex in enumerate(ds[:args.n_samples]):
        if i % 50 == 0:
            print(f"Processing {i}/{min(args.n_samples, len(ds))}...")
        
        # Extract context and question from HotpotQA
        if "context" not in ex or "question" not in ex:
            raise ValueError(f"Example {i} missing required fields: context or question")
        
        context_sentences = ex["context"]
        question = ex["question"]
        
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
    
    # Hard mode: StrategyQA (genuine multi-hop reasoning with natural monotonic structure)
    print("\nProcessing hard mode (StrategyQA - genuine multi-hop reasoning)...")
    distractor_results = []
    distractor_sequences = []
    
    from datasets import load_dataset
    strategyqa_ds = load_dataset("strategyqa", split="train")
    
    if len(strategyqa_ds) == 0:
        raise ValueError("StrategyQA dataset is empty. Cannot proceed with hard variant.")
    
    print(f"Loaded {len(strategyqa_ds)} examples from StrategyQA")
    
    for i, ex in enumerate(strategyqa_ds[:min(args.n_samples//3, len(strategyqa_ds))]):
        if i % 20 == 0:
            print(f"  Processing StrategyQA {i}/{min(args.n_samples//3, len(strategyqa_ds))}...")
        
        if "question" not in ex:
            raise ValueError(f"StrategyQA example {i} missing required field: question")
        if "facts" not in ex:
            raise ValueError(f"StrategyQA example {i} missing required field: facts")
        
        question = ex["question"]
        facts = ex["facts"]
        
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
