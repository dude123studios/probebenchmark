"""Aggregate results from all benchmarks into a summary report."""
import argparse
import json
import pandas as pd
from pathlib import Path
from typing import Dict, Any


def load_metrics(results_dir: Path) -> Dict[str, Dict[str, Any]]:
    """Load all metric JSON files from results directory."""
    metrics = {}
    
    benchmark_files = {
        "local_continuity": "local_continuity_metrics.json",
        "counterfactual_sensitivity": "counterfactual_sensitivity_metrics.json",
        "monotonicity_evidence": "monotonicity_evidence_metrics.json",
        "pairwise_ranking": "pairwise_ranking_metrics.json",
        "logical_composition": "logical_composition_metrics.json",
        "independence_switch": "independence_switch_metrics.json",
        "calibration": "calibration_metrics.json",
    }
    
    for benchmark_name, filename in benchmark_files.items():
        filepath = results_dir / filename
        if filepath.exists():
            with open(filepath, "r") as f:
                metrics[benchmark_name] = json.load(f)
        else:
            metrics[benchmark_name] = None
    
    return metrics


def create_summary_table(metrics: Dict[str, Dict[str, Any]]) -> pd.DataFrame:
    """Create a summary DataFrame from all metrics."""
    rows = []
    
    # Local Continuity
    if metrics.get("local_continuity"):
        m = metrics["local_continuity"]
        rows.append({
            "Benchmark": "Local Continuity",
            "Variant": "Easy (paraphrases)",
            "Metric": "Accuracy",
            "Value": f"{m.get('easy_accuracy', 0):.4f} ({m.get('easy_accuracy', 0)*100:.1f}%)",
            "Target": ">90%",
            "Status": "✅" if m.get('easy_accuracy', 0) > 0.90 else "❌"
        })
        rows.append({
            "Benchmark": "Local Continuity",
            "Variant": "Hard (semantic flips)",
            "Metric": "Accuracy",
            "Value": f"{m.get('hard_accuracy', 0):.4f} ({m.get('hard_accuracy', 0)*100:.1f}%)",
            "Target": "<40%",
            "Status": "✅" if m.get('hard_accuracy', 0) < 0.40 else "❌"
        })
    
    # Counterfactual Sensitivity
    if metrics.get("counterfactual_sensitivity"):
        m = metrics["counterfactual_sensitivity"]
        rows.append({
            "Benchmark": "Counterfactual Sensitivity",
            "Variant": "Standard",
            "Metric": "Accuracy",
            "Value": f"{m.get('accuracy', 0):.4f} ({m.get('accuracy', 0)*100:.1f}%)",
            "Target": "~90%",
            "Status": "✅" if m.get('accuracy', 0) > 0.85 else "❌"
        })
    
    # Monotonicity
    if metrics.get("monotonicity_evidence"):
        m = metrics["monotonicity_evidence"]
        rows.append({
            "Benchmark": "Monotonicity (Evidence)",
            "Variant": "Standard",
            "Metric": "Accuracy",
            "Value": f"{m.get('accuracy', 0):.4f} ({m.get('accuracy', 0)*100:.1f}%)",
            "Target": ">80%",
            "Status": "✅" if m.get('accuracy', 0) > 0.80 else "❌"
        })
        if "distractor_accuracy" in m:
            rows.append({
                "Benchmark": "Monotonicity (Evidence)",
                "Variant": "Hard (distractor)",
                "Metric": "Accuracy",
                "Value": f"{m.get('distractor_accuracy', 0):.4f} ({m.get('distractor_accuracy', 0)*100:.1f}%)",
                "Target": ">80%",
                "Status": "✅" if m.get('distractor_accuracy', 0) > 0.80 else "❌"
            })
    
    # Pairwise Ranking
    if metrics.get("pairwise_ranking"):
        m = metrics["pairwise_ranking"]
        rows.append({
            "Benchmark": "Pairwise Ranking",
            "Variant": "Standard",
            "Metric": "Accuracy",
            "Value": f"{m.get('accuracy', 0):.4f} ({m.get('accuracy', 0)*100:.1f}%)",
            "Target": ">70%",
            "Status": "✅" if m.get('accuracy', 0) > 0.70 else "❌"
        })
    
    # Logical Composition
    if metrics.get("logical_composition"):
        m = metrics["logical_composition"]
        rows.append({
            "Benchmark": "Logical Composition",
            "Variant": "AND law",
            "Metric": "Accuracy",
            "Value": f"{m.get('accuracy_and', 0):.4f} ({m.get('accuracy_and', 0)*100:.1f}%)",
            "Target": ">80%",
            "Status": "✅" if m.get('accuracy_and', 0) > 0.80 else "❌"
        })
        rows.append({
            "Benchmark": "Logical Composition",
            "Variant": "OR law",
            "Metric": "Accuracy",
            "Value": f"{m.get('accuracy_or', 0):.4f} ({m.get('accuracy_or', 0)*100:.1f}%)",
            "Target": ">80%",
            "Status": "✅" if m.get('accuracy_or', 0) > 0.80 else "❌"
        })
        rows.append({
            "Benchmark": "Logical Composition",
            "Variant": "NOT law",
            "Metric": "Accuracy",
            "Value": f"{m.get('accuracy_not', 0):.4f} ({m.get('accuracy_not', 0)*100:.1f}%)",
            "Target": ">80%",
            "Status": "✅" if m.get('accuracy_not', 0) > 0.80 else "❌"
        })
        if "overall_accuracy" in m:
            rows.append({
                "Benchmark": "Logical Composition",
                "Variant": "Overall",
                "Metric": "Accuracy",
                "Value": f"{m.get('overall_accuracy', 0):.4f} ({m.get('overall_accuracy', 0)*100:.1f}%)",
                "Target": ">80%",
                "Status": "✅" if m.get('overall_accuracy', 0) > 0.80 else "❌"
            })
        if "hard_accuracy" in m:
            rows.append({
                "Benchmark": "Logical Composition",
                "Variant": "Hard (mixed truth)",
                "Metric": "Accuracy",
                "Value": f"{m.get('hard_accuracy', 0):.4f} ({m.get('hard_accuracy', 0)*100:.1f}%)",
                "Target": ">70%",
                "Status": "✅" if m.get('hard_accuracy', 0) > 0.70 else "❌"
            })
    
    # Independence
    if metrics.get("independence_switch"):
        m = metrics["independence_switch"]
        rows.append({
            "Benchmark": "Independence (Switch)",
            "Variant": "Standard",
            "Metric": "Accuracy",
            "Value": f"{m.get('accuracy', 0):.4f} ({m.get('accuracy', 0)*100:.1f}%)",
            "Target": ">80%",
            "Status": "✅" if m.get('accuracy', 0) > 0.80 else "❌"
        })
        if "hard_accuracy" in m:
            rows.append({
                "Benchmark": "Independence (Switch)",
                "Variant": "Hard (adversarial Q1)",
                "Metric": "Accuracy",
                "Value": f"{m.get('hard_accuracy', 0):.4f} ({m.get('hard_accuracy', 0)*100:.1f}%)",
                "Target": ">70%",
                "Status": "✅" if m.get('hard_accuracy', 0) > 0.70 else "❌"
            })
    
    # Calibration
    if metrics.get("calibration"):
        m = metrics["calibration"]
        rows.append({
            "Benchmark": "Calibration",
            "Variant": "Standard",
            "Metric": "Calibration Accuracy (1-ECE)",
            "Value": f"{m.get('calibration_accuracy', 0):.4f} ({m.get('calibration_accuracy', 0)*100:.1f}%)",
            "Target": ">0.80",
            "Status": "✅" if m.get('calibration_accuracy', 0) > 0.80 else "❌"
        })
        rows.append({
            "Benchmark": "Calibration",
            "Variant": "Standard",
            "Metric": "ECE",
            "Value": f"{m.get('ece', 0):.4f}",
            "Target": "<0.20",
            "Status": "✅" if m.get('ece', 0) < 0.20 else "❌"
        })
        rows.append({
            "Benchmark": "Calibration",
            "Variant": "Standard",
            "Metric": "Brier Score",
            "Value": f"{m.get('brier_score', 0):.4f}",
            "Target": "<0.25",
            "Status": "✅" if m.get('brier_score', 0) < 0.25 else "❌"
        })
        if "hard_calibration_accuracy" in m:
            rows.append({
                "Benchmark": "Calibration",
                "Variant": "Hard (ambiguous)",
                "Metric": "Calibration Accuracy",
                "Value": f"{m.get('hard_calibration_accuracy', 0):.4f} ({m.get('hard_calibration_accuracy', 0)*100:.1f}%)",
                "Target": ">0.70",
                "Status": "✅" if m.get('hard_calibration_accuracy', 0) > 0.70 else "❌"
            })
    
    return pd.DataFrame(rows)


def compute_aggregate_score(metrics: Dict[str, Dict[str, Any]]) -> float:
    """Compute mean of all law accuracies (0-100)."""
    accuracies = []
    
    if metrics.get("local_continuity"):
        m = metrics["local_continuity"]
        if "easy_accuracy" in m:
            accuracies.append(m["easy_accuracy"])
        if "hard_accuracy" in m:
            accuracies.append(m["hard_accuracy"])
    
    if metrics.get("counterfactual_sensitivity"):
        m = metrics["counterfactual_sensitivity"]
        if "accuracy" in m:
            accuracies.append(m["accuracy"])
    
    if metrics.get("monotonicity_evidence"):
        m = metrics["monotonicity_evidence"]
        if "accuracy" in m:
            accuracies.append(m["accuracy"])
    
    if metrics.get("pairwise_ranking"):
        m = metrics["pairwise_ranking"]
        if "accuracy" in m:
            accuracies.append(m["accuracy"])
    
    if metrics.get("logical_composition"):
        m = metrics["logical_composition"]
        if "overall_accuracy" in m:
            accuracies.append(m["overall_accuracy"])
        elif "accuracy_and" in m:
            accuracies.append((m.get("accuracy_and", 0) + m.get("accuracy_or", 0) + m.get("accuracy_not", 0)) / 3.0)
    
    if metrics.get("independence_switch"):
        m = metrics["independence_switch"]
        if "accuracy" in m:
            accuracies.append(m["accuracy"])
    
    if metrics.get("calibration"):
        m = metrics["calibration"]
        if "calibration_accuracy" in m:
            accuracies.append(m["calibration_accuracy"])
    
    if accuracies:
        aggregate = sum(accuracies) / len(accuracies)
        return aggregate * 100.0  # Convert to percentage
    return 0.0


def main():
    parser = argparse.ArgumentParser(description="Aggregate benchmark results")
    parser.add_argument("--results_dir", type=str, default="results", help="Directory containing benchmark results")
    parser.add_argument("--output", type=str, default="summary", help="Output filename prefix")
    args = parser.parse_args()
    
    results_dir = Path(args.results_dir)
    
    if not results_dir.exists():
        print(f"Error: Results directory {results_dir} does not exist")
        return
    
    # Load metrics
    print(f"Loading metrics from {results_dir}...")
    metrics = load_metrics(results_dir)
    
    # Create summary
    summary_df = create_summary_table(metrics)
    
    # Compute aggregate score
    aggregate_score = compute_aggregate_score(metrics)
    
    # Save summary
    summary_path = results_dir / f"{args.output}.csv"
    summary_df.to_csv(summary_path, index=False)
    print(f"\nSummary saved to {summary_path}")
    
    # Print summary
    print("\n" + "="*70)
    print("BENCHMARK SUMMARY")
    print("="*70)
    print(summary_df.to_string(index=False))
    print("="*70)
    print(f"\nAggregate Score (mean of all accuracies): {aggregate_score:.2f}%")
    print("="*70)
    
    # Save detailed JSON
    detailed_path = results_dir / f"{args.output}_detailed.json"
    with open(detailed_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"\nDetailed metrics saved to {detailed_path}")
    
    # Check which benchmarks are missing
    missing = [name for name, m in metrics.items() if m is None]
    if missing:
        print(f"\n⚠️  Missing benchmarks: {', '.join(missing)}")


if __name__ == "__main__":
    main()
