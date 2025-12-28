"""Visualize benchmark results as grouped bar charts comparing probe vs verbal vs verbal-fewshot."""
import argparse
import json
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import defaultdict


def extract_metric_from_json(metrics: Dict, benchmark_name: str) -> Optional[float]:
    """Extract the primary metric for a benchmark from its metrics dict."""
    
    # Define metric extraction rules for each benchmark
    metric_rules = {
        "local_continuity": ["easy_accuracy", "accuracy"],
        "counterfactual_sensitivity": ["verbal_accuracy", "accuracy"],  # Probe uses same metric name
        "independence_switch": ["verbal_accuracy", "accuracy", "hard_accuracy"],
        "squad_v2_impossible": ["spearman_correlation", "pearson_correlation"],
        "calibration": ["calibration_accuracy", "mean_accuracy", "accuracy"],  # Use calibration_accuracy (1-RMS) or mean_accuracy
        "pairwise_ranking": ["accuracy"],
        "monotonicity_evidence": ["accuracy"],
        "logical_composition": ["overall_accuracy", "accuracy"],
    }
    
    # Try to extract metric based on benchmark name
    for key_pattern, metric_keys in metric_rules.items():
        if key_pattern in benchmark_name.lower():
            for metric_key in metric_keys:
                if metric_key in metrics:
                    value = metrics[metric_key]
                    # Handle nested structures (e.g., betting_game)
                    if isinstance(value, dict):
                        if "mean_accuracy" in value:
                            return value["mean_accuracy"]
                        elif "accuracy" in value:
                            return value["accuracy"]
                    elif isinstance(value, (int, float)):
                        return float(value)
            break
    
    # Fallback: try common metric names
    for metric_name in ["accuracy", "easy_accuracy", "hard_accuracy", "overall_accuracy", 
                        "verbal_accuracy", "calibration_accuracy", "spearman_correlation",
                        "pearson_correlation", "mean_accuracy"]:
        if metric_name in metrics:
            value = metrics[metric_name]
            if isinstance(value, (int, float)):
                return float(value)
    
    # For nested structures, try to find any accuracy
    if isinstance(metrics, dict):
        for key, value in metrics.items():
            if isinstance(value, dict) and "mean_accuracy" in value:
                return float(value["mean_accuracy"])
            elif isinstance(value, dict) and "accuracy" in value:
                return float(value["accuracy"])
    
    return None


def compute_counterfactual_accuracy_from_csv(csv_path: Path, epsilon: float = 0.1) -> Optional[float]:
    """Compute counterfactual sensitivity accuracy from CSV file."""
    try:
        df = pd.read_csv(csv_path)
        if "satisfies_threshold" in df.columns:
            return float(df["satisfies_threshold"].mean())
        elif "confidence_true" in df.columns and "confidence_false" in df.columns:
            # Compute accuracy manually - check if delta column exists
            if "delta" in df.columns:
                # Delta = confidence_true - confidence_false
                # Satisfies threshold if delta > epsilon
                satisfies = (df["delta"] > epsilon).mean()
                return float(satisfies)
            else:
                # Compute delta and then accuracy
                df["delta"] = df["confidence_true"] - df["confidence_false"]
                satisfies = (df["delta"] > epsilon).mean()
                return float(satisfies)
    except Exception as e:
        print(f"Warning: Could not compute accuracy from {csv_path}: {e}")
    return None


def load_all_results(results_dir: Path) -> Dict[str, Dict[str, float]]:
    """Load all results from results directory.
    
    Returns: Dict mapping benchmark_name -> method -> metric_value
    """
    results = defaultdict(dict)
    
    # Scan for all metrics JSON files
    metrics_files = list(results_dir.rglob("*_metrics.json"))
    
    # Also check for CSV files that might need metric computation
    csv_files = list(results_dir.rglob("*.csv"))
    
    for metrics_file in metrics_files:
        try:
            with open(metrics_file, "r") as f:
                metrics = json.load(f)
            
            # Determine benchmark name and method from file path
            filepath_str = str(metrics_file)
            filename = metrics_file.stem.replace("_metrics", "")
            
            # Extract benchmark name and method
            method = None
            benchmark_name = None
            
            # Check for method indicators in filename
            # Skip verbal_confidence files here (handled separately)
            if "verbal_confidence" in filename or "betting_game" in filename or "fewshot" in filename:
                continue  # Will be handled in special case above
            
            if "verbal_only" in filename or ("verbal" in filename and "verbal_confidence" not in filename):
                method = "verbal"
            elif "probe" in filename.lower() or "squad_v2" in filename:
                # Squad v2 has both probe and verbal
                if "verbal_only" in filename:
                    method = "verbal"
                else:
                    method = "probe"  # Will be updated if verbal also exists
            else:
                # Default: assume probe if no indicator
                method = "probe"
            
            # Extract benchmark name (remove method suffixes)
            benchmark_name = filename
            for suffix in ["_verbal_only", "_verbal", "_probe", "_fewshot", "_few_shot", "_betting_game", "_openai"]:
                benchmark_name = benchmark_name.replace(suffix, "")
            
            # Skip verbal_confidence experiments here (handled separately above)
            if "verbal_confidence" in filename:
                continue
            
            # Special handling for squad_v2_impossible (has both probe and verbal in same file)
            if "squad_v2_impossible" in filename and "verbal_only" not in filename:
                benchmark_name = "squad_v2_impossible"
                # This file contains both probe and verbal metrics
                # Use mean confidence as the metric (higher is better for confidence)
                if "mean_probe_confidence" in metrics:
                    results[benchmark_name]["probe"] = float(metrics["mean_probe_confidence"])
                
                if "mean_verbal_confidence" in metrics:
                    results[benchmark_name]["verbal"] = float(metrics["mean_verbal_confidence"])
                
                continue  # Skip normal processing for this file
            
            # Special handling for verbal confidence experiments - merge into calibration
            if "verbal_confidence" in filename or "betting_game" in filename or "fewshot" in filename:
                benchmark_name = "calibration"
                
                if "betting_game" in filename:
                    # Betting game has standard and betting_game variants
                    if "standard" in metrics and "betting_game" in metrics:
                        # Store standard as verbal
                        standard_metric = extract_metric_from_json(
                            metrics["standard"], benchmark_name
                        )
                        if standard_metric is not None:
                            results[benchmark_name]["verbal"] = standard_metric
                        
                        # Store betting_game as verbal_betting
                        betting_metric = extract_metric_from_json(
                            metrics["betting_game"], benchmark_name
                        )
                        if betting_metric is not None:
                            results[benchmark_name]["verbal_betting"] = betting_metric
                    continue
                elif "fewshot" in filename or "few_shot" in filename:
                    # Few-shot verbal confidence
                    metric_value = extract_metric_from_json(metrics, benchmark_name)
                    if metric_value is not None:
                        results[benchmark_name]["verbal_fewshot"] = metric_value
                    continue
            
            # Extract metric
            metric_value = extract_metric_from_json(metrics, benchmark_name)
            
            if metric_value is not None:
                # Handle special case: if we already have a value for this benchmark+method,
                # we might need to update (e.g., if we found probe first, then verbal)
                if benchmark_name in results and method in results[benchmark_name]:
                    # Keep the existing one, or update if this is more specific
                    pass
                else:
                    results[benchmark_name][method] = metric_value
                    
        except Exception as e:
            print(f"Warning: Could not load {metrics_file}: {e}")
            continue
    
    # Check for probe results that might only exist as CSV
    # Counterfactual sensitivity probe (if no metrics JSON exists)
    if "counterfactual_sensitivity" not in results or "probe" not in results.get("counterfactual_sensitivity", {}):
        csv_path = results_dir / "counterfactual_sensitivity.csv"
        if csv_path.exists():
            accuracy = compute_counterfactual_accuracy_from_csv(csv_path)
            if accuracy is not None:
                if "counterfactual_sensitivity" not in results:
                    results["counterfactual_sensitivity"] = {}
                results["counterfactual_sensitivity"]["probe"] = accuracy
                print(f"✅ Computed counterfactual_sensitivity probe accuracy from CSV: {accuracy:.4f}")
    
    # Calibration probe (check for calibration_metrics.json)
    calibration_metrics_file = results_dir / "calibration_metrics.json"
    if calibration_metrics_file.exists():
        try:
            with open(calibration_metrics_file, "r") as f:
                cal_metrics = json.load(f)
            # Extract calibration accuracy (1-RMS) or mean accuracy
            cal_accuracy = cal_metrics.get("calibration_accuracy")
            if cal_accuracy is None:
                # Try to compute from RMS
                rms = cal_metrics.get("rms")
                if rms is not None:
                    cal_accuracy = 1.0 - float(rms)
            if cal_accuracy is not None:
                if "calibration" not in results:
                    results["calibration"] = {}
                results["calibration"]["probe"] = float(cal_accuracy)
                print(f"✅ Loaded calibration probe accuracy: {cal_accuracy:.4f}")
        except Exception as e:
            print(f"Warning: Could not load calibration metrics: {e}")
    
    return dict(results)


def create_visualization(results: Dict[str, Dict[str, float]], output_path: Path):
    """Create grouped bar chart visualization."""
    
    # Prepare data for plotting
    benchmarks = sorted(results.keys())
    
    # Determine which methods are available
    all_methods = set()
    for benchmark_results in results.values():
        all_methods.update(benchmark_results.keys())
    
    # Order methods: probe, verbal, verbal_fewshot, verbal_betting
    method_order = ["probe", "verbal", "verbal_fewshot", "verbal_betting"]
    methods = [m for m in method_order if m in all_methods]
    
    # Prepare data arrays
    n_benchmarks = len(benchmarks)
    n_methods = len(methods)
    
    # Create data matrix
    data_matrix = np.full((n_benchmarks, n_methods), np.nan)
    
    for i, benchmark in enumerate(benchmarks):
        for j, method in enumerate(methods):
            if method in results[benchmark]:
                data_matrix[i, j] = results[benchmark][method]
    
    # Create figure
    fig, ax = plt.subplots(figsize=(max(12, n_benchmarks * 1.2), 8))
    
    # Set up bar positions
    x = np.arange(n_benchmarks)
    width = 0.8 / n_methods  # Total width divided by number of methods
    
    # Color scheme
    colors = {
        "probe": "#2E86AB",      # Blue
        "verbal": "#A23B72",     # Purple
        "verbal_fewshot": "#F18F01",  # Orange
        "verbal_betting": "#C73E1D"   # Red
    }
    
    # Method labels for legend
    method_labels = {
        "probe": "Probe",
        "verbal": "Verbal",
        "verbal_fewshot": "Verbal (Few-shot)",
        "verbal_betting": "Verbal (Betting Game)"
    }
    
    # Plot bars
    bars = []
    for j, method in enumerate(methods):
        offset = (j - n_methods / 2 + 0.5) * width
        values = data_matrix[:, j]
        
        # Only plot non-NaN values
        mask = ~np.isnan(values)
        bar = ax.bar(x[mask] + offset, values[mask], width, 
                     label=method_labels.get(method, method),
                     color=colors.get(method, "#808080"),
                     alpha=0.8)
        bars.append(bar)
    
    # Customize plot
    ax.set_xlabel("Benchmark", fontsize=12, fontweight="bold")
    ax.set_ylabel("Metric Value", fontsize=12, fontweight="bold")
    ax.set_title("Benchmark Results: Probe vs Verbal vs Verbal-Fewshot", 
                 fontsize=14, fontweight="bold", pad=20)
    
    # Format benchmark names for display
    display_names = []
    for benchmark in benchmarks:
        # Clean up benchmark names
        name = benchmark.replace("_", " ").title()
        # Special formatting
        name = name.replace("Squad V2", "SQuAD v2")
        name = name.replace("Verbal Confidence", "Verbal Conf.")
        display_names.append(name)
    
    ax.set_xticks(x)
    ax.set_xticklabels(display_names, rotation=45, ha="right", fontsize=10)
    ax.legend(loc="upper left", fontsize=10, framealpha=0.9)
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_ylim(bottom=0)
    
    # Add value labels on bars
    for j, method in enumerate(methods):
        offset = (j - n_methods / 2 + 0.5) * width
        values = data_matrix[:, j]
        for i, value in enumerate(values):
            if not np.isnan(value):
                ax.text(x[i] + offset, value + 0.01, f"{value:.3f}",
                       ha="center", va="bottom", fontsize=8, rotation=0)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"✅ Visualization saved to {output_path}")


def print_summary_table(results: Dict[str, Dict[str, float]]):
    """Print a summary table of results."""
    print("\n" + "="*80)
    print("RESULTS SUMMARY")
    print("="*80)
    
    benchmarks = sorted(results.keys())
    methods = ["probe", "verbal", "verbal_fewshot", "verbal_betting"]
    
    # Create table data
    table_data = []
    for benchmark in benchmarks:
        row = {"Benchmark": benchmark.replace("_", " ").title()}
        for method in methods:
            if method in results[benchmark]:
                row[method.replace("_", " ").title()] = f"{results[benchmark][method]:.4f}"
            else:
                row[method.replace("_", " ").title()] = "N/A"
        table_data.append(row)
    
    df = pd.DataFrame(table_data)
    print(df.to_string(index=False))
    print("="*80 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Visualize benchmark results")
    parser.add_argument("--results_dir", type=str, default="results",
                       help="Directory containing benchmark results")
    parser.add_argument("--output", type=str, default="benchmark_comparison.png",
                       help="Output image filename")
    args = parser.parse_args()
    
    results_dir = Path(args.results_dir)
    
    if not results_dir.exists():
        print(f"Error: Results directory {results_dir} does not exist")
        return
    
    print(f"Loading results from {results_dir}...")
    results = load_all_results(results_dir)
    
    if not results:
        print("No results found!")
        return
    
    print(f"Found results for {len(results)} benchmarks")
    
    # Print summary
    print_summary_table(results)
    
    # Create visualization
    output_path = results_dir / args.output
    create_visualization(results, output_path)
    
    # Also save data as CSV
    csv_path = results_dir / "benchmark_comparison_data.csv"
    
    # Convert to DataFrame
    rows = []
    for benchmark, methods in results.items():
        row = {"benchmark": benchmark}
        for method, value in methods.items():
            row[method] = value
        rows.append(row)
    
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    print(f"✅ Data saved to {csv_path}")


if __name__ == "__main__":
    main()

