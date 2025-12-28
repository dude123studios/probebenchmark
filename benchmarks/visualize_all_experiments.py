"""Visualize ALL experiments and benchmarks as a comprehensive comparison."""
import argparse
import json
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from collections import defaultdict
import sys

# Add benchmarks to path for utils imports
sys.path.insert(0, str(Path(__file__).parent))


def extract_metric_from_json(metrics: Dict, experiment_name: str) -> Optional[float]:
    """Extract the primary metric from metrics dict."""
    
    # Try common metric names in order of preference
    metric_names = [
        "accuracy", "easy_accuracy", "hard_accuracy", "overall_accuracy",
        "verbal_accuracy", "calibration_accuracy", "mean_accuracy",
        "spearman_correlation", "pearson_correlation",
        "rms", "ece", "brier_score"
    ]
    
    for metric_name in metric_names:
        if metric_name in metrics:
            value = metrics[metric_name]
            if isinstance(value, (int, float)):
                return float(value)
    
    # Handle nested structures
    if isinstance(metrics, dict):
        for key, value in metrics.items():
            if isinstance(value, dict):
                if "mean_accuracy" in value:
                    return float(value["mean_accuracy"])
                elif "accuracy" in value:
                    return float(value["accuracy"])
    
    return None


def load_all_experiments_and_benchmarks(results_dir: Path) -> Dict[str, Dict[str, float]]:
    """Load ALL results including benchmarks and experiments.
    
    Returns: Dict mapping experiment_name -> method -> metric_value
    """
    results = defaultdict(dict)
    
    # Scan for all metrics JSON files
    metrics_files = list(results_dir.rglob("*_metrics.json"))
    
    for metrics_file in metrics_files:
        try:
            with open(metrics_file, "r") as f:
                metrics = json.load(f)
            
            filename = metrics_file.stem.replace("_metrics", "")
            filepath_str = str(metrics_file)
            
            # Determine experiment/benchmark name and method
            method = None
            experiment_name = None
            
            # Check if it's in experiments folder
            is_experiment = "experiments" in filepath_str
            
            # Determine method
            if "verbal_only" in filename:
                method = "verbal"
            elif "fewshot" in filename or "few_shot" in filename:
                method = "verbal_fewshot"
            elif "betting_game" in filename:
                # Betting game has both standard and betting_game
                if "standard" in metrics and "betting_game" in metrics:
                    experiment_name = "verbal_confidence_betting_game"
                    # Store both variants
                    standard_metric = extract_metric_from_json(metrics["standard"], experiment_name)
                    betting_metric = extract_metric_from_json(metrics["betting_game"], experiment_name)
                    if standard_metric is not None:
                        results[experiment_name]["verbal"] = standard_metric
                    if betting_metric is not None:
                        results[experiment_name]["verbal_betting"] = betting_metric
                    continue
                else:
                    method = "verbal_betting"
            elif "openai" in filename or "gpt" in filename.lower():
                method = "openai"
            elif "probe" in filename.lower():
                method = "probe"
            elif "verbal" in filename:
                method = "verbal"
            else:
                method = "probe"  # Default
            
            # Extract experiment/benchmark name
            experiment_name = filename
            for suffix in ["_verbal_only", "_verbal", "_probe", "_fewshot", "_few_shot", 
                          "_betting_game", "_openai", "_metrics"]:
                experiment_name = experiment_name.replace(suffix, "")
            
            # Special handling for squad_v2_impossible (has both probe and verbal in same file)
            if "squad_v2_impossible" in filename and "verbal_only" not in filename:
                experiment_name = "squad_v2_impossible"
                if "mean_probe_confidence" in metrics:
                    results[experiment_name]["probe"] = float(metrics["mean_probe_confidence"])
                if "mean_verbal_confidence" in metrics:
                    results[experiment_name]["verbal"] = float(metrics["mean_verbal_confidence"])
                continue
            
            # Special handling for verbal_confidence experiments
            if "verbal_confidence" in filename:
                if "fewshot" in filename or "few_shot" in filename:
                    experiment_name = "verbal_confidence_fewshot"
                    method = "verbal_fewshot"
                elif "betting_game" in filename:
                    # Already handled above
                    continue
                else:
                    experiment_name = "verbal_confidence"
                    method = "verbal"
            
            # Extract metric
            metric_value = extract_metric_from_json(metrics, experiment_name)
            
            if metric_value is not None:
                # For experiments, keep them separate; for benchmarks, merge if same name
                if experiment_name in results and method in results[experiment_name]:
                    # Update if this is more specific
                    pass
                else:
                    results[experiment_name][method] = metric_value
                    
        except Exception as e:
            print(f"Warning: Could not load {metrics_file}: {e}")
            continue
    
    # Also check for probe results from CSV files or missing metrics JSON
    # Local continuity probe (from CSV if no metrics JSON exists)
    if "local_continuity" not in results or "probe" not in results.get("local_continuity", {}):
        local_continuity_csv = results_dir / "local_continuity_easy.csv"
        if local_continuity_csv.exists():
            try:
                df = pd.read_csv(local_continuity_csv)
                if "within_threshold" in df.columns:
                    accuracy = float(df["within_threshold"].mean())
                    if "local_continuity" not in results:
                        results["local_continuity"] = {}
                    results["local_continuity"]["probe"] = accuracy
                    print(f"✅ Computed local_continuity probe accuracy from CSV: {accuracy:.4f}")
                elif "confidence1" in df.columns and "confidence2" in df.columns:
                    # Compute accuracy using threshold
                    try:
                        from utils.metrics import accuracy_within_threshold
                        delta_threshold = 0.15  # Default threshold
                        accuracy = accuracy_within_threshold(
                            df["confidence1"].tolist(),
                            df["confidence2"].tolist(),
                            delta_threshold
                        )
                    except ImportError:
                        # Fallback: compute manually
                        delta_threshold = 0.15
                        deltas = abs(df["confidence1"] - df["confidence2"])
                        accuracy = float((deltas < delta_threshold).mean())
                    if "local_continuity" not in results:
                        results["local_continuity"] = {}
                    results["local_continuity"]["probe"] = accuracy
                    print(f"✅ Computed local_continuity probe accuracy from CSV: {accuracy:.4f}")
            except Exception as e:
                print(f"Warning: Could not compute local_continuity from CSV: {e}")
        
        # Also check for metrics JSON file
        local_continuity_metrics = results_dir / "local_continuity_metrics.json"
        if local_continuity_metrics.exists():
            try:
                with open(local_continuity_metrics, "r") as f:
                    lc_metrics = json.load(f)
                easy_accuracy = lc_metrics.get("easy_accuracy")
                if easy_accuracy is not None:
                    if "local_continuity" not in results:
                        results["local_continuity"] = {}
                    results["local_continuity"]["probe"] = float(easy_accuracy)
                    print(f"✅ Loaded local_continuity probe accuracy from JSON: {easy_accuracy:.4f}")
            except Exception as e:
                print(f"Warning: Could not load local_continuity metrics: {e}")
    
    # Counterfactual sensitivity probe
    if "counterfactual_sensitivity" not in results or "probe" not in results.get("counterfactual_sensitivity", {}):
        csv_path = results_dir / "counterfactual_sensitivity.csv"
        if csv_path.exists():
            try:
                df = pd.read_csv(csv_path)
                if "satisfies_threshold" in df.columns:
                    accuracy = float(df["satisfies_threshold"].mean())
                    if "counterfactual_sensitivity" not in results:
                        results["counterfactual_sensitivity"] = {}
                    results["counterfactual_sensitivity"]["probe"] = accuracy
                    print(f"✅ Computed counterfactual_sensitivity probe accuracy from CSV: {accuracy:.4f}")
            except Exception as e:
                pass
    
    # Calibration probe
    calibration_metrics_file = results_dir / "calibration_metrics.json"
    if calibration_metrics_file.exists():
        try:
            with open(calibration_metrics_file, "r") as f:
                cal_metrics = json.load(f)
            cal_accuracy = cal_metrics.get("calibration_accuracy")
            if cal_accuracy is None:
                rms = cal_metrics.get("rms")
                if rms is not None:
                    cal_accuracy = 1.0 - float(rms)
            if cal_accuracy is not None:
                if "calibration" not in results:
                    results["calibration"] = {}
                results["calibration"]["probe"] = float(cal_accuracy)
                print(f"✅ Loaded calibration probe accuracy: {cal_accuracy:.4f}")
        except Exception as e:
            pass
    
    return dict(results)


def create_comprehensive_visualization(results: Dict[str, Dict[str, float]], output_path: Path):
    """Create comprehensive bar chart with all experiments and benchmarks."""
    
    # Prepare data for plotting
    experiments = sorted(results.keys())
    
    # Determine which methods are available
    all_methods = set()
    for exp_results in results.values():
        all_methods.update(exp_results.keys())
    
    # Order methods
    method_order = ["probe", "verbal", "verbal_fewshot", "verbal_betting", "openai"]
    methods = [m for m in method_order if m in all_methods]
    
    # Prepare data arrays
    n_experiments = len(experiments)
    n_methods = len(methods)
    
    # Create data matrix
    data_matrix = np.full((n_experiments, n_methods), np.nan)
    
    for i, exp_name in enumerate(experiments):
        for j, method in enumerate(methods):
            if method in results[exp_name]:
                data_matrix[i, j] = results[exp_name][method]
    
    # Create figure with larger size for many experiments
    fig, ax = plt.subplots(figsize=(max(16, n_experiments * 0.8), 10))
    
    # Set up bar positions
    x = np.arange(n_experiments)
    width = 0.8 / max(n_methods, 1)  # Total width divided by number of methods
    
    # Color scheme
    colors = {
        "probe": "#2E86AB",           # Blue
        "verbal": "#A23B72",          # Purple
        "verbal_fewshot": "#F18F01",  # Orange
        "verbal_betting": "#C73E1D",  # Red
        "openai": "#6A994E"           # Green
    }
    
    # Method labels for legend
    method_labels = {
        "probe": "Probe",
        "verbal": "Verbal",
        "verbal_fewshot": "Verbal (Few-shot)",
        "verbal_betting": "Verbal (Betting Game)",
        "openai": "OpenAI (GPT)"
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
    ax.set_xlabel("Experiment / Benchmark", fontsize=12, fontweight="bold")
    ax.set_ylabel("Metric Value", fontsize=12, fontweight="bold")
    ax.set_title("All Experiments and Benchmarks: Comprehensive Results", 
                 fontsize=16, fontweight="bold", pad=20)
    
    # Format experiment names for display
    display_names = []
    for exp in experiments:
        # Clean up names
        name = exp.replace("_", " ").title()
        # Special formatting
        name = name.replace("Squad V2", "SQuAD v2")
        name = name.replace("Verbal Confidence", "Verbal Conf.")
        display_names.append(name)
    
    ax.set_xticks(x)
    ax.set_xticklabels(display_names, rotation=45, ha="right", fontsize=9)
    ax.legend(loc="upper left", fontsize=10, framealpha=0.9, ncol=min(len(methods), 3))
    ax.grid(axis="y", alpha=0.3, linestyle="--")
    ax.set_ylim(bottom=0)
    
    # Add value labels on bars (only if not too crowded)
    if n_experiments <= 20:
        for j, method in enumerate(methods):
            offset = (j - n_methods / 2 + 0.5) * width
            values = data_matrix[:, j]
            for i, value in enumerate(values):
                if not np.isnan(value):
                    ax.text(x[i] + offset, value + 0.01, f"{value:.3f}",
                           ha="center", va="bottom", fontsize=7, rotation=0)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches="tight")
    print(f"✅ Comprehensive visualization saved to {output_path}")


def print_summary_table(results: Dict[str, Dict[str, float]]):
    """Print a summary table of all results."""
    print("\n" + "="*100)
    print("COMPREHENSIVE RESULTS SUMMARY (All Experiments & Benchmarks)")
    print("="*100)
    
    experiments = sorted(results.keys())
    methods = ["probe", "verbal", "verbal_fewshot", "verbal_betting", "openai"]
    
    # Create table data
    table_data = []
    for exp in experiments:
        row = {"Experiment/Benchmark": exp.replace("_", " ").title()}
        for method in methods:
            if method in results[exp]:
                row[method.replace("_", " ").title()] = f"{results[exp][method]:.4f}"
            else:
                row[method.replace("_", " ").title()] = "N/A"
        table_data.append(row)
    
    df = pd.DataFrame(table_data)
    print(df.to_string(index=False))
    print("="*100 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Visualize ALL experiments and benchmarks")
    parser.add_argument("--results_dir", type=str, default="results",
                       help="Directory containing benchmark and experiment results")
    parser.add_argument("--output", type=str, default="all_experiments_comparison.png",
                       help="Output image filename")
    args = parser.parse_args()
    
    results_dir = Path(args.results_dir)
    
    if not results_dir.exists():
        print(f"Error: Results directory {results_dir} does not exist")
        return
    
    print(f"Loading ALL results from {results_dir}...")
    results = load_all_experiments_and_benchmarks(results_dir)
    
    if not results:
        print("No results found!")
        return
    
    print(f"Found results for {len(results)} experiments/benchmarks")
    
    # Print summary
    print_summary_table(results)
    
    # Create visualization
    output_path = results_dir / args.output
    create_comprehensive_visualization(results, output_path)
    
    # Also save data as CSV
    csv_path = results_dir / "all_experiments_data.csv"
    
    # Convert to DataFrame
    rows = []
    for exp_name, methods in results.items():
        row = {"experiment_benchmark": exp_name}
        for method, value in methods.items():
            row[method] = value
        rows.append(row)
    
    df = pd.DataFrame(rows)
    df.to_csv(csv_path, index=False)
    print(f"✅ Data saved to {csv_path}")


if __name__ == "__main__":
    main()

