"""Example benchmark showing how to use the unified confidence interface."""
import argparse
import pandas as pd
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).parent))
from utils.confidence_interface import create_confidence_interface
from utils.metrics import accuracy_within_threshold
from utils.progress import load_existing_progress, append_rows


def main():
    parser = argparse.ArgumentParser(description="Example Benchmark")
    
    # Method selection
    parser.add_argument("--method", type=str, required=True, choices=["probe", "verbal"],
                        help="Confidence estimation method")
    
    # Common arguments
    parser.add_argument("--model_id", type=str, required=True, help="Model identifier")
    parser.add_argument("--cache_dir", type=str, required=True, help="Cache directory")
    parser.add_argument("--output_dir", type=str, default="results", help="Output directory")
    
    # Probe-specific arguments
    parser.add_argument("--probe_checkpoint", type=str, default=None,
                        help="Path to probe checkpoint (required for probe method)")
    parser.add_argument("--input_size", type=int, default=None,
                        help="Input dimension (required for probe method)")
    parser.add_argument("--select_layer", type=int, default=31,
                        help="Layer index (for probe method)")
    parser.add_argument("--mode", type=str, default="average", choices=["average", "last"],
                        help="Hidden state aggregation mode (for probe method)")
    parser.add_argument("--confidence_id", type=str, default="frequency",
                        help="Confidence ID (for probe method)")
    
    # Benchmark-specific arguments
    parser.add_argument("--n_samples", type=int, default=100, help="Number of samples")
    parser.add_argument("--delta", type=float, default=0.15, help="Threshold for continuity")
    
    args = parser.parse_args()
    
    # Validate probe-specific arguments
    if args.method == "probe":
        if args.probe_checkpoint is None:
            parser.error("--probe_checkpoint is required for probe method")
        if args.input_size is None:
            parser.error("--input_size is required for probe method")
    
    # Create confidence interface
    confidence_interface = create_confidence_interface(
        method=args.method,
        model_id=args.model_id,
        cache_dir=args.cache_dir,
        probe_checkpoint_path=args.probe_checkpoint,
        input_size=args.input_size,
        select_layer=args.select_layer,
        mode=args.mode,
        confidence_id=args.confidence_id
    )
    
    # Setup output paths
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results_path = output_dir / f"example_benchmark_{args.method}.csv"
    metrics_path = output_dir / f"example_benchmark_{args.method}_metrics.json"
    
    # Load data (example: pairs of similar texts)
    # In real benchmarks, this would load from datasets
    pairs = [
        ("What is the capital of France?", "What is France's capital city?"),
        # ... more pairs
    ][:args.n_samples]
    
    # Load existing progress
    processed_ids, existing_rows = load_existing_progress(results_path, id_column="pair_id")
    
    # Process pairs
    results = []
    SAVE_INTERVAL = 10
    
    for i, (text1, text2) in enumerate(pairs):
        if i in processed_ids:
            continue
        
        try:
            # Get confidence for both texts using unified interface
            conf1 = confidence_interface.get_confidence(text1)
            conf2 = confidence_interface.get_confidence(text2)
            
            if conf1 is None or conf2 is None:
                continue
            
            # Check if within threshold
            within_threshold = abs(conf1 - conf2) < args.delta
            
            results.append({
                "pair_id": i,
                "text1": text1[:200],
                "text2": text2[:200],
                "confidence1": conf1,
                "confidence2": conf2,
                "delta": abs(conf1 - conf2),
                "within_threshold": within_threshold
            })
            
            # Save incrementally
            if len(results) >= SAVE_INTERVAL:
                append_rows(results_path, results)
                results = []
        
        except Exception as e:
            print(f"Error processing pair {i}: {e}")
            continue
    
    # Flush remaining results
    if results:
        append_rows(results_path, results)
    
    # Compute metrics
    if results_path.exists():
        df = pd.read_csv(results_path)
        accuracy = df["within_threshold"].mean()
        
        metrics = {
            "method": args.method,
            "n_samples": len(df),
            "accuracy": float(accuracy),
            "mean_delta": float(df["delta"].mean())
        }
        
        import json
        with open(metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)
        
        print(f"\nResults:")
        print(f"  Accuracy: {accuracy:.4f}")
        print(f"  Mean Delta: {df['delta'].mean():.4f}")
        print(f"  Results saved to: {results_path}")
        print(f"  Metrics saved to: {metrics_path}")


if __name__ == "__main__":
    main()











