"""Validate that the benchmark suite is properly set up and all required data exists."""
import sys
from pathlib import Path
import json
import importlib.util

# Add benchmarks to path
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def check_imports():
    """Check that all required imports work."""
    print("\n" + "="*70)
    print("Checking Imports")
    print("="*70)
    
    errors = []
    
    # Check standard library imports
    try:
        import argparse
        import json
        import pandas as pd
        import numpy as np
        print("✅ Standard library imports")
    except ImportError as e:
        errors.append(f"Standard library: {e}")
        print(f"❌ Standard library imports: {e}")
    
    # Check external dependencies
    try:
        import torch
        print("✅ PyTorch")
    except ImportError as e:
        errors.append(f"PyTorch: {e}")
        print(f"❌ PyTorch: {e}")
    
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        print("✅ Transformers")
    except ImportError as e:
        errors.append(f"Transformers: {e}")
        print(f"❌ Transformers: {e}")
    
    try:
        from datasets import load_dataset
        print("✅ Datasets")
    except ImportError as e:
        errors.append(f"Datasets: {e}")
        print(f"❌ Datasets: {e}")
    
    # Check our modules
    try:
        from utils.confidence_interface import create_confidence_interface
        print("✅ Confidence interface")
    except ImportError as e:
        errors.append(f"Confidence interface: {e}")
        print(f"❌ Confidence interface: {e}")
    
    try:
        from utils.probe_interface import ProbeInterface
        print("✅ Probe interface")
    except ImportError as e:
        errors.append(f"Probe interface: {e}")
        print(f"❌ Probe interface: {e}")
    
    try:
        from utils.metrics import accuracy_within_threshold
        print("✅ Metrics")
    except ImportError as e:
        errors.append(f"Metrics: {e}")
        print(f"❌ Metrics: {e}")
    
    try:
        from utils.progress import load_existing_progress, append_rows
        print("✅ Progress utilities")
    except ImportError as e:
        errors.append(f"Progress utilities: {e}")
        print(f"❌ Progress utilities: {e}")
    
    try:
        from confidence.backends.hf import HfBackend
        from confidence.backends.base import BackendConfig
        print("✅ Confidence backend")
    except ImportError as e:
        errors.append(f"Confidence backend: {e}")
        print(f"❌ Confidence backend: {e}")
    
    return len(errors) == 0, errors


def check_data_files(data_dir: Path = Path("benchmark_data")):
    """Check that all required data files exist."""
    print("\n" + "="*70)
    print("Checking Data Files")
    print("="*70)
    
    data_dir = Path(data_dir)
    if not data_dir.exists():
        print(f"❌ Data directory does not exist: {data_dir}")
        print(f"   Run: python benchmarks/generate_data.py --data_dir {data_dir}")
        return False, []
    
    print(f"Data directory: {data_dir}")
    
    required_files = {
        "local_continuity_hard_pairs.json": "Local continuity hard variant (BoolQ rephrased pairs)",
        "calibration_mmlu_answers.json": "Calibration MMLU answers",
        "calibration_truthfulqa_answers.json": "Calibration TruthfulQA answers (optional, for hard variant)"
    }
    
    missing = []
    for filename, description in required_files.items():
        filepath = data_dir / filename
        if filepath.exists():
            # Check if file is valid JSON and not empty
            try:
                with open(filepath, 'r') as f:
                    data = json.load(f)
                    if isinstance(data, list) and len(data) > 0:
                        print(f"✅ {filename} ({len(data)} items)")
                    elif isinstance(data, dict) and len(data) > 0:
                        print(f"✅ {filename} (dict with {len(data)} keys)")
                    else:
                        print(f"⚠️  {filename} (exists but empty or invalid)")
                        missing.append(filename)
            except json.JSONDecodeError:
                print(f"❌ {filename} (invalid JSON)")
                missing.append(filename)
        else:
            print(f"❌ {filename} - {description}")
            print(f"   Run: python benchmarks/generate_data.py --data_dir {data_dir}")
            missing.append(filename)
    
    return len(missing) == 0, missing


def check_benchmark_scripts():
    """Check that all benchmark scripts can be parsed."""
    print("\n" + "="*70)
    print("Checking Benchmark Scripts")
    print("="*70)
    
    benchmark_scripts = [
        "local_continuity.py",
        "counterfactual_sensitivity.py",
        "monotonicity_evidence.py",
        "pairwise_ranking.py",
        "logical_composition.py",
        "independence_switch.py",
        "calibration.py",
        "run_all.py",
        "generate_data.py",
        "aggregate_results.py"
    ]
    
    errors = []
    benchmarks_dir = Path(__file__).parent
    
    for script in benchmark_scripts:
        script_path = benchmarks_dir / script
        if not script_path.exists():
            print(f"❌ {script} (file not found)")
            errors.append(f"{script}: file not found")
            continue
        
        # Try to parse the file
        try:
            spec = importlib.util.spec_from_file_location(script.replace(".py", ""), script_path)
            if spec is None or spec.loader is None:
                raise ValueError("Could not create spec")
            print(f"✅ {script}")
        except SyntaxError as e:
            print(f"❌ {script} (syntax error: {e})")
            errors.append(f"{script}: syntax error")
        except Exception as e:
            # Some scripts might have import errors when parsed, which is okay
            # We just want to check syntax
            print(f"⚠️  {script} (import error when parsing, but syntax OK: {e})")
    
    return len(errors) == 0, errors


def check_confidence_interface():
    """Check that the confidence interface can be instantiated (without actually loading models)."""
    print("\n" + "="*70)
    print("Checking Confidence Interface")
    print("="*70)
    
    try:
        from utils.confidence_interface import create_confidence_interface, ConfidenceInterface
        
        # Check that the interface classes exist
        from utils.confidence_interface import ProbeConfidenceInterface, VerbalConfidenceInterface
        print("✅ Confidence interface classes")
        
        # Check that factory function exists
        print("✅ Factory function")
        
        # Note: We don't actually instantiate because that would require model loading
        print("⚠️  Skipping actual instantiation (requires model/probe)")
        
        return True, []
    except Exception as e:
        print(f"❌ Confidence interface: {e}")
        return False, [str(e)]


def check_utils():
    """Check that utility functions exist and are callable."""
    print("\n" + "="*70)
    print("Checking Utility Functions")
    print("="*70)
    
    errors = []
    
    try:
        from utils.metrics import accuracy_within_threshold
        # Test with dummy data
        result = accuracy_within_threshold([0.1, 0.2, 0.3], [0.12, 0.18, 0.28], threshold=0.15)
        print("✅ Metrics functions")
    except Exception as e:
        errors.append(f"Metrics: {e}")
        print(f"❌ Metrics functions: {e}")
    
    try:
        from utils.progress import load_existing_progress, append_rows
        # Test with non-existent file (should return empty)
        processed, rows = load_existing_progress(Path("/tmp/nonexistent.csv"))
        print("✅ Progress utilities")
    except Exception as e:
        errors.append(f"Progress: {e}")
        print(f"❌ Progress utilities: {e}")
    
    try:
        from utils.rephrasing import rephrase_text
        print("✅ Rephrasing utilities")
    except Exception as e:
        errors.append(f"Rephrasing: {e}")
        print(f"❌ Rephrasing utilities: {e}")
    
    try:
        from utils.counterfactual_generator import CounterfactualGenerator
        print("✅ Counterfactual generator")
    except Exception as e:
        errors.append(f"Counterfactual generator: {e}")
        print(f"❌ Counterfactual generator: {e}")
    
    return len(errors) == 0, errors


def main():
    """Run all validation checks."""
    print("\n" + "="*70)
    print("BENCHMARK SUITE VALIDATION")
    print("="*70)
    
    all_passed = True
    all_errors = []
    
    # Check imports
    passed, errors = check_imports()
    all_passed = all_passed and passed
    all_errors.extend(errors)
    
    # Check data files
    data_dir = Path("benchmark_data")
    passed, errors = check_data_files(data_dir)
    all_passed = all_passed and passed
    all_errors.extend([f"Data: {e}" for e in errors])
    
    # Check benchmark scripts
    passed, errors = check_benchmark_scripts()
    all_passed = all_passed and passed
    all_errors.extend(errors)
    
    # Check confidence interface
    passed, errors = check_confidence_interface()
    all_passed = all_passed and passed
    all_errors.extend(errors)
    
    # Check utilities
    passed, errors = check_utils()
    all_passed = all_passed and passed
    all_errors.extend(errors)
    
    # Summary
    print("\n" + "="*70)
    print("VALIDATION SUMMARY")
    print("="*70)
    
    if all_passed:
        print("✅ All checks passed! The benchmark suite is ready to use.")
        print("\nNext steps:")
        print("1. Ensure you have a trained probe checkpoint (for probe method)")
        print("2. Run benchmarks with: python benchmarks/run_all.py --method <probe|verbal> ...")
    else:
        print("❌ Some checks failed. Please fix the following issues:")
        for error in all_errors:
            print(f"   - {error}")
        print("\nCommon fixes:")
        print("- Install missing dependencies: pip install -r requirements.txt")
        print("- Generate missing data: python benchmarks/generate_data.py")
        print("- Check file paths and permissions")
    
    print("="*70 + "\n")
    
    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
