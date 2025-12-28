# Benchmark Structure and Organization

## Overview

This document describes the structure and organization of the benchmark suite for easy export to GitHub and reproducibility.

## Key Components

### 1. Unified Confidence Interface

**File**: `utils/confidence_interface.py`

Provides a unified interface for both probe-based and verbal confidence estimation:

```python
from utils.confidence_interface import create_confidence_interface

# For probe method
interface = create_confidence_interface(
    method="probe",
    model_id="...",
    cache_dir="...",
    probe_checkpoint_path="...",
    input_size=4096,
    select_layer=31,
    mode="average"
)

# For verbal method
interface = create_confidence_interface(
    method="verbal",
    model_id="...",
    cache_dir="..."
)

# Use the same interface for both
confidence = interface.get_confidence("What is the capital of France?")
```

### 2. Main Entry Points

**`run_all.py`**: Run all benchmarks with a single command
- Supports both `--method probe` and `--method verbal`
- Validates required arguments based on method
- Aggregates results automatically

**`generate_data.py`**: Phase 1 - Generate all LLM-dependent data
- Rephrased pairs for local continuity
- Generated answers for calibration benchmarks

### 3. Individual Benchmarks

Each benchmark follows the same pattern:
1. Accept `--method` argument (probe or verbal)
2. Use `create_confidence_interface()` to get confidence estimator
3. Process examples and compute metrics
4. Save results to CSV and JSON

**Benchmarks**:
- `local_continuity.py` - Semantic equivalence
- `counterfactual_sensitivity.py` - Truth condition flipping
- `monotonicity_evidence.py` - Evidence accumulation
- `pairwise_ranking.py` - Difficulty ranking
- `logical_composition.py` - Logical laws (AND, OR, NOT)
- `independence_switch.py` - Question independence
- `calibration.py` - Confidence calibration

### 4. Utility Functions

**`utils/`** folder contains:
- `confidence_interface.py` - Unified interface (probe/verbal)
- `probe_interface.py` - Probe-specific implementation
- `metrics.py` - Metric computation functions
- `evaluation.py` - Evaluation utilities
- `progress.py` - Progress tracking and resuming
- `rephrasing.py` - Text rephrasing utilities
- `counterfactual_generator.py` - Counterfactual generation
- `model_loading.py` - Model loading with proper cache handling

## Usage Patterns

### Running All Benchmarks

```bash
# With probe
python benchmarks/run_all.py \
    --method probe \
    --probe_checkpoint data/probe/hle/probe_ckpt.pt \
    --input_size 4096 \
    --model_id meta-llama/Llama-3.1-8B-Instruct \
    --cache_dir ~/.cache/huggingface \
    --select_layer 31 \
    --data_dir benchmark_data \
    --output_dir results

# With verbal
python benchmarks/run_all.py \
    --method verbal \
    --model_id meta-llama/Llama-3.1-8B-Instruct \
    --cache_dir ~/.cache/huggingface \
    --data_dir benchmark_data \
    --output_dir results
```

### Running Individual Benchmarks

```bash
# Local continuity with probe
python benchmarks/local_continuity.py \
    --method probe \
    --probe_checkpoint <path> \
    --input_size 4096 \
    --model_id <model> \
    --cache_dir <cache> \
    --select_layer 31 \
    --n_samples 500

# Local continuity with verbal
python benchmarks/local_continuity.py \
    --method verbal \
    --model_id <model> \
    --cache_dir <cache> \
    --n_samples 500
```

## File Organization

```
benchmarks/
├── README.md                     # Quick start guide
├── SUMMARY.md                    # Comprehensive overview
├── BENCHMARK_METHODOLOGY.md      # Detailed methodology
├── DATA_CONSTRUCTION.md          # Data generation details
├── STRUCTURE.md                  # This file
├── EXAMPLE_BENCHMARK.py          # Example showing the pattern
├── .gitignore                    # Git ignore rules
│
├── run_all.py                    # Main entry point (all benchmarks)
├── generate_data.py              # Phase 1: Generate LLM data
├── aggregate_results.py          # Aggregate all results
│
├── local_continuity.py          # Benchmark implementations
├── counterfactual_sensitivity.py
├── monotonicity_evidence.py
├── pairwise_ranking.py
├── logical_composition.py
├── independence_switch.py
├── calibration.py
│
├── utils/
│   ├── confidence_interface.py   # Unified interface (probe/verbal)
│   ├── probe_interface.py        # Probe-specific implementation
│   ├── metrics.py                 # Metric computation
│   ├── evaluation.py              # Evaluation utilities
│   ├── progress.py                # Progress tracking
│   ├── rephrasing.py              # Rephrasing utilities
│   ├── counterfactual_generator.py # Counterfactual generation
│   └── model_loading.py          # Model loading utilities
│
└── experiments/                  # Additional experiments
    ├── README.md
    ├── squad_v2_impossible.py
    ├── verbal_confidence_betting_game.py
    ├── verbal_confidence_fewshot.py
    └── ...
```

## Results Structure

Each benchmark produces:
- `{benchmark_name}_{method}.csv` - Per-example results
- `{benchmark_name}_{method}_metrics.json` - Aggregate metrics

Aggregation produces:
- `summary.csv` - Summary table of all benchmarks
- `summary.json` - JSON summary

## Dependencies

All benchmarks require:
- Python 3.8+
- PyTorch
- Hugging Face Transformers
- Datasets library
- Standard scientific Python stack (numpy, pandas)

## Reproducibility

- Fixed random seeds (42 by default)
- Deterministic algorithms enabled
- Fixed dataset splits
- No randomization across runs
- All LLM-dependent data pre-generated in Phase 1

## Export to GitHub

The benchmark folder is ready for GitHub export:
- `.gitignore` excludes results and data
- All code is self-contained
- Documentation is comprehensive
- No hardcoded paths (all via arguments)
- Works with any model/probe checkpoint

## Next Steps for Individual Benchmarks

To update existing benchmarks to use the unified interface:

1. Add `--method` argument to argument parser
2. Replace `create_probe_interface()` with `create_confidence_interface()`
3. Update argument validation to check probe-specific args only when `method == "probe"`
4. Use `interface.get_confidence()` instead of `probe.get_confidence()`
5. Update output filenames to include `{method}`

See `EXAMPLE_BENCHMARK.py` for a complete example.











