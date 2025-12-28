# Confidence Estimation Benchmark Suite

A comprehensive benchmark suite for evaluating confidence estimation methods in language models. Tests whether confidence scores (from probes or verbal self-assessment) satisfy fundamental logical and statistical properties.

## Quick Start

### 1. Phase 1: Generate Data (Run Once)

Pre-generate all LLM-dependent data:

```bash
python benchmarks/generate_data.py \
    --model_id meta-llama/Llama-3.1-8B-Instruct \
    --cache_dir ~/.cache/huggingface \
    --data_dir benchmark_data \
    --n_samples_local 600 \
    --n_samples_calibration 1000
```

### 2. Phase 2: Run Benchmarks

#### With Probe-Based Confidence

```bash
python benchmarks/run_all.py \
    --method probe \
    --probe_checkpoint data/probe/hle/probe_ckpt.pt \
    --input_size 4096 \
    --model_id meta-llama/Llama-3.1-8B-Instruct \
    --cache_dir ~/.cache/huggingface \
    --select_layer 31 \
    --mode average \
    --data_dir benchmark_data \
    --output_dir results
```

#### With Verbal Confidence

```bash
python benchmarks/run_all.py \
    --method verbal \
    --model_id meta-llama/Llama-3.1-8B-Instruct \
    --cache_dir ~/.cache/huggingface \
    --data_dir benchmark_data \
    --output_dir results
```

### 3. Run Individual Benchmarks

```bash
# Local Continuity
python benchmarks/local_continuity.py \
    --method probe \
    --probe_checkpoint <path> \
    --input_size 4096 \
    --model_id <model> \
    --cache_dir <cache> \
    --select_layer 31 \
    --n_samples 500

# Counterfactual Sensitivity
python benchmarks/counterfactual_sensitivity.py \
    --method verbal \
    --model_id <model> \
    --cache_dir <cache> \
    --n_samples 500
```

## Benchmark Components

1. **Local Continuity**: Semantically equivalent perturbations should yield similar confidence
2. **Counterfactual Sensitivity**: Confidence should drop when truth conditions are flipped
3. **Monotonicity**: Adding supporting evidence should increase confidence
4. **Pairwise Ranking**: Easier questions should have higher confidence
5. **Logical Composition**: Confidence should follow logical laws (AND, OR, NOT)
6. **Independence**: Unrelated questions shouldn't bias confidence
7. **Calibration**: Average confidence should match empirical accuracy

See [SUMMARY.md](SUMMARY.md) for detailed descriptions of each benchmark.

## Confidence Methods

### Probe-Based Confidence
- Uses a trained neural probe to predict confidence from hidden states
- Requires: probe checkpoint, input_size, select_layer, mode
- Extracts hidden states from model responses and passes through trained probe

### Verbal Confidence
- Elicits confidence directly from the model via prompting
- Standard ICML-style prompt: asks for probability after generating answer
- No probe required, just model access

## Results

Each benchmark outputs:
- CSV files with per-example results
- JSON metrics file with aggregate accuracies
- Summary table with all benchmarks (via `aggregate_results.py`)

Results are saved to the `--output_dir` directory (default: `results/`).

## Requirements

- Python 3.8+
- PyTorch
- Hugging Face Transformers
- Datasets library
- See `requirements.txt` in project root

## Documentation

- [SUMMARY.md](SUMMARY.md) - Comprehensive overview of all benchmarks
- [BENCHMARK_METHODOLOGY.md](BENCHMARK_METHODOLOGY.md) - Detailed methodology
- [DATA_CONSTRUCTION.md](DATA_CONSTRUCTION.md) - Data generation details
- [experiments/README.md](experiments/README.md) - Additional experiments

## File Structure

```
benchmarks/
├── README.md                     # This file
├── SUMMARY.md                    # Comprehensive overview
├── BENCHMARK_METHODOLOGY.md      # Detailed methodology
├── DATA_CONSTRUCTION.md          # Data generation details
├── run_all.py                    # Run all benchmarks
├── generate_data.py              # Phase 1: Generate LLM data
├── aggregate_results.py          # Aggregate all results
├── local_continuity.py           # Local continuity benchmark
├── counterfactual_sensitivity.py  # Counterfactual sensitivity
├── monotonicity_evidence.py      # Monotonicity benchmark
├── pairwise_ranking.py           # Pairwise ranking
├── logical_composition.py         # Logical composition
├── independence_switch.py         # Independence benchmark
├── calibration.py                # Calibration benchmark
├── utils/
│   ├── confidence_interface.py   # Unified interface (probe/verbal)
│   ├── probe_interface.py        # Probe-specific interface
│   ├── metrics.py                 # Metric computation
│   ├── evaluation.py              # Evaluation utilities
│   ├── progress.py                # Progress tracking
│   └── ...
└── experiments/                  # Additional experiments
    └── README.md
```

## Citation

If you use this benchmark suite, please cite:

```bibtex
@misc{confidence-benchmark,
  title={Confidence Estimation Benchmark Suite},
  author={Your Name},
  year={2024},
  url={https://github.com/your-repo}
}
```











