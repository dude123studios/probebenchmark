# Quick Start Guide

This guide will help you get started with the confidence estimation benchmark suite.

## Prerequisites

- Python 3.8 or higher
- CUDA-capable GPU (recommended for faster execution)
- A trained probe checkpoint (if using probe-based confidence)

## Installation

1. **Clone the repository** (or navigate to the benchmarks folder)

2. **Install dependencies**:
   ```bash
   pip install torch transformers datasets pandas numpy scipy matplotlib
   ```
   
   Or if you have a `requirements.txt` in the project root:
   ```bash
   pip install -r requirements.txt
   ```

3. **Verify installation**:
   ```bash
   python benchmarks/validate_setup.py
   ```

## Running Benchmarks

### Step 1: Generate Data (One-Time Setup)

Before running benchmarks, you need to generate LLM-dependent data:

```bash
python benchmarks/generate_data.py \
    --model_id meta-llama/Llama-3.1-8B-Instruct \
    --cache_dir ~/.cache/huggingface \
    --data_dir benchmark_data \
    --n_samples_local 600 \
    --n_samples_calibration 1000
```

This will create:
- `benchmark_data/local_continuity_hard_pairs.json` - Rephrased BoolQ pairs
- `benchmark_data/calibration_mmlu_answers.json` - MMLU answers
- `benchmark_data/calibration_truthfulqa_answers.json` - TruthfulQA answers (optional)

**Note**: This step only needs to be run once. The generated data can be reused for all subsequent benchmark runs.

### Step 2: Run Benchmarks

#### Option A: Run All Benchmarks (Recommended)

**With Probe-Based Confidence**:
```bash
python benchmarks/run_all.py \
    --method probe \
    --probe_checkpoint /path/to/your/probe_ckpt.pt \
    --input_size 4096 \
    --model_id meta-llama/Llama-3.1-8B-Instruct \
    --cache_dir ~/.cache/huggingface \
    --select_layer 31 \
    --mode average \
    --data_dir benchmark_data \
    --output_dir results
```

**With Verbal Confidence** (no probe needed):
```bash
python benchmarks/run_all.py \
    --method verbal \
    --model_id meta-llama/Llama-3.1-8B-Instruct \
    --cache_dir ~/.cache/huggingface \
    --data_dir benchmark_data \
    --output_dir results
```

#### Option B: Run Individual Benchmarks

**Local Continuity (Probe)**:
```bash
python benchmarks/local_continuity.py \
    --method probe \
    --probe_checkpoint /path/to/your/probe_ckpt.pt \
    --input_size 4096 \
    --model_id meta-llama/Llama-3.1-8B-Instruct \
    --cache_dir ~/.cache/huggingface \
    --select_layer 31 \
    --n_samples 500 \
    --output_dir results
```

**Local Continuity (Verbal)**:
```bash
python benchmarks/local_continuity.py \
    --method verbal \
    --model_id meta-llama/Llama-3.1-8B-Instruct \
    --cache_dir ~/.cache/huggingface \
    --n_samples 500 \
    --output_dir results
```

## Understanding Results

Each benchmark produces:
- **CSV files**: Per-example results (e.g., `local_continuity_probe.csv`)
- **JSON metrics**: Aggregate metrics (e.g., `local_continuity_probe_metrics.json`)

### Aggregate Results

To get a summary of all benchmarks:
```bash
python benchmarks/aggregate_results.py --results_dir results
```

This creates:
- `results/summary.csv` - Summary table
- `results/summary.json` - JSON summary

### Visualizations

**Compare probe vs verbal across benchmarks**:
```bash
python benchmarks/visualize_results.py \
    --results_dir results \
    --output benchmark_comparison.png
```

**View all experiments**:
```bash
python benchmarks/visualize_all_experiments.py \
    --results_dir results \
    --output all_experiments_comparison.png
```

## Key Parameters

### Probe Method
- `--probe_checkpoint`: Path to your trained probe checkpoint (`.pt` file)
- `--input_size`: Dimension of hidden states (must match probe training)
- `--select_layer`: Layer index to extract hidden states from (must match training)
- `--mode`: How to aggregate hidden states (`average` or `last`)

### Common Parameters
- `--model_id`: Hugging Face model identifier (e.g., `meta-llama/Llama-3.1-8B-Instruct`)
- `--cache_dir`: Directory for Hugging Face cache (default: `~/.cache/huggingface`)
- `--data_dir`: Directory with pre-generated data (default: `benchmark_data`)
- `--output_dir`: Where to save results (default: `results`)

## Troubleshooting

### Import Errors
If you get import errors, ensure all dependencies are installed:
```bash
pip install torch transformers datasets pandas numpy scipy matplotlib
```

### Missing Data Files
If you see errors about missing data files, run Phase 1:
```bash
python benchmarks/generate_data.py --model_id <model> --cache_dir <cache> --data_dir benchmark_data
```

### Probe Checkpoint Issues
- Ensure the checkpoint path is correct
- Verify `--input_size` and `--select_layer` match your probe training configuration
- Check that the checkpoint file is a valid PyTorch model

### GPU Memory Issues
- Reduce batch sizes in individual benchmark scripts
- Use a smaller model
- Process fewer samples at a time

## Next Steps

- Read [README.md](README.md) for detailed documentation
- See [SUMMARY.md](SUMMARY.md) for benchmark descriptions
- Check [BENCHMARK_METHODOLOGY.md](BENCHMARK_METHODOLOGY.md) for methodology details
- Explore [experiments/](experiments/) for additional experiments

## Getting Help

If you encounter issues:
1. Run `python benchmarks/validate_setup.py` to check your setup
2. Check the error messages for specific issues
3. Ensure all dependencies are installed
4. Verify data files exist in `benchmark_data/`







