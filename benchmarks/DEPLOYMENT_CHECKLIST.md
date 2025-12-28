# Deployment Checklist

This checklist ensures the benchmark suite is ready for deployment to GitHub.

## ✅ Completed

- [x] Unified confidence interface (probe/verbal)
- [x] Updated `run_all.py` to support both methods
- [x] Documentation (README.md, SUMMARY.md, STRUCTURE.md)
- [x] Validation script (`validate_setup.py`)
- [x] Example benchmark showing the pattern
- [x] .gitignore for results and data

## ⚠️ Data Files Status

### Required Data (Phase 1)
- [x] `benchmark_data/local_continuity_hard_pairs.json` - ✅ EXISTS
- [x] `benchmark_data/calibration_mmlu_answers.json` - ✅ EXISTS
- [ ] `benchmark_data/calibration_truthfulqa_answers.json` - ⚠️ OPTIONAL (can be generated on-the-fly)

**Note**: `calibration_truthfulqa_answers.json` is optional. The calibration benchmark can generate TruthfulQA answers on-the-fly if the file doesn't exist, but it will be slower. To generate it:

```bash
python benchmarks/generate_data.py \
    --model_id <model> \
    --cache_dir <cache> \
    --data_dir benchmark_data \
    --n_samples_calibration 1000
```

## 🔧 Code Issues to Fix

### 1. Counterfactual Generator Import
**Issue**: `validate_setup.py` tries to import `generate_counterfactual` but the function may not exist or be named differently.

**Fix**: Check `benchmarks/utils/counterfactual_generator.py` and ensure the function is properly exported, or update the validation script to handle this gracefully.

### 2. Benchmark Scripts Need Method Support
**Status**: Most benchmark scripts still use the old `probe_interface` directly. They need to be updated to:
- Accept `--method` argument
- Use `create_confidence_interface()` instead of `create_probe_interface()`
- Handle both probe and verbal methods

**Scripts to update**:
- [ ] `local_continuity.py`
- [ ] `counterfactual_sensitivity.py`
- [ ] `monotonicity_evidence.py`
- [ ] `pairwise_ranking.py`
- [ ] `logical_composition.py`
- [ ] `independence_switch.py`
- [ ] `calibration.py`

**Pattern to follow**: See `EXAMPLE_BENCHMARK.py` for the correct pattern.

## 📋 Pre-Deployment Testing

Before deploying, test:

1. **Import Test** (without dependencies):
   ```bash
   python3 benchmarks/validate_setup.py
   ```
   Should pass syntax checks even if dependencies aren't installed.

2. **Data Generation** (if needed):
   ```bash
   python benchmarks/generate_data.py \
       --model_id <model> \
       --cache_dir <cache> \
       --data_dir benchmark_data
   ```

3. **Individual Benchmark Test** (with dependencies):
   ```bash
   # Test with probe
   python benchmarks/local_continuity.py \
       --method probe \
       --probe_checkpoint <path> \
       --input_size 4096 \
       --model_id <model> \
       --cache_dir <cache> \
       --n_samples 10
   
   # Test with verbal
   python benchmarks/local_continuity.py \
       --method verbal \
       --model_id <model> \
       --cache_dir <cache> \
       --n_samples 10
   ```

4. **Full Suite Test** (with dependencies):
   ```bash
   python benchmarks/run_all.py \
       --method probe \
       --probe_checkpoint <path> \
       --input_size 4096 \
       --model_id <model> \
       --cache_dir <cache> \
       --n_samples_local 10 \
       --n_samples_counterfactual 10
   ```

## 📝 Documentation Status

- [x] README.md - Quick start guide
- [x] SUMMARY.md - Comprehensive overview
- [x] STRUCTURE.md - File organization
- [x] BENCHMARK_METHODOLOGY.md - Detailed methodology
- [x] DATA_CONSTRUCTION.md - Data generation details
- [x] experiments/README.md - Experiments documentation

## 🚀 Deployment Steps

1. **Update all benchmark scripts** to use unified interface
2. **Generate missing data** (if needed)
3. **Test all benchmarks** with both methods
4. **Update validation script** to handle missing dependencies gracefully
5. **Create requirements.txt** (if not exists)
6. **Test import** of all modules
7. **Verify .gitignore** excludes results/data
8. **Commit and push** to GitHub

## 📦 Dependencies

Ensure `requirements.txt` includes:
- torch
- transformers
- datasets
- pandas
- numpy
- scipy (for some metrics)
- pydantic (for schemas)

## 🔍 Quick Validation

Run this to check basic structure:
```bash
# Check files exist
ls benchmarks/*.py benchmarks/utils/*.py

# Check data exists
ls benchmark_data/*.json

# Check documentation
ls benchmarks/*.md
```

## ⚠️ Known Issues

1. **Dependencies not installed in validation environment**: The validation script may fail on import checks if dependencies aren't installed. This is expected - the script should be run in the actual environment where benchmarks will run.

2. **TruthfulQA data optional**: The calibration benchmark can work without pre-generated TruthfulQA data, but it will be slower.

3. **Benchmark scripts need updating**: Most scripts still use the old probe-only interface. They need to be updated to support both methods.

## 🎯 Priority Actions

**High Priority** (before deployment):
1. Update all benchmark scripts to use unified interface
2. Test at least one benchmark with both methods
3. Generate TruthfulQA data (optional but recommended)

**Medium Priority**:
1. Fix validation script import checks
2. Add more comprehensive tests
3. Update any hardcoded paths

**Low Priority**:
1. Add CI/CD checks
2. Add more example benchmarks
3. Performance optimizations










