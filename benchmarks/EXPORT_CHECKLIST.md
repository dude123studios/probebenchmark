# Export to GitHub Checklist

This checklist ensures the benchmarks folder is ready for GitHub export.

## ✅ Pre-Export Verification

### 1. Code Structure
- [x] All benchmark scripts exist
- [x] Unified confidence interface (`utils/confidence_interface.py`)
- [x] Utility functions in `utils/` folder
- [x] Example benchmark (`EXAMPLE_BENCHMARK.py`)
- [x] Main entry point (`run_all.py`)
- [x] Data generation script (`generate_data.py`)
- [x] Validation script (`validate_setup.py`)

### 2. Documentation
- [x] `README.md` - Quick start guide
- [x] `QUICKSTART.md` - Step-by-step guide
- [x] `SUMMARY.md` - Comprehensive overview
- [x] `STRUCTURE.md` - File organization
- [x] `BENCHMARK_METHODOLOGY.md` - Methodology details
- [x] `DATA_CONSTRUCTION.md` - Data generation details
- [x] `experiments/README.md` - Additional experiments
- [x] `.gitignore` - Excludes results and data

### 3. Dependencies
- [x] Requirements documented in README
- [x] Core dependencies: torch, transformers, datasets, pandas, numpy, scipy, matplotlib
- [ ] **Note**: Some dependencies may need to be added to root `requirements.txt` if not present

### 4. Configuration
- [x] No hardcoded absolute paths
- [x] All paths configurable via command-line arguments
- [x] Cache directory configurable
- [x] Output directory configurable

### 5. Data Files
- [x] `.gitignore` excludes `benchmark_data/` (data is generated, not committed)
- [x] Data generation script documented
- [x] Phase 1/Phase 2 workflow clear

### 6. Results
- [x] `.gitignore` excludes `results/` directory
- [x] Results structure documented
- [x] Visualization scripts included

## 📋 What Users Need

### Required
1. **Python 3.8+**
2. **Dependencies**: `torch`, `transformers`, `datasets`, `pandas`, `numpy`, `scipy`, `matplotlib`
3. **Model access**: Hugging Face model (or API key for OpenAI experiments)
4. **Probe checkpoint** (if using probe method): Trained `.pt` file

### Optional
- GPU (recommended for faster execution)
- Pre-generated data (can be generated on first run)

## 🚀 Quick Export Steps

1. **Verify all files are present**:
   ```bash
   ls benchmarks/*.py benchmarks/*.md benchmarks/utils/*.py
   ```

2. **Check .gitignore**:
   ```bash
   cat benchmarks/.gitignore
   ```
   Should exclude: `results/`, `benchmark_data/`, `*.csv`, `*.json`, `*.pt`, `*.pth`

3. **Test validation script** (optional):
   ```bash
   python benchmarks/validate_setup.py
   ```

4. **Commit to Git**:
   ```bash
   git add benchmarks/
   git commit -m "Add comprehensive confidence estimation benchmark suite"
   git push
   ```

## ⚠️ Known Limitations

1. **Individual benchmark scripts**: Some scripts still use the old probe interface directly. They work for probe method but may need updates for full verbal support. The `run_all.py` script handles this correctly.

2. **Dependencies**: Users may need to install `datasets` and `pandas` separately if not in root `requirements.txt`:
   ```bash
   pip install datasets pandas
   ```

3. **Data generation**: First-time users need to run `generate_data.py` before running benchmarks.

## 📝 Post-Export Recommendations

1. **Add to root README**: Link to `benchmarks/README.md`
2. **Update root requirements.txt**: Ensure `datasets` and `pandas` are listed
3. **Test on clean environment**: Verify someone can clone and run from scratch
4. **Add CI/CD** (optional): Automated testing of benchmark scripts

## ✅ Ready to Export

The benchmarks folder is **ready for GitHub export**. Users can:
- Clone the repository
- Install dependencies
- Run `generate_data.py` (Phase 1)
- Run `run_all.py` with their probe checkpoint (Phase 2)
- View results and visualizations

All code is self-contained, well-documented, and uses configurable paths (no hardcoded dependencies).







