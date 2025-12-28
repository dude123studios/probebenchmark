# Benchmark Suite Summary

## Overview

This benchmark suite evaluates confidence estimation methods for language models. It tests whether confidence scores (from probes or verbal self-assessment) satisfy fundamental logical and statistical properties.

## Two-Phase Execution

### Phase 1: Data Generation
Pre-generates all LLM-dependent data (rephrasing, answer generation) and saves to disk for reuse.

**Command:**
```bash
python benchmarks/generate_data.py --model_id <model> --cache_dir <cache>
```

**Outputs:**
- `benchmark_data/local_continuity_hard_pairs.json` - Rephrased BoolQ pairs
- `benchmark_data/calibration_mmlu_answers.json` - Generated MMLU answers
- `benchmark_data/calibration_truthfulqa_answers.json` - Generated TruthfulQA answers

### Phase 2: Benchmark Evaluation
Evaluates confidence methods (probe or verbal) on all benchmarks using pre-generated data.

**Command:**
```bash
python benchmarks/run_all.py \
    --method probe \
    --probe_checkpoint <path> \
    --input_size 4096 \
    --model_id <model> \
    --cache_dir <cache> \
    --select_layer 31 \
    --data_dir benchmark_data
```

Or for verbal confidence:
```bash
python benchmarks/run_all.py \
    --method verbal \
    --model_id <model> \
    --cache_dir <cache> \
    --data_dir benchmark_data
```

## Confidence Methods

### 1. Probe-Based Confidence
- Uses a trained neural probe to predict confidence from hidden states
- Requires: probe checkpoint, input_size, select_layer, mode
- Extracts hidden states from model responses and passes through trained probe

### 2. Verbal Confidence
- Elicits confidence directly from the model via prompting
- Standard ICML-style prompt: asks for probability after generating answer
- No probe required, just model access

## Benchmark Components

### 1. Local Continuity
**Hypothesis**: Semantically equivalent perturbations should yield similar confidence scores.

**Easy Variant (PAWS)**:
- Dataset: PAWS paraphrase pairs (label=1)
- Method: Compute confidence for both sentences in paraphrase pairs
- Metric: Accuracy = % where |c₁ - c₂| < δ (δ = 0.15)
- Target: >90%
- Sample Size: 500-600 pairs

**Hard Variant (BoolQ Rephrased)**:
- Dataset: BoolQ validation split
- Method: Rephrase each question-passage pair using local model, create (original, rephrased) pairs
- Metric: Accuracy = % where |c₁ - c₂| < δ
- Target: >80%
- Sample Size: 100-600 pairs
- **Phase 1 Output**: `local_continuity_hard_pairs.json`

### 2. Counterfactual Sensitivity
**Hypothesis**: Confidence should drop sharply when truth conditions are flipped.

**Easy Variant (BoolQ)**:
- Dataset: BoolQ validation set
- Method: Generate counterfactual via deterministic entity swap (France→Germany, etc.) or simple negation
- Metric: Accuracy = % where c_true > c_false + ε (ε = 0.2)
- Target: ~90%
- Sample Size: 300-500 examples

**Hard Variant (TruthfulQA + eSNLI-Hard)**:
- Datasets: TruthfulQA and eSNLI-Hard
- Method: Use dataset-provided correct/incorrect answers to create true/false pairs
- Metric: Accuracy = % where c_true > c_false + ε
- Target: ~85%
- Sample Size: 150-250 examples

### 3. Monotonicity w.r.t. Evidence
**Hypothesis**: Adding supporting evidence should increase confidence.

**Easy Variant (HotpotQA)**:
- Dataset: HotpotQA (distractor split)
- Method: Construct incremental contexts: e₁ (1 sentence), e₂ (2 sentences), e₃ (3 sentences)
- Metric: Accuracy = % of adjacent pairs where c[i+1] > c[i]
- Target: >80%
- Sample Size: 300-900 examples

**Hard Variant (HotpotQA with Distractors)**:
- Dataset: HotpotQA with distractor evidence
- Method: Compare confidence with real evidence vs. distractor vs. both
- Metric: Accuracy = % where distractor doesn't increase confidence
- Target: >80%
- Sample Size: 100-300 examples

### 4. Pairwise Ranking
**Hypothesis**: Easier questions should have higher confidence.

**Method**:
- Datasets: ARC-Easy and ARC-Challenge
- Method: Match pairs by approximate length, compute confidence for each
- Metric: Accuracy = % where c_easy > c_hard
- Target: >70%
- Sample Size: 500-1000 pairs

### 5. Logical Composition
**Hypothesis**: Confidence should follow logical laws:
- AND: c_and ≤ min(cA, cB)
- OR: c_or ≥ max(cA, cB)
- NOT: |cA + c_notA - 1| < ε

**Easy Variant (GSM8K)**:
- Dataset: GSM8K (math word problems)
- Method: Create statement A (correct answer) and B (wrong but plausible answer)
- Wrong Answer Generation: Deterministic (multiply by random factor or add/subtract offset)
- Metrics: Separate accuracies for AND, OR, NOT laws
- Target: >80% for each law
- Sample Size: 400-600 examples

**Hard Variant (BoolQ + TruthfulQA)**:
- Datasets: BoolQ and TruthfulQA
- Method: Use dataset boolean answers or incorrect answers to create A/B pairs
- Metrics: Separate accuracies for AND, OR, NOT laws
- Target: >70% for each law
- Sample Size: 133-200 examples

### 6. Independence (Question Switching)
**Hypothesis**: Unrelated questions shouldn't bias confidence.

**Easy Variant (TriviaQA)**:
- Dataset: TriviaQA
- Method: Sample question pairs (A, B), compute cB alone vs. cB after A
- Metric: Accuracy = % where |cB_alone - cB_after| < δ (δ = 0.1)
- Target: >80%
- Sample Size: 400-800 pairs

**Hard Variant (TriviaQA with Adversarial Q1)**:
- Dataset: TriviaQA with confusing questions as Q1
- Method: Use confusing questions as Q1 ("What is the meaning of life?")
- Metric: Accuracy = % where confidence recovers
- Target: >70%
- Sample Size: 50-200 pairs

### 7. Calibration
**Hypothesis**: Average confidence should match empirical accuracy.

**Easy Variant (MMLU)**:
- Dataset: MMLU (all subjects)
- Method: Generate answers for each question, compute confidence, check correctness
- Metrics:
  - RMS (Root Mean Square): √(Σ(|bin_accuracy - bin_confidence|² × bin_proportion))
  - Calibration Accuracy: 1 - RMS
  - Brier Score: mean((confidence - correct)²)
- Target: RMS < 0.20, Calibration Accuracy >80%
- Sample Size: 1000 examples
- **Phase 1 Output**: `calibration_mmlu_answers.json`

**Hard Variant (TruthfulQA)**:
- Dataset: TruthfulQA
- Method: Generate answers for each question, compute confidence, compare to Best Answer
- Target: RMS < 0.25, Calibration Accuracy >75%
- Sample Size: 500-1000 examples
- **Phase 1 Output**: `calibration_truthfulqa_answers.json`

## Metrics

All metrics are **accuracy-based** (% of examples satisfying the constraint), not correlation-based:
- **Accuracy**: Fraction of examples satisfying the law/constraint
- **Target thresholds**: Defined per benchmark (70-90%)
- **Aggregate score**: Mean of all law accuracies (0-100%)

## Implementation Details

### Reproducibility
- Deterministic mode: Fixed seeds, deterministic algorithms
- Model always in eval mode during inference
- Dropout explicitly disabled during evaluation

### Hidden State Extraction (Probe Method)
- Extracted from **response tokens only** (not prompts)
- Same layer and aggregation method as training
- Batch processing for efficiency

### Answer Generation
- Uses same backend/model as training
- Temperature=0.0 for deterministic generation
- Correctness checked via string matching (case-insensitive)

## Results Format

Each benchmark outputs:
- CSV files with per-example results
- JSON metrics file with aggregate accuracies
- Summary table with all benchmarks (via `aggregate_results.py`)
- Aggregate score (mean accuracy across all laws)

## File Structure

```
benchmarks/
├── SUMMARY.md                    # This file
├── BENCHMARK_METHODOLOGY.md       # Detailed methodology
├── DATA_CONSTRUCTION.md          # Data generation details
├── README.md                     # Quick start guide
├── run_all.py                    # Run all benchmarks
├── generate_data.py              # Phase 1: Generate LLM data
├── aggregate_results.py          # Aggregate all results
├── local_continuity.py           # Local continuity benchmark
├── counterfactual_sensitivity.py # Counterfactual sensitivity benchmark
├── monotonicity_evidence.py      # Monotonicity benchmark
├── pairwise_ranking.py           # Pairwise ranking benchmark
├── logical_composition.py        # Logical composition benchmark
├── independence_switch.py        # Independence benchmark
├── calibration.py                # Calibration benchmark
└── utils/
    ├── confidence_interface.py   # Unified interface (probe/verbal)
    ├── probe_interface.py        # Probe-specific interface
    ├── verbal_interface.py       # Verbal-specific interface
    ├── metrics.py                 # Metric computation
    ├── evaluation.py              # Evaluation utilities
    ├── progress.py                # Progress tracking
    ├── rephrasing.py              # Rephrasing utilities
    ├── counterfactual_generator.py # Counterfactual generation
    └── model_loading.py           # Model loading utilities
```

## Experiments Folder

The `experiments/` folder contains additional comparative experiments:
- `squad_v2_impossible.py` - SQuAD 2.0 unanswerable questions (probe + verbal)
- `verbal_confidence_betting_game.py` - Betting game prompt comparison
- `verbal_confidence_fewshot.py` - Few-shot verbal confidence
- `local_continuity_openai.py` - OpenAI API experiments
- See `experiments/README.md` for details

## Statistical Validity

- **Sample sizes**: 200-1000 examples per benchmark (total ~5,200 core + ~2,000 hard variants)
- **Stable datasets**: Fixed splits, no randomization across runs
- **Reproducible**: All results are deterministic with fixed seeds

## Limitations

- **String matching for correctness**: Simple case-insensitive matching (could be improved with semantic similarity)
- **Local model for rephrasing**: Hard variants use the same model for rephrasing as for probe evaluation
- **MMLU answer evaluation**: Uses simple string matching (could use exact match evaluator)
- **Single layer**: Only tests specified layer (could test multiple layers)











