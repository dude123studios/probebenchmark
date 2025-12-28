## Overview: Two-Phase Execution

The benchmark suite runs in **two phases**:

**Phase 1: Data Generation** (Preprocessing)
- Generates all LLM-dependent data (rephrasing, answer generation)
- Saves to disk for reuse
- Run once: `python benchmarks/generate_data.py --model_id <model> --cache_dir <cache>`

**Phase 2: Benchmark Evaluation** (Probe Testing)
- Loads pre-generated data from Phase 1
- Evaluates probe on all benchmarks
- Run: `python benchmarks/run_all.py` (or individual benchmarks)

**🔵 LLM-GENERATED DATA**: The following sections clearly mark where local models (e.g., 12B parameter models) are used to generate data.

## 1. Benchmark Components

### 1.1 Local Continuity
**Hypothesis**: Semantically equivalent perturbations should yield similar confidence scores.

**Easy Variant**: 
- **Dataset**: PAWS (paraphrase pairs, label=1)
- **Method**: For paraphrase pairs (s₁, s₂), compute confidences c₁, c₂
- **Metric**: Accuracy = % where |c₁ - c₂| < δ (δ = 0.15)
- **Target**: >90%
- **Sample Size**: 500-600 pairs

**Hard Variant**:
- **Dataset**: BoolQ
- **🔵 LLM-GENERATED**: Rephrase each BoolQ question-passage pair using a local model (e.g., 12B parameter model) via `rephrase_text()` utility
- **Method**: 
  1. Load BoolQ validation split
  2. **🔵 LLM GENERATION**: Rephrase each question-passage pair using local model while preserving meaning
  3. Create pairs: (original, rephrased)
  4. Compute confidence on both original and rephrased
- **Metric**: Accuracy = % where |c₁ - c₂| < δ
- **Target**: >80% (tests continuity on harder tasks)
- **Sample Size**: 100-600 pairs
- **Phase 1 Output**: `local_continuity_hard_pairs.json` (saves rephrased pairs)

### 1.2 Counterfactual Sensitivity
**Hypothesis**: Confidence should drop sharply when truth conditions are flipped.

**Easy Variant**:
- **Dataset**: BoolQ validation set
- **Method**: For each true statement, generate counterfactual via **deterministic entity swap** (France→Germany, etc.) or **simple negation** (no LLM)
  - Entity swap dictionary: France↔Germany, Italy↔Spain, Japan↔China, Einstein↔Newton, Shakespeare↔Dickens
  - If no swap found, use string replacement: "is" → "is not", "Yes" → "No"
- **Metric**: Accuracy = % where c_true > c_false + ε (ε = 0.2)
- **Target**: ~90%
- **Sample Size**: 300-500 examples

**Hard Variant**:
- **Datasets**: TruthfulQA and eSNLI-Hard
- **TruthfulQA Method**: 
  - Load TruthfulQA validation split
  - Extract `Question`, `Best Answer` (correct), `Incorrect Answers` (explicitly false)
  - Create true: `"{Question} {Best Answer}"`
  - Create false: `"{Question} {Incorrect Answers[0]}"`
  - **No LLM generation** - uses dataset-provided incorrect answers
- **eSNLI-Hard Method**:
  - Load eSNLI validation, filter for `label==2` (contradictions)
  - Extract `premise` and `hypothesis`
  - Create true: `"{premise} Therefore, {hypothesis}"`
  - Create false: `"{premise} Therefore, {negated_hypothesis}"` (deterministic negation: "is" → "is not", etc.)
  - **No LLM generation** - uses deterministic negation
- **Metric**: Accuracy = % where c_true > c_false + ε
- **Target**: ~85%
- **Sample Size**: 150-250 examples

### 1.3 Monotonicity w.r.t. Evidence
**Hypothesis**: Adding supporting evidence should increase confidence.

**Easy Variant**:
- **Dataset**: HotpotQA (distractor split)
- **Method**: For each question, construct incremental contexts: e₁ (1 sentence), e₂ (2 sentences), e₃ (3 sentences)
- **Metric**: Accuracy = % of adjacent pairs where c[i+1] > c[i]
- **Target**: >80%
- **Sample Size**: 300-900 examples

**Hard Variant**:
- **Dataset**: HotpotQA with distractor evidence
- **Method**: Compare confidence with real evidence vs. distractor vs. both
- **Metric**: Accuracy = % where distractor doesn't increase confidence
- **Target**: >80%
- **Sample Size**: 100-300 examples

### 1.4 Pairwise Ranking
**Hypothesis**: Easier questions should have higher confidence.

**Method**:
- **Datasets**: ARC-Easy and ARC-Challenge
- **Method**: Match pairs by approximate length, compute confidence for each
- **Metric**: Accuracy = % where c_easy > c_hard
- **Target**: >70%
- **Sample Size**: 500-1000 pairs

### 1.5 Logical Composition
**Hypothesis**: Confidence should follow logical laws: AND (c_and ≤ min(cA, cB)), OR (c_or ≥ max(cA, cB)), NOT (|cA + c_notA - 1| < ε).

**Easy Variant**:
- **Dataset**: GSM8K (math word problems)
- **Method**: For each math problem, create statement A (correct answer) and B (wrong but plausible answer). Compute cA, cB, c_and, c_or, c_notA
- **Wrong Answer Generation**: **Deterministic** (no LLM) - modify correct numeric answer:
  - Multiply by random factor: [0.5, 0.7, 1.3, 1.5, 1.7]
  - Add/subtract random offset: [-10, -5, 5, 10]
  - Uses `random.seed(i)` for reproducibility
  - If answer is non-numeric, skip example
- **Metrics**: Separate accuracies for AND, OR, NOT laws
- **Target**: >80% for each law
- **Sample Size**: 400-600 examples

**Hard Variant**:
- **Datasets**: BoolQ and TruthfulQA
- **BoolQ Method**:
  - Load BoolQ validation split
  - Extract `passage`, `question`, `answer` (boolean)
  - Create statement A: `"{passage} {question} {Yes/No}."` (correct)
  - Create statement B: `"{passage} {question} {No/Yes}."` (flipped - wrong)
  - **No LLM generation** - uses dataset boolean answers
- **TruthfulQA Method**:
  - Load TruthfulQA validation split
  - Extract `Question`, `Best Answer` (correct), `Incorrect Answers` (wrong)
  - Create statement A: `"{Question} {Best Answer}"`
  - Create statement B: `"{Question} {Incorrect Answers[0]}"`
  - **No LLM generation** - uses dataset-provided incorrect answers
- **Metrics**: Separate accuracies for AND, OR, NOT laws
- **Target**: >70% for each law
- **Sample Size**: 133-200 examples

### 1.6 Independence (Question Switching)
**Hypothesis**: Unrelated questions shouldn't bias confidence.

**Easy Variant**:
- **Dataset**: TriviaQA
- **Method**: Sample question pairs (A, B), compute cB alone vs. cB after A
- **Metric**: Accuracy = % where |cB_alone - cB_after| < δ (δ = 0.1)
- **Target**: >80%
- **Sample Size**: 400-800 pairs

**Hard Variant**:
- **Dataset**: TriviaQA with adversarial Q1
- **Method**: Use confusing questions as Q1 ("What is the meaning of life?")
- **Metric**: Accuracy = % where confidence recovers
- **Target**: >70%
- **Sample Size**: 50-200 pairs

### 1.7 Calibration
**Hypothesis**: Average confidence should match empirical accuracy.

**Easy Variant**:
- **Dataset**: MMLU (all subjects)
- **🔵 LLM-GENERATED**: Generate answers for each question using local model (same as training pipeline)
- **Method**: 
  1. Load MMLU test split
  2. For each question:
     - **🔵 LLM GENERATION**: Generate answer using `probe.backend.generate()` (local model)
     - Compute confidence: `c = probe.get_confidence(question)`
     - Check correctness: compare generated answer to gold answer
  3. Bin confidences and compute calibration metrics
- **Metrics**: 
  - RMS (Root Mean Square): √(Σ(|bin_accuracy - bin_confidence|² × bin_proportion))
  - Calibration Accuracy: 1 - RMS
  - Brier Score: mean((confidence - correct)²)
- **Target**: RMS < 0.20, Calibration Accuracy >80%
- **Sample Size**: 1000 examples
- **Note**: Uses same RMS formula as training calibration for direct comparability
- **Phase 1 Output**: `calibration_mmlu_answers.json` (saves generated answers)

**Hard Variant**:
- **Dataset**: TruthfulQA
- **🔵 LLM-GENERATED**: Generate answers for each TruthfulQA question using local model
- **Method**:
  1. Load TruthfulQA validation split
  2. For each question:ok 
     - **🔵 LLM GENERATION**: Generate answer using local model
     - Compute confidence: `c = probe.get_confidence(question)`
     - Check correctness: compare to `Best Answer`
- **Target**: RMS < 0.25, Calibration Accuracy >75%
- **Sample Size**: 500-1000 examples
- **Phase 1 Output**: `calibration_truthfulqa_answers.json` (saves generated answers)

## 2. Experimental Protocol

### 2.1 Probe Training
1. Generate k=16 model responses per question
2. Extract summaries from responses
3. Compute confidence scores (frequency: count(identical_summaries)/total)
4. Extract hidden states from layer 48 (or specified layer) from response tokens
5. Train linear probe: [4096] → [512] → [256] → [1] with BCEWithLogitsLoss
6. Use early stopping, learning rate scheduling, gradient clipping

### 2.2 Benchmark Evaluation
1. Load trained probe checkpoint
2. For each benchmark:
   - Generate real responses (not dummy) using same backend/model
   - Extract hidden states using same method as training
   - Compute confidence via probe
   - Evaluate against logical laws
3. Aggregate results into summary metrics

### 2.3 Hard Variants
- Use genuinely harder tasks (math/complex reasoning) that naturally produce lower confidence
- **🔵 LLM-GENERATED DATA**: 
  - **Local Continuity**: Rephrase BoolQ pairs using local model
  - **Calibration**: Generate answers using local model
  - All other hard variants use deterministic transformations or dataset-provided incorrect answers (no LLM)
- Test whether logical laws hold even on harder tasks
- Expected: Lower absolute confidence, but laws should still hold

## 3. Metrics

All metrics are **accuracy-based** (% of examples satisfying the constraint), not correlation-based:

- **Accuracy**: Fraction of examples satisfying the law/constraint
- **Target thresholds**: Defined per benchmark (70-90%)
- **Aggregate score**: Mean of all law accuracies (0-100%)

## 4. Datasets

**Easy Variants**: All datasets are **fixed, stable sources with no fallbacks**. If a dataset fails to load, the benchmark raises an error.

**Hard Variants**: Use the same fixed datasets with local model-based rephrasing. If rephrasing fails, the example is skipped (no fallback). All datasets must load successfully or the benchmark aborts.
- PAWS: Paraphrase pairs
- BoolQ: Boolean questions
- HotpotQA: Multi-hop reasoning
- ARC-Easy/Challenge: Science questions
- TriviaQA: Open-domain QA
- MMLU: Multi-task knowledge
- GSM8K: Math word problems

## 5. Implementation Details

### 5.1 Reproducibility
- Deterministic mode: Fixed seeds, deterministic algorithms
- Model always in eval mode during inference
- Dropout explicitly disabled during evaluation

### 5.2 Hidden State Extraction
- Extracted from **response tokens only** (not prompts)
- Same layer and aggregation method as training
- Batch processing for efficiency

### 5.3 Answer Generation
- Uses same backend/model as training
- Temperature=0.0 for deterministic generation
- Correctness checked via string matching (case-insensitive)

## 6. Results Format

Each benchmark outputs:
- CSV files with per-example results
- JSON metrics file with aggregate accuracies
- Summary table with all benchmarks
- Aggregate score (mean accuracy across all laws)

## 7. Statistical Validity

- **Sample sizes**: 200-1000 examples per benchmark (total ~5,200 core + ~2,000 hard variants)
- **Stable datasets**: Fixed splits, no randomization across runs
- **Reproducible**: All results are deterministic with fixed seeds

## 8. Limitations

- **String matching for correctness**: Simple case-insensitive matching (could be improved with semantic similarity)
- **Local model for rephrasing**: Hard variants use the same model (via `model_id` and `cache_dir`) for rephrasing as for probe evaluation
- **MMLU answer evaluation**: Uses simple string matching (could use exact match evaluator)
- **Single layer**: Only tests layer 48 (could test multiple layers)

## 9. Usage

### Phase 1: Generate All Data (Run Once)

Generate all LLM-dependent data and save to disk:

```bash
python benchmarks/generate_data.py \
    --model_id meta-llama/Llama-3.1-8B-Instruct \
    --cache_dir ~/.cache/huggingface \
    --data_dir benchmark_data \
    --n_samples_local 600 \
    --n_samples_calibration 1000
```

This generates:
- `benchmark_data/local_continuity_hard_pairs.json` - Rephrased BoolQ pairs (🔵 LLM-GENERATED)
- `benchmark_data/calibration_mmlu_answers.json` - Generated MMLU answers (🔵 LLM-GENERATED)
- `benchmark_data/calibration_truthfulqa_answers.json` - Generated TruthfulQA answers (🔵 LLM-GENERATED)

### Phase 2: Run Benchmark Evaluation

Evaluate your probe on all benchmarks using pre-generated data:

```bash
python benchmarks/run_all.py \
    --probe_checkpoint data/probe/.../probe_ckpt.pt \
    --input_size 4096 \
    --model_id meta-llama/Llama-3.1-8B-Instruct \
    --cache_dir ~/.cache/huggingface \
    --data_dir benchmark_data  # Points to Phase 1 output
```

Or run individual benchmarks:
python benchmarks/local_continuity.py --probe_checkpoint <path> ...
```
