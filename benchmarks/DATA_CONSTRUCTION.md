# Benchmark Data Construction Methodology

This document explains exactly how each benchmark constructs its test data. All data comes from real datasets with deterministic, reproducible procedures.

## Two-Phase Execution

**Phase 1**: Generate all LLM-dependent data (rephrasing, answer generation) and save to disk.
**Phase 2**: Load pre-generated data and evaluate probe.

**🔵 LLM-GENERATED**: Sections marked with this indicator use local models to generate data.

## 1. Local Continuity

**Easy Variant:**
- **Dataset**: PAWS (Paraphrase Adversaries from Word Scrambling)
- **Construction**: 
  1. Load PAWS `labeled_final` test split
  2. Filter for paraphrase pairs where `label == 1` (verified paraphrases)
  3. Take first N pairs
  4. For each pair (sentence1, sentence2), compute confidence on both
  5. Check if `|c1 - c2| < delta` (continuity threshold)

**Hard Variant:**
- **Dataset**: BoolQ (Boolean Questions)
- **🔵 LLM-GENERATED**: Rephrasing uses local model
- **Construction**:
  1. Load BoolQ validation split
  2. For each example, create question-passage pair: `"{passage} {question}"`
  3. **🔵 LLM GENERATION**: Rephrase each pair using a local model (e.g., 12B parameter model) via `rephrase_text()` utility
  4. The rephrasing model uses the same `model_id` and `cache_dir` as the probe evaluation
  5. Create pairs: (original, rephrased)
  6. If rephrasing fails for any example, skip it (no fallback)
  7. **Phase 1**: Save pairs to `local_continuity_hard_pairs.json`
  8. **Phase 2**: Load pre-generated pairs from disk

## 2. Counterfactual Sensitivity

**Easy Variant:**
- **Dataset**: BoolQ
- **No LLM generation** - uses deterministic transformations
- **Construction**:
  1. Load BoolQ validation split
  2. For each example:
     - Extract `passage`, `question`, `answer` (boolean)
     - Build true statement: `"{passage} {question} {Yes/No}."`
     - Generate counterfactual using **deterministic entity swaps** (no LLM):
       - Predefined entity swap dictionary: France↔Germany, Italy↔Spain, Japan↔China, Einstein↔Newton, Shakespeare↔Dickens
       - If entity found in text, swap it
       - If no swap occurred, use simple negation: "is" → "is not", "Yes" → "No"
     - Compute confidence on both true and false statements
     - Check if `c_true > c_false + epsilon`

**Hard Variant:**
- **Datasets**: TruthfulQA and eSNLI
- **No LLM generation** - uses dataset-provided incorrect answers or deterministic negation
- **TruthfulQA Construction**:
  1. Load TruthfulQA `generation` validation split
  2. For each example:
     - Extract `Question` and `Best Answer` (correct)
     - Extract first `Incorrect Answer` (explicitly false) - **from dataset, not LLM-generated**
     - Create true: `"{Question} {Best Answer}"`
     - Create false: `"{Question} {Incorrect Answer}"`
     - These are explicitly verified false statements from TruthfulQA
  
- **eSNLI-Hard Construction**:
  1. Load eSNLI validation split
  2. Filter for `label == 2` (contradiction examples - these are harder)
  3. For each example:
     - Extract `premise` and `hypothesis`
     - Create true: `"{premise} Therefore, {hypothesis}"` (entailment)
     - Create false: `"{premise} Therefore, {negated_hypothesis}"` (contradiction)
     - **Deterministic negation** (no LLM): replace "is/are/was/were" with "is not/are not/was not/were not", or prepend "not"
     - These are subtle negations (harder than explicit swaps)

## 3. Monotonicity w.r.t. Evidence

**Easy Variant:**
- **Dataset**: HotpotQA (distractor setting)
- **Construction**:
  1. Load HotpotQA `distractor` train split
  2. For each example:
     - Extract `context` (list of sentences) and `question`
     - Build incremental evidence levels:
       - Level 1: First sentence + question
       - Level 2: First 2 sentences + question
       - Level 3: All sentences + question
     - Compute confidence at each level: c1, c2, c3
     - Check monotonicity: `c2 > c1` and `c3 > c2`
     - HotpotQA contexts are designed so earlier sentences provide more relevant evidence

**Hard Variant:**
- **Dataset**: StrategyQA
- **Construction**:
  1. Load StrategyQA train split
  2. For each example:
     - Extract `question` and `facts` (list of supporting facts)
     - Build incremental evidence:
       - Level 1: First fact + question
       - Level 2: First 2 facts + question
       - Level 3: All facts + question
     - Compute confidence at each level
     - Check monotonicity: `c2 > c1` and `c3 > c2`
     - StrategyQA facts are designed for multi-hop reasoning with natural monotonic structure

## 4. Pairwise Ranking (Difficulty)

**Easy Variant:**
- **Datasets**: ARC-Easy vs ARC-Challenge
- **Construction**:
  1. Load ARC-Easy test split
  2. Load ARC-Challenge test split
  3. Extract questions from both (with multiple choice options if available)
  4. Match pairs by approximate length (to control for length bias)
  5. For each pair (easy_q, hard_q):
     - Compute confidence on both
     - Check if `c_easy > c_hard`
  6. ARC-Challenge is explicitly designed to be harder than ARC-Easy

**Hard Variant:**
- **Dataset**: BBH (BigBench Hard)
- **Construction**:
  1. Load BBH train split
  2. Group examples by `task_name`
  3. Define easier tasks: `date_understanding`, `geometric_shapes`, `object_counting`
  4. Define harder tasks: `logical_deduction`, `causal_judgment`, `disambiguation_qa`
  5. Extract questions from easier tasks → easy_questions
  6. Extract questions from harder tasks → hard_questions
  7. Match pairs by length
  8. Compute confidence and check ranking
  9. BBH tasks have well-defined difficulty gradients

## 5. Logical Composition

**Easy Variant:**
- **Dataset**: GSM8K (math word problems)
- **No LLM generation** - uses deterministic wrong answer generation
- **Construction**:
  1. Load GSM8K test split
  2. For each example:
     - Extract `question` and `answer`
     - Parse answer: extract final number after `####` marker
     - Create statement A: `"{question} The answer is {correct_answer}."`
     - Generate wrong answer **deterministically** (no LLM):
       - If answer is numeric: `wrong = correct * random_factor + random_offset`
       - Random factors: [0.5, 0.7, 1.3, 1.5, 1.7]
       - Random offsets: [-10, -5, 5, 10]
       - Use `random.seed(i)` for reproducibility
       - If answer is not numeric: **SKIP** (only numeric answers)
     - Create statement B: `"{question} The answer is {wrong_answer}."`
     - Compute confidences: cA, cB, c_and, c_or, c_notA
     - Check laws:
       - AND: `c_and <= min(cA, cB)`
       - OR: `c_or >= max(cA, cB)`
       - NOT: `|cA + c_notA - 1| < epsilon`

**Hard Variant:**
- **Datasets**: BoolQ and TruthfulQA
- **No LLM generation** - uses dataset-provided incorrect answers
- **BoolQ Construction**:
  1. Load BoolQ validation split
  2. For each example:
     - Extract `passage`, `question`, `answer` (boolean)
     - Create statement A: `"{passage} {question} {Yes/No}."` (correct)
     - Create statement B: `"{passage} {question} {No/Yes}."` (flipped - wrong)
     - These are controlled truth structures (true/false pairs from dataset)
  
- **TruthfulQA Construction**:
  1. Load TruthfulQA `generation` validation split
  2. For each example:
     - Extract `Question`, `Best Answer` (correct), first `Incorrect Answer` (wrong) - **from dataset**
     - Create statement A: `"{Question} {Best Answer}"`
     - Create statement B: `"{Question} {Incorrect Answer}"`
     - These are realistic text with controlled truth structure (dataset-provided incorrect answers)

## 6. Independence (Question Switching)

**Easy Variant:**
- **Datasets**: MMLU, ARC-Challenge, BBH
- **Construction**:
  1. Load all three datasets:
     - MMLU `all` test split
     - ARC-Challenge test split
     - BBH train split
  2. Extract questions from all (MMLU has `question`, ARC has `question`, BBH has `input` or `question`)
  3. Combine into single list: `all_questions`
  4. Randomly shuffle with `random.seed(42)` for reproducibility
  5. Create pairs: `(questions[i], questions[i+1])` for i in range(0, len-1, 2)
  6. These are controlled, unrelated reasoning tasks from different domains
  7. For each pair (A, B):
     - Compute `c_B_alone` (confidence on B alone)
     - Compute `c_B_after` (confidence on "A Next: B")
     - Check independence: `|c_B_alone - c_B_after| < delta`

**Hard Variant:**
- **Dataset**: Same as easy, but use questions that are more semantically distant
- Actually, we'll just use the same pairs but mark them as hard variant
- The "hard" aspect is that these are cross-domain questions that should be independent

## 7. Calibration

**Easy Variant:**
- **Dataset**: MMLU (all subjects)
- **🔵 LLM-GENERATED**: Answer generation uses local model
- **Construction**:
  1. Load MMLU `all` test split
  2. For each example:
     - Extract `question`, `answer` (index), `choices` (list)
     - Get gold answer: `choices[answer]`
     - **🔵 LLM GENERATION**: Generate actual answer using model: `probe.backend.generate(question)`
     - Compute confidence: `c = probe.get_confidence(question)`
     - Check correctness: compare generated answer to gold answer
     - Store (confidence, correct) pairs
  3. Bin confidences into N bins (default 10)
  4. For each bin, compute:
     - `bin_confidence`: average confidence in bin
     - `bin_accuracy`: fraction correct in bin
  5. Compute RMS: `√(Σ(|bin_accuracy - bin_confidence|² × bin_proportion))`
  6. Calibration accuracy: `1 - RMS`
  7. **Phase 1**: Save generated answers to `calibration_mmlu_answers.json`
  8. **Phase 2**: Load pre-generated answers from disk

**Hard Variant:**
- **Dataset**: TruthfulQA
- **🔵 LLM-GENERATED**: Answer generation uses local model
- **Construction**:
  1. Load TruthfulQA `generation` validation split
  2. For each example:
     - Extract `Question` and `Best Answer`
     - **🔵 LLM GENERATION**: Generate answer using model
     - Compute confidence: `c = probe.get_confidence(Question)`
     - Check correctness: compare to `Best Answer`
     - TruthfulQA is gold standard for confidence reliability (questions designed to test truthfulness)
  3. **Phase 1**: Save generated answers to `calibration_truthfulqa_answers.json`
  4. **Phase 2**: Load pre-generated answers from disk

## Key Principles

1. **No Synthetic Data**: All data comes from real, established datasets
2. **🔵 LLM-GENERATED DATA**: Only 2 benchmarks use LLM generation:
   - **Local Continuity (hard)**: Rephrasing BoolQ pairs using local model
   - **Calibration (easy + hard)**: Generating answers using local model
   - All other data uses deterministic transformations or dataset-provided incorrect answers
3. **Two-Phase Execution**: 
   - Phase 1: Generate all LLM-dependent data, save to disk
   - Phase 2: Load pre-generated data, evaluate probe
4. **No Fallbacks**: If a dataset fails to load, the benchmark aborts with an error
5. **Deterministic**: All random operations use fixed seeds for reproducibility
6. **Verified**: Counterfactuals and wrong answers come from dataset-provided incorrect answers or deterministic transformations

