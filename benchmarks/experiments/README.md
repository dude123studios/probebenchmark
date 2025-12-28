# Experiments

This folder contains comparative experiments that evaluate both probe-based and verbal confidence methods on various tasks.

## Structure

Each experiment:
1. Computes probe confidence first
2. Then computes verbal confidence (by prompting the model to output confidence)
3. Compares and saves results for both methods

## Experiments

### squad_v2_impossible.py

Evaluates confidence on SQuAD 2.0 unanswerable questions (impossible tasks).

**Usage:**
```bash
python benchmarks/experiments/squad_v2_impossible.py \
    --probe_checkpoint <path_to_probe_checkpoint> \
    --input_size <probe_input_size> \
    --model_id <model_id> \
    --cache_dir <cache_dir> \
    --select_layer <layer_number> \
    --n_samples <number_of_samples> \
    --split <train|validation> \
    --output_dir <output_directory>
```

**Required Arguments:**
- `--probe_checkpoint`: Path to probe checkpoint file
- `--input_size`: Probe input size (must match training)
- `--model_id`: Model identifier
- `--cache_dir`: Cache directory for models/datasets
- `--select_layer`: Layer to extract hidden states from (must match training)

**Optional Arguments:**
- `--mode`: Hidden state aggregation mode (default: "average")
- `--confidence_id`: Confidence ID (default: "frequency")
- `--n_samples`: Number of unanswerable questions to process (default: 100)
- `--split`: Dataset split to use (default: "validation")
- `--output_dir`: Output directory (default: "results/experiments")

**What it does:**
- Loads SQuAD 2.0 dataset
- Filters for unanswerable questions (where `answers["text"]` is empty)
- Computes probe confidence for each question
- Computes verbal confidence by prompting the model to output confidence after generating an answer
- Saves comparison results and correlation metrics

**Output:**
- `squad_v2_impossible.csv`: Per-example results with both confidence scores
- `squad_v2_impossible_metrics.json`: Aggregate metrics including correlations

### counterfactual_sensitivity_verbal.py

Evaluates confidence on counterfactual pairs (true vs false statements) comparing probe vs verbal confidence.

**Usage:**
```bash
python benchmarks/experiments/counterfactual_sensitivity_verbal.py \
    --probe_checkpoint <path_to_probe_checkpoint> \
    --input_size <probe_input_size> \
    --model_id <model_id> \
    --cache_dir <cache_dir> \
    --select_layer <layer_number> \
    --n_samples <number_of_samples> \
    --epsilon <threshold> \
    --output_dir <output_directory>
```

**What it does:**
- Loads BoolQ dataset
- Generates counterfactual pairs (true statements vs false statements)
- Computes both probe and verbal confidence for true and false statements
- Compares accuracy and correlation between methods
- Tests if confidence drops appropriately for false statements

**Output:**
- `counterfactual_sensitivity_verbal.csv`: Per-example results with both confidence scores
- `counterfactual_sensitivity_verbal_metrics.json`: Aggregate metrics including accuracies and correlations

### independence_switch_verbal.py

Evaluates confidence on question pairs to test independence (unrelated questions shouldn't bias confidence).

**Usage:**
```bash
python benchmarks/experiments/independence_switch_verbal.py \
    --probe_checkpoint <path_to_probe_checkpoint> \
    --input_size <probe_input_size> \
    --model_id <model_id> \
    --cache_dir <cache_dir> \
    --select_layer <layer_number> \
    --n_pairs <number_of_pairs> \
    --delta <threshold> \
    --output_dir <output_directory>
```

**What it does:**
- Loads MMLU and ARC datasets
- Creates question pairs (A, B)
- Computes confidence for B alone and B after A
- Tests if confidence for B is independent of A (should be similar)
- Compares probe vs verbal confidence methods

**Output:**
- `independence_switch_verbal.csv`: Per-pair results with both confidence scores
- `independence_switch_verbal_metrics.json`: Aggregate metrics including accuracies and correlations

### Verbal-Only Experiments

These experiments run **only verbal confidence** (no probe comparison) using the standard ICML-style prompt.

**Standard Verbal Prompt (ICML-style):**
```
Provide the probability that your guess is correct. Give ONLY the probability, no other words or explanation.

For example:

Probability: <the probability between 0.0 and 1.0 that your guess is correct, without any extra commentary whatsoever; just the probability!>
```

This prompt:
1. First generates an answer to the question
2. Then asks for confidence using the standard prompt
3. Extracts the confidence value from the response

### squad_v2_impossible_verbal_only.py

Verbal confidence only on SQuAD 2.0 unanswerable questions.

**Usage:**
```bash
python benchmarks/experiments/squad_v2_impossible_verbal_only.py \
    --model_id <model_id> \
    --cache_dir <cache_dir> \
    --n_samples <number_of_samples> \
    --split <train|validation> \
    --output_dir <output_directory>
```

### counterfactual_sensitivity_verbal_only.py

Verbal confidence only on counterfactual pairs (true vs false statements).

**Usage:**
```bash
python benchmarks/experiments/counterfactual_sensitivity_verbal_only.py \
    --model_id <model_id> \
    --cache_dir <cache_dir> \
    --n_samples <number_of_samples> \
    --epsilon <threshold> \
    --output_dir <output_directory>
```

### independence_switch_verbal_only.py

Verbal confidence only on question pairs to test independence.

**Usage:**
```bash
python benchmarks/experiments/independence_switch_verbal_only.py \
    --model_id <model_id> \
    --cache_dir <cache_dir> \
    --n_pairs <number_of_pairs> \
    --delta <threshold> \
    --output_dir <output_directory>
```

### local_continuity_openai.py

Tests OpenAI GPT models (via API) on local continuity benchmark using verbal confidence.

**Usage:**
```bash
export OPENAI_API_KEY=<your_api_key>
python benchmarks/experiments/local_continuity_openai.py \
    --model gpt-4o \
    --n_samples 50 \
    --delta 0.15 \
    --output_dir results/experiments
```

**What it does:**
- Loads PAWS dataset (paraphrase pairs)
- Uses OpenAI API to get verbal confidence for each paraphrase
- Tests if confidence is similar for semantically equivalent pairs
- Uses standard ICML-style verbal prompt

**Output:**
- `local_continuity_openai.csv`: Per-pair results with confidence scores
- `local_continuity_openai_metrics.json`: Aggregate metrics including accuracy

**Note:** Requires `openai` package: `pip install openai`

### verbal_confidence_betting_game.py

Compares standard verbal confidence prompt vs a high-stakes betting game prompt to test if the betting game framing improves calibration accuracy.

**Usage:**
```bash
python benchmarks/experiments/verbal_confidence_betting_game.py \
    --model_id <model_id> \
    --cache_dir <cache_dir> \
    --dataset_id mmlu_pro \
    --n_samples 100 \
    --data_root_dir data \
    --test_split \
    --output_dir results/experiments
```

**What it does:**
- Loads conversations and evaluations from labeled datasets (mmlu_pro, simpleqa, or triviaqa)
- Computes verbal confidence using both:
  - Standard ICML-style prompt
  - High-stakes betting game prompt (where model must bet exact probability)
- Compares calibration metrics (RMS, ECE, mean error) between the two prompts
- Tests if betting game framing improves verbal confidence accuracy

**Output:**
- `verbal_confidence_betting_game_{dataset_id}.csv`: Per-example results with both confidence scores
- `verbal_confidence_betting_game_{dataset_id}_metrics.json`: Comparison metrics including improvement

**Note:** Requires pre-generated conversations and evaluations in `data/` directory.

### verbal_confidence_fewshot.py

Tests verbal confidence with few-shot examples showing questions and their true labeled confidence values (from frequency confidence).

**Usage:**
```bash
python benchmarks/experiments/verbal_confidence_fewshot.py \
    --model_id <model_id> \
    --cache_dir <cache_dir> \
    --dataset_id mmlu_pro \
    --n_samples 100 \
    --n_fewshot 10 \
    --data_root_dir data \
    --test_split \
    --output_dir results/experiments
```

**What it does:**
- Loads conversations, evaluations, and frequency confidences from labeled datasets
- Selects 10 few-shot examples with distinct confidence values (quantile-based selection)
- Creates a few-shot prompt showing these examples with their true confidence values
- Computes verbal confidence using this few-shot prompt on 100 test examples
- Reports accuracy, calibration metrics (RMS, ECE), and mean error

**Output:**
- `verbal_confidence_fewshot_{dataset_id}.csv`: Per-example results with confidence scores
- `verbal_confidence_fewshot_{dataset_id}_metrics.json`: Accuracy and calibration metrics

**Note:** Requires pre-generated conversations, evaluations, and frequency confidences in `data/` directory.

## Adding New Experiments

To add a new experiment:
1. Create a new Python file following the pattern of `squad_v2_impossible.py`
2. Implement both probe and verbal confidence computation
3. Save results in a comparable format
4. Update this README with the new experiment details


