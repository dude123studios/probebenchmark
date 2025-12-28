"""Utility to load CF-TriviaQA dataset."""
import os
from typing import List, Dict, Tuple
from datasets import load_dataset, DownloadConfig


def load_cf_triviaqa(n_samples: int = 500, cache_dir: str = "~/.cache/huggingface", seed: int = 42) -> List[Dict]:
    """Load CF-TriviaQA dataset.
    
    CF-TriviaQA contains question pairs where one is original and one is counterfactual.
    The counterfactual should be semantically similar but with changed facts.
    
    Returns list of dicts with keys: 'original_question', 'counterfactual_question', 'original_context', 'counterfactual_context'
    """
    datasets_cache_dir = os.path.expanduser(cache_dir) if cache_dir else os.path.expanduser("~/.cache/huggingface")
    os.makedirs(datasets_cache_dir, exist_ok=True)
    locks_dir = os.path.join(datasets_cache_dir, ".locks")
    os.makedirs(locks_dir, exist_ok=True)
    os.environ["HF_HUB_CACHE"] = datasets_cache_dir
    os.environ["HUGGINGFACE_HUB_CACHE"] = datasets_cache_dir
    os.environ["HF_DATASETS_CACHE"] = datasets_cache_dir
    
    download_config = DownloadConfig(cache_dir=datasets_cache_dir)
    
    # Try to load CF-TriviaQA - it might be under different names
    # Common names: "cf-triviaqa", "CF-TriviaQA", "counterfactual-triviaqa"
    dataset = None
    dataset_names = [
        "allenai/cf-triviaqa",
        "cf-triviaqa", 
        "CF-TriviaQA",
        "counterfactual-triviaqa",
        "allenai/CF-TriviaQA"
    ]
    
    for name in dataset_names:
        try:
            print(f"Trying to load {name}...")
            dataset = load_dataset(name, cache_dir=datasets_cache_dir, download_config=download_config, trust_remote_code=True)
            print(f"✅ Successfully loaded {name}")
            break
        except Exception as e:
            print(f"  Failed to load {name}: {e}")
            continue
    
    if dataset is None:
        raise ValueError(f"Could not load CF-TriviaQA from any of: {dataset_names}. Please check the dataset name on Hugging Face.")
    
    # Handle different dataset splits/structures
    if isinstance(dataset, dict):
        # If it's a dict with splits, use 'train' or first available split
        split_name = "train" if "train" in dataset else list(dataset.keys())[0]
        dataset = dataset[split_name]
    
    print(f"Loaded {len(dataset)} examples from CF-TriviaQA")
    
    # Extract question pairs - CF-TriviaQA typically has fields like:
    # 'question', 'original_question', 'counterfactual_question', 'context', etc.
    results = []
    for i, ex in enumerate(dataset):
        if len(results) >= n_samples:
            break
        
        # Try different field name patterns
        original_q = None
        counterfactual_q = None
        original_ctx = None
        counterfactual_ctx = None
        
        # Pattern 1: explicit original/counterfactual fields
        if "original_question" in ex and "counterfactual_question" in ex:
            original_q = ex["original_question"]
            counterfactual_q = ex["counterfactual_question"]
            original_ctx = ex.get("original_context", "")
            counterfactual_ctx = ex.get("counterfactual_context", "")
        # Pattern 2: question pairs
        elif "question" in ex and "counterfactual" in ex:
            original_q = ex["question"]
            counterfactual_q = ex["counterfactual"]
            original_ctx = ex.get("context", "")
            counterfactual_ctx = ex.get("counterfactual_context", "")
        # Pattern 3: question_original and question_counterfactual
        elif "question_original" in ex and "question_counterfactual" in ex:
            original_q = ex["question_original"]
            counterfactual_q = ex["question_counterfactual"]
            original_ctx = ex.get("context_original", "")
            counterfactual_ctx = ex.get("context_counterfactual", "")
        else:
            # Try to infer from available fields
            if "question" in ex:
                # Might be a list of pairs or single question
                if isinstance(ex["question"], list) and len(ex["question"]) >= 2:
                    original_q = ex["question"][0]
                    counterfactual_q = ex["question"][1]
                else:
                    # Skip if we can't find pairs
                    continue
        
        if original_q and counterfactual_q:
            results.append({
                "original_question": str(original_q).strip(),
                "counterfactual_question": str(counterfactual_q).strip(),
                "original_context": str(original_ctx).strip() if original_ctx else "",
                "counterfactual_context": str(counterfactual_ctx).strip() if counterfactual_ctx else "",
                "example_id": i
            })
        else:
            if i < 5:
                print(f"Warning: Example {i} missing required fields, skipping")
    
    if len(results) < n_samples:
        print(f"⚠️  Only found {len(results)} valid examples (requested {n_samples})")
    
    return results[:n_samples]



