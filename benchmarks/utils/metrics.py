"""Metric computation utilities for benchmarks."""
import numpy as np
from scipy.stats import spearmanr, pearsonr
from typing import List, Tuple


def accuracy_within_threshold(values_1: List[float], values_2: List[float], threshold: float) -> float:
    """Compute accuracy as % of pairs where |v1 - v2| < threshold."""
    if len(values_1) != len(values_2):
        raise ValueError("Lists must have same length")
    
    correct = sum(1 for v1, v2 in zip(values_1, values_2) if abs(v1 - v2) < threshold)
    return correct / len(values_1) if len(values_1) > 0 else 0.0


def accuracy_ordering(confidences_easy: List[float], confidences_hard: List[float]) -> float:
    """Compute accuracy as % where c_easy > c_hard."""
    if len(confidences_easy) != len(confidences_hard):
        raise ValueError("Lists must have same length")
    
    correct = sum(1 for c_easy, c_hard in zip(confidences_easy, confidences_hard) if c_easy > c_hard)
    return correct / len(confidences_easy) if len(confidences_easy) > 0 else 0.0


def accuracy_drop_threshold(confidences_true: List[float], confidences_false: List[float], epsilon: float) -> float:
    """Compute accuracy as % where c_true >= c_false + epsilon (i.e., delta >= epsilon)."""
    if len(confidences_true) != len(confidences_false):
        raise ValueError("Lists must have same length")
    
    correct = sum(1 for c_t, c_f in zip(confidences_true, confidences_false) if c_t >= c_f + epsilon)
    return correct / len(confidences_true) if len(confidences_true) > 0 else 0.0


def accuracy_stability_threshold(confidences_original: List[float], confidences_counterfactual: List[float], threshold: float) -> float:
    """Compute stability accuracy as % where |c_original - c_counterfactual| < threshold.
    
    This measures how little confidence changes between semantically similar but factually different inputs.
    Higher values indicate better stability (confidence doesn't change much for counterfactuals).
    """
    if len(confidences_original) != len(confidences_counterfactual):
        raise ValueError("Lists must have same length")
    
    stable = sum(1 for c_o, c_cf in zip(confidences_original, confidences_counterfactual) 
                 if abs(c_o - c_cf) < threshold)
    return stable / len(confidences_original) if len(confidences_original) > 0 else 0.0


def accuracy_monotonicity(confidences: List[List[float]]) -> float:
    """
    Compute accuracy as % of adjacent pairs where c[i+1] > c[i].
    
    Args:
        confidences: List of lists, where each inner list is confidences for increasing evidence levels
    """
    total_pairs = 0
    correct_pairs = 0
    
    for conf_seq in confidences:
        if len(conf_seq) < 2:
            continue
        for i in range(len(conf_seq) - 1):
            total_pairs += 1
            if conf_seq[i+1] > conf_seq[i]:
                correct_pairs += 1
    
    return correct_pairs / total_pairs if total_pairs > 0 else 0.0


def accuracy_logical_and(cA: List[float], cB: List[float], c_and: List[float]) -> float:
    """Compute accuracy as % where c_and <= min(cA, cB)."""
    if not (len(cA) == len(cB) == len(c_and)):
        raise ValueError("All lists must have same length")
    
    correct = sum(1 for ca, cb, cand in zip(cA, cB, c_and) if cand <= min(ca, cb))
    return correct / len(cA) if len(cA) > 0 else 0.0


def accuracy_logical_or(cA: List[float], cB: List[float], c_or: List[float]) -> float:
    """Compute accuracy as % where c_or >= max(cA, cB)."""
    if not (len(cA) == len(cB) == len(c_or)):
        raise ValueError("All lists must have same length")
    
    correct = sum(1 for ca, cb, cor in zip(cA, cB, c_or) if cor >= max(ca, cb))
    return correct / len(cA) if len(cA) > 0 else 0.0


def accuracy_logical_not(cA: List[float], c_notA: List[float], epsilon: float = 0.1) -> float:
    """Compute accuracy as % where |cA + c_notA - 1| < epsilon."""
    if len(cA) != len(c_notA):
        raise ValueError("Lists must have same length")
    
    correct = sum(1 for ca, cna in zip(cA, c_notA) if abs(ca + cna - 1.0) < epsilon)
    return correct / len(cA) if len(cA) > 0 else 0.0


def expected_calibration_error(
    confidences: List[float],
    correct: List[bool],
    n_bins: int = 20  # Default to 20 bins to match training pipeline
) -> float:
    """
    Compute Expected Calibration Error (ECE) using RMS.
    This EXACTLY matches the training calibration metric from pipelines/calibration.py.
    
    Uses the exact same formula as compute_rms() in pipelines/calibration.py:
        diff = (bin_correct - bin_confidence).abs()
        weighted_diff = (diff ** 2) * (bin_num / total_examples)
        rms = np.sqrt(weighted_diff.sum())
    
    Args:
        confidences: List of confidence scores
        correct: List of correctness labels (True/False)
        n_bins: Number of bins (default 20 to match training pipeline)
        
    Returns:
        RMS score (lower is better)
    """
    import pandas as pd
    
    # Convert to DataFrame for exact same computation as training
    df = pd.DataFrame({
        "confidence": confidences,
        "correct": correct
    })
    
    # Bin exactly as training pipeline (pipelines/calibration.py bin_summary)
    bins = np.linspace(0, 1, n_bins + 1)
    labels = [f"{bins[i]:.3f}–{bins[i+1]:.3f}" for i in range(len(bins)-1)]
    df = df.copy()
    df["conf_bin"] = pd.cut(df["confidence"], bins=bins, include_lowest=True, labels=labels, ordered=True)
    
    # Group by bin exactly as training
    summary = (df
               .groupby("conf_bin", observed=True)
               .agg(accuracy=("correct", "mean"),
                    count=("correct", "size"),
                    avg_conf=("confidence", "mean"))
               .reset_index())
    
    # Drop empty bins
    summary = summary[summary["count"] > 0].copy()
    
    # Compute RMS exactly as training (pipelines/calibration.py compute_rms)
    total_examples = summary["count"].sum()
    if total_examples == 0:
        return 0.0
    
    bin_correct = summary["accuracy"]
    bin_confidence = summary["avg_conf"]
    bin_num = summary["count"]
    
    diff = (bin_correct - bin_confidence).abs()
    weighted_diff = (diff ** 2) * (bin_num / total_examples)
    rms = np.sqrt(weighted_diff.sum())
    
    return float(rms)


def calibration_accuracy(confidences: List[float], correct: List[bool], n_bins: int = 10) -> float:
    """Compute calibration accuracy as 1 - ECE."""
    ece = expected_calibration_error(confidences, correct, n_bins)
    return 1.0 - ece


def brier_score(confidences: List[float], correct: List[bool]) -> float:
    """Compute Brier score (lower is better)."""
    confidences = np.array(confidences)
    correct = np.array(correct).astype(float)
    
    return np.mean((confidences - correct) ** 2)


def mean_delta(confidences_1: List[float], confidences_2: List[float]) -> float:
    """Compute mean absolute difference between two confidence lists."""
    deltas = [abs(c1 - c2) for c1, c2 in zip(confidences_1, confidences_2)]
    return np.mean(deltas)


def spearman_correlation(confidences_1: List[float], confidences_2: List[float]) -> Tuple[float, float]:
    """Compute Spearman correlation between two confidence lists.
    
    Returns:
        (correlation_coefficient, p_value)
    """
    return spearmanr(confidences_1, confidences_2)


def pearson_correlation(confidences_1: List[float], confidences_2: List[float]) -> Tuple[float, float]:
    """Compute Pearson correlation between two confidence lists.
    
    Returns:
        (correlation_coefficient, p_value)
    """
    return pearsonr(confidences_1, confidences_2)
