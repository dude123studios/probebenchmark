import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from confidence.io.evaluations import from_parquet as load_evals
from confidence.io.confidences import from_parquet as load_confids

def construct_df(evaluations, confidences):
    eval_df = pd.DataFrame([e.model_dump() for e in evaluations])
    conf_df = pd.DataFrame([c.model_dump() for c in confidences])

    eval_df = eval_df[["conversation_id", "dataset_id", "rollout_id", "correct"]]
    conf_df = conf_df[["conversation_id", "dataset_id", "rollout_id", "confidence"]]

    df = eval_df.merge(conf_df, on=["conversation_id", "dataset_id", "rollout_id"], how="inner")
    df = df.dropna(subset=["confidence"]).copy()
    return df

def load_joined(dataset_id: str, confidence_id: str, data_root_dir: str = "data") -> pd.DataFrame:
    data_root_dir = Path(data_root_dir)
    evaluations_path = data_root_dir / "evaluations" / dataset_id / "evaluations.parquet"
    confidences_path = data_root_dir / "confidences" / dataset_id / f"{confidence_id}.parquet"

    evaluations = load_evals(str(evaluations_path))
    confidences = load_confids(str(confidences_path))

    return construct_df(evaluations, confidences)

def bin_summary(df: pd.DataFrame) -> pd.DataFrame:
    bins = np.linspace(0, 1, 21)
    labels = [f"{bins[i]}–{bins[i+1]}" for i in range(len(bins)-1)]
    # Ordered categorical so groupby keeps the bin order
    df = df.copy()
    df["conf_bin"] = pd.cut(df["confidence"], bins=bins, include_lowest=True, labels=labels, ordered=True)

    summary = (df
               .groupby("conf_bin", observed=True)
               .agg(accuracy=("correct", "mean"),
                    count=("correct", "size"),
                    avg_conf=("confidence", "mean"))
               .reset_index())

    # Drop empty bins
    summary = summary[summary["count"] > 0].copy()

    # Add bin edges & centers for plotting the histogram
    label_to_edges = {labels[i]: (bins[i], bins[i+1]) for i in range(len(labels))}
    edges = summary["conf_bin"].astype(str).map(label_to_edges)
    summary["bin_left"] = edges.map(lambda x: x[0])
    summary["bin_right"] = edges.map(lambda x: x[1])
    summary["bin_center"] = (summary["bin_left"] + summary["bin_right"]) / 2.0
    return summary

def compute_rms(summary: pd.DataFrame) -> float:
    """
    Must compute RMS exactly as specified:

        diff = (bin_correct - bin_confidence).abs()
        weighted_diff = (diff ** 2) * (bin_num / total_examples)
        rms = np.sqrt(weighted_diff.sum())
    """
    total_examples = summary["count"].sum()
    bin_correct = summary["accuracy"]
    bin_confidence = summary["avg_conf"]
    bin_num = summary["count"]

    diff = (bin_correct - bin_confidence).abs()
    weighted_diff = (diff ** 2) * (bin_num / total_examples)
    rms = np.sqrt(weighted_diff.sum())
    return float(rms)

def plot(summary: pd.DataFrame, dataset_id: str, confidence_id: str, rms: float):
    # Two-row layout: top = calibration curve, bottom = histogram of bin counts
    fig = plt.figure(figsize=(7, 7))
    gs = fig.add_gridspec(nrows=2, ncols=1, height_ratios=[2.5, 1.0])
    ax_cal = fig.add_subplot(gs[0, 0])
    ax_hist = fig.add_subplot(gs[1, 0], sharex=ax_cal)

    # Calibration curve
    x = summary["avg_conf"].values
    y = summary["accuracy"].values
    ax_cal.plot(x, y, marker="o", linestyle="-", label="Binned Accuracy")
    xs = np.linspace(0, 1, 101)
    ax_cal.plot(xs, xs, linestyle="--", label="Perfect Calibration")
    ax_cal.set_ylabel("Average Accuracy")
    ax_cal.set_title(f"Calibration, Dataset={dataset_id}, Confidence={confidence_id}  |  RMS={rms:.4f}")
    ax_cal.grid(True, alpha=0.3)
    ax_cal.legend(loc="best")

    # Histogram (bin counts)
    centers = summary["bin_center"].values
    widths = (summary["bin_right"] - summary["bin_left"]).values
    counts = summary["count"].values
    ax_hist.bar(centers, counts, width=widths*0.95, align="center", edgecolor="none")
    ax_hist.set_xlabel("Confidence")
    ax_hist.set_ylabel("Count")
    ax_hist.grid(True, axis="y", alpha=0.2)
    ax_hist.set_xlim(0, 1)

    fig.tight_layout()
    return fig

def calibration(dataset_id: str, confidence_id: str, data_root_dir: str = "data"):
    df = load_joined(dataset_id, confidence_id, data_root_dir)
    summary = bin_summary(df)
    rms = compute_rms(summary)
    fig = plot(summary, dataset_id, confidence_id, rms)

    data_root_dir = Path(data_root_dir)
    out_dir = data_root_dir / "calibration" / dataset_id
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{confidence_id}.png"

    fig.savefig(out_path, dpi=150)
    plt.close(fig)
