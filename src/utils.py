"""Plotting, the competition metric (MAP@3) and submission helpers."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def bar_counts(series, title, ax=None, horizontal=False):
    """Bar chart of value counts, largest first."""
    counts = series.value_counts()
    ax = ax or plt.subplots(figsize=(9, 4))[1]
    if horizontal:
        counts[::-1].plot.barh(ax=ax, color="#4C72B0")
        ax.set_xlabel("rows")
    else:
        counts.plot.bar(ax=ax, color="#4C72B0")
        ax.set_ylabel("rows")
    ax.set_title(title)
    return ax


def map_at_3(y_true, top3):
    """Mean Average Precision @ 3 with one correct label per row.

    A hit at rank 1, 2 or 3 scores 1, 1/2 or 1/3; a miss scores 0.
    """
    total = 0.0
    for truth, preds in zip(y_true, top3):
        for rank, pred in enumerate(preds[:3], start=1):
            if pred == truth:
                total += 1.0 / rank
                break
    return total / len(y_true)


def average_precision(y_true, top3):
    """The MAP@3 points of every single row (1, 1/2, 1/3 or 0)."""
    return np.array([map_at_3([truth], [preds]) for truth, preds in zip(y_true, top3)])


def paired_bootstrap(ap_a, ap_b, n=2000, seed=42):
    """Mean difference ap_a - ap_b with its 95 % interval: (difference, low, high).

    Both arrays hold one score per row, for the same rows. Resampling the per-row
    differences keeps the pairs together.
    """
    diff = np.asarray(ap_a, dtype=float) - np.asarray(ap_b, dtype=float)
    rng = np.random.default_rng(seed)
    means = [diff[rng.integers(0, len(diff), len(diff))].mean() for _ in range(n)]
    low, high = np.percentile(means, [2.5, 97.5])
    return diff.mean(), low, high


def top_confusions(y_true, y_pred, n=10):
    """The n most frequent (true label, predicted label) pairs among the wrong predictions."""
    pairs = pd.DataFrame({"true": np.asarray(y_true), "predicted": np.asarray(y_pred)})
    wrong = pairs[pairs["true"] != pairs["predicted"]]
    return wrong.value_counts().head(n).rename("rows").reset_index()


def save_submission(row_ids, top3, path="submission.csv"):
    """Write the Kaggle submission: up to 3 space-separated labels per row."""
    sub = pd.DataFrame({
        "row_id": row_ids,
        "Category:Misconception": [" ".join(p) for p in top3],
    })
    sub.to_csv(path, index=False)
    return sub
