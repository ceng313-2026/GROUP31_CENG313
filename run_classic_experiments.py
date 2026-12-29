"""5-fold experiments with the classic models (CPU, about 7 minutes with 4 processes).

    python run_classic_experiments.py

Writes artifacts/classic_experiments.json (train and fold scores of every experiment) and
artifacts/classic_oof.npz (out-of-fold probabilities of the best one).
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# one thread per process, otherwise the parallel experiments slow each other down
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(variable, "1")

import numpy as np

from src.data import load_clean_train, make_splits
from src.models import (align_proba, cross_validate, predict_per_question, rank_with_rules,
                        train_baseline, train_per_question)
from src.utils import map_at_3

# name: (one model per question?, C, class_weight)
EXPERIMENTS = {
    "one model, C=5 (Assignment 1)": (False, 5, None),
    "per question, C=1": (True, 1, None),
    "per question, C=2": (True, 2, None),
    "per question, C=5": (True, 5, None),
    "per question, C=10": (True, 10, None),
    "per question, C=20": (True, 20, None),
    "per question, C=5, balanced": (True, 5, "balanced"),
}


def run(name):
    """(train scores, validation scores, out-of-fold probabilities) of one experiment."""
    per_question, C, class_weight = EXPERIMENTS[name]
    train = load_clean_train()
    all_labels = sorted(train["target"].unique())
    tr, _, fold_ids = make_splits(train)
    train_scores = []

    def fit_predict(train_df, valid_df):
        if per_question:
            models = train_per_question(train_df, C, class_weight)

            def predict(df):
                return predict_per_question(models, df, all_labels)
        else:
            model = train_baseline(train_df["text"], train_df["target"], C, class_weight)

            def predict(df):
                return align_proba(model.predict_proba(df["text"]), model.classes_, all_labels)

        top3 = rank_with_rules(predict(train_df), train_df, all_labels, train_df)
        train_scores.append(map_at_3(train_df["target"], top3))
        return predict(valid_df)

    fold_scores, oof_proba = cross_validate(tr, fold_ids, fit_predict, all_labels)
    print(f"{name}: train {np.mean(train_scores):.4f}, valid {np.mean(fold_scores):.4f}", flush=True)
    return train_scores, fold_scores, oof_proba


def main():
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = dict(zip(EXPERIMENTS, pool.map(run, EXPERIMENTS)))

    Path("artifacts").mkdir(exist_ok=True)
    scores = {name: {"train": train_scores, "folds": fold_scores}
              for name, (train_scores, fold_scores, _) in results.items()}
    Path("artifacts/classic_experiments.json").write_text(json.dumps(scores, indent=1) + "\n")

    best = max(results, key=lambda name: np.mean(results[name][1]))
    train = load_clean_train()
    tr, _, fold_ids = make_splits(train)
    np.savez_compressed("artifacts/classic_oof.npz", proba=results[best][2].astype(np.float32),
                        row_id=tr["row_id"].to_numpy(), fold=fold_ids, experiment=best,
                        labels=np.array(sorted(train["target"].unique()), dtype=str))
    print("best:", best)


if __name__ == "__main__":
    main()
