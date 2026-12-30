"""Two extra checks with the per-question TF-IDF models (CPU, about 3 minutes with 4 processes).

    python run_extra_checks.py

1. Other classifiers on the same features: k-nearest neighbours and a decision tree.
2. What balanced class weights change per category.
Both use the 5 folds of the training part only. They were run after the final model was fixed and
did not change it. Writes artifacts/extra_checks.json.
"""
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

# one thread per process, otherwise the parallel experiments slow each other down
for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(variable, "1")

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from src.data import find_correct_answers, load_clean_train, make_splits, preprocess
from src.models import cross_validate, predict_per_question, rank_with_rules, train_per_question
from src.utils import average_precision

# name: arguments of train_per_question
CHECKS = {
    "logistic regression, C=5": {},
    "logistic regression, C=5, balanced": {"class_weight": "balanced"},
    **{f"kNN, k={k}": {"classifier": KNeighborsClassifier(k, metric="cosine", weights="distance")}
       for k in (5, 15, 45)},
    **{f"decision tree, at least {n} rows per leaf": {
        "classifier": DecisionTreeClassifier(min_samples_leaf=n, random_state=42)} for n in (1, 5, 20)},
}


def run(name):
    """MAP@3 per fold and per category, both on the validation folds."""
    train = load_clean_train()
    all_labels = sorted(train["target"].unique())
    tr, _, fold_ids = make_splits(train)

    def fit_predict(train_df, valid_df):
        return predict_per_question(train_per_question(train_df, **CHECKS[name]), valid_df, all_labels)

    fold_scores, oof_proba = cross_validate(tr, fold_ids, fit_predict, all_labels)
    points = np.zeros(len(tr))
    for fold in np.unique(fold_ids):
        valid_rows = fold_ids == fold
        correct_answers = find_correct_answers(tr[~valid_rows])
        train_df = preprocess(tr[~valid_rows], correct_answers)
        valid_df = preprocess(tr[valid_rows], correct_answers)
        points[valid_rows] = average_precision(
            valid_df["target"], rank_with_rules(oof_proba[valid_rows], valid_df, all_labels, train_df))
    categories = pd.Series(points).groupby(tr["Category"].to_numpy()).mean()
    print(f"{name}: {np.mean(fold_scores):.4f}", flush=True)
    return {"folds": fold_scores, "categories": categories.to_dict()}


def main():
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = dict(zip(CHECKS, pool.map(run, CHECKS)))
    Path("artifacts/extra_checks.json").write_text(json.dumps(results, indent=1) + "\n")


if __name__ == "__main__":
    main()
