"""Loading and preprocessing for the MAP - Charting Student Math Misunderstandings data."""
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

# rows with the same values here show the same explanation to the model
TEXT_KEY = ["QuestionId", "MC_Answer", "StudentExplanation"]


def load_data(data_dir="data"):
    """Read train.csv and test.csv from data_dir."""
    data_dir = Path(data_dir)
    # "NA" in Misconception is a real label, not a missing value
    train = pd.read_csv(data_dir / "train.csv", keep_default_na=False, na_values=[""])
    test = pd.read_csv(data_dir / "test.csv", keep_default_na=False, na_values=[""])
    return train, test


def add_target(df):
    """Competition target = Category and Misconception joined with a colon."""
    df = df.copy()
    df["target"] = df["Category"] + ":" + df["Misconception"]
    return df


def find_correct_answers(train):
    """For every question, the MC answer that students labelled True_* chose.

    The True/False part of Category only says whether the chosen answer is right,
    so each question should have exactly one such answer.
    """
    is_true = train["Category"].str.startswith("True")
    return (
        train[is_true]
        .groupby("QuestionId")["MC_Answer"]
        .agg(lambda s: s.value_counts().index[0])
        .to_dict()
    )


def clean_text(text):
    """Lowercase, drop LaTeX delimiters and squeeze whitespace."""
    text = str(text).lower()
    text = text.replace("\\(", " ").replace("\\)", " ")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def preprocess(df, correct_answers):
    """Add the features the baseline uses.

    is_correct: 1 if the student picked the right MC answer (known from train).
    text:       answer + correctness + explanation in one string for TF-IDF.
    """
    df = df.copy()
    df["StudentExplanation"] = df["StudentExplanation"].fillna("")
    df["is_correct"] = (
        df["MC_Answer"] == df["QuestionId"].map(correct_answers)
    ).astype(int)
    df["text"] = (
        "answer " + df["MC_Answer"].map(clean_text)
        + " correct " + df["is_correct"].map({1: "yes", 0: "no"})
        + " explanation " + df["StudentExplanation"].map(clean_text)
    )
    return df


def load_clean_train(data_dir="data"):
    """Training table as used in Assignment 1: target added, exact copies dropped.

    Copies that carry different labels are kept, they are real label noise.
    """
    train, _ = load_data(data_dir)
    train = add_target(train)
    return train.drop_duplicates(subset=TEXT_KEY + ["target"]).reset_index(drop=True)


def make_splits(train):
    """Split into (tr, holdout, fold_ids).

    holdout:  the 20 % validation set of Assignment 1, not used for any choice in Assignment 2.
    fold_ids: for every row of tr, the fold (0-4) in which it is validated. Rows with
              the same text share a fold, so no fold is tested on a text it has seen.
    """
    tr, holdout = train_test_split(
        train, test_size=0.2, random_state=42, stratify=train["Category"]
    )
    tr, holdout = tr.reset_index(drop=True), holdout.reset_index(drop=True)

    groups = tr.groupby(TEXT_KEY).ngroup()
    fold_ids = np.empty(len(tr), dtype=int)
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    for fold, (_, valid_rows) in enumerate(folds.split(tr, tr["Category"], groups)):
        fold_ids[valid_rows] = fold
    return tr, holdout, fold_ids
