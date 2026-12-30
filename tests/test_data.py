"""Tests for the clean training table and the Assignment 2 splits."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data import clean_text, find_correct_answers, load_clean_train, make_splits

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
TEXT_KEY = ["QuestionId", "MC_Answer", "StudentExplanation"]

needs_data = pytest.mark.skipif(
    not (DATA_DIR / "train.csv").exists(), reason="Kaggle data is not in data/"
)


@pytest.fixture(scope="module")
def train():
    return load_clean_train(DATA_DIR)


@pytest.fixture(scope="module")
def splits(train):
    return make_splits(train)


def test_load_clean_train_drops_exact_copies_but_keeps_conflicting_labels(tmp_path):
    header = "row_id,QuestionId,QuestionText,MC_Answer,StudentExplanation,Category,Misconception\n"
    (tmp_path / "train.csv").write_text(
        header
        + "0,1,q,a,same text,True_Correct,NA\n"
        + "1,1,q,a,same text,True_Correct,NA\n"
        + "2,1,q,a,same text,True_Neither,NA\n"
    )
    (tmp_path / "test.csv").write_text("row_id,QuestionId,QuestionText,MC_Answer,StudentExplanation\n")

    clean = load_clean_train(tmp_path)

    assert clean["row_id"].tolist() == [0, 2]
    assert clean["target"].tolist() == ["True_Correct:NA", "True_Neither:NA"]
    assert clean.index.tolist() == [0, 1]


def test_find_correct_answers_takes_the_most_common_true_answer():
    # "b" is the most common answer, and one True_ row has the wrong answer "c"
    rows = [("a", "True_Correct")] * 3 + [("c", "True_Neither")] + [("b", "False_Neither")] * 5
    train = pd.DataFrame(rows, columns=["MC_Answer", "Category"]).assign(QuestionId=1)
    assert find_correct_answers(train) == {1: "a"}


def test_clean_text_lowercases_and_drops_latex_delimiters():
    assert clean_text(r" Because \( 2X \)   is Even") == "because 2x is even"


@needs_data
def test_clean_train_has_the_assignment1_size_and_labels(train):
    assert len(train) == 35960
    assert train["target"].nunique() == 65


@needs_data
def test_holdout_is_the_assignment1_validation_set(train, splits):
    from sklearn.model_selection import train_test_split

    tr, holdout, _ = splits
    a1_tr, a1_val = train_test_split(
        train, test_size=0.2, random_state=42, stratify=train["Category"]
    )
    assert (len(tr), len(holdout)) == (28768, 7192)
    assert tr["row_id"].tolist() == a1_tr["row_id"].tolist()
    assert holdout["row_id"].tolist() == a1_val["row_id"].tolist()


@needs_data
def test_split_tables_have_a_clean_index(splits):
    tr, holdout, fold_ids = splits
    assert tr.index.equals(pd.RangeIndex(len(tr)))
    assert holdout.index.equals(pd.RangeIndex(len(holdout)))
    assert len(fold_ids) == len(tr)


@needs_data
def test_five_folds_have_equal_size(splits):
    _, _, fold_ids = splits
    folds, sizes = np.unique(fold_ids, return_counts=True)
    assert folds.tolist() == [0, 1, 2, 3, 4]
    assert sizes.max() - sizes.min() <= 1


@needs_data
def test_same_text_never_crosses_folds(splits):
    tr, _, fold_ids = splits
    folds_per_text = tr.assign(fold=fold_ids).groupby(TEXT_KEY)["fold"].nunique()
    assert folds_per_text.max() == 1


@needs_data
def test_folds_keep_the_category_proportions(splits):
    tr, _, fold_ids = splits
    overall = tr["Category"].value_counts(normalize=True)
    for fold in range(5):
        share = tr.loc[fold_ids == fold, "Category"].value_counts(normalize=True)
        assert (share - overall).abs().max() < 0.005


@needs_data
def test_splits_are_reproducible(train, splits):
    _, _, again = make_splits(train)
    assert np.array_equal(again, splits[2])


@needs_data
def test_folds_are_the_same_on_every_machine(splits):
    """scikit-learn 1.6.1 (Colab) deals the same rows into other folds than 1.9.1."""
    _, _, fold_ids = splits
    fingerprint = hashlib.md5(",".join(map(str, fold_ids)).encode()).hexdigest()
    assert fingerprint[:12] == "719155805240", "install the scikit-learn version of requirements.txt"
