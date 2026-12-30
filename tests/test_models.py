"""Tests for cross-validation, per-question models and blending, on small made-up tables."""
import numpy as np
import pandas as pd
import pytest
from sklearn.tree import DecisionTreeClassifier

from src.data import find_correct_answers, preprocess
from src.models import (align_proba, blend, cross_validate, majority_top3, predict_per_question,
                        train_per_question)


@pytest.fixture
def toy():
    """Two questions with their own misconception, 20 rows each."""
    kinds = [("a", "added both numbers", "True_Correct", "NA"),
             ("b", "just guessed it", "False_Neither", "NA")]
    rows = [(q, answer, f"{text} {i}", category, misconception)
            for q in (1, 2) for i in range(5)
            for answer, text, category, misconception in
            kinds + [("b", "took them away", "False_Misconception", f"M{q}"),
                     ("a", "dunno", "True_Neither", "NA")]]
    df = pd.DataFrame(rows, columns=["QuestionId", "MC_Answer", "StudentExplanation",
                                     "Category", "Misconception"])
    df["target"] = df["Category"] + ":" + df["Misconception"]
    return df


def test_align_proba_fills_missing_labels_and_fixes_the_order():
    proba = np.array([[0.7, 0.3], [0.1, 0.9]])
    aligned = align_proba(proba, ["C", "A"], ["A", "B", "C"])
    assert aligned.tolist() == [[0.3, 0.0, 0.7], [0.9, 0.0, 0.1]]


def test_blend_weights():
    a, b = np.array([[1.0, 0.0]]), np.array([[0.0, 1.0]])
    assert np.array_equal(blend(a, b, 1.0), a)
    assert np.array_equal(blend(a, b, 0.0), b)
    assert np.allclose(blend(a, b, 0.25), [[0.25, 0.75]])


def test_cross_validate_fills_every_row_once_and_scores_a_perfect_model(toy):
    labels = sorted(toy["target"].unique())
    fold_ids = np.arange(len(toy)) // 4 % 5
    predicted = []

    def perfect(train_df, valid_df):
        assert not set(train_df.index) & set(valid_df.index)
        predicted.extend(valid_df.index)
        return (valid_df["target"].to_numpy()[:, None] == np.array(labels)).astype(float)

    scores, oof = cross_validate(toy, fold_ids, perfect, labels)
    assert scores == [1.0] * 5
    assert sorted(predicted) == list(range(len(toy)))
    assert np.array_equal(np.array(labels)[oof.argmax(axis=1)], toy["target"])


def test_cross_validate_applies_the_label_rules(toy):
    """With equal probabilities only the rules can lift the right label into the top 3."""
    labels = sorted(toy["target"].unique())
    fold_ids = np.arange(len(toy)) // 4 % 5
    scores, _ = cross_validate(
        toy, fold_ids, lambda tr, va: np.full((len(va), len(labels)), 1 / len(labels)), labels)
    # two labels are left per row (right/wrong answer, seen for the question): ranks 1 and 2
    assert np.allclose(scores, 0.75)


def test_per_question_models_only_predict_labels_of_their_question(toy):
    labels = sorted(toy["target"].unique())
    df = preprocess(toy, find_correct_answers(toy))
    shuffled = df.sample(frac=1, random_state=0)
    models = train_per_question(df)
    proba = predict_per_question(models, shuffled, labels)

    assert sorted(models) == [1, 2]
    assert np.allclose(proba.sum(axis=1), 1)
    assert np.array_equal(np.array(labels)[proba.argmax(axis=1)], shuffled["target"])
    assert (proba[shuffled["QuestionId"] == 1, labels.index("False_Misconception:M2")] == 0).all()


def test_train_per_question_uses_the_given_classifier():
    rows = [(q, f"{word} number {i % 3}", f"True_{word}:NA") for q in (1, 2) for word in ("Correct", "Neither")
            for i in range(6)]
    df = pd.DataFrame(rows, columns=["QuestionId", "text", "target"])
    tree = DecisionTreeClassifier(max_depth=1)
    models = train_per_question(df, classifier=tree)
    assert all(isinstance(model[-1], DecisionTreeClassifier) for model in models.values())
    assert models[1][-1] is not models[2][-1]  # every question gets its own copy
    assert models[1].predict(["Neither number 1"]).tolist() == ["True_Neither:NA"]


def test_majority_predicts_the_three_most_common_labels():
    labels = pd.Series(["A"] * 4 + ["B"] * 3 + ["C"] * 2 + ["D"])
    assert majority_top3(labels, 2) == [["A", "B", "C"]] * 2


def test_cross_validate_learns_the_right_answers_from_the_training_folds_only():
    # all True_ rows of the question are in fold 0, so the other fold cannot know the right answer
    tr = pd.DataFrame({"QuestionId": 1, "MC_Answer": ["a", "a", "b", "b"],
                       "StudentExplanation": ["w", "x", "y", "z"],
                       "Category": ["True_Correct", "True_Correct", "False_Neither", "False_Neither"],
                       "Misconception": "NA"})
    tr["target"] = tr["Category"] + ":NA"
    is_correct = []

    def fit_predict(train_df, valid_df):
        is_correct.append(valid_df["is_correct"].tolist())
        return np.full((len(valid_df), 2), 0.5)

    cross_validate(tr, np.array([0, 0, 1, 1]), fit_predict, sorted(tr["target"].unique()))
    assert is_correct == [[0, 0], [0, 0]]


def test_cross_validate_allows_only_labels_seen_in_the_training_folds():
    # the misconception M occurs only in fold 1, so it cannot be the first guess there
    tr = pd.DataFrame({"QuestionId": 1, "MC_Answer": ["a", "b", "b"],
                       "StudentExplanation": ["x", "y", "z"],
                       "Category": ["True_Correct", "False_Neither", "False_Misconception"],
                       "Misconception": ["NA", "NA", "M"]})
    tr["target"] = tr["Category"] + ":" + tr["Misconception"]

    def fit_predict(train_df, valid_df):
        return np.tile([0.8, 0.1, 0.1], (len(valid_df), 1))  # M is the most probable label

    scores, _ = cross_validate(tr, np.array([0, 0, 1]), fit_predict, sorted(tr["target"].unique()))
    assert scores[1] == 0.5  # behind the allowed False_Neither
