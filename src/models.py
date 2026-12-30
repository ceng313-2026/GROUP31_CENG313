"""Baseline models, label rules, cross-validation and blending."""
import numpy as np
from sklearn.base import clone
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from src.data import find_correct_answers, preprocess
from src.utils import map_at_3


def majority_top3(y_train, n_rows):
    """Dumb baseline: predict the 3 most frequent labels for every row."""
    top = list(y_train.value_counts().index[:3])
    return [top] * n_rows


def train_baseline(texts, y, C=5.0, class_weight=None, classifier=None):
    """TF-IDF (word + character n-grams) followed by multinomial logistic regression.

    Another scikit-learn classifier can take the place of the logistic regression.
    """
    if classifier is None:
        classifier = LogisticRegression(C=C, max_iter=2000, class_weight=class_weight)
    features = FeatureUnion([
        ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
        ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3,
                                 sublinear_tf=True, max_features=100_000)),
    ])
    model = Pipeline([
        ("tfidf", features),
        ("clf", clone(classifier)),
    ])
    model.fit(texts, y)
    return model


def allowed_mask(df, classes, labels_per_question=None):
    """Boolean matrix (rows x classes): which labels are possible for each row.

    - The True_/False_ prefix must match is_correct (whether the chosen answer is right).
    - If labels_per_question is given, the label must have been seen for that question in train.
    """
    label_is_true = np.array([c.startswith("True") for c in classes])
    is_correct = df["is_correct"].to_numpy().astype(bool)
    mask = label_is_true[None, :] == is_correct[:, None]
    if labels_per_question is not None:
        seen = np.array([
            [c in labels_per_question.get(q, set()) for c in classes]
            for q in df["QuestionId"]
        ])
        mask &= seen
    return mask


def top3_from_proba(proba, classes, allowed=None):
    """Turn class probabilities into the 3 best labels per row.

    Labels outside `allowed` are pushed to the end of the ranking.
    """
    proba = proba.copy()
    if allowed is not None:
        proba[~allowed] -= 1.0  # probabilities are in [0, 1], so these always rank last
    best = np.argsort(-proba, axis=1)[:, :3]
    return [list(classes[row]) for row in best]


def align_proba(proba, classes, all_labels):
    """Reorder the columns of proba from `classes` to `all_labels`.

    A model only knows the labels it was trained on; the missing ones get probability 0.
    """
    column = {label: i for i, label in enumerate(all_labels)}
    aligned = np.zeros((len(proba), len(all_labels)))
    aligned[:, [column[c] for c in classes]] = proba
    return aligned


def train_per_question(df, C=5.0, class_weight=None, classifier=None):
    """One TF-IDF + classifier (default: logistic regression) per question: {QuestionId: model}."""
    return {
        question: train_baseline(rows["text"], rows["target"], C, class_weight, classifier)
        for question, rows in df.groupby("QuestionId")
    }


def predict_per_question(models, df, all_labels):
    """Class probabilities (rows x all_labels), each row predicted by the model of its question."""
    proba = np.zeros((len(df), len(all_labels)))
    questions = df["QuestionId"].to_numpy()
    for question in np.unique(questions):
        rows = questions == question
        model = models[question]
        proba[rows] = align_proba(model.predict_proba(df.loc[rows, "text"]),
                                  model.classes_, all_labels)
    return proba


def rank_with_rules(proba, df, all_labels, train_df):
    """Top 3 labels per row after the EDA rules, with the labels per question taken from train_df."""
    labels_per_question = train_df.groupby("QuestionId")["target"].agg(set).to_dict()
    return top3_from_proba(proba, np.array(all_labels),
                           allowed_mask(df, all_labels, labels_per_question))


def cross_validate(tr, fold_ids, fit_predict, all_labels):
    """Score fit_predict on every fold and return (fold_scores, oof_proba).

    fit_predict(train_df, valid_df) returns probabilities, valid rows x all_labels.
    The right answers and the labels per question come from the training folds only.
    oof_proba has one row per row of tr, predicted by the model that did not see it.
    """
    oof_proba = np.zeros((len(tr), len(all_labels)))
    fold_scores = []
    for fold in np.unique(fold_ids):
        valid_rows = fold_ids == fold
        correct_answers = find_correct_answers(tr[~valid_rows])
        train_df = preprocess(tr[~valid_rows], correct_answers)
        valid_df = preprocess(tr[valid_rows], correct_answers)
        proba = fit_predict(train_df, valid_df)
        oof_proba[valid_rows] = proba
        top3 = rank_with_rules(proba, valid_df, all_labels, train_df)
        fold_scores.append(map_at_3(valid_df["target"], top3))
    return fold_scores, oof_proba


def blend(p_a, p_b, w):
    """Weighted mean of two probability tables: w * p_a + (1 - w) * p_b."""
    return w * p_a + (1 - w) * p_b
