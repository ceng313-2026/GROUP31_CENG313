"""Tests for the transformer code. They use a tiny random BERT, so no download is needed."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

from src.data import load_clean_train, make_splits
from src.transformer import build_text, fit_transformer, predict_transformer
from train_transformer import select_rows

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
LABELS = ["False_Neither:NA", "True_Correct:NA", "True_Neither:NA"]


@pytest.fixture(scope="module")
def tiny_model(tmp_path_factory):
    """A 1-layer BERT with a small word vocabulary, saved like a Hugging Face model."""
    path = tmp_path_factory.mktemp("tiny")
    words = ["[PAD]", "[UNK]", "good", "bad", "long", "yes", "no"]
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="[PAD]", unk_token="[UNK]").save_pretrained(path)
    config = BertConfig(vocab_size=len(words), hidden_size=32, num_hidden_layers=1,
                        num_attention_heads=2, intermediate_size=32, max_position_embeddings=64)
    BertModel(config).save_pretrained(path)
    return str(path)


@pytest.fixture
def toy():
    """'good' -> True_Correct, 'bad' -> False_Neither, with explanations of different length."""
    n = 64
    good = np.arange(n) % 2 == 0
    return pd.DataFrame({
        "QuestionText": "q", "MC_Answer": "a", "is_correct": 1,
        "StudentExplanation": [("good" if g else "bad") + " long" * (i % 7) for i, g in enumerate(good)],
        "target": np.where(good, "True_Correct:NA", "False_Neither:NA"),
    })


def fit(df, model, out_dir, **kwargs):
    args = dict(epochs=15, lr=5e-3, batch_size=8, max_length=32, seed=42) | kwargs
    fit_transformer(df, LABELS, model_name=model, out_dir=out_dir, **args)


def test_build_text_has_question_answer_correctness_and_explanation():
    df = pd.DataFrame({"QuestionText": ["What is 1+1?"] * 2, "MC_Answer": ["2", "3"],
                       "is_correct": [1, 0], "StudentExplanation": ["I added", "I guessed"]})
    right, wrong = build_text(df)
    for part in ["What is 1+1?", "2", "correct: yes", "I added"]:
        assert part in right
    for part in ["What is 1+1?", "3", "correct: no", "I guessed"]:
        assert part in wrong


def test_build_text_accepts_a_missing_explanation():
    df = pd.DataFrame({"QuestionText": ["q"], "MC_Answer": ["a"],
                       "is_correct": [1], "StudentExplanation": [None]})
    text = build_text(df)[0]
    assert "None" not in text and "nan" not in text


def test_fit_and_predict_learn_the_toy_labels_in_row_order(toy, tiny_model, tmp_path):
    fit(toy, tiny_model, tmp_path)
    proba = predict_transformer(tmp_path, toy, batch_size=8)
    assert proba.shape == (len(toy), len(LABELS))
    assert np.allclose(proba.sum(axis=1), 1, atol=1e-5)
    predicted = np.array(LABELS)[proba.argmax(axis=1)]
    assert (predicted == toy["target"]).all()


def test_max_steps_stops_training_early(toy, tiny_model, tmp_path):
    fit(toy, tiny_model, tmp_path / "short", max_steps=1)
    proba = predict_transformer(tmp_path / "short", toy, batch_size=8)
    assert proba.max() < 0.9  # one step cannot make the model confident


def test_training_stops_when_the_loss_is_not_finite(toy, tiny_model, tmp_path):
    with pytest.raises(FloatingPointError):
        fit(toy, tiny_model, tmp_path, lr=float("inf"))


@pytest.mark.skipif(not (DATA_DIR / "train.csv").exists(), reason="Kaggle data is not in data/")
def test_each_mode_uses_the_right_rows():
    train = load_clean_train(DATA_DIR)
    tr, holdout, fold_ids = make_splits(train)

    fit_df, pred_df = select_rows("fold0", train)
    assert set(pred_df["row_id"]) == set(tr.loc[fold_ids == 0, "row_id"])
    assert set(fit_df["row_id"]) == set(tr.loc[fold_ids != 0, "row_id"])

    fit_df, pred_df = select_rows("holdout", train)
    assert fit_df["row_id"].tolist() == tr["row_id"].tolist()
    assert pred_df["row_id"].tolist() == holdout["row_id"].tolist()

    fit_df, pred_df = select_rows("full", train)
    assert len(fit_df) == len(train) and pred_df is None
