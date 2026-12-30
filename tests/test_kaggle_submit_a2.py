"""Runs kaggle_submit_a2.py on a toy input folder and compares it with the src/ code."""
import runpy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import BertConfig, BertForSequenceClassification, PreTrainedTokenizerFast

from src.data import find_correct_answers, load_clean_train, load_data, preprocess
from src.models import blend, predict_per_question, rank_with_rules, train_per_question
from src.transformer import predict_transformer

SCRIPT = Path(__file__).resolve().parents[1] / "kaggle_submit_a2.py"


def write_competition_data(folder):
    folder.mkdir(parents=True)
    kinds = [("good added", "a", "True_Correct", "NA"), ("bad guess", "a", "True_Neither", "NA"),
             ("long wrong", "b", "False_Misconception", "Add"), ("no idea", "b", "False_Neither", "NA")]
    # the misconception differs per question, so no question has all the labels
    rows = [(q, f"question {q}", answer, f"{text.capitalize()} \\( {'long ' * (i % 5)}\\) {i}", category,
             misconception if misconception == "NA" else f"{misconception}{q}")
            for q in (1, 2) for i in range(12) for text, answer, category, misconception in kinds]
    columns = ["QuestionId", "QuestionText", "MC_Answer", "StudentExplanation", "Category", "Misconception"]
    # capitals, LaTeX and one True_ row with a wrong answer, as in the real data
    rows.append((1, "question 1", "b", "Good \\( ADDED \\)", "True_Correct", "NA"))
    train = pd.DataFrame(rows, columns=columns)
    train.to_csv(folder / "train.csv", index_label="row_id")
    test = train.iloc[:, :4].sample(frac=1, random_state=0).reset_index(drop=True)
    test.loc[0, "StudentExplanation"] = None  # an empty explanation must not crash the submission
    test.index += 1000
    test.to_csv(folder / "test.csv", index_label="row_id")


def write_model(folder, labels):
    words = ["[PAD]", "[UNK]", "good", "bad", "long", "yes", "no", "wrong", "idea", "added"]
    tok = Tokenizer(models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="[PAD]", unk_token="[UNK]",
                            model_max_length=20).save_pretrained(folder)
    torch.manual_seed(0)  # large random weights, so that the predictions differ from row to row
    BertForSequenceClassification(BertConfig(
        vocab_size=len(words), hidden_size=32, num_hidden_layers=1, num_attention_heads=2,
        intermediate_size=32, max_position_embeddings=64, initializer_range=1.0,
        id2label=dict(enumerate(labels)), label2id={c: i for i, c in enumerate(labels)},
    )).save_pretrained(folder)


def test_submission_equals_the_final_model_of_the_notebook(tmp_path, monkeypatch):
    data_dir = tmp_path / "input" / "map-charting-toy"
    model_dir = tmp_path / "input" / "weights" / "deberta_full"
    write_competition_data(data_dir)
    train = load_clean_train(data_dir)
    labels = sorted(train["target"].unique())
    write_model(model_dir, labels)

    monkeypatch.setenv("KAGGLE_INPUT", str(tmp_path / "input"))
    monkeypatch.chdir(tmp_path)
    script = runpy.run_path(str(SCRIPT))
    submission = pd.read_csv(tmp_path / "submission.csv")

    answers = find_correct_answers(train)
    train, test = preprocess(train, answers), preprocess(load_data(data_dir)[1], answers)
    classic = predict_per_question(train_per_question(train), test, labels)
    # the toy labels are easy to rank, so also compare the probabilities
    assert np.allclose(script["classic_proba"], classic, atol=1e-6)
    proba = blend(predict_transformer(model_dir, test), classic, 0.5)
    expected = rank_with_rules(proba, test, labels, train)

    assert submission.columns.tolist() == ["row_id", "Category:Misconception"]
    assert submission["row_id"].tolist() == test["row_id"].tolist()
    assert submission["Category:Misconception"].tolist() == [" ".join(row) for row in expected]
