"""Assignment 2 submission: DeBERTa blended with one TF-IDF model per question.

Runs on Kaggle without internet. Paste into a new notebook on the competition page (a GPU is
optional, internet off). Under Input attach the competition data and the weights saved by `train_transformer.py --mode full`.
"""
import glob
import os
import re

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from transformers import AutoModelForSequenceClassification, PreTrainedTokenizerFast

DEBERTA_WEIGHT = 0.5  # chosen on fold 0, the classic model gets the rest
INPUT_DIR = os.environ.get("KAGGLE_INPUT", "/kaggle/input")

# Kaggle has used more than one input folder layout, so search for the files
paths = glob.glob(f"{INPUT_DIR}/**/train.csv", recursive=True)
assert paths, "train.csv not found: attach the competition data under Input"
# another attached dataset may also have a train.csv
train_path = next((p for p in paths if "map-charting" in p), paths[0])
data_dir = os.path.dirname(train_path)
train = pd.read_csv(f"{data_dir}/train.csv", keep_default_na=False, na_values=[""])
test = pd.read_csv(f"{data_dir}/test.csv", keep_default_na=False, na_values=[""])

# preprocessing, as in notebook section 4 and src/data.py
train["target"] = train["Category"] + ":" + train["Misconception"]
train = train.drop_duplicates(
    subset=["QuestionId", "MC_Answer", "StudentExplanation", "target"]).reset_index(drop=True)

is_true = train["Category"].str.startswith("True")
correct_answers = (train[is_true].groupby("QuestionId")["MC_Answer"]
                   .agg(lambda s: s.value_counts().index[0]).to_dict())


def clean_text(text):
    text = str(text).lower().replace("\\(", " ").replace("\\)", " ")
    return re.sub(r"\s+", " ", text).strip()


def preprocess(df):
    df = df.copy()
    df["StudentExplanation"] = df["StudentExplanation"].fillna("")
    df["is_correct"] = (df["MC_Answer"] == df["QuestionId"].map(correct_answers)).astype(int)
    df["text"] = ("answer " + df["MC_Answer"].map(clean_text)
                  + " correct " + df["is_correct"].map({1: "yes", 0: "no"})
                  + " explanation " + df["StudentExplanation"].map(clean_text))
    return df


train, test = preprocess(train), preprocess(test)

# classic model: one TF-IDF + logistic regression per question, as in src/models.py
classes = np.array(sorted(train["target"].unique()))
classic_proba = np.zeros((len(test), len(classes)))
for question in test["QuestionId"].unique():
    model = Pipeline([
        ("tfidf", FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3,
                                     sublinear_tf=True, max_features=100_000)),
        ])),
        ("clf", LogisticRegression(C=5.0, max_iter=2000)),
    ])
    train_rows = train[train["QuestionId"] == question]
    model.fit(train_rows["text"], train_rows["target"])
    test_rows = np.flatnonzero(test["QuestionId"] == question)
    # the model only knows the labels of its question, the others keep probability 0
    classic_proba[np.ix_(test_rows, np.searchsorted(classes, model.classes_))] = (
        model.predict_proba(test["text"].iloc[test_rows]))

# DeBERTa, as in src/transformer.py
paths = glob.glob(f"{INPUT_DIR}/**/tokenizer.json", recursive=True)
assert len(paths) == 1, f"expected one fine-tuned model under Input, found {paths}"
model_dir = os.path.dirname(paths[0])
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("DeBERTa runs on", device)
deberta = AutoModelForSequenceClassification.from_pretrained(model_dir).float().to(device).eval()
# read tokenizer.json directly: AutoTokenizer of transformers 4 cannot open one saved by version 5
max_length = pd.read_json(f"{model_dir}/tokenizer_config.json", typ="series")["model_max_length"]
tokenizer = PreTrainedTokenizerFast(tokenizer_file=paths[0], pad_token="[PAD]",
                                    model_max_length=int(max_length))
assert [deberta.config.id2label[i] for i in range(len(classes))] == list(classes), \
    "DeBERTa was trained on other labels"

texts = ("question: " + test["QuestionText"] + " answer: " + test["MC_Answer"]
         + " correct: " + test["is_correct"].map({1: "yes", 0: "no"})
         + " explanation: " + test["StudentExplanation"]).to_numpy(dtype=object)
deberta_proba = np.zeros((len(texts), len(classes)))
# texts of similar length share a batch, which saves padding
order = np.argsort([len(t) for t in texts], kind="stable")
with torch.no_grad():
    for i in range(0, len(order), 64):
        rows = order[i:i + 64]
        batch = tokenizer(list(texts[rows]), truncation=True, padding=True,
                          return_tensors="pt").to(device)
        deberta_proba[rows] = deberta(**batch).logits.float().softmax(dim=1).cpu().numpy()

proba = DEBERTA_WEIGHT * deberta_proba + (1 - DEBERTA_WEIGHT) * classic_proba

# EDA rules: True/False must match is_correct, and the label must have been seen for the question
labels_per_question = train.groupby("QuestionId")["target"].agg(set).to_dict()
label_is_true = np.array([c.startswith("True") for c in classes])
allowed = label_is_true[None, :] == test["is_correct"].to_numpy().astype(bool)[:, None]
allowed &= np.array([[c in labels_per_question.get(q, set()) for c in classes]
                     for q in test["QuestionId"]])
proba[~allowed] -= 1.0

top3 = np.argsort(-proba, axis=1)[:, :3]
submission = pd.DataFrame({
    "row_id": test["row_id"],
    "Category:Misconception": [" ".join(classes[row]) for row in top3],
})
submission.to_csv("submission.csv", index=False)
print(submission.head())
