"""Train the transformer on a GPU (Colab or Kaggle) and save its probabilities.

    python train_transformer.py --mode smoke     200 steps, checks the pipeline and estimates the time
    python train_transformer.py --mode fold0     train on folds 1-4, predict fold 0 (model choices)
    python train_transformer.py --mode holdout   train on all folds, predict the hold-out (final score)
    python train_transformer.py --mode full      train on all of train.csv (Kaggle submission)
"""
import argparse
import math
from pathlib import Path

import numpy as np

from src.data import find_correct_answers, load_clean_train, make_splits, preprocess
from src.models import allowed_mask, top3_from_proba
from src.transformer import fit_transformer, predict_transformer
from src.utils import map_at_3


def select_rows(mode, train):
    """(rows to train on, rows to predict or None), with is_correct learned from the first part."""
    if mode == "full":
        fit_df, pred_df = train, None
    else:
        tr, holdout, fold_ids = make_splits(train)
        if mode == "holdout":
            fit_df, pred_df = tr, holdout
        else:  # fold0 and smoke
            fit_df, pred_df = tr[fold_ids != 0], tr[fold_ids == 0]
    correct_answers = find_correct_answers(fit_df)
    fit_df = preprocess(fit_df, correct_answers)
    if pred_df is not None:
        pred_df = preprocess(pred_df, correct_answers)
    return fit_df, pred_df


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=["smoke", "fold0", "holdout", "full"], required=True)
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--model-name", default="microsoft/deberta-v3-base")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-steps", type=int, default=200)
    args = parser.parse_args()

    train = load_clean_train(args.data_dir)
    all_labels = sorted(train["target"].unique())
    fit_df, pred_df = select_rows(args.mode, train)
    smoke = args.mode == "smoke"
    if smoke:
        pred_df = pred_df.sample(500, random_state=args.seed)

    model_dir = Path("models") / f"deberta_{args.mode}"
    seconds = fit_transformer(
        fit_df, all_labels, model_name=args.model_name, epochs=args.epochs, lr=args.lr,
        batch_size=args.batch_size, max_length=args.max_length, seed=args.seed,
        out_dir=model_dir, max_steps=args.smoke_steps if smoke else None)
    steps = args.epochs * math.ceil(len(fit_df) / args.batch_size)
    print(f"{seconds:.2f} s/step, a complete training of {steps} steps takes "
          f"about {seconds * steps / 3600:.1f} h")
    if pred_df is None:
        return

    proba = predict_transformer(model_dir, pred_df)
    labels_per_question = fit_df.groupby("QuestionId")["target"].agg(set).to_dict()
    top3 = top3_from_proba(proba, np.array(all_labels),
                           allowed_mask(pred_df, all_labels, labels_per_question))
    print(f"{args.mode} MAP@3 with EDA rules: {map_at_3(pred_df['target'], top3):.4f}")
    if not smoke:
        Path("artifacts").mkdir(exist_ok=True)
        np.savez_compressed(f"artifacts/deberta_{args.mode}.npz", proba=proba,
                            row_id=pred_df["row_id"].to_numpy(), labels=np.array(all_labels, dtype=str))


if __name__ == "__main__":
    main()
