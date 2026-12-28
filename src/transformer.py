"""Fine-tuning a pre-trained transformer (DeBERTa-v3) on the 65 target labels."""
import math
import time

import numpy as np
import torch
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)


def get_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def build_text(df):
    """Question, chosen answer, its correctness and the explanation as one string per row.

    Expects the is_correct column from src.data.preprocess.
    """
    correct = df["is_correct"].map({1: "yes", 0: "no"})
    explanation = df["StudentExplanation"].fillna("")
    return ("question: " + df["QuestionText"] + " answer: " + df["MC_Answer"]
            + " correct: " + correct + " explanation: " + explanation).tolist()


def fit_transformer(train_df, all_labels, model_name, epochs, lr, batch_size,
                    max_length, seed, out_dir, max_steps=None):
    """Fine-tune model_name on train_df["target"], save it to out_dir.

    Returns the training time per step in seconds. max_steps stops early (smoke test).
    """
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    device = get_device()

    # the length limit is saved with the tokenizer, so prediction uses the same one
    tokenizer = AutoTokenizer.from_pretrained(model_name, model_max_length=max_length)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name, num_labels=len(all_labels),
        id2label=dict(enumerate(all_labels)),
        label2id={label: i for i, label in enumerate(all_labels)},
    )
    # DeBERTa-v3 weights are stored in fp16, training them that way gives NaN losses
    model = model.float().to(device).train()

    texts = np.array(build_text(train_df), dtype=object)
    y = train_df["target"].map(model.config.label2id).to_numpy()

    total_steps = epochs * math.ceil(len(texts) / batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    schedule = get_linear_schedule_with_warmup(optimizer, total_steps // 10, total_steps)
    # mixed precision only on NVIDIA GPUs: faster there, not needed elsewhere
    use_fp16 = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

    step, start = 0, time.time()
    for epoch in range(epochs):
        order = rng.permutation(len(texts))
        for i in range(0, len(order), batch_size):
            rows = order[i:i + batch_size]
            batch = tokenizer(list(texts[rows]), truncation=True, padding=True,
                              return_tensors="pt").to(device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=use_fp16):
                logits = model(**batch).logits
            loss = torch.nn.functional.cross_entropy(
                logits.float(), torch.as_tensor(y[rows], device=device))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"loss is {loss.item()} at step {step}")

            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
            schedule.step()

            step += 1
            if step % 50 == 0:
                print(f"epoch {epoch + 1} step {step}/{total_steps} loss {loss.item():.3f} "
                      f"{(time.time() - start) / step:.2f} s/step", flush=True)
            if step == max_steps:
                break
        if step == max_steps:
            break

    seconds_per_step = (time.time() - start) / step
    model.save_pretrained(out_dir)
    tokenizer.save_pretrained(out_dir)
    return seconds_per_step


@torch.no_grad()
def predict_transformer(model_dir, df, batch_size=64):
    """Class probabilities, rows x labels, columns in the all_labels order of training."""
    device = get_device()
    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model = model.float().to(device).eval()

    texts = np.array(build_text(df), dtype=object)
    proba = np.zeros((len(texts), model.config.num_labels), dtype=np.float32)
    # texts of similar length share a batch, which saves padding
    order = np.argsort([len(t) for t in texts], kind="stable")
    for i in range(0, len(order), batch_size):
        rows = order[i:i + batch_size]
        batch = tokenizer(list(texts[rows]), truncation=True, padding=True,
                          return_tensors="pt").to(device)
        proba[rows] = model(**batch).logits.float().softmax(dim=1).cpu().numpy()
    return proba
