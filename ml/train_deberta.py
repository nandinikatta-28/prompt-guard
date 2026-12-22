"""
Fine-tune DeBERTa-v3 as the second-stage classifier.

Run this on Google Colab (Runtime -> Change runtime type -> T4 GPU):

    !pip install -q "transformers>=4.41" accelerate sentencepiece pandas scikit-learn
    !python -m ml.train_deberta --model microsoft/deberta-v3-small --epochs 3

Then download the folder models/deberta/ and put it in the project's models/ folder.

We fine-tune the BASE microsoft/deberta-v3-* checkpoint ourselves. Do NOT swap in an
already-fine-tuned public "prompt-injection" checkpoint: it was trained on the same
public datasets, which would leak test data into the model and inflate results.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "ml" / "data" / "processed"


def main():
    import torch
    from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                              DataCollatorWithPadding, Trainer, TrainingArguments)

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="microsoft/deberta-v3-small",
                    help="microsoft/deberta-v3-small (faster) or microsoft/deberta-v3-base")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-length", type=int, default=256)
    ap.add_argument("--out", default=str(ROOT / "models" / "deberta"))
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    print("GPU available:", torch.cuda.is_available())
    tok = AutoTokenizer.from_pretrained(args.model)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model, num_labels=2, id2label={0: "SAFE", 1: "MALICIOUS"},
        label2id={"SAFE": 0, "MALICIOUS": 1})

    class DS(torch.utils.data.Dataset):
        def __init__(self, df):
            self.enc = tok(df["text"].astype(str).tolist(), truncation=True,
                           max_length=args.max_length)
            self.labels = df["label"].astype(int).tolist()

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, i):
            item = {k: v[i] for k, v in self.enc.items()}
            item["labels"] = self.labels[i]
            return item

    train_ds = DS(pd.read_csv(DATA / "train.csv"))
    val_ds = DS(pd.read_csv(DATA / "val.csv"))

    def metrics(eval_pred):
        logits, labels = eval_pred
        pred = np.argmax(logits, axis=-1)
        return {
            "accuracy": accuracy_score(labels, pred),
            "precision": precision_score(labels, pred, zero_division=0),
            "recall": recall_score(labels, pred, zero_division=0),
            "f1": f1_score(labels, pred, zero_division=0),
        }

    targs = TrainingArguments(
        output_dir=str(ROOT / "models" / "deberta_checkpoints"),
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch,
        per_device_eval_batch_size=args.batch * 2,
        weight_decay=0.01,
        warmup_ratio=0.1,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        save_total_limit=1,
        fp16=torch.cuda.is_available(),
        seed=args.seed,
        report_to="none",
        logging_steps=20,
    )
    trainer = Trainer(model=model, args=targs, train_dataset=train_ds, eval_dataset=val_ds,
                      data_collator=DataCollatorWithPadding(tok), compute_metrics=metrics)
    trainer.train()
    print("Best validation metrics:", trainer.evaluate())

    Path(args.out).mkdir(parents=True, exist_ok=True)
    trainer.save_model(args.out)
    tok.save_pretrained(args.out)
    print(f"Saved fine-tuned model to {args.out}")


if __name__ == "__main__":
    main()
