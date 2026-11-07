"""
Дотренування XLM-RoBERTa на PHEME. Запускати в Google Colab (GPU T4).
Fine-tuning XLM-RoBERTa on PHEME. Run in Google Colab (T4 GPU).

  !pip install transformers datasets accelerate scikit-learn
  !python train_xlmr.py --csv pheme.csv --test-event charliehebdo --out xlmr

Після тренування скопіюйте папку xlmr/ у ml/models/xlmr/.
After training copy the xlmr/ folder to ml/models/xlmr/.
"""
import argparse

import numpy as np
import pandas as pd
from datasets import Dataset
from sklearn.metrics import precision_recall_fscore_support
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, Trainer,
                          TrainingArguments)

MODEL_NAME = "xlm-roberta-base"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--test-event", default="charliehebdo", help="подія для тесту / held-out event")
    ap.add_argument("--out", default="xlmr")
    ap.add_argument("--epochs", type=int, default=3)
    args = ap.parse_args()

    df = pd.read_csv(args.csv).dropna(subset=["text"])
    train_df, test_df = df[df["event"] != args.test_event], df[df["event"] == args.test_event]
    print(f"Train: {len(train_df)}, test ({args.test_event}): {len(test_df)}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    def tokenize(batch):
        return tokenizer(batch["text"], truncation=True, max_length=128, padding="max_length")

    train_ds = Dataset.from_pandas(train_df[["text", "label"]]).map(tokenize, batched=True)
    test_ds = Dataset.from_pandas(test_df[["text", "label"]]).map(tokenize, batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)

    def compute_metrics(pred):
        y_pred = np.argmax(pred.predictions, axis=-1)
        p, r, f1, _ = precision_recall_fscore_support(pred.label_ids, y_pred, average="macro", zero_division=0)
        return {"precision": p, "recall": r, "f1": f1}

    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir="checkpoints", num_train_epochs=args.epochs, learning_rate=2e-5,
            per_device_train_batch_size=16, per_device_eval_batch_size=32,
            eval_strategy="epoch", save_strategy="no", fp16=True, report_to="none",
        ),
        train_dataset=train_ds, eval_dataset=test_ds, compute_metrics=compute_metrics,
    )
    trainer.train()
    print("Метрики на тестовій події / Held-out event metrics:", trainer.evaluate())

    trainer.save_model(args.out)
    tokenizer.save_pretrained(args.out)
    print(f"Модель збережено / Model saved: {args.out}")


if __name__ == "__main__":
    main()
