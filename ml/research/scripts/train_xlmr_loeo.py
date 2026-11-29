"""
XLM-RoBERTa за тим самим протоколом, що й інші моделі (leave-one-event-out).
XLM-RoBERTa with the same protocol as the other models (leave-one-event-out).

Для кожної з 7 тестових подій / For each of the 7 test events:
  • тестова подія в навчанні НЕ бере участі (ні як train, ні як validation);
    the test event takes NO part in training (neither as train nor as validation);
  • з навчальних подій 15% гілок (стратифіковано) відкладається як validation —
    на ній підбирається поріг; решта 85% — навчання;
    15% of training-event threads (stratified) are held out as validation —
    the threshold is tuned there; the other 85% are for training;
  • гіперпараметри фіксовані заздалегідь (lr 2e-5, 3 епохи, batch 16, max_len 128),
    тест на них не впливає;
    hyperparameters are fixed in advance (lr 2e-5, 3 epochs, batch 16, max_len 128),
    the test does not influence them;
  • ймовірності тестової події одразу пишуться на Google Drive. Якщо Colab
    відключиться — перезапустіть ту саму команду, готові події буде пропущено.
    test-event probabilities are written to Google Drive right away. If Colab
    disconnects, rerun the same command — finished events are skipped.

Google Colab (GPU T4), ~5–8 хв на подію, ~45–60 хв усього / ~5–8 min per event, ~45–60 min total:
  from google.colab import drive; drive.mount('/content/drive')
  !pip install -q transformers datasets accelerate scikit-learn
  !python train_xlmr_loeo.py --csv pheme.csv --out /content/drive/MyDrive/rumor_xlmr

  # фінальна модель на всьому PHEME (для українських текстів і сайту), ~8 хв:
  # final model on all of PHEME (for Ukrainian texts and the site), ~8 min:
  !python train_xlmr_loeo.py --csv pheme.csv --out /content/drive/MyDrive/rumor_xlmr --final

Результат / Output:
  <out>/folds/<event>.csv   — прогнози по кожній події / per-event predictions
  <out>/xlmr.csv            — усі 7 подій разом → скопіюйте в ml/research/results/predictions/
                              all 7 events together → copy to ml/research/results/predictions/
  <out>/final/              — модель + threshold.json → скопіюйте в ml/models/xlmr/
                              model + threshold.json → copy to ml/models/xlmr/
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

MODEL_NAME = "xlm-roberta-base"
EXCLUDED_TEST_EVENTS = ("ebola-essien", "prince-toronto")
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)
HPARAMS = {"lr": 2e-5, "epochs": 3, "batch": 16, "max_len": 128, "val_share": 0.15}
SEED = 42


def macro_f1(y, p) -> float:
    s = []
    for c in (0, 1):
        tp = np.sum((p == c) & (y == c)); fp = np.sum((p == c) & (y != c)); fn = np.sum((p != c) & (y == c))
        d = 2 * tp + fp + fn
        s.append(2 * tp / d if d else 0.0)
    return float(np.mean(s))


def best_threshold(y, prob) -> float:
    best_t, best_f = 0.5, -1.0
    for t in THRESHOLDS:
        f = macro_f1(y, (prob >= t).astype(int))
        if f > best_f + 1e-9 or (abs(f - best_f) <= 1e-9 and abs(t - 0.5) < abs(best_t - 0.5)):
            best_t, best_f = float(t), f
    return best_t


def load(csv: str) -> pd.DataFrame:
    df = pd.read_csv(csv, dtype={"id": str})
    df["text"] = df["text"].fillna("")
    return df[df["text"].str.strip() != ""].reset_index(drop=True)  # як у evalkit.load_threads


def train_and_predict(train_df: pd.DataFrame, predict_dfs: list[pd.DataFrame], save_dir: str | None = None):
    """
    Навчає XLM-R на train_df (з відкладеною validation) і повертає поріг та ймовірності.
    Trains XLM-R on train_df (with a held-out validation) and returns the threshold and probabilities.
    """
    import torch
    from datasets import Dataset
    from sklearn.model_selection import train_test_split
    from transformers import (AutoModelForSequenceClassification, AutoTokenizer, Trainer,
                              TrainingArguments, set_seed)

    set_seed(SEED)
    tr, va = train_test_split(train_df, test_size=HPARAMS["val_share"], stratify=train_df["label"],
                              random_state=SEED)
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)

    def ds(frame):
        d = Dataset.from_pandas(frame[["text", "label"]].reset_index(drop=True))
        return d.map(lambda b: tok(b["text"], truncation=True, max_length=HPARAMS["max_len"],
                                   padding="max_length"), batched=True)

    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=2)
    trainer = Trainer(
        model=model,
        args=TrainingArguments(
            output_dir="/content/tmp_ckpt", num_train_epochs=HPARAMS["epochs"],
            learning_rate=HPARAMS["lr"], per_device_train_batch_size=HPARAMS["batch"],
            per_device_eval_batch_size=64, eval_strategy="no", save_strategy="no",
            fp16=torch.cuda.is_available(), report_to="none", seed=SEED, logging_steps=50,
        ),
        train_dataset=ds(tr),
    )
    trainer.train()

    def proba(frame):
        logits = trainer.predict(ds(frame)).predictions
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        return (e / e.sum(axis=1, keepdims=True))[:, 1]

    thr = best_threshold(va["label"].to_numpy(), proba(va))
    probs = [proba(f) for f in predict_dfs]

    if save_dir:
        trainer.save_model(save_dir)
        tok.save_pretrained(save_dir)
        Path(save_dir, "threshold.json").write_text(json.dumps({"threshold": thr, **HPARAMS}, indent=2))

    del trainer, model
    torch.cuda.empty_cache()
    return thr, probs


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--final", action="store_true", help="навчити на всьому PHEME / train on all of PHEME")
    args = ap.parse_args()

    df = load(args.csv)
    out = Path(args.out)
    (out / "folds").mkdir(parents=True, exist_ok=True)

    if args.final:
        thr, _ = train_and_predict(df, [], save_dir=str(out / "final"))
        print(f"Фінальна модель / Final model → {out / 'final'} (поріг / threshold {thr:.2f})")
        return

    events = sorted(e for e in df["event"].unique() if e not in EXCLUDED_TEST_EVENTS)
    for ev in events:
        path = out / "folds" / f"{ev}.csv"
        if path.exists():
            print(f"[{ev}] вже є — пропускаю / already done — skipping")
            continue
        train = df[df["event"] != ev].reset_index(drop=True)
        test = df[df["event"] == ev].reset_index(drop=True)
        print(f"\n[{ev}] train={len(train)} test={len(test)}")
        thr, (prob,) = train_and_predict(train, [test])
        part = pd.DataFrame({"id": test["id"], "event": ev, "label": test["label"],
                             "prob": np.round(prob, 6), "threshold": thr,
                             "pred": (prob >= thr).astype(int), "param": ""})
        part.to_csv(path, index=False)
        print(f"[{ev}] поріг / threshold={thr:.2f}  F1={macro_f1(part['label'].to_numpy(), part['pred'].to_numpy()):.3f}"
              f"  (@0.5: {macro_f1(part['label'].to_numpy(), (prob >= 0.5).astype(int)):.3f})")

    done = [out / "folds" / f"{e}.csv" for e in events]
    if all(p.exists() for p in done):
        allp = pd.concat([pd.read_csv(p, dtype={"id": str}) for p in done], ignore_index=True)
        allp.to_csv(out / "xlmr.csv", index=False)
        per = [macro_f1(g["label"].to_numpy(), g["pred"].to_numpy()) for _, g in allp.groupby("event")]
        print(f"\nУсі 7 подій готові / All 7 events done: середній F1 / mean F1 = {np.mean(per):.3f} → {out / 'xlmr.csv'}")


if __name__ == "__main__":
    main()
