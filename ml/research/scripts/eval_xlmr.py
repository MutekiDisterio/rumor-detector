"""
Чесне порівняння трьох моделей на ОДНІЙ відкладеній події (тій, що XLM-R не бачила в Colab).
Fair comparison of all three models on ONE held-out event (the one XLM-R never saw in Colab).

  • rules        — без навчання / no training
  • tfidf_logreg — тренується тут на всіх подіях, крім тестової / trained here on all events except the test one
  • xlmr         — готова модель з ml/models/xlmr (інференс на CPU) / ready model from ml/models/xlmr (CPU inference)

Результат дописується в results/experiments.json у блок "heldOut" (сторінка «Дослідження» його показує).
The result is added to results/experiments.json under "heldOut" (shown on the "Research" page).

Запуск — з venv ML-сервісу, бо там є torch і transformers:
Run with the ML service venv, because it has torch and transformers:
  cd ml/service
  .venv\\Scripts\\activate
  python ../research/scripts/eval_xlmr.py --csv ../../data/pheme.csv --test-event charliehebdo
"""
import argparse
import csv
import json
import sys
import time
from pathlib import Path

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "service"))
from app.predictors.rules import RulesPredictor  # noqa: E402


def load_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [r for r in csv.DictReader(f) if r["text"].strip()]


def metrics(y_true, y_pred) -> dict:
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"precision": round(float(p), 4), "recall": round(float(r), 4), "f1": round(float(f1), 4),
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4)}


def predict_xlmr(texts: list[str], model_dir: Path, batch_size: int = 32) -> list[int]:
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()

    preds: list[int] = []
    started = time.time()
    for i in range(0, len(texts), batch_size):
        batch = texts[i:i + batch_size]
        inputs = tokenizer(batch, truncation=True, max_length=128, padding=True, return_tensors="pt")
        with torch.no_grad():
            logits = model(**inputs).logits
        preds += logits.argmax(dim=-1).tolist()
        done = min(i + batch_size, len(texts))
        print(f"\r  XLM-R: {done}/{len(texts)}  ({time.time() - started:.0f} с / s)", end="", flush=True)
    print()
    return preds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, type=Path)
    ap.add_argument("--test-event", default="charliehebdo")
    ap.add_argument("--xlmr-dir", type=Path, default=ROOT / "models" / "xlmr")
    ap.add_argument("--results", type=Path, default=ROOT / "research" / "results" / "experiments.json")
    args = ap.parse_args()

    rows = load_csv(args.csv)
    train = [r for r in rows if r["event"] != args.test_event]
    test = [r for r in rows if r["event"] == args.test_event]
    if not test:
        sys.exit(f"Подію '{args.test_event}' не знайдено / Event not found")
    y_test = [int(r["label"]) for r in test]
    texts = [r["text"] for r in test]
    print(f"Тестова подія / Test event: {args.test_event} ({len(test)} гілок / threads)")

    # 1. Правила / Rules
    rules = RulesPredictor()
    pred_rules = [int(rules.predict_proba(t)[0] >= 0.5) for t in texts]

    # 2. TF-IDF — ті самі гіперпараметри, що в train_baselines.py / same hyperparameters as train_baselines.py
    tfidf = Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, max_features=50_000, sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", C=2.0)),
    ]).fit([r["text"] for r in train], [int(r["label"]) for r in train])
    pred_tfidf = tfidf.predict(texts).tolist()

    # 3. XLM-R
    pred_xlmr = predict_xlmr(texts, args.xlmr_dir)

    preds = {"rules": pred_rules, "tfidf_logreg": pred_tfidf, "xlmr": pred_xlmr}
    held_out = {
        "event": args.test_event,
        "size": len(test),
        "models": [{"name": n, **metrics(y_test, p)} for n, p in preds.items()],
        "confusion": {n: confusion_matrix(y_test, p, labels=[0, 1]).tolist() for n, p in preds.items()},
    }

    results = json.loads(args.results.read_text(encoding="utf-8")) if args.results.exists() else {}
    results["heldOut"] = held_out
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\nПорівняння на «{args.test_event}» / Comparison on '{args.test_event}':")
    print(f"  {'модель':>14}  {'P':>6} {'R':>6} {'F1':>6} {'Acc':>6}")
    for m in held_out["models"]:
        print(f"  {m['name']:>14}  {m['precision']:.3f} {m['recall']:.3f} {m['f1']:.3f} {m['accuracy']:.3f}")
    print(f"Збережено / Saved: {args.results}")


if __name__ == "__main__":
    main()
