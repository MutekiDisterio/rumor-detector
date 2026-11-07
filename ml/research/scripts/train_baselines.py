"""
Експерименти з базовою лінією (правила) і TF-IDF + LogReg.
Experiments with the baseline (rules) and TF-IDF + LogReg.

  • Оцінка leave-one-event-out: тренуємо на N-1 подіях, тестуємо на події, якої модель не бачила
    Leave-one-event-out evaluation: train on N-1 events, test on the unseen event
  • Зберігає results/experiments.json (для сторінки «Дослідження») і models/tfidf_logreg.joblib
    Saves results/experiments.json (for the "Research" page) and models/tfidf_logreg.joblib

Запуск / Run:
  python train_baselines.py --csv ../../../data/pheme.csv
"""
import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.pipeline import Pipeline

# Ті самі правила, що й у сервісі / Same rules as in the service
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "service"))
from app.predictors.rules import RulesPredictor  # noqa: E402


def build_tfidf() -> Pipeline:
    return Pipeline([
        ("tfidf", TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, max_features=50_000,
                                  sublinear_tf=True)),
        ("clf", LogisticRegression(max_iter=2000, class_weight="balanced", C=2.0)),
    ])


def metrics(y_true, y_pred) -> dict:
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4),
            "accuracy": round(accuracy_score(y_true, y_pred), 4)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, type=Path)
    ap.add_argument("--results", type=Path, default=ROOT / "research" / "results" / "experiments.json")
    ap.add_argument("--models", type=Path, default=ROOT / "models")
    args = ap.parse_args()

    df = pd.read_csv(args.csv).dropna(subset=["text"])
    events = sorted(df["event"].unique())
    print(f"Записів / Rows: {len(df)}, подій / events: {len(events)}")

    rules = RulesPredictor()
    all_true, pred_rules, pred_tfidf = [], [], []
    per_event = []

    for ev in events:
        train, test = df[df["event"] != ev], df[df["event"] == ev]
        if train["label"].nunique() < 2 or test.empty:
            continue

        y_rules = [int(rules.predict_proba(t)[0] >= 0.5) for t in test["text"]]
        model = build_tfidf().fit(train["text"], train["label"])
        y_tfidf = model.predict(test["text"]).tolist()

        all_true += test["label"].tolist()
        pred_rules += y_rules
        pred_tfidf += y_tfidf
        per_event.append({
            "event": ev, "size": len(test),
            "rules": metrics(test["label"], y_rules)["f1"],
            "tfidf_logreg": metrics(test["label"], y_tfidf)["f1"],
        })
        print(f"  [{ev:>20}] F1 rules={per_event[-1]['rules']:.3f}  tfidf={per_event[-1]['tfidf_logreg']:.3f}")

    # Фінальна модель на всіх даних — для сервісу / Final model on all data — for the service
    final = build_tfidf().fit(df["text"], df["label"])
    args.models.mkdir(parents=True, exist_ok=True)
    joblib.dump(final, args.models / "tfidf_logreg.joblib")

    # Найсильніші слова / Strongest tokens
    names = final.named_steps["tfidf"].get_feature_names_out()
    coef = final.named_steps["clf"].coef_[0]
    order = np.argsort(coef)
    top_rumor = [{"token": names[i], "weight": round(float(coef[i]), 3)} for i in order[::-1][:20]]
    top_non = [{"token": names[i], "weight": round(float(coef[i]), 3)} for i in order[:20]]

    results = {
        "evaluation": "leave-one-event-out",
        "models": [
            {"name": "rules", **metrics(all_true, pred_rules)},
            {"name": "tfidf_logreg", **metrics(all_true, pred_tfidf)},
        ],
        "perEvent": per_event,
        "confusion": {
            "rules": confusion_matrix(all_true, pred_rules, labels=[0, 1]).tolist(),
            "tfidf_logreg": confusion_matrix(all_true, pred_tfidf, labels=[0, 1]).tolist(),
        },
        "topTokens": {"rumor": top_rumor, "nonRumor": top_non},
    }
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nПідсумок / Summary:")
    for m in results["models"]:
        print(f"  {m['name']:>14}: P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f}")
    print(f"Збережено / Saved: {args.results}, {args.models / 'tfidf_logreg.joblib'}")


if __name__ == "__main__":
    main()
