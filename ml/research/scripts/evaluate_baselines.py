"""
Чесна переоцінка класичних моделей за спільним протоколом (evalkit.py).
Honest re-evaluation of the classic models with the shared protocol (evalkit.py).

Моделі / Models:
  dummy            — завжди «не чутка» / always "not a rumour"
  rules            — ручні правила (поріг підбирається на навчальних подіях) / hand rules (threshold tuned on training events)
  style_lr         — LR на 9 стильових ознаках / LR on 9 style features
  tfidf_lr         — TF-IDF + LR
  tfidf_reactions  — TF-IDF + усі реакції (для порівняння з ранніми) / TF-IDF + all reactions (reference for early ones)

Прогнози з ймовірностями → results/predictions/<model>.csv.
Таблицю й bootstrap рахує compare_models.py.
Predictions with probabilities → results/predictions/<model>.csv.
The table and bootstrap are computed by compare_models.py.

Запуск / Run (з ml/research), ~5–10 хв / min:
  python scripts/evaluate_baselines.py --json ../../data/pheme_threads.json
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import evalkit as ek
from train_ablation import style_features          # 9 стильових ознак / 9 style features
from train_reactions import reaction_features      # 9 ознак реакцій / 9 reaction features

sys.path.insert(0, str(ek.ROOT / "service"))
from app.predictors.rules import RulesPredictor  # noqa: E402

C_GRID = [0.25, 0.5, 1.0, 2.0, 4.0]


def make_tfidf() -> TfidfVectorizer:
    return TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, max_features=50_000, sublinear_tf=True)


def make_lr(C: float) -> LogisticRegression:
    return LogisticRegression(max_iter=3000, class_weight="balanced", C=C)


# --- Функції моделей: (train, test, параметр) → ймовірності / model functions ---
def dummy_fn(train, test, _):
    return np.zeros(len(test))


_rules = RulesPredictor()


def rules_fn(train, test, _):
    return np.array([_rules.predict_proba(t)[0] for t in test["text"]])


def style_fn(train, test, C):
    sc = StandardScaler()
    X_tr = sc.fit_transform(np.vstack(train["style"].to_numpy()))
    X_te = sc.transform(np.vstack(test["style"].to_numpy()))
    return make_lr(C).fit(X_tr, train["label"]).predict_proba(X_te)[:, 1]


def tfidf_fn(train, test, C):
    vec = make_tfidf()
    X_tr, X_te = vec.fit_transform(train["text"]), vec.transform(test["text"])
    return make_lr(C).fit(X_tr, train["label"]).predict_proba(X_te)[:, 1]


def tfidf_reactions_fn(train, test, C):
    vec, sc = make_tfidf(), StandardScaler()
    R_tr = csr_matrix(sc.fit_transform(np.vstack(train["react"].to_numpy())))
    R_te = csr_matrix(sc.transform(np.vstack(test["react"].to_numpy())))
    X_tr = hstack([vec.fit_transform(train["text"]), R_tr]).tocsr()
    X_te = hstack([vec.transform(test["text"]), R_te]).tocsr()
    return make_lr(C).fit(X_tr, train["label"]).predict_proba(X_te)[:, 1]


MODELS = {
    # назва: (функція, сітка параметрів, чи підбирати поріг) / name: (function, grid, tune threshold)
    "dummy": (dummy_fn, [None], False),
    "rules": (rules_fn, [None], True),
    "style_lr": (style_fn, C_GRID, True),
    "tfidf_lr": (tfidf_fn, C_GRID, True),
    "tfidf_reactions": (tfidf_reactions_fn, C_GRID, True),
}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, type=Path)
    ap.add_argument("--only", nargs="*", help="лише ці моделі / only these models")
    args = ap.parse_args()

    df = ek.load_threads(args.json)
    df["style"] = [style_features(t) for t in df["text"]]
    df["react"] = [reaction_features(t) for t in df.to_dict("records")]
    print(f"Гілок / Threads: {len(df)}; тестові події / test events: {ek.test_events(df)}")

    for name, (fn, grid, tune) in MODELS.items():
        if args.only and name not in args.only:
            continue
        t0 = time.time()
        print(f"\n== {name} ==")
        pred = ek.run_loeo(df, name, fn, grid, tune_threshold=tune)
        path = ek.save_predictions(pred, name)
        s = ek.summarize(pred)
        print(f"  → середній F1 по подіях / mean per-event F1 = {s['meanF1']:.3f} "
              f"(при порозі 0,5 / at 0.5: {s['meanF1At05']:.3f}); pooled F1 = {s['pooled']['f1']:.3f}; "
              f"{time.time() - t0:.0f} с / s → {path.name}")

    print("\nДалі / Next: python scripts/compare_models.py")


if __name__ == "__main__":
    main()
