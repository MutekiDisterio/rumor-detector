"""
Питання 2 курсової: що важливіше — текст поста чи реакції на нього?
Coursework question 2: what matters more — the post text or the reactions to it?

Порівнюються три варіанти (усі — логістична регресія, оцінка leave-one-event-out):
Three variants are compared (all logistic regression, leave-one-event-out):
  • text       — TF-IDF тексту поста / TF-IDF of the post text
  • reactions  — лише ознаки реакцій і автора / reaction and author features only
  • combined   — текст + реакції / text + reactions

Результат дописується в results/experiments.json у блок "reactions".
The result is added to results/experiments.json under "reactions".

Запуск / Run (з ml/research, venv досліджень / research venv):
  python scripts/train_reactions.py --json ../../data/pheme_threads.json
"""
import argparse
import json
import math
import re
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]

# Слова сумніву та заперечення у відповідях / Doubt and denial words in replies
DOUBT_RE = re.compile(r"\b(is (this|it|that) true|really\??|source\??|confirm(ed)?\?|any proof|unconfirmed|"
                      r"not sure|is that right|citation)\b", re.I)
DENY_RE = re.compile(r"\b(fake|hoax|not true|false|lie|lies|wrong|debunked|untrue|bs|bullshit|photoshop(ped)?)\b", re.I)
URL_RE = re.compile(r"https?://\S+")

# Назви ознак (порядок важливий) / Feature names (order matters)
FEATURES = [
    "reply_count_log",       # log(1 + кількість відповідей / number of replies)
    "question_share",        # частка відповідей зі знаком «?» / share of replies with "?"
    "doubt_share",           # частка відповідей із сумнівом / share of replies expressing doubt
    "deny_share",            # частка відповідей із запереченням / share of replies expressing denial
    "first_reply_min_log",   # log(1 + хвилин до першої відповіді / minutes to first reply)
    "replies_first_hour",    # частка відповідей у першу годину / share of replies in the first hour
    "author_followers_log",  # log(1 + підписників автора / author followers)
    "author_verified",       # верифікований автор / verified author
    "source_has_url",        # у пості є посилання / the post has a link
]


def parse_time(value: str) -> datetime | None:
    try:
        return datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def reaction_features(t: dict) -> list[float]:
    replies = t["replies"]
    n = len(replies)
    texts = [r["text"] for r in replies]
    share = (lambda cond: sum(1 for x in texts if cond(x)) / n) if n else (lambda cond: 0.0)

    src_time = parse_time(t["createdAt"])
    deltas = []
    if src_time:
        for r in replies:
            rt = parse_time(r["createdAt"])
            if rt:
                deltas.append(max((rt - src_time).total_seconds() / 60, 0))
    first_reply = min(deltas) if deltas else 24 * 60  # немає відповідей → «доба» / no replies → "a day"
    first_hour = (sum(1 for d in deltas if d <= 60) / len(deltas)) if deltas else 0.0

    return [
        math.log1p(n),
        share(lambda x: "?" in x),
        share(lambda x: bool(DOUBT_RE.search(x))),
        share(lambda x: bool(DENY_RE.search(x))),
        math.log1p(first_reply),
        first_hour,
        math.log1p(t.get("authorFollowers", 0)),
        float(bool(t.get("authorVerified"))),
        float(bool(URL_RE.search(t["text"]))),
    ]


def metrics(y_true, y_pred) -> dict:
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"precision": round(float(p), 4), "recall": round(float(r), 4), "f1": round(float(f1), 4),
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4)}


def make_clf() -> LogisticRegression:
    return LogisticRegression(max_iter=3000, class_weight="balanced", C=2.0)


def fit_predict(variant: str, texts_tr, X_tr, y_tr, texts_te, X_te):
    """Тренує один варіант і повертає прогнози / Trains one variant and returns predictions."""
    if variant in ("text", "combined"):
        tfidf = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, max_features=50_000, sublinear_tf=True)
        T_tr, T_te = tfidf.fit_transform(texts_tr), tfidf.transform(texts_te)
    if variant in ("reactions", "combined"):
        scaler = StandardScaler()
        R_tr, R_te = csr_matrix(scaler.fit_transform(X_tr)), csr_matrix(scaler.transform(X_te))

    if variant == "text":
        A_tr, A_te = T_tr, T_te
    elif variant == "reactions":
        A_tr, A_te = R_tr, R_te
    else:
        A_tr, A_te = hstack([T_tr, R_tr]).tocsr(), hstack([T_te, R_te]).tocsr()

    return make_clf().fit(A_tr, y_tr).predict(A_te)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, type=Path)
    ap.add_argument("--results", type=Path, default=ROOT / "research" / "results" / "experiments.json")
    args = ap.parse_args()

    threads = json.loads(args.json.read_text(encoding="utf-8"))
    threads = [t for t in threads if t["text"].strip()]
    texts = np.array([t["text"] for t in threads], dtype=object)
    X = np.array([reaction_features(t) for t in threads])
    y = np.array([int(t["isRumor"]) for t in threads])
    events = np.array([t["event"] for t in threads])
    print(f"Гілок / Threads: {len(threads)}, ознак реакцій / reaction features: {X.shape[1]}")

    variants = ["text", "reactions", "combined"]
    all_true: list[int] = []
    all_pred = {v: [] for v in variants}
    per_event = []

    for ev in sorted(set(events)):
        tr, te = events != ev, events == ev
        if len(set(y[tr])) < 2:
            continue
        row = {"event": ev, "size": int(te.sum())}
        for v in variants:
            pred = fit_predict(v, texts[tr], X[tr], y[tr], texts[te], X[te])
            all_pred[v] += pred.tolist()
            row[v] = metrics(y[te], pred)["f1"]
        all_true += y[te].tolist()
        per_event.append(row)
        print(f"  [{ev:>20}] F1 text={row['text']:.3f}  reactions={row['reactions']:.3f}  combined={row['combined']:.3f}")

    # Ваги ознак реакцій на всіх даних (стандартизовані → порівнянні)
    # Reaction feature weights on all data (standardized → comparable)
    clf = make_clf().fit(StandardScaler().fit_transform(X), y)
    weights = sorted(
        ({"feature": f, "weight": round(float(w), 3)} for f, w in zip(FEATURES, clf.coef_[0])),
        key=lambda d: -abs(d["weight"]),
    )

    # Середні значення ознак для чуток і не-чуток / Mean feature values for rumours vs non-rumours
    means = [{"feature": f,
              "rumor": round(float(X[y == 1, i].mean()), 3),
              "nonRumor": round(float(X[y == 0, i].mean()), 3)} for i, f in enumerate(FEATURES)]

    block = {
        "evaluation": "leave-one-event-out",
        "models": [{"name": v, **metrics(all_true, all_pred[v])} for v in variants],
        "perEvent": per_event,
        "featureWeights": weights,
        "featureMeans": means,
    }

    results = json.loads(args.results.read_text(encoding="utf-8")) if args.results.exists() else {}
    results["reactions"] = block
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nПідсумок / Summary:")
    for m in block["models"]:
        print(f"  {m['name']:>10}: P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} Acc={m['accuracy']:.3f}")
    print("\nВаги ознак реакцій (+ → чутка) / Reaction feature weights (+ → rumour):")
    for w in weights:
        print(f"  {w['feature']:>22}: {w['weight']:+.3f}")
    print(f"\nЗбережено / Saved: {args.results}")


if __name__ == "__main__":
    main()
