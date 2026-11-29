"""
Чи допомагають реакції РАНО, поки чутка ще не поширилася?
Do reactions help EARLY, before the rumour has spread?

Раніше бралися всі відповіді, навіть через добу. Тут — лише раннє вікно:
Before, all replies were used, even a day later. Here only an early window:
  k10  — перші 10 відповідей (за часом) / first 10 replies (by time)
  t30  — відповіді за перші 30 хвилин / replies within the first 30 minutes

Варіанти (усі — LR за спільним протоколом evalkit.py) / Variants (all LR, shared protocol):
  text                    — лише TF-IDF тексту поста (= tfidf_lr) / post text TF-IDF only
  text+feats_<w>          — + 9 ознак реакцій, пораховані лише у вікні / + 9 reaction features computed in the window
  text+feats+replies_<w>  — + TF-IDF самого тексту ранніх відповідей / + TF-IDF of the early replies' text
  text+all_reactions      — довідково: усі відповіді, як раніше / reference: all replies, as before

Кожен варіант порівнюється з «text» парним bootstrap (2000 повторів).
Each variant is compared with "text" by paired bootstrap (2000 resamples).
Результат → блок "early" у results/experiments.json.
Output → the "early" block in results/experiments.json.

Запуск / Run (з ml/research), ~5 хв / min:
  python scripts/train_early.py --json ../../data/pheme_threads.json
"""
import argparse
import json
import math
import re
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

import evalkit as ek
from train_reactions import DENY_RE, DOUBT_RE, URL_RE

C_GRID = [0.25, 0.5, 1.0, 2.0, 4.0]
WINDOWS = {"k10": ("count", 10), "t30": ("minutes", 30)}
NO_REPLY_MIN = 24 * 60  # «немає відповіді» = доба / "no reply" = a day
MENTION_RE = re.compile(r"@\w+")

EARLY_FEATURES = [
    "reply_count_log",       # log(1 + відповідей у вікні / replies in the window)
    "question_share",        # частка з «?» / share with "?"
    "doubt_share",           # частка із сумнівом / share with doubt
    "deny_share",            # частка із запереченням / share with denial
    "first_reply_min_log",   # log(1 + хв до першої відповіді) / minutes to the first reply
    "window_span_min_log",   # log(1 + хв до останньої відповіді у вікні) — швидкість / minutes to the last reply in the window — speed
    "author_followers_log",  # відомо одразу / known immediately
    "author_verified",
    "source_has_url",
]


def _t(value):
    try:
        return datetime.fromisoformat(value)
    except (TypeError, ValueError):
        return None


def early_replies(thread: dict, kind: str, limit: int) -> list[tuple[float, str]]:
    """
    Відповіді в ранньому вікні: [(хвилин від поста, текст)], за часом.
    Replies in the early window: [(minutes since the post, text)], by time.
    """
    src = _t(thread["createdAt"])
    items = []
    for r in thread["replies"]:
        rt = _t(r["createdAt"])
        if src and rt:
            items.append((max((rt - src).total_seconds() / 60, 0.0), r["text"]))
    items.sort(key=lambda x: x[0])
    if kind == "count":
        return items[:limit]
    return [x for x in items if x[0] <= limit]


def early_features(thread: dict, window: list[tuple[float, str]]) -> list[float]:
    n = len(window)
    texts = [x[1] for x in window]
    share = (lambda cond: sum(1 for x in texts if cond(x)) / n) if n else (lambda cond: 0.0)
    first = window[0][0] if n else NO_REPLY_MIN
    span = window[-1][0] if n else NO_REPLY_MIN
    return [
        math.log1p(n),
        share(lambda x: "?" in x),
        share(lambda x: bool(DOUBT_RE.search(x))),
        share(lambda x: bool(DENY_RE.search(x))),
        math.log1p(first),
        math.log1p(span),
        math.log1p(thread.get("authorFollowers", 0)),
        float(bool(thread.get("authorVerified"))),
        float(bool(URL_RE.search(thread["text"]))),
    ]


def replies_text(window: list[tuple[float, str]]) -> str:
    # @згадки прибираємо: це імена, а не зміст / @mentions removed: they are names, not content
    return " ".join(MENTION_RE.sub(" ", URL_RE.sub(" urltoken ", t)) for _, t in window)


def tfidf() -> TfidfVectorizer:
    return TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, max_features=50_000, sublinear_tf=True)


def make_fn(feat_col: str | None, reply_col: str | None):
    """Модель «текст [+ ознаки вікна] [+ текст відповідей]» / "text [+ window features] [+ reply text]"."""
    def fn(train, test, C):
        v = tfidf()
        blocks_tr, blocks_te = [v.fit_transform(train["text"])], [v.transform(test["text"])]
        if feat_col:
            sc = StandardScaler()
            blocks_tr.append(csr_matrix(sc.fit_transform(np.vstack(train[feat_col].to_numpy()))))
            blocks_te.append(csr_matrix(sc.transform(np.vstack(test[feat_col].to_numpy()))))
        if reply_col:
            rv = tfidf()
            blocks_tr.append(rv.fit_transform(train[reply_col]))
            blocks_te.append(rv.transform(test[reply_col]))
        X_tr, X_te = hstack(blocks_tr).tocsr(), hstack(blocks_te).tocsr()
        clf = LogisticRegression(max_iter=3000, class_weight="balanced", C=C)
        return clf.fit(X_tr, train["label"]).predict_proba(X_te)[:, 1]
    return fn


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, type=Path)
    ap.add_argument("--results", type=Path, default=ek.RESULTS / "experiments.json")
    ap.add_argument("--n", type=int, default=2000)
    args = ap.parse_args()

    df = ek.load_threads(args.json)
    records = df.to_dict("records")
    window_stats = {}
    for w, (kind, limit) in WINDOWS.items():
        wins = [early_replies(t, kind, limit) for t in records]
        df[f"feats_{w}"] = [early_features(t, win) for t, win in zip(records, wins)]
        df[f"replies_{w}"] = [replies_text(win) for win in wins]
        counts = np.array([len(x) for x in wins])
        window_stats[w] = {"meanReplies": round(float(counts.mean()), 2),
                           "noReplyShare": round(float((counts == 0).mean()), 4)}
    total = np.array([len(t["replies"]) for t in records])
    window_stats["all"] = {"meanReplies": round(float(total.mean()), 2),
                           "noReplyShare": round(float((total == 0).mean()), 4)}
    print("Відповідей у вікні в середньому / mean replies in the window:",
          {k: v["meanReplies"] for k, v in window_stats.items()})

    variants = {}
    # «text» і «усі реакції» беремо з evaluate_baselines.py, щоб числа збігалися
    # "text" and "all reactions" are taken from evaluate_baselines.py so the numbers match
    for name, file in (("text", "tfidf_lr"), ("text+all_reactions", "tfidf_reactions")):
        path = ek.PRED_DIR / f"{file}.csv"
        if not path.exists():
            raise SystemExit(f"Спершу запустіть evaluate_baselines.py / Run evaluate_baselines.py first ({path.name})")
        variants[name] = pd.read_csv(path, dtype={"id": str})

    for w in WINDOWS:
        for name, fn in ((f"text+feats_{w}", make_fn(f"feats_{w}", None)),
                         (f"text+feats+replies_{w}", make_fn(f"feats_{w}", f"replies_{w}"))):
            t0 = time.time()
            print(f"\n== {name} ==")
            pred = ek.run_loeo(df, name, fn, C_GRID)
            ek.save_predictions(pred, name.replace("+", "_"))
            variants[name] = pred
            print(f"  → mean F1 = {ek.summarize(pred)['meanF1']:.3f} ({time.time() - t0:.0f} с / s)")

    print(f"\nПорівняння з «text» (bootstrap {args.n}) / Comparison with \"text\":")
    rows = []
    for name, pred in variants.items():
        s = ek.summarize(pred)
        row = {"name": name, "meanF1": s["meanF1"], "pooledF1": s["pooled"]["f1"], "perEvent": s["perEvent"]}
        if name != "text":
            row["vsText"] = ek.paired_bootstrap(pred, variants["text"], n=args.n)
            b = row["vsText"]
            mark = "✓ значуща / significant" if b["significant"] else "— випадкова / not significant"
            print(f"  {name:<26} F1={s['meanF1']:.3f}  Δ={b['diff']:+.3f} [{b['ciLow']:+.3f}; {b['ciHigh']:+.3f}]  {mark}")
        else:
            print(f"  {name:<26} F1={s['meanF1']:.3f}")
        rows.append(row)

    results = json.loads(args.results.read_text(encoding="utf-8")) if args.results.exists() else {}
    results["early"] = {"windows": {"k10": "перші 10 відповідей / first 10 replies",
                                    "t30": "перші 30 хвилин / first 30 minutes"},
                        "windowStats": window_stats, "features": EARLY_FEATURES, "variants": rows}
    args.results.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nЗбережено / Saved: {args.results} → \"early\"")


if __name__ == "__main__":
    main()
