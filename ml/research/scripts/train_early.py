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

Протокол після рецензії 30.11 / Protocol after the 30.11 review:
  • ОСНОВНИЙ варіант (оголошено заздалегідь): «текст + текст перших 10 відповідей» —
    він має змістове обґрунтування: відповіді людей містять сумніви й спростування.
    PRIMARY variant (declared in advance): "text + text of the first 10 replies".
  • Решта чотири ранні варіанти — аналіз чутливості з поправкою Holm.
    The other four early variants are a sensitivity analysis with the Holm correction.
  • Крива «скільки чекати»: N = 3, 5, 10, 20 відповідей.
    "How long to wait" curve: N = 3, 5, 10, 20 replies.
  • Розбір по подіях; ознака «0 відповідей» і окремий звіт для гілок, де відповіді є.
    Per-event breakdown; a "0 replies" feature and a separate report for threads with replies.
  • Якщо є xlmr_r10.csv (Colab, «пост </s> відповіді»), XLM-R з відповідями порівнюється з XLM-R без них.
    If xlmr_r10.csv exists, XLM-R with replies is compared with XLM-R without them.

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


def make_fn(feat_col: str | None, reply_col: str | None, flag_col: str | None = None):
    """
    Модель «текст [+ ознаки вікна] [+ текст відповідей] [+ ознака «0 відповідей»]».
    Model "text [+ window features] [+ reply text] [+ "0 replies" flag]".
    """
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
        if flag_col:
            blocks_tr.append(csr_matrix(train[[flag_col]].to_numpy(dtype=float)))
            blocks_te.append(csr_matrix(test[[flag_col]].to_numpy(dtype=float)))
        X_tr, X_te = hstack(blocks_tr).tocsr(), hstack(blocks_te).tocsr()
        clf = LogisticRegression(max_iter=3000, class_weight="balanced", C=C)
        return clf.fit(X_tr, train["label"]).predict_proba(X_te)[:, 1]
    return fn


PRIMARY = "text+replies_k10"
SENSITIVITY = ["text+feats_k10", "text+feats+replies_k10", "text+feats_t30", "text+feats+replies_t30"]
CURVE_N = [3, 5, 10, 20]


def run_or_load(df, name: str, fn, force: bool) -> pd.DataFrame:
    """Прогін LOEO або готові прогнози з файлу / LOEO run or saved predictions."""
    path = ek.PRED_DIR / f"{name.replace('+', '_')}.csv"
    if path.exists() and not force:
        print(f"  [{name}] з файлу / from file {path.name}")
        return pd.read_csv(path, dtype={"id": str})
    t0 = time.time()
    print(f"\n== {name} ==")
    pred = ek.run_loeo(df, name, fn, C_GRID, verbose=False)
    ek.save_predictions(pred, name.replace("+", "_"))
    print(f"  → mean F1 = {ek.summarize(pred)['meanF1']:.3f} ({time.time() - t0:.0f} с / s)")
    return pred


def vs(a: pd.DataFrame, b: pd.DataFrame, n: int, ids=None) -> dict:
    if ids is not None:
        a, b = a[a["id"].isin(ids)], b[b["id"].isin(ids)]
    return ek.paired_bootstrap(a, b, n=n)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, type=Path)
    ap.add_argument("--results", type=Path, default=ek.RESULTS / "experiments.json")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--force", action="store_true", help="перерахувати навіть готові / recompute even saved ones")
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
    for n_ in CURVE_N:
        if n_ != 10:
            df[f"replies_k{n_}"] = [replies_text(early_replies(t, "count", n_)) for t in records]
    df["has_reply_k10"] = [1 if early_replies(t, "count", 1) else 0 for t in records]
    total = np.array([len(t["replies"]) for t in records])
    window_stats["all"] = {"meanReplies": round(float(total.mean()), 2),
                           "noReplyShare": round(float((total == 0).mean()), 4)}

    base = {}
    for name, file in (("text", "tfidf_lr"), ("text+all_reactions", "tfidf_reactions")):
        path = ek.PRED_DIR / f"{file}.csv"
        if not path.exists():
            raise SystemExit(f"Спершу запустіть evaluate_baselines.py / Run evaluate_baselines.py first ({path.name})")
        base[name] = pd.read_csv(path, dtype={"id": str})
    text = base["text"]

    # 1) Основний варіант / primary variant
    primary = run_or_load(df, PRIMARY, make_fn(None, "replies_k10"), args.force)
    s_text, s_pr = ek.summarize(text), ek.summarize(primary)
    prim = {"name": PRIMARY, "meanF1": s_pr["meanF1"], "textF1": s_text["meanF1"],
            "vsText": vs(primary, text, args.n),
            "perEvent": {ev: {"text": s_text["perEvent"][ev], "withReplies": s_pr["perEvent"][ev],
                              "diff": round(s_pr["perEvent"][ev] - s_text["perEvent"][ev], 4)}
                         for ev in s_text["perEvent"]}}
    b = prim["vsText"]
    print(f"\nОСНОВНИЙ / PRIMARY {PRIMARY}: {s_pr['meanF1']:.3f} vs text {s_text['meanF1']:.3f}  "
          f"Δ={b['diff']:+.3f} [{b['ciLow']:+.3f}; {b['ciHigh']:+.3f}] p={b['p']:.3f}")
    for ev, d in prim["perEvent"].items():
        print(f"    {ev:>18}: {d['text']:.3f} → {d['withReplies']:.3f} ({d['diff']:+.3f})")

    # 2) Аналіз чутливості з Holm / sensitivity analysis with Holm
    fns = {"text+feats_k10": make_fn("feats_k10", None), "text+feats+replies_k10": make_fn("feats_k10", "replies_k10"),
           "text+feats_t30": make_fn("feats_t30", None), "text+feats+replies_t30": make_fn("feats_t30", "replies_t30")}
    sens = []
    for name in SENSITIVITY:
        pred = run_or_load(df, name, fns[name], args.force)
        sens.append({"name": name, "meanF1": ek.summarize(pred)["meanF1"], "vsText": vs(pred, text, args.n)})
    adj = ek.holm({r["name"]: r["vsText"]["p"] for r in sens})
    print("\nАналіз чутливості (Holm) / Sensitivity analysis (Holm):")
    for r in sens:
        r["pHolm"] = adj[r["name"]]
        r["significantHolm"] = bool(adj[r["name"]] < 0.05)
        print(f"  {r['name']:<24} F1={r['meanF1']:.3f} Δ={r['vsText']['diff']:+.3f} p={r['vsText']['p']:.3f} "
              f"p_Holm={r['pHolm']:.3f} {'✓' if r['significantHolm'] else '—'}")
    ref = {"name": "text+all_reactions", "meanF1": ek.summarize(base["text+all_reactions"])["meanF1"],
           "vsText": vs(base["text+all_reactions"], text, args.n)}

    # 3) Крива «скільки чекати» / "how long to wait" curve
    curve = []
    for n_ in CURVE_N:
        pred = primary if n_ == 10 else run_or_load(df, f"text+replies_k{n_}", make_fn(None, f"replies_k{n_}"), args.force)
        r = vs(pred, text, args.n)
        curve.append({"n": n_, "meanF1": ek.summarize(pred)["meanF1"], **{k: r[k] for k in ("diff", "ciLow", "ciHigh", "p", "significant")}})
    print("\nКрива / Curve:", [(c["n"], c["meanF1"], c["diff"]) for c in curve])

    # 4) Ознака «0 відповідей» і гілки з відповідями / "0 replies" flag and threads with replies
    flag = run_or_load(df, "text+replies_k10+noreply", make_fn(None, "replies_k10", "has_reply_k10"), args.force)
    with_ids = set(df.loc[df["has_reply_k10"] == 1, "id"])
    test_ids = set(text["id"])
    share = len(with_ids & test_ids) / len(test_ids)
    sub = vs(primary, text, args.n, ids=with_ids)
    nr = {"noReplyFlag": {"meanF1": ek.summarize(flag)["meanF1"], "vsText": vs(flag, text, args.n)},
          "threadsWithReplies": {"share": round(share, 4), "vsText": sub}}
    print(f"\n«0 відповідей» / flag: F1={nr['noReplyFlag']['meanF1']:.3f}; "
          f"лише гілки з відповідями ({share:.0%}) / only threads with replies: Δ={sub['diff']:+.3f} [{sub['ciLow']:+.3f}; {sub['ciHigh']:+.3f}]")

    # 5) XLM-R з відповідями (якщо вже пораховано в Colab) / XLM-R with replies (if computed in Colab)
    xl = None
    px, pxr = ek.PRED_DIR / "xlmr.csv", ek.PRED_DIR / "xlmr_r10.csv"
    if px.exists() and pxr.exists():
        a, b_ = pd.read_csv(pxr, dtype={"id": str}), pd.read_csv(px, dtype={"id": str})
        xl = {"meanF1": ek.summarize(a)["meanF1"], "baseF1": ek.summarize(b_)["meanF1"], "vsText": vs(a, b_, args.n)}
        print(f"\nXLM-R + 10 відповідей / replies: {xl['meanF1']:.3f} vs {xl['baseF1']:.3f}  Δ={xl['vsText']['diff']:+.3f} "
              f"[{xl['vsText']['ciLow']:+.3f}; {xl['vsText']['ciHigh']:+.3f}]")

    results = json.loads(args.results.read_text(encoding="utf-8")) if args.results.exists() else {}
    results["early"] = {
        "windows": {"k10": "перші 10 відповідей / first 10 replies", "t30": "перші 30 хвилин / first 30 minutes"},
        "windowStats": window_stats, "features": EARLY_FEATURES,
        "primary": prim, "sensitivity": sens, "reference": ref, "curve": curve, "noReply": nr, "xlmrReplies": xl,
    }
    args.results.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nЗбережено / Saved: {args.results} → \"early\"")


if __name__ == "__main__":
    main()
