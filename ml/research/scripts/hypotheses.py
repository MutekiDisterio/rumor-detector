"""
Гіпотези H1 і H2 за чесним протоколом.
Hypotheses H1 and H2 under the honest protocol.

H1 — текстова модель вчить тему події, тому на нових подіях її якість нижча, ніж при випадковому поділі.
     The text model learns the event topic, so on new events it is worse than with a random split.
     • спершу прибираються ретвіти й дублікати (точні та після нормалізації: регістр, URL, @згадки, пунктуація);
       retweets and duplicates are removed first (exact and after normalisation);
     • TF-IDF + LR: випадковий 5-fold проти leave-one-event-out на ТИХ САМИХ гілках, однаковий підбір C і порогу;
       TF-IDF + LR: random 5-fold vs leave-one-event-out on THE SAME threads, same tuning of C and threshold;
     • розрив pooled macro-F1 з 95% ДІ (парний bootstrap, 2000). Підтверджено, якщо ДІ > 0.
       gap in pooled macro-F1 with a 95% CI (paired bootstrap, 2000). Confirmed if the CI > 0.

H2 — TF-IDF і XLM-R помиляються на різних постах, тож їхнє поєднання краще за кожну окремо.
     TF-IDF and XLM-R err on different posts, so combining them beats each one.
     • стекінг: LR на [logit p_tfidf, logit p_xlmr]; для тестової події стекер і поріг навчаються лише
       на інших 6 подіях (out-of-fold ймовірності); stacking: LR on the two logits, trained on the other 6 events;
     • парний bootstrap «стекінг − найкраща окрема модель». Підтверджено, якщо ДІ > 0 і за середнім
       по подіях, і за pooled. paired bootstrap "stacking − best single model". Confirmed if the CI > 0
       both by the per-event mean and pooled.

Запуск / Run (з ml/research), ~5 хв / min:
  python scripts/hypotheses.py --json ../../data/pheme_threads.json
"""
import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

import evalkit as ek

C_GRID = [0.25, 0.5, 1.0, 2.0, 4.0]
EPS = 1e-6


def normalize(text: str) -> str:
    t = text.lower()
    t = re.sub(r"https?://\S+", " ", t)
    t = re.sub(r"@\w+", " ", t)
    t = re.sub(r"^rt\b", " ", t)
    t = re.sub(r"[^\w\s#]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def deduplicate(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    is_rt = df["text"].str.match(r"^\s*RT\s+@", case=False)
    norm = df["text"].map(normalize)
    exact = df["text"].duplicated()
    near = norm.duplicated() & ~exact
    keep = ~(is_rt | exact | near)
    stats = {"total": int(len(df)), "retweets": int(is_rt.sum()), "exactDuplicates": int((exact & ~is_rt).sum()),
             "nearDuplicates": int((near & ~is_rt).sum()), "kept": int(keep.sum()),
             "crossEventNear": int(norm[norm.duplicated(keep=False)].groupby(norm).apply(
                 lambda s: df.loc[s.index, "event"].nunique() > 1).sum())}
    return df[keep].reset_index(drop=True), stats


def tfidf_fn(train, test, C):
    v = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, max_features=50_000, sublinear_tf=True)
    clf = LogisticRegression(max_iter=3000, class_weight="balanced", C=C)
    return clf.fit(v.fit_transform(train["text"]), train["label"]).predict_proba(v.transform(test["text"]))[:, 1]


def random_oof(df: pd.DataFrame, seed: int = ek.SEED) -> pd.DataFrame:
    """
    Випадковий 5-fold з тим самим вкладеним підбором C і порогу (внутрішній 4-fold, теж випадковий).
    Random 5-fold with the same nested tuning of C and threshold (inner 4-fold, also random).
    """
    out = np.zeros(len(df)); thr_out = np.zeros(len(df))
    outer = StratifiedKFold(5, shuffle=True, random_state=seed)
    for tr_idx, te_idx in outer.split(df, df["label"]):
        train, test = df.iloc[tr_idx].reset_index(drop=True), df.iloc[te_idx].reset_index(drop=True)
        best = (None, 0.5, -1)
        for C in C_GRID:
            oof = np.zeros(len(train))
            for a, b in StratifiedKFold(4, shuffle=True, random_state=seed).split(train, train["label"]):
                oof[b] = tfidf_fn(train.iloc[a], train.iloc[b], C)
            t, f = ek.best_threshold(train["label"].to_numpy(), oof)
            if f > best[2]:
                best = (C, t, f)
        out[te_idx] = tfidf_fn(train, test, best[0]); thr_out[te_idx] = best[1]
    return pd.DataFrame({"id": df["id"], "event": df["event"], "label": df["label"], "prob": out,
                         "threshold": thr_out, "pred": (out >= thr_out).astype(int)})


def logit(p):
    p = np.clip(np.asarray(p, dtype=float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def stacking(a: pd.DataFrame, b: pd.DataFrame) -> pd.DataFrame:
    """Стекінг LR на двох логітах; для кожної події — навчання на інших подіях / stacking, trained on other events."""
    m = a[["id", "event", "label", "prob"]].merge(b[["id", "prob"]], on="id", suffixes=("_a", "_b"))
    X = np.column_stack([logit(m["prob_a"]), logit(m["prob_b"])])
    y = m["label"].to_numpy()
    prob = np.zeros(len(m)); thr = np.zeros(len(m))
    events = sorted(m["event"].unique())
    for ev in events:
        te, tr = (m["event"] == ev).to_numpy(), (m["event"] != ev).to_numpy()
        # поріг — на out-of-fold стекінгу всередині навчальних подій / threshold on inner out-of-fold stacking
        inner = np.zeros(tr.sum()); tr_events = m.loc[tr, "event"].to_numpy()
        Xtr, ytr = X[tr], y[tr]
        for ev2 in sorted(set(tr_events)):
            k = tr_events == ev2
            inner[k] = LogisticRegression().fit(Xtr[~k], ytr[~k]).predict_proba(Xtr[k])[:, 1]
        t, _ = ek.best_threshold(ytr, inner)
        prob[te] = LogisticRegression().fit(Xtr, ytr).predict_proba(X[te])[:, 1]; thr[te] = t
    return pd.DataFrame({"id": m["id"], "event": m["event"], "label": y, "prob": np.round(prob, 6),
                         "threshold": thr, "pred": (prob >= thr).astype(int)})


def mcnemar(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    from scipy.stats import binomtest
    m = a[["id", "label", "pred"]].merge(b[["id", "pred"]], on="id", suffixes=("_a", "_b"))
    ra, rb = m["pred_a"] == m["label"], m["pred_b"] == m["label"]
    n01, n10 = int((ra & ~rb).sum()), int((~ra & rb).sum())
    return {"onlyA": n01, "onlyB": n10, "disagree": int((m["pred_a"] != m["pred_b"]).sum()),
            "p": round(float(binomtest(n01, n01 + n10).pvalue), 4) if n01 + n10 else 1.0}


def kappa(a: pd.DataFrame, b: pd.DataFrame) -> float:
    from sklearn.metrics import cohen_kappa_score
    m = a[["id", "pred"]].merge(b[["id", "pred"]], on="id")
    return round(float(cohen_kappa_score(m["pred_x"], m["pred_y"])), 4)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, type=Path)
    ap.add_argument("--results", type=Path, default=ek.RESULTS / "experiments.json")
    ap.add_argument("--n", type=int, default=2000)
    args = ap.parse_args()
    results = json.loads(args.results.read_text(encoding="utf-8")) if args.results.exists() else {}

    # ---------------- H1 ----------------
    t0 = time.time()
    df = ek.load_threads(args.json)[["id", "event", "text", "label"]]
    dd, stats = deduplicate(df)
    print(f"H1. Дедуплікація / dedup: {stats}")
    loeo = ek.run_loeo(dd, "tfidf_dedup", tfidf_fn, C_GRID, verbose=False)
    rnd = random_oof(dd)
    rnd7 = rnd[rnd["id"].isin(loeo["id"])].copy()
    gap = ek.paired_bootstrap(rnd7.assign(event="all"), loeo.assign(event="all"), n=args.n)
    f_r = ek.full_metrics(rnd7["label"].to_numpy(), rnd7["pred"].to_numpy())["f1"]
    f_l = ek.full_metrics(loeo["label"].to_numpy(), loeo["pred"].to_numpy())["f1"]
    gap_ev = ek.paired_bootstrap(rnd7, loeo, n=args.n)  # середнє по подіях / per-event mean
    h1 = {"dedup": stats, "randomPooledF1": f_r, "loeoPooledF1": f_l, "gapPooled": gap,
          "randomMeanF1": ek.summarize(rnd7)["meanF1"], "loeoMeanF1": ek.summarize(loeo)["meanF1"], "gapMean": gap_ev,
          "confirmed": bool(gap["ciLow"] > 0)}
    print(f"   random {f_r:.3f} vs LOEO {f_l:.3f}: розрив / gap {gap['diff']:+.3f} [{gap['ciLow']:+.3f}; {gap['ciHigh']:+.3f}] "
          f"→ {'підтверджено / confirmed' if h1['confirmed'] else 'не підтверджено / not confirmed'} ({time.time() - t0:.0f} с)")

    # ---------------- H2 ----------------
    P = lambda n: pd.read_csv(ek.PRED_DIR / f"{n}.csv", dtype={"id": str})
    tf, xl = P("tfidf_lr"), P("xlmr")
    st = stacking(tf, xl)
    ek.save_predictions(st, "stack_tfidf_xlmr")
    s_tf, s_xl, s_st = (ek.summarize(x)["meanF1"] for x in (tf, xl, st))
    best_name, best = ("xlmr", xl) if s_xl >= s_tf else ("tfidf_lr", tf)
    h2 = {"meanF1": {"tfidf_lr": s_tf, "xlmr": s_xl, "stacking": s_st},
          "stackVsBest": {"best": best_name, **ek.paired_bootstrap(st, best, n=args.n)},
          "stackVsBestPooled": ek.paired_bootstrap(st.assign(event="all"), best.assign(event="all"), n=args.n),
          "mcnemar": mcnemar(tf, xl), "kappa": kappa(tf, xl)}
    # Підтверджено лише якщо стекінг значуще кращий І за середнім по подіях, І за pooled
    # Confirmed only if stacking is significantly better BOTH by per-event mean AND pooled
    h2["confirmed"] = bool(h2["stackVsBest"]["ciLow"] > 0 and h2["stackVsBestPooled"]["ciLow"] > 0)
    b = h2["stackVsBest"]
    print(f"H2. TF-IDF {s_tf:.3f}, XLM-R {s_xl:.3f}, стекінг / stacking {s_st:.3f}; "
          f"стекінг − {best_name} = {b['diff']:+.3f} [{b['ciLow']:+.3f}; {b['ciHigh']:+.3f}] "
          f"→ {'підтверджено' if h2['confirmed'] else 'не підтверджено'}; κ={h2['kappa']}; McNemar {h2['mcnemar']}")

    results = json.loads(args.results.read_text(encoding="utf-8")) if args.results.exists() else results
    results["hypotheses"] = {"H1": h1, "H2": h2}
    args.results.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Збережено / Saved: \"hypotheses\"")


if __name__ == "__main__":
    main()
