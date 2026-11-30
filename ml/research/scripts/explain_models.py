"""
Пояснюваність і вибір фінальної моделі.
Explainability and the choice of the final model.

  1. Топ-20 слів TF-IDF + LR для кожного класу (модель на всьому PHEME, C і поріг — вкладеним підбором).
     Top-20 TF-IDF + LR words per class (model on all PHEME, C and threshold by nested tuning).
  2. Сурогат XLM-R: TF-IDF + LR, навчена на ПЕРЕДБАЧЕННЯХ XLM-R замість справжніх міток.
     Для кожної тестової події сурогат вчиться на рішеннях XLM-R на інших подіях і передбачає тестову;
     вірність (fidelity) = частка постів, де сурогат і XLM-R збігаються. Якщо ≥ 85–90%, ваги сурогату
     можна подавати як пояснення XLM-R.
     XLM-R surrogate: TF-IDF + LR trained on XLM-R PREDICTIONS instead of true labels. Fidelity = share of posts
     where the surrogate agrees with XLM-R on an unseen event. If ≥ 85–90%, its weights explain XLM-R.
  3. Зведена таблиця: F1 англ./укр., час прогнозу (якщо є results/benchmark.json), пояснюваність.
     Summary table: F1 en/uk, prediction time (if results/benchmark.json exists), explainability.

Запуск / Run (з ml/research), ~3 хв / min:
  python scripts/explain_models.py --json ../../data/pheme_threads.json
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

import evalkit as ek

C_GRID = [0.25, 0.5, 1.0, 2.0, 4.0]
TOP = 20


def vec():
    return TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, max_features=50_000, sublinear_tf=True)


def tfidf_fn(train, test, C, target="label"):
    v = vec()
    clf = LogisticRegression(max_iter=3000, class_weight="balanced", C=C)
    return clf.fit(v.fit_transform(train["text"]), train[target]).predict_proba(v.transform(test["text"]))[:, 1]


def top_words(df: pd.DataFrame) -> dict:
    best = (None, -1.0)
    for C in C_GRID:
        oof = ek.inner_oof(df, tfidf_fn, C)
        _, f = ek.best_threshold(df["label"].to_numpy(), oof)
        if f > best[1]:
            best = (C, f)
    v = vec(); X = v.fit_transform(df["text"])
    clf = LogisticRegression(max_iter=3000, class_weight="balanced", C=best[0]).fit(X, df["label"])
    names, w = np.array(v.get_feature_names_out()), clf.coef_[0]
    order = np.argsort(w)
    return {"C": best[0],
            "rumour": [{"token": names[i], "weight": round(float(w[i]), 3)} for i in order[::-1][:TOP]],
            "nonRumour": [{"token": names[i], "weight": round(float(w[i]), 3)} for i in order[:TOP]]}


def surrogate(df: pd.DataFrame, xl: pd.DataFrame) -> dict:
    """Вірність сурогату на невідомих подіях / surrogate fidelity on unseen events."""
    d = df.merge(xl[["id", "pred"]].rename(columns={"pred": "xlmr"}), on="id")
    per_event, agree_all = {}, []
    for ev in sorted(d["event"].unique()):
        tr, te = d[d["event"] != ev], d[d["event"] == ev]
        p = tfidf_fn(tr, te, 1.0, target="xlmr")
        # поріг — так, щоб частка «чуток» сурогату збігалась із часткою XLM-R на навчальних подіях
        # threshold so that the surrogate's rumour share matches XLM-R's on the training events
        p_tr = tfidf_fn(tr, tr, 1.0, target="xlmr")
        thr = float(np.quantile(p_tr, 1 - tr["xlmr"].mean()))
        agree = ((p >= thr).astype(int) == te["xlmr"].to_numpy())
        per_event[ev] = round(float(agree.mean()), 4)
        agree_all.append(agree)
    allv = np.concatenate(agree_all)
    # Глобальні слова сурогату — на всіх подіях / global surrogate words — on all events
    v = vec(); X = v.fit_transform(d["text"])
    clf = LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0).fit(X, d["xlmr"])
    names, w = np.array(v.get_feature_names_out()), clf.coef_[0]
    order = np.argsort(w)
    return {"fidelity": round(float(allv.mean()), 4), "fidelityPerEvent": per_event, "n": int(len(allv)),
            "usableAsExplanation": bool(allv.mean() >= 0.85),
            "rumour": [{"token": names[i], "weight": round(float(w[i]), 3)} for i in order[::-1][:TOP]],
            "nonRumour": [{"token": names[i], "weight": round(float(w[i]), 3)} for i in order[:TOP]]}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, type=Path)
    ap.add_argument("--results", type=Path, default=ek.RESULTS / "experiments.json")
    args = ap.parse_args()

    df = ek.load_threads(args.json)[["id", "event", "text", "label"]]
    tw = top_words(df)
    print("Топ-слова «чутка» / rumour:", [t["token"] for t in tw["rumour"]])
    print("Топ-слова «не чутка» / non-rumour:", [t["token"] for t in tw["nonRumour"]])

    xl = pd.read_csv(ek.PRED_DIR / "xlmr.csv", dtype={"id": str})
    sg = surrogate(df, xl)
    print(f"Сурогат XLM-R / surrogate fidelity: {sg['fidelity']:.1%} (по подіях / per event {sg['fidelityPerEvent']})")

    results = json.loads(args.results.read_text(encoding="utf-8")) if args.results.exists() else {}
    cmp = {m["name"]: m for m in results.get("comparison", {}).get("models", [])}
    uk = {m["name"]: m for m in results.get("ukrainian", {}).get("models", [])}
    bench_path = ek.RESULTS / "benchmark.json"
    bench = json.loads(bench_path.read_text()) if bench_path.exists() else {}
    explain = {"dummy": "немає (текст не читається)", "rules": "повна: видно спрацьовані правила",
               "tfidf_lr": "внесок кожного слова", "emb_lr": "немає (вектор не прив'язаний до слів)",
               "xlmr": f"через сурогат TF-IDF (вірність {sg['fidelity']:.0%})"}
    uk_name = {"tfidf_lr": "tfidf"}
    table = []
    for name in ("dummy", "rules", "tfidf_lr", "emb_lr", "xlmr"):
        m = cmp.get(name, {})
        per = list(m.get("perEvent", {}).values())
        u = uk.get(uk_name.get(name, name), {})
        table.append({"name": name, "enMeanF1": m.get("meanF1"), "enStd": round(float(np.std(per)), 4) if per else None,
                      "enSeeds": m.get("seeds"),
                      "ukF1": u.get("f1"), "ukCi": [u.get("ciLow"), u.get("ciHigh")] if u else None,
                      "msPerPost": bench.get(name, {}).get("msPerPost"), "sizeMb": bench.get(name, {}).get("sizeMb"),
                      "explainability": explain[name]})
    results["finalModel"] = {"table": table, "topWords": tw, "surrogate": sg,
                             "decision": "XLM-R — основна модель; TF-IDF + LR — прозора опорна / "
                                         "XLM-R is the main model; TF-IDF + LR is the transparent reference"}
    args.results.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Збережено / Saved: \"finalModel\"")


if __name__ == "__main__":
    main()
