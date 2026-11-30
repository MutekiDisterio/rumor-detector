"""
Зведена таблиця моделей + bootstrap (2000 повторів) для ключових пар.
Summary table of models + bootstrap (2000 resamples) for key pairs.

Бере всі файли results/predictions/*.csv, які вже є. Моделі, яких ще немає
(наприклад, xlmr до запуску в Colab), просто пропускаються.
Uses every results/predictions/*.csv that exists. Models not yet available
(e.g. xlmr before the Colab run) are simply skipped.

Результат → блок "comparison" у results/experiments.json.
Output → the "comparison" block in results/experiments.json.

Запуск / Run (з ml/research), ~1 хв / min:
  python scripts/compare_models.py
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import evalkit as ek

# Сходинки від найпростішої до найскладнішої / Steps from simplest to most complex
LADDER = [
    ("dummy", 0, "Dummy (завжди «не чутка»)"),
    ("rules", 0, "Правила (ручні ваги)"),
    ("style_lr", 1, "LR на 9 стильових ознаках"),
    ("tfidf_lr", 1, "TF-IDF + LR"),
    ("emb_lr", 2, "Ембедінги MiniLM + LR"),
    ("xlmr", 3, "XLM-RoBERTa base (дотренована)"),
]

# Пари для bootstrap: (A, B) — чи A краща за B / Bootstrap pairs: is A better than B
PAIRS = [
    ("rules", "dummy"), ("style_lr", "dummy"), ("tfidf_lr", "dummy"), ("emb_lr", "dummy"), ("xlmr", "dummy"),
    ("style_lr", "rules"), ("tfidf_lr", "rules"), ("tfidf_lr", "style_lr"),
    ("emb_lr", "tfidf_lr"), ("xlmr", "tfidf_lr"), ("xlmr", "emb_lr"),
]


def mean_auc(pred: pd.DataFrame) -> float:
    """ROC-AUC, середнє по подіях (не залежить від порогу) / ROC-AUC averaged over events (threshold-free)."""
    from sklearn.metrics import roc_auc_score
    return round(float(np.mean([roc_auc_score(g["label"], g["prob"]) if g["prob"].nunique() > 1 else 0.5
                                for _, g in pred.groupby("event")])), 4)


def load_pred(name: str) -> pd.DataFrame | None:
    path = ek.PRED_DIR / f"{name}.csv"
    return pd.read_csv(path, dtype={"id": str}) if path.exists() else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=ek.RESULTS / "experiments.json")
    ap.add_argument("--n", type=int, default=2000, help="кількість повторів bootstrap / bootstrap resamples")
    args = ap.parse_args()

    preds = {name: p for name, *_ in LADDER if (p := load_pred(name)) is not None}
    missing = [name for name, *_ in LADDER if name not in preds]

    models = []
    print(f"{'модель / model':<18}{'сх.':>4}{'mean F1':>9}{'± std':>8}{'AUC':>7}{'@0.5':>8}{'pooled':>8}")
    for name, step, title in LADDER:
        if name not in preds:
            continue
        s = ek.summarize(preds[name])
        per = list(s["perEvent"].values())
        s["stdEvents"] = round(float(np.std(per)), 4)
        s["meanAuc"] = mean_auc(preds[name])
        # Розкид за seed-ами (XLM-R з Colab: xlmr_seed1.csv, xlmr_seed2.csv) / spread over seeds
        seeds = [preds[name]] + [load_pred(f"{name}_seed{k}") for k in (1, 2)]
        seeds = [x for x in seeds if x is not None]
        if len(seeds) > 1:
            vals = [ek.summarize(x)["meanF1"] for x in seeds]
            s["seeds"] = {"n": len(vals), "meanF1": round(float(np.mean(vals)), 4),
                          "std": round(float(np.std(vals, ddof=1)), 4), "values": vals}
        models.append({"name": name, "step": step, "title": title, **s})
        extra = f"  seeds {s['seeds']['meanF1']:.3f} ± {s['seeds']['std']:.3f} (n={s['seeds']['n']})" if "seeds" in s else ""
        print(f"{name:<18}{step:>4}{s['meanF1']:>9.3f}{s['stdEvents']:>8.3f}{s['meanAuc']:>7.3f}"
              f"{s['meanF1At05']:>8.3f}{s['pooled']['f1']:>8.3f}{extra}")
    if missing:
        print(f"Ще немає прогнозів / No predictions yet: {', '.join(missing)}")

    print(f"\nBootstrap ({args.n} повторів / resamples), різниця середнього F1 по подіях / per-event mean F1 difference:")
    tests = []
    for a, b in PAIRS:
        if a in preds and b in preds:
            r = ek.paired_bootstrap(preds[a], preds[b], n=args.n)
            # Додатково: pooled (усі гілки разом, велика подія важить більше)
            # Additionally: pooled (all threads together, a large event weighs more)
            pa, pb = preds[a].assign(event="all"), preds[b].assign(event="all")
            rp = ek.paired_bootstrap(pa, pb, n=args.n)
            tests.append({"a": a, "b": b, **r, "pooled": rp})
            mark = "✓ значуща / significant" if r["significant"] else "— випадкова / not significant"
            markp = "✓" if rp["significant"] else "—"
            print(f"  {a:>9} − {b:<9} = {r['diff']:+.3f}  95% CI [{r['ciLow']:+.3f}; {r['ciHigh']:+.3f}]  p={r['p']:.3f}  {mark}"
                  f"   | pooled {rp['diff']:+.3f} [{rp['ciLow']:+.3f}; {rp['ciHigh']:+.3f}] {markp}")

    block = {
        "protocol": {
            "evaluation": "leave-one-event-out",
            "testEvents": sorted(preds[next(iter(preds))]["event"].unique().tolist()) if preds else [],
            "excludedTestEvents": list(ek.EXCLUDED_TEST_EVENTS),
            "metric": "macro-F1 per event, averaged",
            "tuning": f"C і поріг — GroupKFold({ek.INNER_SPLITS}) лише на навчальних подіях; "
                      "XLM-R — поріг на 15% навчальних гілок",
            "bootstrap": args.n,
        },
        "models": models,
        "bootstrap": tests,
    }
    results = json.loads(args.results.read_text(encoding="utf-8")) if args.results.exists() else {}
    results["comparison"] = block
    args.results.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nЗбережено / Saved: {args.results} → \"comparison\"")


if __name__ == "__main__":
    main()
