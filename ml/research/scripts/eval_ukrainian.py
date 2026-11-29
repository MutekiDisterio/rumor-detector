"""
Перевірка на українських постах з Telegram: чи працюють моделі, навчені на англійському PHEME.
Check on Ukrainian Telegram posts: do models trained on English PHEME work?

Усі моделі навчені ЛИШЕ на PHEME (англійська); українські пости вони бачать уперше.
Поріг кожної моделі підібрано на PHEME, не на українських даних.
All models are trained ONLY on PHEME (English); they see Ukrainian posts for the first time.
Each model's threshold is tuned on PHEME, not on the Ukrainian data.

  dummy   — завжди «не чутка» / always "not a rumour"
  rules   — ручні правила (є українські маркери) / hand rules (include Ukrainian markers)
  tfidf   — TF-IDF + LR на PHEME: англійський словник, очікувано не працює
            TF-IDF + LR on PHEME: English vocabulary, expected to fail
  emb_lr  — багатомовні ембедінги + LR (потрібен ml/models/emb_lr.joblib з train_embeddings.py --final)
            multilingual embeddings + LR (needs ml/models/emb_lr.joblib)
  xlmr    — XLM-R (потрібна ml/models/xlmr/ + threshold.json з train_xlmr_loeo.py --final)
            XLM-R (needs ml/models/xlmr/ + threshold.json)

Якщо модель недоступна — її пропущено з попередженням.
If a model is unavailable it is skipped with a warning.

Запуск / Run (з ml/research, venv ml/service):
  python scripts/eval_ukrainian.py --labeled ../../data/ukrainian/posts_to_label.xlsx --json ../../data/pheme_threads.json
  (для .xlsx потрібен / .xlsx needs: pip install openpyxl)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

import evalkit as ek

sys.path.insert(0, str(ek.ROOT / "service"))
from app.predictors.rules import RulesPredictor  # noqa: E402

C_GRID = [0.25, 0.5, 1.0, 2.0, 4.0]
PAIRS = [("rules", "dummy"), ("tfidf", "dummy"), ("emb_lr", "dummy"), ("xlmr", "dummy"),
         ("emb_lr", "tfidf"), ("xlmr", "tfidf"), ("emb_lr", "rules"), ("xlmr", "rules"), ("xlmr", "emb_lr")]


def load_labeled(path: Path) -> pd.DataFrame:
    """Читає розмітку з .xlsx або .csv / Reads labels from .xlsx or .csv."""
    if path.suffix.lower() == ".xlsx":
        df = pd.read_excel(path, sheet_name=0, dtype=str)   # потрібен openpyxl / needs openpyxl
        df.columns = [str(c).split(" ")[0] for c in df.columns]  # «label (1 — чутка…)» → «label»
    else:
        df = pd.read_csv(path, dtype={"id": str, "label": str}, encoding="utf-8-sig")
    df["label"] = df["label"].fillna("").astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    skipped = (~df["label"].isin(["0", "1"])).sum()
    df = df[df["label"].isin(["0", "1"])].copy()
    df["label"] = df["label"].astype(int)
    df["event"] = "telegram_uk"  # одна «подія» — щоб використати той самий bootstrap / one "event" to reuse the same bootstrap
    print(f"Розмічених постів / Labeled posts: {len(df)} (чуток / rumours: {df['label'].sum()}, "
          f"{df['label'].mean():.0%}); пропущено без мітки / skipped unlabeled: {skipped}")
    return df.reset_index(drop=True)


def tuned_on_pheme(pheme: pd.DataFrame, fn, grid) -> tuple[object, float]:
    """Параметр і поріг вкладеним підбором на всьому PHEME / parameter and threshold tuned on all of PHEME."""
    best = (None, 0.5, -1.0)
    for g in grid:
        oof = ek.inner_oof(pheme, fn, g)
        t, f = ek.best_threshold(pheme["label"].to_numpy(), oof)
        if f > best[2]:
            best = (g, t, f)
    return best[0], best[1]


# --- Моделі / Models ---
_rules = RulesPredictor()


def rules_fn(train, test, _):
    return np.array([_rules.predict_proba(t)[0] for t in test["text"]])


def tfidf_fn(train, test, C):
    v = TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, max_features=50_000, sublinear_tf=True)
    clf = LogisticRegression(max_iter=3000, class_weight="balanced", C=C)
    return clf.fit(v.fit_transform(train["text"]), train["label"]).predict_proba(v.transform(test["text"]))[:, 1]


def emb_predict(texts: list[str]):
    path = ek.ROOT / "models" / "emb_lr.joblib"
    if not path.exists():
        print(f"  ! emb_lr пропущено: немає {path} (запустіть train_embeddings.py --final)")
        return None
    import joblib
    from train_embeddings import encode
    bundle = joblib.load(path)
    prob = bundle["model"].predict_proba(encode(texts))[:, 1]
    return prob, float(bundle["threshold"])


def xlmr_predict(texts: list[str]):
    model_dir = ek.ROOT / "models" / "xlmr"
    thr_file = model_dir / "threshold.json"
    if not (model_dir / "config.json").exists():
        print(f"  ! xlmr пропущено: немає моделі в {model_dir}")
        return None
    if not thr_file.exists():
        print("  ! xlmr: немає threshold.json — це стара модель; беру поріг 0,5. "
              "Для чесного порівняння візьміть модель з train_xlmr_loeo.py --final")
    thr = json.loads(thr_file.read_text())["threshold"] if thr_file.exists() else 0.5
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
    probs = []
    with torch.no_grad():
        for i in range(0, len(texts), 32):
            enc = tok(texts[i:i + 32], truncation=True, max_length=128, padding=True, return_tensors="pt")
            probs.append(torch.softmax(model(**enc).logits, dim=-1)[:, 1].numpy())
    return np.concatenate(probs), float(thr)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--labeled", required=True, type=Path)
    ap.add_argument("--json", required=True, type=Path, help="pheme_threads.json — для навчання / for training")
    ap.add_argument("--results", type=Path, default=ek.RESULTS / "experiments.json")
    ap.add_argument("--n", type=int, default=2000)
    ap.add_argument("--source", default="Telegram, розмітка за формалізованими критеріями / labeled by formal criteria",
                    help="хто і як розмічав — пишеться в результати / who labeled and how — saved to results")
    args = ap.parse_args()

    uk = load_labeled(args.labeled)
    pheme = ek.load_threads(args.json)
    texts = uk["text"].tolist()

    outputs: dict[str, tuple[np.ndarray, float]] = {"dummy": (np.zeros(len(uk)), 0.5)}
    _, thr = tuned_on_pheme(pheme, rules_fn, [None])
    outputs["rules"] = (rules_fn(None, uk, None), thr)
    C, thr = tuned_on_pheme(pheme, tfidf_fn, C_GRID)
    outputs["tfidf"] = (tfidf_fn(pheme, uk, C), thr)
    for name, f in (("emb_lr", emb_predict), ("xlmr", xlmr_predict)):
        r = f(texts)
        if r is not None:
            outputs[name] = r

    preds, models = {}, []
    print(f"\n{'модель / model':<10}{'поріг':>7}{'F1':>7}{'P':>7}{'R':>7}{'Acc':>7}{'  95% CI F1':>18}")
    rng = np.random.default_rng(ek.SEED)
    y = uk["label"].to_numpy()
    for name, (prob, thr) in outputs.items():
        p = (prob >= thr).astype(int)
        if name == "dummy":
            p = np.zeros(len(uk), dtype=int)
        preds[name] = pd.DataFrame({"id": uk["id"], "event": uk["event"], "label": y,
                                    "prob": np.round(prob, 6), "threshold": thr, "pred": p})
        m = ek.full_metrics(y, p)
        boots = [ek.macro_f1(y[i], p[i]) for i in (rng.integers(0, len(y), len(y)) for _ in range(args.n))]
        lo, hi = np.percentile(boots, [2.5, 97.5])
        m.update({"name": name, "threshold": thr, "ciLow": round(float(lo), 4), "ciHigh": round(float(hi), 4),
                  "rumourShare": round(float(p.mean()), 4)})
        models.append(m)
        print(f"{name:<10}{thr:>7.2f}{m['f1']:>7.3f}{m['precision']:>7.3f}{m['recall']:>7.3f}{m['accuracy']:>7.3f}"
              f"   [{lo:.3f}; {hi:.3f}]")

    print(f"\nBootstrap ({args.n}):")
    tests = []
    for a, b in PAIRS:
        if a in preds and b in preds:
            r = ek.paired_bootstrap(preds[a], preds[b], n=args.n)
            tests.append({"a": a, "b": b, **r})
            mark = "✓ значуща / significant" if r["significant"] else "— випадкова / not significant"
            print(f"  {a:>7} − {b:<7} = {r['diff']:+.3f} [{r['ciLow']:+.3f}; {r['ciHigh']:+.3f}]  {mark}")

    out_csv = ek.PRED_DIR / "ukrainian.csv"
    ek.PRED_DIR.mkdir(parents=True, exist_ok=True)
    wide = uk[["id", "text", "label"]].copy()
    for name, d in preds.items():
        wide[f"prob_{name}"] = d["prob"].to_numpy()
    wide.to_csv(out_csv, index=False, encoding="utf-8-sig")

    results = json.loads(args.results.read_text(encoding="utf-8")) if args.results.exists() else {}
    results["ukrainian"] = {"size": int(len(uk)), "rumourShare": round(float(y.mean()), 4),
                            "source": args.source,
                            "training": "лише PHEME (англ.) / PHEME only (English)",
                            "models": models, "bootstrap": tests}
    args.results.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nЗбережено / Saved: {args.results} → \"ukrainian\"; прогнози / predictions → {out_csv}")


if __name__ == "__main__":
    main()
