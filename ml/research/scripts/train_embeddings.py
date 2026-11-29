"""
Ембедінги + логістична регресія: проміжна сходинка між TF-IDF і XLM-R.
Embeddings + logistic regression: the step between TF-IDF and XLM-R.

Готова багатомовна модель paraphrase-multilingual-MiniLM-L12-v2 перетворює кожен твіт
на вектор із 384 чисел. Нейромережа НЕ навчається — на векторах вчиться звичайна LR.
A ready multilingual model turns each tweet into a 384-number vector. The network is NOT
trained — a plain LR is trained on the vectors.

Кроки / Steps:
  1) ембедінги рахуються один раз і кешуються в data/embeddings_minilm.npz
     embeddings are computed once and cached in data/embeddings_minilm.npz
  2) LR оцінюється за спільним протоколом (evalkit.py) → results/predictions/emb_lr.csv
     LR is evaluated with the shared protocol → results/predictions/emb_lr.csv
  3) з --final: LR навчається на всьому PHEME і зберігається в ml/models/emb_lr.joblib
     (потрібна для перевірки на українських текстах)
     with --final: LR is trained on all of PHEME and saved to ml/models/emb_lr.joblib
     (needed for the Ukrainian check)

Встановлення / Install (venv ml/service, там уже є torch / it already has torch):
  pip install sentence-transformers
Запуск / Run (з ml/research), перший раз ~2–5 хв на CPU / first time ~2–5 min on CPU:
  python scripts/train_embeddings.py --json ../../data/pheme_threads.json --final
"""
import argparse
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression

import evalkit as ek

MODEL_NAME = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
C_GRID = [0.25, 0.5, 1.0, 2.0, 4.0]
DEFAULT_CACHE = ek.REPO / "data" / "embeddings_minilm.npz"


def encode(texts: list[str], batch_size: int = 64) -> np.ndarray:
    """Ембедінги, нормовані до довжини 1 / Embeddings normalized to unit length."""
    from sentence_transformers import SentenceTransformer  # імпорт тут — щоб решта працювала без пакета
    model = SentenceTransformer(MODEL_NAME)
    return model.encode(texts, batch_size=batch_size, show_progress_bar=True,
                        normalize_embeddings=True, convert_to_numpy=True).astype(np.float32)


def load_or_encode(df, cache: Path) -> np.ndarray:
    ids = df["id"].to_numpy().astype(str)
    if cache.exists():
        z = np.load(cache, allow_pickle=False)
        if np.array_equal(z["ids"].astype(str), ids):
            print(f"Ембедінги з кешу / Embeddings from cache: {cache.name} {z['emb'].shape}")
            return z["emb"]
        print("Кеш не збігається з даними — перераховую / Cache does not match the data — recomputing")
    t0 = time.time()
    emb = encode(df["text"].tolist())
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(cache, ids=ids, emb=emb)
    print(f"Пораховано за {time.time() - t0:.0f} с / Computed in {time.time() - t0:.0f} s → {cache}")
    return emb


def make_lr(C: float) -> LogisticRegression:
    return LogisticRegression(max_iter=5000, class_weight="balanced", C=C)


def emb_fn(train, test, C):
    X_tr, X_te = np.vstack(train["emb"].to_numpy()), np.vstack(test["emb"].to_numpy())
    return make_lr(C).fit(X_tr, train["label"]).predict_proba(X_te)[:, 1]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, type=Path)
    ap.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    ap.add_argument("--final", action="store_true", help="зберегти модель на всьому PHEME / save a model trained on all PHEME")
    args = ap.parse_args()

    df = ek.load_threads(args.json)
    emb = load_or_encode(df, args.cache)
    df["emb"] = list(emb)

    print("\n== emb_lr ==")
    pred = ek.run_loeo(df, "emb_lr", emb_fn, C_GRID)
    path = ek.save_predictions(pred, "emb_lr")
    s = ek.summarize(pred)
    print(f"  → середній F1 по подіях / mean per-event F1 = {s['meanF1']:.3f} "
          f"(@0.5: {s['meanF1At05']:.3f}); pooled F1 = {s['pooled']['f1']:.3f} → {path.name}")

    if args.final:
        # C і поріг — вкладеним підбором на всіх подіях / C and threshold by nested tuning on all events
        best = (None, 0.5, -1.0)
        for C in C_GRID:
            oof = ek.inner_oof(df, emb_fn, C)
            t, f = ek.best_threshold(df["label"].to_numpy(), oof)
            if f > best[2]:
                best = (C, t, f)
        C, thr, _ = best
        clf = make_lr(C).fit(emb, df["label"])
        out = ek.ROOT / "models" / "emb_lr.joblib"
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"model": clf, "threshold": thr, "encoder": MODEL_NAME, "C": C}, out)
        print(f"Фінальна модель / Final model: C={C}, поріг / threshold={thr:.2f} → {out}")

    print("\nДалі / Next: python scripts/compare_models.py")


if __name__ == "__main__":
    main()
