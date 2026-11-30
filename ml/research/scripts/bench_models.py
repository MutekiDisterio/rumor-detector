"""
Заміряє час прогнозу на CPU і розмір файлів усіх моделей сайту.
Measures CPU prediction time and file size of all site models.

Беруться ті самі предиктори, що й у ML-сервісі (ml/service/app/predictors), і 200 твітів PHEME.
Uses the same predictors as the ML service and 200 PHEME tweets.
Результат / Output: results/benchmark.json і колонки часу/розміру в таблиці "finalModel".

Запуск / Run (з ml/research, у venv із torch і sentence-transformers), ~2 хв / min:
  python scripts/bench_models.py --json ../../data/pheme_threads.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import evalkit as ek

sys.path.insert(0, str(ek.ROOT / "service"))
from app.registry import ModelRegistry  # noqa: E402

FILES = {"dummy": [], "rules": [], "tfidf_lr": ["tfidf_logreg.joblib"], "emb_lr": ["emb_lr.joblib"], "xlmr": ["xlmr"]}
SERVICE_NAME = {"tfidf_lr": "tfidf_logreg"}


def size_mb(paths: list[Path]) -> float:
    total = 0
    for p in paths:
        if p.is_dir():
            total += sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
        elif p.exists():
            total += p.stat().st_size
    return round(total / 1024 ** 2, 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, type=Path)
    ap.add_argument("--n", type=int, default=200)
    args = ap.parse_args()

    texts = ek.load_threads(args.json)["text"].sample(args.n, random_state=ek.SEED).tolist()
    models_dir = ek.ROOT / "models"
    registry = ModelRegistry(models_dir)
    bench = {}
    for name, files in FILES.items():
        pred = registry.get(SERVICE_NAME.get(name, name)) if hasattr(registry, "get") else None
        if pred is None or not getattr(pred, "is_ready", True):
            print(f"  {name}: не завантажена — пропускаю / not loaded — skipping")
            continue
        pred.predict(texts[0])                     # прогрів / warm-up
        t0 = time.perf_counter()
        for t in texts:
            pred.predict(t)
        ms = (time.perf_counter() - t0) * 1000 / len(texts)
        mb = size_mb([models_dir / f for f in files])
        if name == "emb_lr":
            # Енкодер MiniLM лежить у кеші Hugging Face, а не в ml/models / the MiniLM encoder lives in the HF cache
            try:
                from huggingface_hub import scan_cache_dir
                mb += round(sum(r.size_on_disk for r in scan_cache_dir().repos
                                if "paraphrase-multilingual-MiniLM" in r.repo_id) / 1024 ** 2, 2)
            except Exception:  # noqa: BLE001 — кеш недоступний / cache unavailable
                pass
        bench[name] = {"msPerPost": round(ms, 3), "sizeMb": mb, "n": len(texts)}
        print(f"  {name:<9} {ms:9.3f} мс/пост / ms per post   {mb:8.2f} МБ / MB")

    out = ek.RESULTS / "benchmark.json"
    out.write_text(json.dumps(bench, indent=2), encoding="utf-8")
    res_path = ek.RESULTS / "experiments.json"
    results = json.loads(res_path.read_text(encoding="utf-8"))
    for row in results.get("finalModel", {}).get("table", []):
        if row["name"] in bench:
            row["msPerPost"], row["sizeMb"] = bench[row["name"]]["msPerPost"], bench[row["name"]]["sizeMb"]
    res_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Збережено / Saved: {out}, finalModel")


if __name__ == "__main__":
    main()
