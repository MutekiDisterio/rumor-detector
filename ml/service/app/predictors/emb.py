"""
Ембедінги + логістична регресія (див. ml/research/scripts/train_embeddings.py --final).
Embeddings + logistic regression (see ml/research/scripts/train_embeddings.py --final).

Багатомовна модель paraphrase-multilingual-MiniLM-L12-v2 перетворює текст на вектор,
LR на векторах дає ймовірність чутки. Поріг береться з emb_lr.joblib.
The multilingual model turns text into a vector; LR on vectors gives the rumour probability.
The threshold is taken from emb_lr.joblib.

sentence-transformers імпортується ліниво, щоб сервіс працював і без нього.
При першому запуску модель-енкодер (~470 МБ) завантажується з Hugging Face і кешується.
sentence-transformers is imported lazily so the service works without it.
On first start the encoder (~470 MB) is downloaded from Hugging Face and cached.
"""
import logging
from pathlib import Path

import joblib

from app.predictors.base import BasePredictor
from app.schemas import TokenWeight

logger = logging.getLogger(__name__)


class EmbeddingPredictor(BasePredictor):
    name = "emb_lr"

    def __init__(self, model_path: Path):
        self.clf = None
        self.encoder = None
        if not model_path.exists():
            logger.warning("Модель ембедінгів не знайдена / Embedding model not found: %s", model_path)
            return
        try:
            from sentence_transformers import SentenceTransformer

            bundle = joblib.load(model_path)
            self.encoder = SentenceTransformer(bundle["encoder"])
            self.clf = bundle["model"]
            self.threshold = float(bundle.get("threshold", 0.5))
            logger.info("Модель ембедінгів завантажена / Embedding model loaded: %s (поріг / threshold %.2f)",
                        model_path, self.threshold)
        except ImportError:
            logger.warning("sentence-transformers не встановлено / sentence-transformers not installed")

    @property
    def is_ready(self) -> bool:
        return self.clf is not None

    def predict_proba(self, text: str) -> tuple[float, list[TokenWeight]]:
        if self.clf is None:
            raise RuntimeError("Модель ембедінгів не завантажена / Embedding model is not loaded")
        vec = self.encoder.encode([text], normalize_embeddings=True, convert_to_numpy=True)
        prob = float(self.clf.predict_proba(vec)[0][1])
        # Вектор із 384 чисел не прив'язаний до окремих слів, тож пояснення по токенах немає
        # A 384-number vector is not tied to individual words, so there is no per-token explanation
        return prob, []
