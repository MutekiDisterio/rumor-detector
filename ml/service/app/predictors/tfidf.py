"""
TF-IDF + Logistic Regression. Модель тренується в ml/research/scripts/train_baselines.py.
TF-IDF + Logistic Regression. The model is trained in ml/research/scripts/train_baselines.py.
"""
import logging
from pathlib import Path

import joblib
import numpy as np

from app.predictors.base import BasePredictor
from app.schemas import TokenWeight

logger = logging.getLogger(__name__)


class TfidfPredictor(BasePredictor):
    name = "tfidf_logreg"

    def __init__(self, model_path: Path, top_k: int = 8):
        self.top_k = top_k
        self.pipeline = None
        if model_path.exists():
            self.pipeline = joblib.load(model_path)
            logger.info("TF-IDF модель завантажена / TF-IDF model loaded: %s", model_path)
        else:
            logger.warning("TF-IDF модель не знайдена / TF-IDF model not found: %s", model_path)

    @property
    def is_ready(self) -> bool:
        return self.pipeline is not None

    def predict_proba(self, text: str) -> tuple[float, list[TokenWeight]]:
        if self.pipeline is None:
            raise RuntimeError("Модель не натренована / Model is not trained")

        vectorizer = self.pipeline.named_steps["tfidf"]
        clf = self.pipeline.named_steps["clf"]

        prob = float(self.pipeline.predict_proba([text])[0][1])

        # Внесок слова = tf-idf значення * коефіцієнт моделі
        # Token contribution = tf-idf value * model coefficient
        vec = vectorizer.transform([text])
        names = vectorizer.get_feature_names_out()
        contributions = vec.multiply(clf.coef_[0]).tocsr()
        idx = contributions.indices
        vals = contributions.data
        order = np.argsort(-np.abs(vals))[: self.top_k]
        explanation = [TokenWeight(token=str(names[idx[i]]), weight=round(float(vals[i]), 4)) for i in order]

        return prob, explanation
