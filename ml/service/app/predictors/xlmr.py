"""
XLM-RoBERTa, дотренована на PHEME (див. ml/research/scripts/train_xlmr.py, запуск у Colab).
XLM-RoBERTa fine-tuned on PHEME (see ml/research/scripts/train_xlmr.py, run in Colab).

torch/transformers імпортуються ліниво, щоб сервіс працював і без них.
torch/transformers are imported lazily so the service works without them.
"""
import logging
from pathlib import Path

from app.predictors.base import BasePredictor
from app.schemas import TokenWeight

logger = logging.getLogger(__name__)


class XlmrPredictor(BasePredictor):
    name = "xlmr"

    def __init__(self, model_dir: Path):
        self.model = None
        self.tokenizer = None
        if not (model_dir / "config.json").exists():
            logger.warning("XLM-R модель не знайдена / XLM-R model not found: %s", model_dir)
            return
        try:
            import torch  # noqa: F401
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
            logger.info("XLM-R модель завантажена / XLM-R model loaded: %s", model_dir)
        except ImportError:
            logger.warning("torch/transformers не встановлені / torch/transformers not installed")

    @property
    def is_ready(self) -> bool:
        return self.model is not None

    def predict_proba(self, text: str) -> tuple[float, list[TokenWeight]]:
        if self.model is None:
            raise RuntimeError("XLM-R не завантажена / XLM-R is not loaded")
        import torch

        inputs = self.tokenizer(text, truncation=True, max_length=128, return_tensors="pt")
        with torch.no_grad():
            logits = self.model(**inputs).logits
        prob = float(torch.softmax(logits, dim=-1)[0][1])

        # TODO: пояснення через LIME/SHAP або градієнти / explanation via LIME/SHAP or gradients
        return prob, []
