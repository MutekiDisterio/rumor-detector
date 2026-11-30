"""
XLM-RoBERTa, дотренована на PHEME (див. ml/research/scripts/train_xlmr_loeo.py, запуск у Colab).
XLM-RoBERTa fine-tuned on PHEME (see ml/research/scripts/train_xlmr_loeo.py, run in Colab).

torch/transformers імпортуються ліниво, щоб сервіс працював і без них.
torch/transformers are imported lazily so the service works without them.
"""
import json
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
        # Temperature scaling (ml/research/scripts/calibrate_xlmr.py): логіт ділиться на T
        # Temperature scaling: the logit is divided by T
        self.temperature = 1.0
        if not (model_dir / "config.json").exists():
            logger.warning("XLM-R модель не знайдена / XLM-R model not found: %s", model_dir)
            return
        try:
            import torch  # noqa: F401
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            self.tokenizer = AutoTokenizer.from_pretrained(model_dir)
            self.model = AutoModelForSequenceClassification.from_pretrained(model_dir).eval()
            # Поріг, підібраний під час навчання (train_xlmr_loeo.py --final) / threshold tuned during training
            thr_file = model_dir / "threshold.json"
            if thr_file.exists():
                self.threshold = float(json.loads(thr_file.read_text(encoding="utf-8"))["threshold"])
            # Калібрування: T і поріг у каліброваній шкалі (рішення ті самі, число чесніше)
            # Calibration: T and the threshold on the calibrated scale (same decisions, a more honest number)
            cal_file = model_dir / "calibration.json"
            if cal_file.exists():
                cal = json.loads(cal_file.read_text(encoding="utf-8"))
                self.temperature = float(cal["temperature"])
                self.threshold = float(cal["threshold"])
            logger.info("XLM-R модель завантажена / XLM-R model loaded: %s (поріг / threshold %.3f, T %.2f)",
                        model_dir, self.threshold, self.temperature)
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
        prob = float(torch.softmax(logits / self.temperature, dim=-1)[0][1])

        # TODO: пояснення через LIME/SHAP або градієнти / explanation via LIME/SHAP or gradients
        return prob, []
