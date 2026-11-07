"""Базовий інтерфейс предиктора / Base predictor interface."""
from abc import ABC, abstractmethod

from app.schemas import Prediction, TokenWeight


class BasePredictor(ABC):
    name: str = "base"

    @property
    def is_ready(self) -> bool:
        """Чи завантажена модель / Whether the model is loaded."""
        return True

    @abstractmethod
    def predict_proba(self, text: str) -> tuple[float, list[TokenWeight]]:
        """Повертає (ймовірність чутки, пояснення) / Returns (rumor probability, explanation)."""

    def predict(self, text: str) -> Prediction:
        prob, explanation = self.predict_proba(text)
        return Prediction(
            model=self.name,
            probability=round(float(prob), 4),
            label="Rumor" if prob >= 0.5 else "NonRumor",
            explanation=explanation,
        )
