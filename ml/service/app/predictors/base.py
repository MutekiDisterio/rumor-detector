"""Базовий інтерфейс предиктора / Base predictor interface."""
from abc import ABC, abstractmethod

from app.schemas import Prediction, TokenWeight


class BasePredictor(ABC):
    name: str = "base"
    # Поріг «чутка / не чутка». Моделі з підібраним порогом перевизначають його.
    # Rumour / non-rumour threshold. Models with a tuned threshold override it.
    threshold: float = 0.5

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
            label="Rumor" if prob >= self.threshold else "NonRumor",
            explanation=explanation,
        )
