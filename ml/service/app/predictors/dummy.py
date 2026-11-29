"""
Dummy — найпростіша модель-мірило: завжди відповідає «не чутка».
Dummy — the simplest yardstick model: always answers "not a rumour".

Ймовірність — частка чуток у PHEME (2402 з 6425 ≈ 0,374), як у sklearn DummyClassifier(strategy="prior").
Вона завжди нижча за поріг 0,5, тож відповідь на будь-який текст однакова.
Будь-яка корисна модель має бути кращою за неї.
The probability is the rumour share in PHEME (≈ 0.374), as in sklearn DummyClassifier(strategy="prior").
It is always below the 0.5 threshold, so the answer is the same for any text.
Any useful model must beat it.
"""
from app.predictors.base import BasePredictor
from app.schemas import TokenWeight

RUMOUR_PRIOR = round(2402 / 6425, 4)


class DummyPredictor(BasePredictor):
    name = "dummy"

    def predict_proba(self, text: str) -> tuple[float, list[TokenWeight]]:
        # Текст не аналізується / The text is not analysed
        return RUMOUR_PRIOR, []
