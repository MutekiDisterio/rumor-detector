"""
Базова лінія без машинного навчання: прості евристики.
Baseline without machine learning: simple heuristics.

Цей самий клас використовується в ml/research для оцінки на PHEME.
The same class is used in ml/research for evaluation on PHEME.
"""
import math
import re

from app.predictors.base import BasePredictor
from app.schemas import TokenWeight

# Маркери непевності (англ. для PHEME + укр./рос. для Telegram)
# Uncertainty markers (English for PHEME + Ukrainian/Russian for Telegram)
UNCERTAINTY_MARKERS = [
    # en
    "reportedly", "unconfirmed", "rumor", "rumour", "allegedly", "sources say",
    "breaking", "apparently", "claims", "may have", "possibly", "unverified",
    # uk
    "кажуть", "за чутками", "за неперевіреними даними", "джерела повідомляють",
    "нібито", "ймовірно", "інсайд", "терміново", "увага", "за інформацією",
    # ru
    "говорят", "по слухам", "якобы", "источники сообщают", "срочно",
]

URL_RE = re.compile(r"https?://\S+")


class RulesPredictor(BasePredictor):
    name = "rules"

    # Ваги правил підібрані вручну — це і є «базова лінія»
    # Rule weights are hand-tuned — this is the "baseline"
    W_MARKER = 1.2
    W_EXCLAMATION = 0.4
    W_CAPS = 0.6
    W_QUESTION = 0.5
    W_NO_URL = 0.5
    BIAS = -1.5

    def predict_proba(self, text: str) -> tuple[float, list[TokenWeight]]:
        lower = text.lower()
        score = self.BIAS
        explanation: list[TokenWeight] = []

        for marker in UNCERTAINTY_MARKERS:
            if marker in lower:
                score += self.W_MARKER
                explanation.append(TokenWeight(token=marker, weight=self.W_MARKER))

        exclamations = min(text.count("!"), 3)
        if exclamations:
            score += self.W_EXCLAMATION * exclamations
            explanation.append(TokenWeight(token="!", weight=self.W_EXCLAMATION * exclamations))

        caps_words = [w for w in re.findall(r"\b\w{3,}\b", text) if w.isupper()]
        if caps_words:
            score += self.W_CAPS
            explanation.extend(TokenWeight(token=w, weight=self.W_CAPS) for w in caps_words[:3])

        if "?" in text:
            score += self.W_QUESTION
            explanation.append(TokenWeight(token="?", weight=self.W_QUESTION))

        if not URL_RE.search(text):
            score += self.W_NO_URL
            explanation.append(TokenWeight(token="[немає посилання / no link]", weight=self.W_NO_URL))

        prob = 1 / (1 + math.exp(-score))  # сигмоїда / sigmoid
        return prob, explanation
