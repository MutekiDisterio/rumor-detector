"""Тести API / API tests.  Запуск / Run:  pytest"""
from fastapi.testclient import TestClient

from app.main import app
from app.predictors.rules import RulesPredictor


def test_health():
    with TestClient(app) as client:
        r = client.get("/health")
        assert r.status_code == 200
        assert r.json()["models"]["rules"] is True


def test_predict_rules():
    with TestClient(app) as client:
        r = client.post("/predict", json={"text": "Кажуть, що у місті ТЕРМІНОВО перекрили дороги!!!", "model": "rules"})
        assert r.status_code == 200
        body = r.json()
        assert body["label"] == "Rumor"
        assert 0 <= body["probability"] <= 1
        assert any(t["token"] == "кажуть" for t in body["explanation"])


def test_unknown_model_returns_400():
    with TestClient(app) as client:
        r = client.post("/predict", json={"text": "test text", "model": "gpt"})
        assert r.status_code == 400


def test_dummy_always_says_not_rumour():
    with TestClient(app) as client:
        for text in ("Кажуть, що ТЕРМІНОВО перекрили всі мости!!!", "Police confirmed the arrest https://bbc.com"):
            r = client.post("/predict", json={"text": text, "model": "dummy"})
            assert r.status_code == 200
            assert r.json()["label"] == "NonRumor"


def test_rules_news_with_link_is_less_suspicious():
    p = RulesPredictor()
    rumor, _ = p.predict_proba("Reportedly the gunmen are still inside!!! Unconfirmed")
    news, _ = p.predict_proba("Police confirmed the suspects were arrested https://bbc.com/news/1")
    assert rumor > news
