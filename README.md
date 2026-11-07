# Детектор чуток у соціальних мережах / Rumor Detection in Social Media

Курсова робота: виявлення чуток методами машинного навчання з урахуванням тексту та реакцій користувачів.
Coursework: rumor detection with machine learning using post text and user reactions.

## Архітектура / Architecture

```
React (Vite, TS)  →  ASP.NET Core 8 Web API  →  Python FastAPI (ML inference)
     :3000                  :5000                        :8000
                              ↓
                        PostgreSQL :5432
```

| Папка | Що всередині |
|---|---|
| `backend/` | C# solution: `Api` (контролери, middleware), `Application` (сервіси, DTO, інтерфейси), `Domain` (сутності), `Infrastructure` (EF Core, репозиторії, ML-клієнт), `tests/` (xUnit) |
| `ml/service/` | FastAPI: `/predict`, `/predict/batch`, `/models`, `/health`; моделі `rules`, `tfidf_logreg`, `xlmr` |
| `ml/research/` | Дослідницька частина: скрипти підготовки даних, тренування, notebooks, `results/experiments.json` |
| `ml/models/` | Натреновані моделі (не в git) |
| `frontend/` | React: 6 сторінок — Аналіз, Порівняння, Дослідження, Датасет, Історія, Пакетний аналіз |
| `data/` | PHEME та згенеровані файли (не в git) |

## Швидкий старт / Quick start

### 1. Дані та моделі / Data and models
```bash
# PHEME → data/raw/ (див. data/README.md)
cd ml/research
pip install -r requirements.txt
python scripts/export_pheme.py --root ../../data/raw/all-rnr-annotated-threads --out ../../data
python scripts/train_baselines.py --csv ../../data/pheme.csv
# → ml/models/tfidf_logreg.joblib, ml/research/results/experiments.json
```
XLM-R тренується в Google Colab (`scripts/train_xlmr.py`), результат копіюється в `ml/models/xlmr/`.
Без XLM-R система теж працює — модель просто позначається як недоступна.

### 2а. Усе в Docker / Everything in Docker
```bash
docker compose up --build
```
- Фронтенд: http://localhost:3000
- Swagger API: http://localhost:5000/swagger
- ML docs: http://localhost:8000/docs

### 2б. Локально для розробки / Local dev
```bash
# БД / DB
docker compose up db -d

# ML
cd ml/service && pip install -r requirements-dev.txt && uvicorn app.main:app --reload --port 8000

# API
cd backend && dotnet run --project src/RumorDetection.Api      # http://localhost:5000/swagger

# Frontend
cd frontend && npm install && npm run dev                      # http://localhost:5173
```

## Тести / Tests
```bash
cd backend && dotnet test
cd ml/service && pytest
```

## API (C#)

| Метод | Шлях | Опис |
|---|---|---|
| POST | `/api/analysis` | Аналіз тексту однією моделлю |
| POST | `/api/analysis/compare` | Усі моделі на одному тексті |
| POST | `/api/analysis/batch?model=` | CSV-файл → результати (до 100) |
| GET | `/api/analysis/history?page=&pageSize=` | Історія |
| GET / DELETE | `/api/analysis/{id}` | Деталі / видалення |
| GET | `/api/models` | Моделі та метрики |
| GET | `/api/experiments` | Результати експериментів |
| GET | `/api/dataset/threads?event=&label=&page=` | Гілки PHEME |
| GET | `/api/dataset/threads/{id}` | Гілка з деревом відповідей |
| GET | `/api/dataset/stats` | Статистика датасету |

## Що далі / Next steps (TODO)

- [ ] `ml/research/notebooks/01_eda.ipynb` — розвідувальний аналіз
- [ ] Ознаки реакцій + стенси RumourEval, порівняння «текст» vs «текст + реакції»
- [ ] XLM-R у Colab, пояснення через LIME/SHAP
- [ ] Український мінінабір (200–300 постів з Telegram)
- [ ] Оновити метрики в `DbSeeder` реальними значеннями
- [ ] (опційно) JWT-авторизація, міграції EF замість `EnsureCreated`

**Диплом:** збирач Telegram (BackgroundService / Telethon), SignalR-стрічка в реальному часі, граф пересилань, Telegram-бот.
