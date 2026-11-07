# Notebooks

Рекомендований порядок / Recommended order:

1. `01_eda.ipynb` — розподіл чуток за подіями, довжина текстів, кількість відповідей, графіки для розділу 2
2. `02_baselines.ipynb` — правила + TF-IDF (можна просто викликати `scripts/train_baselines.py`)
3. `03_reactions.ipynb` — ознаки реакцій (кількість відповідей, стенси) і порівняння «текст» vs «текст + реакції»
4. `04_xlmr.ipynb` — дотренування XLM-R у Colab (`scripts/train_xlmr.py`)
5. `05_ukrainian.ipynb` — перевірка на українському мінінаборі
6. `06_error_analysis.ipynb` — аналіз помилок

Графіки зберігайте в `../results/figures/` — вони підуть у пояснювальну записку.
Save figures to `../results/figures/` — they go into the report.
