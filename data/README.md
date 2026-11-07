# Дані / Data

1. Завантажте PHEME (9 подій) з figshare: шукайте **"PHEME dataset for Rumour Detection and Veracity Classification"**
   (архів `PHEME_veracity.tar.bz2`) і розпакуйте в `data/raw/`.
   Download PHEME (9 events) from figshare and extract it into `data/raw/`.

2. Згенеруйте CSV і JSON / Generate CSV and JSON:
   ```bash
   cd ml/research/scripts
   python export_pheme.py --root ../../../data/raw/all-rnr-annotated-threads --out ../../../data
   ```

Після цього тут з'являться / After that you'll have:
- `pheme.csv` — для тренування / for training
- `pheme_threads.json` — для імпорту в БД (C# робить це автоматично при старті) / for DB import (C# does it on startup)

Ці файли не комітяться в git / These files are not committed to git.
