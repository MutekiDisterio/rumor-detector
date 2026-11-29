"""
Експорт Telegram Desktop → таблиця для ручної розмітки.
Telegram Desktop export → a table for manual labeling.

Як отримати експорт / How to get the export:
  Telegram Desktop → відкрити канал → ⋮ → «Експорт історії чату» →
  формат «Машиночитаний JSON», без фото/відео, період — останні 1–3 місяці.
  Telegram Desktop → open the channel → ⋮ → "Export chat history" →
  format "Machine-readable JSON", no photos/videos, period — last 1–3 months.
  Кожен канал дає папку з result.json / Each channel gives a folder with result.json.

Скрипт бере кілька result.json, відкидає короткі пости й дублікати і
випадково відбирає рівну кількість постів з кожного каналу.
The script takes several result.json files, drops short posts and duplicates and
randomly samples an equal number of posts from each channel.

Запуск / Run (з ml/research):
  python scripts/telegram_to_sheet.py --exports ../../data/telegram/*/result.json --per-channel 40 \
      --out ../../data/ukrainian/posts_to_label.csv

Далі відкрийте CSV в Excel / Google Sheets і заповніть колонку label (1 — чутка, 0 — ні).
Then open the CSV in Excel / Google Sheets and fill the label column (1 — rumour, 0 — not).
"""
import argparse
import csv
import json
import random
import re
from pathlib import Path

MIN_CHARS = 40          # коротші пости — зазвичай підписи або реклама / shorter posts are usually captions or ads
MAX_CHARS = 1500        # довгі лонгріди не схожі на твіти / long reads do not resemble tweets
AD_RE = re.compile(r"(реклам|промокод|знижк|розіграш|підписуйтесь|переходьте за посиланням|#ad\b)", re.I)


def message_text(msg: dict) -> str:
    """У JSON-експорті текст — рядок або список фрагментів / In the JSON export text is a string or a list of fragments."""
    t = msg.get("text", "")
    if isinstance(t, list):
        t = "".join(x if isinstance(x, str) else x.get("text", "") for x in t)
    return re.sub(r"\s+", " ", t).strip()


def read_export(path: Path) -> tuple[str, list[dict]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    channel = data.get("name") or path.parent.name
    posts = []
    for m in data.get("messages", []):
        if m.get("type") != "message":
            continue
        text = message_text(m)
        if not (MIN_CHARS <= len(text) <= MAX_CHARS) or AD_RE.search(text):
            continue
        posts.append({"id": f"{data.get('id', channel)}:{m['id']}", "channel": channel,
                      "date": m.get("date", ""), "forwarded_from": m.get("forwarded_from", "") or "",
                      "text": text})
    return channel, posts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exports", nargs="+", required=True, type=Path)
    ap.add_argument("--per-channel", type=int, default=40)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    seen, rows = set(), []
    for path in args.exports:
        channel, posts = read_export(path)
        uniq = []
        for p in posts:
            key = p["text"][:120].lower()
            if key not in seen:
                seen.add(key)
                uniq.append(p)
        picked = rng.sample(uniq, min(args.per_channel, len(uniq)))
        rows += picked
        print(f"  {channel}: придатних / usable {len(uniq)}, відібрано / sampled {len(picked)}")

    rng.shuffle(rows)  # перемішуємо, щоб під час розмітки не бачити, з якого каналу пост / shuffle so the channel is not obvious
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8-sig", newline="") as f:   # utf-8-sig — щоб Excel відкрив кирилицю
        w = csv.DictWriter(f, fieldnames=["id", "channel", "date", "forwarded_from", "text", "label", "note"])
        w.writeheader()
        for r in rows:
            w.writerow({**r, "label": "", "note": ""})
    print(f"Готово / Done: {len(rows)} постів / posts → {args.out}")


if __name__ == "__main__":
    main()
