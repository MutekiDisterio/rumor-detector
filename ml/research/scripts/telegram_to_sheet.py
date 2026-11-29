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

Додатково / Additionally:
  • --lang uk     — лише українські пости (за літерами і/ї/є/ґ проти ы/э/ъ/ё)
                    Ukrainian posts only (by і/ї/є/ґ vs ы/э/ъ/ё letters)
  • --since       — лише пости, починаючи з дати / posts from this date only
  • --counts      — скільки постів брати з кожного експорту (у тому ж порядку)
                    how many posts to take from each export (same order)
  • підписи каналів («ТРУХА⚡️Україна | Надіслати новину» тощо) вирізаються автоматично:
    фрагмент у кінці, що повторюється в ≥15% постів каналу, видаляється — щоб назва
    каналу не підказувала мітку.
    channel signatures are cut automatically: an ending repeated in ≥15% of a channel's
    posts is removed so the channel name does not give the label away.

Запуск / Run (з ml/research):
  python scripts/telegram_to_sheet.py --exports a/result.json b/result.json --counts 120 50 \
      --lang uk --since 2026-09-29 --out ../../data/ukrainian/posts_to_label.csv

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
AD_RE = re.compile(r"(реклам|промокод|знижк|розіграш|розпрода|підписуйтесь|переходьте за посиланням|aliexpress|"
                   r"#ad\b|переходь|реєструйся|бонус)", re.I)
UK_RE = re.compile("[іїєґІЇЄҐ]")
RU_RE = re.compile("[ыэъёЫЭЪЁ]")
SIGNATURE_SHARE = 0.15
# Хвости із закликом підписатися — у різних варіантах, тому окремим правилом
# Subscribe-call endings — they vary, so a separate rule
FOOTER_RE = re.compile(r"\s*(‼️\s*)?(Детальніше\s*)?(Підписатися|Підпишись|Підписуйтеся|Підписуйтесь|Надіслати новину)"
                       r"(?!.*[.!?]\s+\w{4,}.*[.!?]).*$", re.I | re.S)
TRAIL_TAG_RE = re.compile(r"\s*📹\s*[\w\s|]{0,40}$")


def language(text: str) -> str:
    """Груба оцінка мови / rough language guess: uk | ru | ?"""
    u, r = len(UK_RE.findall(text)), len(RU_RE.findall(text))
    return "uk" if u > r else "ru" if r > u else "?"


def find_signatures(texts: list[str]) -> list[str]:
    """
    Кінцівки, що повторюються в багатьох постах каналу (підписи, «надіслати новину»).
    Endings repeated across many of a channel's posts (signatures, "send news").
    """
    from collections import Counter
    found = []
    for k in range(12, 1, -1):  # довші — першими / longer first
        tails = Counter(" ".join(t.split()[-k:]) for t in texts if len(t.split()) > k)
        for tail, n in tails.most_common(3):
            if n >= SIGNATURE_SHARE * len(texts) and not any(tail in f for f in found):
                found.append(tail)
    return found


def strip_signatures(text: str, signatures: list[str]) -> str:
    for sig in signatures:
        if text.endswith(sig):
            text = text[: -len(sig)].rstrip(" |—-–·•")
    text = FOOTER_RE.sub("", text)
    text = TRAIL_TAG_RE.sub("", text)
    return text.strip().rstrip("▪️‼️ ").strip()


def message_text(msg: dict) -> str:
    """У JSON-експорті текст — рядок або список фрагментів / In the JSON export text is a string or a list of fragments."""
    t = msg.get("text", "")
    if isinstance(t, list):
        t = "".join(x if isinstance(x, str) else x.get("text", "") for x in t)
    return re.sub(r"\s+", " ", t).strip()


def read_export(path: Path, lang: str | None, since: str | None) -> tuple[str, list[dict], list[str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    channel = data.get("name") or path.parent.name
    raw = []
    for m in data.get("messages", []):
        if m.get("type") != "message":
            continue
        if since and m.get("date", "") < since:
            continue
        text = message_text(m)
        if text:
            raw.append((m, text))
    signatures = find_signatures([t for _, t in raw])
    posts = []
    for m, text in raw:
        text = strip_signatures(text, signatures)
        if not (MIN_CHARS <= len(text) <= MAX_CHARS) or AD_RE.search(text):
            continue
        if lang and language(text) != lang:
            continue
        posts.append({"id": f"{data.get('id', channel)}:{m['id']}", "channel": channel,
                      "date": m.get("date", ""), "forwarded_from": m.get("forwarded_from", "") or "",
                      "text": text})
    return channel, posts, signatures


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--exports", nargs="+", required=True, type=Path)
    ap.add_argument("--per-channel", type=int, default=40)
    ap.add_argument("--counts", type=int, nargs="*", help="кількість на кожен експорт / count per export")
    ap.add_argument("--lang", choices=["uk", "ru"], help="лише ця мова / only this language")
    ap.add_argument("--since", help="з дати РРРР-ММ-ДД / from date YYYY-MM-DD")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    seen, rows = set(), []
    if args.counts and len(args.counts) != len(args.exports):
        raise SystemExit("--counts має містити стільки чисел, скільки експортів / --counts must match --exports")
    for i, path in enumerate(args.exports):
        channel, posts, signatures = read_export(path, args.lang, args.since)
        if signatures:
            print(f"  {channel}: вирізано підписи / signatures removed: {signatures}")
        want = args.counts[i] if args.counts else args.per_channel
        uniq = []
        for p in posts:
            key = p["text"][:120].lower()
            if key not in seen:
                seen.add(key)
                uniq.append(p)
        picked = rng.sample(uniq, min(want, len(uniq)))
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
