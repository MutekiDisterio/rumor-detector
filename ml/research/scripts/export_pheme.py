"""
Перетворює сирий датасет PHEME у дві форми:
  1) data/pheme.csv            — плоска таблиця для тренування моделей
  2) data/pheme_threads.json   — гілки з відповідями для імпорту в C# бекенд

Converts the raw PHEME dataset into two forms:
  1) data/pheme.csv            — flat table for model training
  2) data/pheme_threads.json   — threads with replies for the C# backend import

Очікувана структура (PHEME 9 подій, all-rnr-annotated-threads):
Expected layout (PHEME 9 events, all-rnr-annotated-threads):
  <root>/<event>-all-rnr-threads/{rumours,non-rumours}/<tweet_id>/
        source-tweets/<tweet_id>.json
        reactions/*.json
        annotation.json      (лише для чуток / rumours only)

Запуск / Run:
  python export_pheme.py --root ../../../data/raw/all-rnr-annotated-threads --out ../../../data
"""
import argparse
import csv
import json
from datetime import datetime
from pathlib import Path

TWITTER_DATE = "%a %b %d %H:%M:%S %z %Y"


def parse_date(value: str) -> str:
    try:
        return datetime.strptime(value, TWITTER_DATE).isoformat()
    except (ValueError, TypeError):
        return "1970-01-01T00:00:00+00:00"


def is_real_file(path: Path) -> bool:
    """
    Пропускає службові файли macOS (._*, .DS_Store), які є в архіві PHEME.
    Skips macOS metadata files (._*, .DS_Store) present in the PHEME archive.
    """
    return not path.name.startswith(".")


def json_files(folder: Path) -> list[Path]:
    return sorted(p for p in folder.glob("*.json") if is_real_file(p))


def read_json(path: Path) -> dict | None:
    """Читає JSON; биті файли пропускає з попередженням / Reads JSON; skips broken files with a warning."""
    try:
        with path.open(encoding="utf-8") as f:
            return json.load(f)
    except (UnicodeDecodeError, json.JSONDecodeError) as e:
        print(f"  ! пропущено / skipped {path.name}: {e.__class__.__name__}")
        return None


def veracity_from_annotation(path: Path) -> str | None:
    """Правдивість чутки з annotation.json / Rumour veracity from annotation.json."""
    if not path.exists():
        return None
    a = read_json(path)
    if a is None:
        return "unverified"
    if str(a.get("misinformation")) == "1":
        return "false"
    if str(a.get("true")) == "1":
        return "true"
    return "unverified"


def parse_thread(thread_dir: Path, event: str, is_rumor: bool) -> dict | None:
    # У різних версіях PHEME папка зветься source-tweets або source-tweet
    # Different PHEME versions name the folder source-tweets or source-tweet
    src_files = json_files(thread_dir / "source-tweets") or json_files(thread_dir / "source-tweet")
    if not src_files:
        return None
    src = read_json(src_files[0])
    if src is None:
        return None
    user = src.get("user", {})

    replies = []
    for rf in json_files(thread_dir / "reactions"):
        r = read_json(rf)
        if r is None:
            continue
        if str(r.get("id_str", r.get("id"))) == str(src.get("id_str", src.get("id"))):
            continue  # деякі дампи дублюють пост / some dumps duplicate the source
        replies.append({
            "id": str(r.get("id_str", r.get("id"))),
            "parentId": str(r["in_reply_to_status_id_str"]) if r.get("in_reply_to_status_id_str") else None,
            "text": r.get("text", ""),
            "stance": None,  # заповнюється з RumourEval / filled from RumourEval
            "createdAt": parse_date(r.get("created_at")),
        })

    return {
        "id": str(src.get("id_str", src.get("id"))),
        "event": event,
        "text": src.get("text", ""),
        "isRumor": is_rumor,
        "veracity": veracity_from_annotation(thread_dir / "annotation.json") if is_rumor else None,
        "authorName": user.get("screen_name", ""),
        "authorFollowers": int(user.get("followers_count", 0) or 0),
        "authorVerified": bool(user.get("verified", False)),
        "createdAt": parse_date(src.get("created_at")),
        "replies": replies,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    threads = []
    for event_dir in sorted(p for p in args.root.iterdir() if p.is_dir() and is_real_file(p)):
        event = event_dir.name.replace("-all-rnr-threads", "")
        for folder, is_rumor in (("rumours", True), ("non-rumours", False)):
            for thread_dir in sorted(p for p in (event_dir / folder).glob("*") if p.is_dir() and is_real_file(p)):
                t = parse_thread(thread_dir, event, is_rumor)
                if t:
                    threads.append(t)
        print(f"[{event}] гілок / threads: {sum(1 for t in threads if t['event'] == event)}")

    if not threads:
        print("Не знайдено жодної гілки — перевірте шлях --root / No threads found — check the --root path")
        return

    with (args.out / "pheme_threads.json").open("w", encoding="utf-8") as f:
        json.dump(threads, f, ensure_ascii=False)

    with (args.out / "pheme.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["id", "event", "text", "label", "veracity", "reply_count",
                    "author_followers", "author_verified", "created_at"])
        for t in threads:
            w.writerow([t["id"], t["event"], t["text"], int(t["isRumor"]), t["veracity"] or "",
                        len(t["replies"]), t["authorFollowers"], int(t["authorVerified"]), t["createdAt"]])

    rumors = sum(t["isRumor"] for t in threads)
    print(f"Готово / Done: {len(threads)} гілок / threads, чуток / rumours: {rumors} ({rumors / max(len(threads), 1):.1%})")


if __name__ == "__main__":
    main()
