"""
Аналіз помилок XLM-R (каліброваної) на PHEME і на українських постах.
Error analysis of (calibrated) XLM-R on PHEME and on Ukrainian posts.

  • найвпевненіші помилки: 10 FP і 10 FN на PHEME, 8 FP і 8 FN на українських постах;
    most confident errors: 10 FP and 10 FN on PHEME, 8 + 8 on Ukrainian posts;
  • окремо putinmissing — найслабша подія / putinmissing separately — the weakest event;
  • зрізи / slices: подія, правдивість чутки, «BREAKING», питання, URL, довжина, офіційне джерело (укр.).
Результат / Output: results/error_analysis/*.csv і блок "errors" у experiments.json.

Спершу / First: python scripts/calibrate_xlmr.py
Запуск / Run (з ml/research):  python scripts/error_analysis.py --json ../../data/pheme_threads.json
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

import evalkit as ek

OFFICIAL_UK = re.compile(r"[—–-]\s*(?:кличко|ова|ода|кмва|мва|прокуратур|генштаб|зеленськ|буданов|нацпол|дснс|мвс|"
                         r"сили оборони|пресслужб|міністр|голова)", re.I)
ANON_UK = re.compile(r"(?:з посиланням на (?:джерел|високопоставлен)|монітор|місцеві (?:змі|канали)|пабліки|у мережі|"
                     r"кажуть|нібито|ймовірно|за даними росзмі)", re.I)


def slice_table(df: pd.DataFrame, col: str) -> list[dict]:
    rows = []
    for val, g in df.groupby(col):
        err = (g["pred"] != g["label"])
        rows.append({"value": str(val), "n": int(len(g)), "errorRate": round(float(err.mean()), 4),
                     "fp": int(((g["pred"] == 1) & (g["label"] == 0)).sum()),
                     "fn": int(((g["pred"] == 0) & (g["label"] == 1)).sum())})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", required=True, type=Path)
    ap.add_argument("--results", type=Path, default=ek.RESULTS / "experiments.json")
    args = ap.parse_args()
    out_dir = ek.RESULTS / "error_analysis"; out_dir.mkdir(parents=True, exist_ok=True)
    results = json.loads(args.results.read_text(encoding="utf-8"))
    cal = results["calibration"]

    # ---------- PHEME ----------
    th = ek.load_threads(args.json)[["id", "text", "veracity"]]
    x = pd.read_csv(ek.PRED_DIR / "xlmr_calibrated.csv", dtype={"id": str})
    x = x.merge(pd.read_csv(ek.PRED_DIR / "xlmr.csv", dtype={"id": str})[["id", "pred"]], on="id").merge(th, on="id")
    x["veracity"] = x["veracity"].fillna("— (не чутка)")
    x["breaking"] = x["text"].str.contains(r"\bbreaking\b", case=False)
    x["question"] = x["text"].str.contains(r"\?")
    x["url"] = x["text"].str.contains(r"https?://")
    x["long"] = x["text"].str.len() > 100
    err = x[x["pred"] != x["label"]]
    fp = err[err["label"] == 0].sort_values("prob_cal", ascending=False).head(10)
    fn = err[err["label"] == 1].sort_values("prob_cal").head(10)
    cols = ["event", "label", "prob_cal", "veracity", "text"]
    pd.concat([fp.assign(kind="FP"), fn.assign(kind="FN")])[["kind"] + cols].to_csv(out_dir / "pheme_top_errors.csv", index=False)
    pu = x[x["event"] == "putinmissing"]
    pu[pu["pred"] != pu["label"]].sort_values("prob_cal")[cols].to_csv(out_dir / "putinmissing_errors.csv", index=False)

    pheme = {"n": int(len(x)), "errors": int(len(err)),
             "fp": int((err["label"] == 0).sum()), "fn": int((err["label"] == 1).sum()),
             "slices": {c: slice_table(x, c) for c in ("event", "veracity", "breaking", "question", "url", "long")},
             "putinmissing": {"n": int(len(pu)), "errors": int((pu["pred"] != pu["label"]).sum()),
                              "fp": int(((pu["pred"] == 1) & (pu["label"] == 0)).sum()),
                              "fn": int(((pu["pred"] == 0) & (pu["label"] == 1)).sum()),
                              "questionShareRumours": round(float(pu[pu["label"] == 1]["question"].mean()), 4)}}

    # ---------- Українська / Ukrainian ----------
    uk = pd.read_csv(ek.PRED_DIR / "ukrainian.csv", encoding="utf-8-sig", dtype={"id": str})
    p = np.clip(uk["prob_xlmr"].to_numpy(), 1e-6, 1 - 1e-6)
    uk["prob_cal"] = 1 / (1 + np.exp(-np.log(p / (1 - p)) / cal["temperatureFinal"]))
    uk["pred"] = (uk["prob_cal"] >= cal["serviceThreshold"]["calibrated"]).astype(int)
    uk["source"] = np.where(uk["text"].str.contains(OFFICIAL_UK), "офіційне джерело",
                            np.where(uk["text"].str.contains(ANON_UK), "анонімне джерело", "без явного джерела"))
    uk["casualties"] = uk["text"].str.contains(r"(?:загин|поранен|постраждал|вбит|тіло|жертв)", case=False)
    ue = uk[uk["pred"] != uk["label"]]
    ufp = ue[ue["label"] == 0].sort_values("prob_cal", ascending=False).head(8)
    ufn = ue[ue["label"] == 1].sort_values("prob_cal").head(8)
    pd.concat([ufp.assign(kind="FP"), ufn.assign(kind="FN")])[["kind", "label", "prob_cal", "source", "text"]] \
        .to_csv(out_dir / "ukrainian_top_errors.csv", index=False, encoding="utf-8-sig")
    ukr = {"n": int(len(uk)), "errors": int(len(ue)), "fp": int((ue["label"] == 0).sum()), "fn": int((ue["label"] == 1).sum()),
           "slices": {c: slice_table(uk, c) for c in ("source", "casualties")}}

    print(f"PHEME: помилок / errors {pheme['errors']} з / of {pheme['n']} (FP {pheme['fp']}, FN {pheme['fn']})")
    for c in ("veracity", "breaking", "question"):
        print(f"  {c}: {[(r['value'], r['n'], r['errorRate'], r['fp'], r['fn']) for r in pheme['slices'][c]]}")
    print(f"  putinmissing: {pheme['putinmissing']}")
    print(f"Українська: помилок {ukr['errors']} з {ukr['n']} (FP {ukr['fp']}, FN {ukr['fn']})")
    for c in ("source", "casualties"):
        print(f"  {c}: {[(r['value'], r['n'], r['errorRate'], r['fp'], r['fn']) for r in ukr['slices'][c]]}")

    results["errors"] = {"pheme": pheme, "ukrainian": ukr,
                         "files": ["results/error_analysis/pheme_top_errors.csv",
                                   "results/error_analysis/putinmissing_errors.csv",
                                   "results/error_analysis/ukrainian_top_errors.csv"]}
    args.results.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print("Збережено / Saved: \"errors\" + CSV")


if __name__ == "__main__":
    main()
