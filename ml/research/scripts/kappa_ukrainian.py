"""
Узгодженість розмітки українського набору: κ Коена між двома розмітниками.
Agreement of the Ukrainian labels: Cohen's κ between two annotators.

Крок 1 / Step 1 — аркуш для другої людини (60 постів, стратифіковано за міткою, без міток і причин):
  python scripts/kappa_ukrainian.py make --labeled ../../data/ukrainian/posts_labeled.xlsx \
      --out ../../data/ukrainian/second_annotator.xlsx
Крок 2 / Step 2 — друга людина заповнює колонку label (0 / 1 / порожньо), не бачачи перших міток.
Крок 3 / Step 3 — підрахунок / computing:
  python scripts/kappa_ukrainian.py score --labeled ../../data/ukrainian/posts_labeled.xlsx \
      --second ../../data/ukrainian/second_annotator.xlsx
Результат / Output: κ, частка збігів, матриця 2×2, список розбіжностей → блок "ukrainianAgreement".
Інтерпретація κ (Landis & Koch): 0,41–0,60 помірна, 0,61–0,80 суттєва, > 0,80 майже повна.
Interpretation (Landis & Koch): 0.41–0.60 moderate, 0.61–0.80 substantial, > 0.80 almost perfect.
"""
import argparse
import json
from pathlib import Path

import pandas as pd

import evalkit as ek

N_DEFAULT = 60


def read_labels(path: Path) -> pd.DataFrame:
    df = pd.read_excel(path, sheet_name=0, dtype=str)
    df.columns = [str(c).split(" ")[0] for c in df.columns]
    df["label"] = df["label"].fillna("").astype(str).str.strip().str.replace(r"\.0$", "", regex=True)
    return df


def make(args) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.worksheet.datavalidation import DataValidation

    df = read_labels(args.labeled)
    lab = df[df["label"].isin(["0", "1"])]
    share = (lab["label"] == "1").mean()
    n1 = round(args.n * share); n0 = args.n - n1
    pick = pd.concat([lab[lab["label"] == "1"].sample(n1, random_state=ek.SEED),
                      lab[lab["label"] == "0"].sample(n0, random_state=ek.SEED)]).sample(frac=1, random_state=ek.SEED)

    wb = Workbook(); ws = wb.active; ws.title = "Розмітка"
    ws.append(["id", "text (текст поста)", "label (1 — чутка, 0 — ні, порожньо — пропустити)", "note"])
    for _, r in pick.iterrows():
        ws.append([r["id"], r["text"], None, None])
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor="1F3A26")
        c.alignment = Alignment(wrap_text=True, vertical="center")
    for col, w in {"A": 14, "B": 95, "C": 16, "D": 22}.items():
        ws.column_dimensions[col].width = w
    for row in ws.iter_rows(min_row=2):
        row[1].alignment = Alignment(wrap_text=True, vertical="top")
    dv = DataValidation(type="list", formula1='"0,1"', allow_blank=True)
    ws.add_data_validation(dv); dv.add(f"C2:C{ws.max_row}")
    ws.freeze_panes = "C2"
    ws2 = wb.create_sheet("Як розмічати")
    for line in [
        "Розмічайте самостійно, не дивлячись на чужі мітки й не перевіряючи факти в інтернеті.",
        "1 — чутка: твердження про факт без підтвердженого джерела на момент публікації "
        "(«кажуть», «джерела», «монітори», «місцеві ЗМІ», «пабліки», «за неперевіреними даними»).",
        "0 — не чутка: твердження з перевірюваним джерелом (названа офіційна особа чи орган, документ, рішення, "
        "оголошення самої організації, власний кореспондент на місці).",
        "порожньо — пост не про факт: думка, жарт, реклама, привітання, анонс.",
        "Чутка ≠ неправда: оцінюйте лише, чи було твердження підтверджене в момент публікації.",
    ]:
        ws2.append([line])
    ws2.column_dimensions["A"].width = 130
    args.out.parent.mkdir(parents=True, exist_ok=True)
    wb.save(args.out)
    print(f"Аркуш / Sheet: {args.out} ({len(pick)} постів, чуток / rumours {n1})")


def score(args) -> None:
    from sklearn.metrics import cohen_kappa_score

    a, b = read_labels(args.labeled), read_labels(args.second)
    m = a[["id", "label", "text"]].merge(b[["id", "label"]], on="id", suffixes=("_1", "_2"))
    both = m[m["label_1"].isin(["0", "1"]) & m["label_2"].isin(["0", "1"])]
    skipped = int(len(m) - len(both))
    k = float(cohen_kappa_score(both["label_1"], both["label_2"]))
    agree = float((both["label_1"] == both["label_2"]).mean())
    cm = pd.crosstab(both["label_1"], both["label_2"]).reindex(index=["0", "1"], columns=["0", "1"], fill_value=0)
    level = ("майже повна" if k > 0.8 else "суттєва" if k > 0.6 else "помірна" if k > 0.4 else "слабка")
    dis = both[both["label_1"] != both["label_2"]][["id", "label_1", "label_2", "text"]]
    print(f"Постів з обома мітками / posts with both labels: {len(both)} (пропущено / skipped {skipped})")
    print(f"κ Коена = {k:.3f} ({level}); збіг / agreement {agree:.1%}")
    print(cm)
    out = ek.RESULTS / "error_analysis" / "ukrainian_disagreements.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    dis.to_csv(out, index=False, encoding="utf-8-sig")
    results = json.loads(args.results.read_text(encoding="utf-8")) if args.results.exists() else {}
    results["ukrainianAgreement"] = {"n": int(len(both)), "skipped": skipped, "kappa": round(k, 4),
                                     "agreement": round(agree, 4), "level": level,
                                     "confusion": cm.values.tolist(), "disagreements": int(len(dis))}
    args.results.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Збережено / Saved: \"ukrainianAgreement\", розбіжності / disagreements → {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("make"); p1.add_argument("--labeled", type=Path, required=True)
    p1.add_argument("--out", type=Path, required=True); p1.add_argument("--n", type=int, default=N_DEFAULT)
    p2 = sub.add_parser("score"); p2.add_argument("--labeled", type=Path, required=True)
    p2.add_argument("--second", type=Path, required=True)
    p2.add_argument("--results", type=Path, default=ek.RESULTS / "experiments.json")
    args = ap.parse_args()
    make(args) if args.cmd == "make" else score(args)


if __name__ == "__main__":
    main()
