"""
Спільний протокол оцінки для всіх моделей курсової.
Shared evaluation protocol for all coursework models.

Правила протоколу / Protocol rules:
  1. Leave-one-event-out: модель вчиться на всіх подіях, крім тестової.
     Leave-one-event-out: the model trains on all events except the test one.
  2. Тестових подій 7: ebola-essien і prince-toronto не тестуються (там майже самі чутки),
     але беруть участь у навчанні.
     There are 7 test events: ebola-essien and prince-toronto are not tested (almost all
     rumours there), but they are used for training.
  3. Гіперпараметри (C) і поріг підбираються ЛИШЕ на навчальних подіях — вкладеною
     крос-валідацією GroupKFold(4) за подіями. Тестова подія в підборі не бере участі.
     Hyperparameters (C) and the threshold are tuned ONLY on training events — nested
     GroupKFold(4) by event. The test event never takes part in tuning.
  4. Для кожної гілки зберігається ймовірність, поріг і відповідь.
     For each thread the probability, threshold and prediction are saved.
  5. Основна метрика — macro-F1, порахований для кожної тестової події окремо й усереднений.
     The main metric is macro-F1 computed per test event and averaged.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]          # ml/
REPO = ROOT.parent                                  # корінь репозиторію / repo root
RESULTS = ROOT / "research" / "results"
PRED_DIR = RESULTS / "predictions"

EXCLUDED_TEST_EVENTS = ("ebola-essien", "prince-toronto")
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)
INNER_SPLITS = 4
SEED = 42

# Тип моделі: (train_df, test_df, параметр) → ймовірності чутки для test_df
# Model type: (train_df, test_df, parameter) → rumour probabilities for test_df
ProbaFn = Callable[[pd.DataFrame, pd.DataFrame, object], np.ndarray]


# ---------------------------------------------------------------------------
# Дані / Data
# ---------------------------------------------------------------------------
def load_threads(path: Path) -> pd.DataFrame:
    """
    Читає pheme_threads.json у таблицю (одна гілка — один рядок).
    Reads pheme_threads.json into a table (one thread per row).
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = [t for t in raw if t.get("text", "").strip()]
    df = pd.DataFrame(rows)
    df["id"] = df["id"].astype(str)
    df["label"] = df["isRumor"].astype(int)
    return df.reset_index(drop=True)


def test_events(df: pd.DataFrame) -> list[str]:
    return sorted(e for e in df["event"].unique() if e not in EXCLUDED_TEST_EVENTS)


# ---------------------------------------------------------------------------
# Метрики (швидкі, на numpy) / Metrics (fast, numpy)
# ---------------------------------------------------------------------------
def macro_f1(y: np.ndarray, p: np.ndarray) -> float:
    scores = []
    for c in (0, 1):
        tp = np.sum((p == c) & (y == c))
        fp = np.sum((p == c) & (y != c))
        fn = np.sum((p != c) & (y == c))
        d = 2 * tp + fp + fn
        scores.append(2 * tp / d if d else 0.0)
    return float(np.mean(scores))


def full_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    out = {}
    prec, rec = [], []
    for c in (0, 1):
        tp = np.sum((p == c) & (y == c))
        fp = np.sum((p == c) & (y != c))
        fn = np.sum((p != c) & (y == c))
        prec.append(tp / (tp + fp) if tp + fp else 0.0)
        rec.append(tp / (tp + fn) if tp + fn else 0.0)
    out["precision"] = round(float(np.mean(prec)), 4)
    out["recall"] = round(float(np.mean(rec)), 4)
    out["f1"] = round(macro_f1(y, p), 4)
    out["accuracy"] = round(float(np.mean(y == p)), 4)
    return out


def best_threshold(y: np.ndarray, prob: np.ndarray) -> tuple[float, float]:
    """
    Поріг з найбільшим macro-F1; за рівності — найближчий до 0,5.
    Threshold with the highest macro-F1; ties go to the one closest to 0.5.
    """
    best_t, best_f = 0.5, -1.0
    for t in THRESHOLDS:
        f = macro_f1(y, (prob >= t).astype(int))
        if f > best_f + 1e-9 or (abs(f - best_f) <= 1e-9 and abs(t - 0.5) < abs(best_t - 0.5)):
            best_t, best_f = float(t), f
    return best_t, best_f


# ---------------------------------------------------------------------------
# Leave-one-event-out з вкладеним підбором / LOEO with nested tuning
# ---------------------------------------------------------------------------
def inner_oof(train: pd.DataFrame, fn: ProbaFn, param) -> np.ndarray:
    """
    Out-of-fold ймовірності на навчальних подіях (GroupKFold за подіями).
    Out-of-fold probabilities on the training events (GroupKFold by event).
    """
    oof = np.zeros(len(train))
    gkf = GroupKFold(n_splits=INNER_SPLITS)
    for tr_idx, va_idx in gkf.split(train, train["label"], groups=train["event"]):
        tr, va = train.iloc[tr_idx], train.iloc[va_idx]
        if tr["label"].nunique() < 2:
            oof[va_idx] = tr["label"].mean()
            continue
        oof[va_idx] = fn(tr, va, param)
    return oof


def run_loeo(df: pd.DataFrame, name: str, fn: ProbaFn, grid: Sequence = (None,),
             tune_threshold: bool = True, verbose: bool = True) -> pd.DataFrame:
    """
    Повний прогін однієї моделі. Повертає таблицю прогнозів для 7 тестових подій.
    Full run of one model. Returns a prediction table for the 7 test events.
    """
    parts = []
    for ev in test_events(df):
        train = df[df["event"] != ev].reset_index(drop=True)
        test = df[df["event"] == ev].reset_index(drop=True)

        # 1) Підбір параметра і порогу на навчальних подіях / tune parameter and threshold on training events
        best = (None, 0.5, -1.0)
        if tune_threshold or len(grid) > 1:
            for param in grid:
                oof = inner_oof(train, fn, param)
                t, f = best_threshold(train["label"].to_numpy(), oof) if tune_threshold \
                    else (0.5, macro_f1(train["label"].to_numpy(), (oof >= 0.5).astype(int)))
                if f > best[2]:
                    best = (param, t, f)
        else:
            best = (grid[0], 0.5, float("nan"))
        param, thr, inner_f1 = best

        # 2) Навчання на всіх навчальних подіях і прогноз на тестовій / fit on all training events, predict the test one
        prob = fn(train, test, param)
        part = pd.DataFrame({
            "id": test["id"], "event": ev, "label": test["label"],
            "prob": np.round(prob, 6), "threshold": thr,
            "pred": (prob >= thr).astype(int),
            "param": "" if param is None else str(param),
        })
        parts.append(part)
        if verbose:
            f = macro_f1(part["label"].to_numpy(), part["pred"].to_numpy())
            f05 = macro_f1(part["label"].to_numpy(), (part["prob"] >= 0.5).astype(int).to_numpy())
            print(f"  [{name:>16} | {ev:>18}] param={param!s:>5} thr={thr:.2f} "
                  f"innerF1={inner_f1:.3f}  testF1={f:.3f} (@0.5: {f05:.3f})")
    return pd.concat(parts, ignore_index=True)


def save_predictions(pred: pd.DataFrame, name: str) -> Path:
    PRED_DIR.mkdir(parents=True, exist_ok=True)
    path = PRED_DIR / f"{name}.csv"
    pred.to_csv(path, index=False)
    return path


def summarize(pred: pd.DataFrame) -> dict:
    """
    Підсумок по одній моделі: середнє по подіях, pooled і F1 при порозі 0,5.
    Summary for one model: per-event mean, pooled, and F1 at threshold 0.5.
    """
    y, p = pred["label"].to_numpy(), pred["pred"].to_numpy()
    p05 = (pred["prob"].to_numpy() >= 0.5).astype(int)
    per_event = {}
    for ev, g in pred.groupby("event"):
        per_event[ev] = round(macro_f1(g["label"].to_numpy(), g["pred"].to_numpy()), 4)
    per_event_05 = [macro_f1(g["label"].to_numpy(), (g["prob"].to_numpy() >= 0.5).astype(int))
                    for _, g in pred.groupby("event")]
    return {
        "meanF1": round(float(np.mean(list(per_event.values()))), 4),
        "meanF1At05": round(float(np.mean(per_event_05)), 4),
        "pooled": full_metrics(y, p),
        "perEvent": per_event,
        "thresholds": {ev: float(g["threshold"].iloc[0]) for ev, g in pred.groupby("event")},
    }


# ---------------------------------------------------------------------------
# Bootstrap / Bootstrap
# ---------------------------------------------------------------------------
def paired_bootstrap(a: pd.DataFrame, b: pd.DataFrame, n: int = 2000, seed: int = SEED) -> dict:
    """
    Парний bootstrap різниці «середній F1 по подіях» (A − B).
    Гілки перевибираються з поверненням усередині кожної події, однакові індекси для обох моделей.
    Paired bootstrap of the difference in per-event mean F1 (A − B).
    Threads are resampled with replacement within each event, same indices for both models.
    """
    m = a[["id", "event", "label", "pred"]].merge(b[["id", "pred"]], on="id", suffixes=("_a", "_b"))
    if len(m) != len(a) or len(m) != len(b):
        raise ValueError(f"Набори гілок не збігаються / Thread sets differ: {len(a)} vs {len(b)} (common {len(m)})")
    rng = np.random.default_rng(seed)
    groups = [(g["label"].to_numpy(), g["pred_a"].to_numpy(), g["pred_b"].to_numpy())
              for _, g in m.groupby("event")]

    observed = np.mean([macro_f1(y, pa) - macro_f1(y, pb) for y, pa, pb in groups])
    diffs = np.empty(n)
    for i in range(n):
        d = 0.0
        for y, pa, pb in groups:
            idx = rng.integers(0, len(y), len(y))
            d += macro_f1(y[idx], pa[idx]) - macro_f1(y[idx], pb[idx])
        diffs[i] = d / len(groups)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    # Двобічне p: частка повторів, де знак різниці протилежний / two-sided p: share of resamples with the opposite sign
    p = 2 * min(np.mean(diffs <= 0), np.mean(diffs >= 0))
    return {"diff": round(float(observed), 4), "ciLow": round(float(lo), 4), "ciHigh": round(float(hi), 4),
            "p": round(float(min(p, 1.0)), 4), "significant": bool(lo > 0 or hi < 0), "n": n}


def holm(pvalues: dict[str, float]) -> dict[str, float]:
    """
    Поправка Holm–Bonferroni на множинні порівняння: повертає скориговані p.
    Holm–Bonferroni correction for multiple comparisons: returns adjusted p-values.
    """
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m, running, out = len(items), 0.0, {}
    for i, (name, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[name] = round(running, 4)
    return out
