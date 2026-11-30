"""
Калібрування XLM-R: temperature scaling.
XLM-R calibration: temperature scaling.

Навіщо / Why: XLM-R видає дуже впевнені числа (98–99%), які не можна читати як ймовірність.
Temperature scaling ділить логіт на T > 0: порядок постів і рішення за порогом не змінюються,
змінюється лише те, наскільки «впевнено» звучить число.
XLM-R outputs very confident numbers (98–99%) that cannot be read as probabilities.
Temperature scaling divides the logit by T > 0: the ranking and threshold decisions do not change,
only how "confident" the number sounds.

Протокол без витоку / Leak-free protocol:
  для кожної з 7 тестових подій T підбирається на ймовірностях ІНШИХ 6 подій
  (out-of-fold, кожну з них модель не бачила) і застосовується до тестової.
  for each of the 7 test events T is fitted on the probabilities of the OTHER 6 events
  (out-of-fold, each unseen by its model) and applied to the test event.
  Фінальне T для сайту — на всіх 7 подіях / the final T for the site — on all 7 events.

Метрики / Metrics: Brier, ECE (10 кошиків / bins), діаграма надійності / reliability diagram.
Результат / Output: блок "calibration" у experiments.json, results/figures/calibration_xlmr.png,
                    ml/models/xlmr/calibration.json (T і поріг для сервісу / T and threshold for the service).

Запуск / Run (з ml/research):  python scripts/calibrate_xlmr.py
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

import evalkit as ek

EPS = 1e-6
BINS = 10


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, EPS, 1 - EPS)
    return np.log(p / (1 - p))


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-z))


def fit_temperature(z: np.ndarray, y: np.ndarray) -> float:
    """T з мінімальним log-loss / T with minimal log-loss."""
    def nll(log_t: float) -> float:
        p = np.clip(sigmoid(z / np.exp(log_t)), EPS, 1 - EPS)
        return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    return float(np.exp(minimize_scalar(nll, bounds=(-3, 3), method="bounded").x))


def brier(y, p) -> float:
    return float(np.mean((p - y) ** 2))


def ece(y, p, bins: int = BINS) -> float:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean()
                     for b in range(bins) if (idx == b).any()))


def reliability(y, p, bins: int = BINS) -> list[dict]:
    edges = np.linspace(0, 1, bins + 1)
    idx = np.clip(np.digitize(p, edges[1:-1]), 0, bins - 1)
    return [{"bin": f"{edges[b]:.1f}–{edges[b + 1]:.1f}", "meanPred": round(float(p[idx == b].mean()), 4),
             "fracRumour": round(float(y[idx == b].mean()), 4), "n": int((idx == b).sum())}
            for b in range(bins) if (idx == b).any()]


def plot(y, p_before, p_after, path: Path, t_final: float) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], ls="--", color="#9aa39a", label="ідеальне калібрування / perfect")
    for p, label, color in ((p_before, f"до / before (Brier {brier(y, p_before):.3f})", "#8a3a22"),
                            (p_after, f"після / after (Brier {brier(y, p_after):.3f})", "#1f3a26")):
        r = reliability(y, p)
        ax.plot([b["meanPred"] for b in r], [b["fracRumour"] for b in r], marker="o", color=color, label=label)
    ax.set_xlabel("передбачена ймовірність чутки / predicted rumour probability")
    ax.set_ylabel("справжня частка чуток / actual rumour share")
    ax.set_title(f"XLM-R: діаграма надійності (T = {t_final:.2f})")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.grid(alpha=0.3)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, default=ek.PRED_DIR / "xlmr.csv")
    ap.add_argument("--results", type=Path, default=ek.RESULTS / "experiments.json")
    ap.add_argument("--model-dir", type=Path, default=ek.ROOT / "models" / "xlmr")
    args = ap.parse_args()

    df = pd.read_csv(args.pred, dtype={"id": str})
    df["z"] = logit(df["prob"].to_numpy())
    calibrated = np.zeros(len(df))
    temps = {}
    for ev in sorted(df["event"].unique()):
        other, mask = df[df["event"] != ev], (df["event"] == ev).to_numpy()
        t = fit_temperature(other["z"].to_numpy(), other["label"].to_numpy())
        temps[ev] = round(t, 3)
        calibrated[mask] = sigmoid(df.loc[mask, "z"].to_numpy() / t)
    df["prob_cal"] = calibrated

    y, p0, p1 = df["label"].to_numpy(), df["prob"].to_numpy(), df["prob_cal"].to_numpy()
    per_event = {ev: {"brierBefore": round(brier(g["label"], g["prob"]), 4),
                      "brierAfter": round(brier(g["label"], g["prob_cal"]), 4)} for ev, g in df.groupby("event")}
    t_final = fit_temperature(df["z"].to_numpy(), y)

    # Поріг сервісу в каліброваній шкалі: те саме рішення, інше число / service threshold on the calibrated scale
    thr_file = args.model_dir / "threshold.json"
    thr_raw = json.loads(thr_file.read_text())["threshold"] if thr_file.exists() else 0.62
    thr_cal = float(sigmoid(logit(np.array([thr_raw]))[0] / t_final))

    block = {
        "method": "temperature scaling; T для кожної події — на інших 6 подіях / T per event fitted on the other 6",
        "temperatureFinal": round(t_final, 3), "temperaturePerEvent": temps,
        "brierBefore": round(brier(y, p0), 4), "brierAfter": round(brier(y, p1), 4),
        "eceBefore": round(ece(y, p0), 4), "eceAfter": round(ece(y, p1), 4),
        "shareAbove95Before": round(float(np.mean((p0 > 0.95) | (p0 < 0.05))), 4),
        "shareAbove95After": round(float(np.mean((p1 > 0.95) | (p1 < 0.05))), 4),
        "perEvent": per_event,
        "reliabilityBefore": reliability(y, p0), "reliabilityAfter": reliability(y, p1),
        "serviceThreshold": {"raw": thr_raw, "calibrated": round(thr_cal, 4)},
    }
    print(f"T (фінальне / final) = {t_final:.3f};  по подіях / per event: {temps}")
    print(f"Brier: {block['brierBefore']:.4f} → {block['brierAfter']:.4f};  ECE: {block['eceBefore']:.4f} → {block['eceAfter']:.4f}")
    print(f"Частка «понад 95% впевненості» / share over 95% confidence: "
          f"{block['shareAbove95Before']:.0%} → {block['shareAbove95After']:.0%}")
    print(f"Поріг сервісу / service threshold: {thr_raw} → {thr_cal:.3f} (рішення ті самі / same decisions)")

    fig = ek.RESULTS / "figures" / "calibration_xlmr.png"
    plot(y, p0, p1, fig, t_final)
    df[["id", "event", "label", "prob", "prob_cal"]].to_csv(ek.PRED_DIR / "xlmr_calibrated.csv", index=False)

    args.model_dir.mkdir(parents=True, exist_ok=True)
    (args.model_dir / "calibration.json").write_text(json.dumps(
        {"temperature": round(t_final, 4), "threshold": round(thr_cal, 4), "rawThreshold": thr_raw}, indent=2))

    results = json.loads(args.results.read_text(encoding="utf-8")) if args.results.exists() else {}
    results["calibration"] = block
    args.results.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Збережено / Saved: \"calibration\", {fig.name}, {args.model_dir / 'calibration.json'}")


if __name__ == "__main__":
    main()
