"""
Абляційне дослідження і перевірка гіпотез H1, H3, H4.
Ablation study and checks for hypotheses H1, H3, H4.

Варіанти (усі — логістична регресія, оцінка leave-one-event-out, C підбирається
вкладеною крос-валідацією лише на навчальних подіях):
Variants (all logistic regression, leave-one-event-out, C tuned by nested
cross-validation on training events only):
  tfidf_raw         — TF-IDF на сирому тексті (як у train_baselines.py) / TF-IDF on raw text
  tfidf_norm        — + нормалізація (URL, @, числа, HTML, «!» і «?» як токени) / + normalization
  tfidf_mask        — + маскування теми (хештеги → токен) / + topic masking (hashtags → token)
  tfidf_mask_style  — + 9 стильових ознак / + 9 style features
  style_only        — лише стильові ознаки (H4: навчені ваги проти ручних правил)
                      style features only (H4: learned weights vs hand-set rules)

H1 — розрив узагальнення: F1 на випадковому поділі проти LOEO + частка «тематичних» ознак.
H1 — generalization gap: F1 on a random split vs LOEO + share of topic-specific features.
H3 — кореляція лексичної близькості події з перевагою тексту над реакціями
     (потрібен блок "reactions" з train_reactions.py).
H3 — correlation of an event's lexical similarity with the text-over-reactions advantage
     (needs the "reactions" block from train_reactions.py).

Результат дописується в results/experiments.json у блок "ablation".
The result is added to results/experiments.json under "ablation".

Запуск / Run (з ml/research, venv досліджень / research venv), ~2–5 хв / min:
  python scripts/train_ablation.py --csv ../../data/pheme.csv
"""
import argparse
import html
import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from scipy.stats import spearmanr
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "service"))
from app.predictors.rules import UNCERTAINTY_MARKERS, RulesPredictor  # noqa: E402

C_GRID = [0.25, 0.5, 1.0, 2.0, 4.0]
SEED = 42

# ---------------------------------------------------------------------------
# Підготовка тексту / Text preparation
# ---------------------------------------------------------------------------
URL_RE = re.compile(r"https?://\S+|www\.\S+")
MENTION_RE = re.compile(r"@\w+")
HASHTAG_RE = re.compile(r"#(\w+)")
NUM_RE = re.compile(r"\b\d+([.,]\d+)?\b")
RT_RE = re.compile(r"^\s*RT\b[:\s]*", re.I)


def normalize(text: str, mask_topic: bool) -> str:
    """
    Нормалізація твіта. Службові токени — звичайні слова, щоб їх бачив TF-IDF.
    Tweet normalization. Placeholder tokens are plain words so TF-IDF keeps them.
    """
    t = html.unescape(text)
    t = RT_RE.sub("", t)
    t = URL_RE.sub(" urltoken ", t)
    t = MENTION_RE.sub(" usertoken ", t)
    # Маскування теми: хештег → один спільний токен; інакше лишаємо саме слово
    # Topic masking: hashtag → one shared token; otherwise keep the word itself
    t = HASHTAG_RE.sub(" hashtagtoken " if mask_topic else r" \1 ", t)
    t = NUM_RE.sub(" numtoken ", t)
    # Пунктуацію, важливу для чуток, робимо токенами / Rumour-relevant punctuation becomes tokens
    t = t.replace("!", " exclmark ").replace("?", " qmark ")
    return re.sub(r"\s+", " ", t).strip()


def prepare(texts: list[str], mode: str) -> list[str]:
    if mode == "raw":
        return texts
    return [normalize(t, mask_topic=(mode == "mask")) for t in texts]


# ---------------------------------------------------------------------------
# Стильові ознаки (ті самі сигнали, що в правилах) / Style features (same signals as the rules)
# ---------------------------------------------------------------------------
STYLE_FEATURES = [
    "uncertainty_markers",  # кількість маркерів непевності / number of uncertainty markers
    "exclamations",         # кількість «!» (до 3) / number of "!" (capped at 3)
    "has_question",         # є «?» / has "?"
    "caps_ratio",           # частка слів КАПСОМ / share of ALL-CAPS words
    "has_url",              # є посилання / has a link
    "length_log",           # log(1 + довжина) / log(1 + length)
    "hashtags",             # кількість хештегів / number of hashtags
    "mentions",             # кількість @згадок / number of @mentions
    "has_number",           # є числа / has numbers
]


def style_features(text: str) -> list[float]:
    lower = text.lower()
    words = re.findall(r"\b\w{3,}\b", text)
    return [
        float(sum(1 for m in UNCERTAINTY_MARKERS if m in lower)),
        float(min(text.count("!"), 3)),
        float("?" in text),
        (sum(1 for w in words if w.isupper()) / len(words)) if words else 0.0,
        float(bool(URL_RE.search(text))),
        math.log1p(len(text)),
        float(len(HASHTAG_RE.findall(text))),
        float(len(MENTION_RE.findall(text))),
        float(bool(NUM_RE.search(text))),
    ]


# ---------------------------------------------------------------------------
# Моделі / Models
# ---------------------------------------------------------------------------
VARIANTS = [
    # (назва / name, підготовка / prep, текст / text, стиль / style)
    ("tfidf_raw", "raw", True, False),
    ("tfidf_norm", "norm", True, False),
    ("tfidf_mask", "mask", True, False),
    ("tfidf_mask_style", "mask", True, True),
    ("style_only", "raw", False, True),
]


def make_vectorizer() -> TfidfVectorizer:
    # Ті самі параметри, що в train_baselines.py / Same parameters as train_baselines.py
    return TfidfVectorizer(lowercase=True, ngram_range=(1, 2), min_df=2, max_features=50_000, sublinear_tf=True)


def build_matrices(texts_tr, texts_te, S_tr, S_te, use_text: bool, use_style: bool):
    """Будує матриці ознак (навчання підганяється лише на train) / Builds feature matrices (fit on train only)."""
    parts_tr, parts_te = [], []
    if use_text:
        vec = make_vectorizer()
        parts_tr.append(vec.fit_transform(texts_tr))
        parts_te.append(vec.transform(texts_te))
    if use_style:
        scaler = StandardScaler()
        parts_tr.append(csr_matrix(scaler.fit_transform(S_tr)))
        parts_te.append(csr_matrix(scaler.transform(S_te)))
    return hstack(parts_tr).tocsr(), hstack(parts_te).tocsr()


def make_clf(C: float) -> LogisticRegression:
    return LogisticRegression(max_iter=3000, class_weight="balanced", C=C)


def macro_f1(y_true, y_pred) -> float:
    return float(precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)[2])


def metrics(y_true, y_pred) -> dict:
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {"precision": round(float(p), 4), "recall": round(float(r), 4), "f1": round(float(f1), 4),
            "accuracy": round(float(accuracy_score(y_true, y_pred)), 4)}


def select_C(texts, S, y, groups, idx, use_text, use_style) -> float:
    """
    Вкладена крос-валідація за подіями всередині навчальної частини.
    Векторизатор будується один раз на внутрішній fold, далі перебираються лише значення C.
    Nested cross-validation by events inside the training part.
    The vectorizer is built once per inner fold; only C values are iterated.
    """
    n_groups = len(set(groups[idx]))
    if n_groups < 2:
        return 2.0
    inner = GroupKFold(n_splits=min(3, n_groups))
    preds = {c: np.zeros(len(idx), dtype=int) for c in C_GRID}
    for in_tr, in_va in inner.split(idx, y[idx], groups[idx]):
        tr, va = idx[in_tr], idx[in_va]
        if len(set(y[tr])) < 2:
            continue
        A_tr, A_va = build_matrices([texts[i] for i in tr], [texts[i] for i in va], S[tr], S[va], use_text, use_style)
        for c in C_GRID:
            preds[c][in_va] = make_clf(c).fit(A_tr, y[tr]).predict(A_va)
    scores = {c: macro_f1(y[idx], preds[c]) for c in C_GRID}
    return max(scores, key=scores.get)


def fit_predict(texts, S, y, tr, te, use_text, use_style, C):
    A_tr, A_te = build_matrices([texts[i] for i in tr], [texts[i] for i in te], S[tr], S[te], use_text, use_style)
    return make_clf(C).fit(A_tr, y[tr]).predict(A_te)


# ---------------------------------------------------------------------------
# H1: тематичність найсильніших ознак / topic specificity of the strongest features
# ---------------------------------------------------------------------------
def topic_specificity(texts, y, events, top_k=20, threshold=0.8) -> dict:
    """
    Для кожної з top_k ознак (обидва класи) рахує частку документів з нею, що припадає
    на одну найчастішу подію. Ознака «тематична», якщо ця частка ≥ threshold.
    For each of the top_k features (both classes) computes the share of documents containing it
    that come from its most frequent event. A feature is "topic-specific" if this share ≥ threshold.
    """
    vec = make_vectorizer()
    X = vec.fit_transform(texts)
    clf = make_clf(2.0).fit(X, y)
    names = vec.get_feature_names_out()
    coef = clf.coef_[0]
    order = np.argsort(coef)
    top_idx = list(order[::-1][:top_k]) + list(order[:top_k])

    present = (X[:, top_idx] > 0).tocsc()
    ev_list = sorted(set(events))
    rows = []
    for j, fi in enumerate(top_idx):
        docs = present[:, j].nonzero()[0]
        counts = pd.Series(events[docs]).value_counts()
        top_event, share = (counts.index[0], counts.iloc[0] / counts.sum()) if len(counts) else ("-", 0.0)
        rows.append({"token": str(names[fi]), "weight": round(float(coef[fi]), 3),
                     "class": "rumor" if coef[fi] > 0 else "nonRumor",
                     "topEvent": str(top_event), "eventShare": round(float(share), 3)})
    specific = sum(1 for r in rows if r["eventShare"] >= threshold)
    return {"threshold": threshold, "topK": top_k, "events": ev_list,
            "shareTopicSpecific": round(specific / len(rows), 3), "features": rows}


# ---------------------------------------------------------------------------
# H3: лексична близькість події до решти / lexical similarity of an event to the rest
# ---------------------------------------------------------------------------
def lexical_similarity(texts, events) -> dict[str, float]:
    X = make_vectorizer().fit_transform(texts)
    out = {}
    for ev in sorted(set(events)):
        a = np.asarray(X[events == ev].mean(axis=0)).ravel()
        b = np.asarray(X[events != ev].mean(axis=0)).ravel()
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        out[ev] = round(float(a @ b / denom), 4) if denom else 0.0
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, type=Path)
    ap.add_argument("--results", type=Path, default=ROOT / "research" / "results" / "experiments.json")
    args = ap.parse_args()

    df = pd.read_csv(args.csv).dropna(subset=["text"]).reset_index(drop=True)
    raw = df["text"].astype(str).tolist()
    y = df["label"].to_numpy(dtype=int)
    events = df["event"].to_numpy()
    S = np.array([style_features(t) for t in raw])
    prepared = {mode: prepare(raw, mode) for mode in ("raw", "norm", "mask")}
    print(f"Гілок / Threads: {len(df)}, подій / events: {len(set(events))}")
    started = time.time()

    # --- 1. Абляція під LOEO / Ablation under LOEO ---
    all_true: list[int] = []
    all_pred = {v[0]: [] for v in VARIANTS}
    chosen_C = {v[0]: [] for v in VARIANTS}
    per_event = []
    rules = RulesPredictor()

    for ev in sorted(set(events)):
        tr, te = np.where(events != ev)[0], np.where(events == ev)[0]
        if len(set(y[tr])) < 2:
            continue
        row = {"event": ev, "size": int(len(te)),
               "rules": round(macro_f1(y[te], [int(rules.predict_proba(raw[i])[0] >= 0.5) for i in te]), 4)}
        for name, mode, use_text, use_style in VARIANTS:
            texts = prepared[mode]
            C = select_C(texts, S, y, events, tr, use_text, use_style)
            pred = fit_predict(texts, S, y, tr, te, use_text, use_style, C)
            all_pred[name] += pred.tolist()
            chosen_C[name].append(C)
            row[name] = round(macro_f1(y[te], pred), 4)
        all_true += y[te].tolist()
        per_event.append(row)
        print(f"  [{ev:>20}] " + "  ".join(f"{v[0]}={row[v[0]]:.3f}" for v in VARIANTS)
              + f"  ({time.time() - started:.0f} с / s)")

    rules_pred = [int(rules.predict_proba(t)[0] >= 0.5) for t in raw]
    variants_out = [{"name": "rules", **metrics(y, rules_pred), "C": None}]
    for name, *_ in VARIANTS:
        variants_out.append({"name": name, **metrics(all_true, all_pred[name]),
                             "C": float(pd.Series(chosen_C[name]).median())})

    # --- 2. H1: випадковий поділ проти LOEO / random split vs LOEO ---
    # C фіксоване (медіана з LOEO), щоб порівнювати лише спосіб поділу
    # C is fixed (median from LOEO) so only the split strategy differs
    gap = []
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for name, mode, use_text, use_style in VARIANTS:
        if name not in ("tfidf_raw", "tfidf_mask"):
            continue
        C = float(pd.Series(chosen_C[name]).median())
        pred = np.zeros(len(y), dtype=int)
        for tr, te in skf.split(raw, y):
            pred[te] = fit_predict(prepared[mode], S, y, tr, te, use_text, use_style, C)
        random_f1 = macro_f1(y, pred)
        loeo_f1 = next(v["f1"] for v in variants_out if v["name"] == name)
        gap.append({"name": name, "randomF1": round(random_f1, 4), "loeoF1": loeo_f1,
                    "gap": round(random_f1 - loeo_f1, 4)})
        print(f"  H1 {name}: random={random_f1:.3f}  LOEO={loeo_f1:.3f}  gap={random_f1 - loeo_f1:+.3f}")

    spec_raw = topic_specificity(prepared["raw"], y, events)
    spec_mask = topic_specificity(prepared["mask"], y, events)

    # --- 3. H3: лексична близькість і перевага тексту над реакціями ---
    # H3: lexical similarity and the text-over-reactions advantage
    results = json.loads(args.results.read_text(encoding="utf-8")) if args.results.exists() else {}
    sim = lexical_similarity(prepared["raw"], events)
    h3_rows, h3 = [], None
    react = results.get("reactions", {}).get("perEvent")
    if react:
        for r in react:
            h3_rows.append({"event": r["event"], "similarity": sim.get(r["event"], 0.0),
                            "textMinusReactions": round(r["text"] - r["reactions"], 4)})
        rho, p = spearmanr([r["similarity"] for r in h3_rows], [r["textMinusReactions"] for r in h3_rows])
        # Константні дані дають NaN — тоді кореляцію не повідомляємо / Constant input gives NaN — report none
        h3 = None if np.isnan(rho) else {"spearman": round(float(rho), 3), "pValue": round(float(p), 4), "n": len(h3_rows)}
    else:
        print("  ! Немає блоку reactions — спершу train_reactions.py / No reactions block — run train_reactions.py first")

    results["ablation"] = {
        "evaluation": "leave-one-event-out, C — вкладена крос-валідація за подіями / nested CV by events",
        "cGrid": C_GRID,
        "variants": variants_out,
        "perEvent": per_event,
        "generalizationGap": gap,
        "topicSpecificity": {"raw": spec_raw, "mask": spec_mask},
        "lexicalSimilarity": h3_rows,
        "h3": h3,
        "styleFeatures": STYLE_FEATURES,
    }
    args.results.parent.mkdir(parents=True, exist_ok=True)
    args.results.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\nАбляція (LOEO) / Ablation (LOEO):")
    for v in variants_out:
        c = f"  C={v['C']}" if v["C"] is not None else ""
        print(f"  {v['name']:>17}: P={v['precision']:.3f} R={v['recall']:.3f} F1={v['f1']:.3f} Acc={v['accuracy']:.3f}{c}")
    print(f"\nH1: тематичних ознак у топ-{spec_raw['topK']}×2 / topic-specific top features: "
          f"сирий текст / raw {spec_raw['shareTopicSpecific']:.0%}, з маскуванням / masked {spec_mask['shareTopicSpecific']:.0%}")
    if h3:
        print(f"H3: Spearman ρ = {h3['spearman']:+.3f} (p = {h3['pValue']:.3f}, n = {h3['n']})")
    print(f"\nЗбережено / Saved: {args.results}  ({time.time() - started:.0f} с / s)")


if __name__ == "__main__":
    main()
