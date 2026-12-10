"""Learned routing between a cheap tier and an expensive one, and how to measure it.

The router predicts, from the prompt alone, the probability that the expensive tier gets a
question right that the cheap tier gets wrong. Requests above a threshold go to the expensive
tier. Sweeping the threshold traces a cost-quality curve, summarised as in the RouteLLM paper
(Ong et al., 2024):

  * PGR(c), performance gap recovered at expensive-call share c:
        (accuracy(c) - accuracy(cheap only)) / (accuracy(expensive only) - accuracy(cheap only))
  * APGR: PGR averaged over c from 0 to 1 (0.5 is what random routing achieves);
  * CPT(p): the smallest expensive-call share at which PGR reaches p.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np

_NUM = re.compile(r"\d+(?:\.\d+)?")
_MATH = re.compile(r"[=+\-*/^%<>]|\b(?:sum|product|percent|ratio|probability|integer|equation)\b", re.I)
_OPTION = re.compile(r"^\s*\(?[A-J][).:]\s", re.M)


def surface_features(texts) -> np.ndarray:
    """Cheap signals of difficulty: length, numbers, maths vocabulary, multiple-choice options."""
    rows = []
    for t in texts:
        words = len(t.split())
        rows.append([
            np.log1p(len(t)), np.log1p(words), np.log1p(len(_NUM.findall(t))), np.log1p(len(_MATH.findall(t))),
            float(len(_OPTION.findall(t))), float(t.count("?")), np.log1p(sum(c.isupper() for c in t)),
        ])  # fmt: skip
    return np.asarray(rows, dtype=float)


def make_pipeline(kind: str, seed: int = 0):
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.linear_model import LogisticRegression
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import FeatureUnion, make_pipeline
    from sklearn.preprocessing import FunctionTransformer, StandardScaler

    words = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=20000)
    chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True, max_features=30000)
    surface = make_pipeline(FunctionTransformer(surface_features), StandardScaler())
    if kind == "logreg":
        feats = FeatureUnion([("words", words), ("chars", chars), ("surface", surface)])
        return make_pipeline(feats, LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000, random_state=seed))
    if kind == "knn":
        return make_pipeline(words, KNeighborsClassifier(n_neighbors=15, metric="cosine", weights="distance"))
    if kind == "surface":
        return make_pipeline(
            FunctionTransformer(surface_features), StandardScaler(), LogisticRegression(class_weight="balanced", max_iter=2000)
        )
    raise ValueError(f"unknown router kind {kind!r}")


@dataclass
class LearnedRouter:
    kind: str
    pipeline: object
    strong: str
    weak: str
    threshold: float = 0.5
    meta: dict | None = None

    def score(self, texts) -> np.ndarray:
        return self.pipeline.predict_proba(list(texts))[:, 1]

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> LearnedRouter:
        return joblib.load(path)


def labels(fast_ok: np.ndarray, deep_ok: np.ndarray) -> np.ndarray:
    """1 where only the expensive tier is right: the questions worth paying for."""
    return (np.asarray(deep_ok, bool) & ~np.asarray(fast_ok, bool)).astype(int)


def out_of_fold_scores(texts: list[str], y: np.ndarray, kind: str, folds: int = 5, seed: int = 0) -> np.ndarray:
    from sklearn.model_selection import KFold, StratifiedKFold

    y = np.asarray(y)
    k = min(folds, int(y.sum()), int(len(y) - y.sum()))
    splitter = StratifiedKFold(k, shuffle=True, random_state=seed) if k >= 2 else KFold(folds, shuffle=True, random_state=seed)
    out = np.zeros(len(texts))
    arr = np.asarray(texts, dtype=object)
    for tr, te in splitter.split(arr, y):
        if y[tr].min() == y[tr].max():  # a fold without positives: nothing to learn
            out[te] = y[tr].mean()
            continue
        m = make_pipeline(kind, seed).fit(list(arr[tr]), y[tr])
        out[te] = m.predict_proba(list(arr[te]))[:, 1]
    return out


def routing_curve(scores, fast_ok, deep_ok, fast_cost, deep_cost, grid: int = 101, seed: int = 0) -> dict:
    """Accuracy and cost when the k highest-scoring questions go to the expensive tier, for k = 0..N,
    read off at `grid` evenly spaced expensive-call shares. Ties are broken at random."""
    scores, fast_ok, deep_ok = np.asarray(scores, float), np.asarray(fast_ok, float), np.asarray(deep_ok, float)
    fast_cost, deep_cost = np.asarray(fast_cost, float), np.asarray(deep_cost, float)
    n = len(scores)
    tiebreak = np.random.default_rng(seed).random(n)
    order = np.lexsort((tiebreak, -scores))
    gain = np.concatenate([[0.0], np.cumsum(deep_ok[order] - fast_ok[order])])
    extra = np.concatenate([[0.0], np.cumsum(deep_cost[order] - fast_cost[order])])
    share = np.linspace(0, 1, grid)
    k = np.rint(share * n).astype(int)
    acc = (fast_ok.sum() + gain[k]) / n
    cost = fast_cost.sum() + extra[k]
    lo, hi = fast_ok.mean(), deep_ok.mean()
    pgr = (acc - lo) / (hi - lo) if hi > lo else np.full(grid, np.nan)
    return {"share": share, "accuracy": acc, "cost": cost, "pgr": pgr, "acc_fast": lo, "acc_deep": hi}


def apgr(curve: dict) -> float:
    p = curve["pgr"]
    return float(np.trapezoid(p, curve["share"])) if not np.isnan(p).all() else float("nan")


def cpt(curve: dict, target: float) -> float:
    hit = np.nonzero(curve["pgr"] >= target - 1e-12)[0]
    return float(curve["share"][hit[0]]) if len(hit) else float("nan")


def oracle_scores(fast_ok, deep_ok) -> np.ndarray:
    """Perfect hindsight: questions only the expensive tier gets right first."""
    return labels(fast_ok, deep_ok).astype(float)


def bootstrap_apgr(scores, fast_ok, deep_ok, fast_cost, deep_cost, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    """95% interval for APGR, resampling questions (scores stay out-of-fold)."""
    rng = np.random.default_rng(seed)
    arrays = [np.asarray(a, float) for a in (scores, fast_ok, deep_ok, fast_cost, deep_cost)]
    vals = []
    for _ in range(n):
        idx = rng.integers(0, len(arrays[0]), len(arrays[0]))
        sample = [a[idx] for a in arrays]
        if sample[2].mean() <= sample[1].mean():
            continue
        vals.append(apgr(routing_curve(*sample, grid=51)))
    if not vals:
        return float("nan"), float("nan")
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# --- cascades: decide after the cheap tier has answered ---------------------------------------
#
# A prompt-only router must guess difficulty before anything is spent. A cascade lets the cheap
# tier answer first and escalates only when that answer looks unreliable, paying for both tiers
# on escalated requests. Signals come from the cheap answer itself: hedging and self-correction
# ("wait", "approximately", "let's check"), length, and, optionally, disagreement between two
# independent cheap samples (self-consistency).

_HEDGE = re.compile(
    r"\b(?:wait|actually|approximately|approx|roughly|assum\w*|usually|likely|probably|perhaps|hmm|however|"
    r"re-?evaluat\w*|re-?check\w*|closest|nearest|standard textbook|let'?s (?:check|test|select|re\w*|try|look|assume))\b",
    re.I,
)
_FINAL = re.compile(r"answer\s*(?:is)?\s*[:：]\s*(.+)", re.I)


def final_answer(text: str) -> str:
    """The answer a reply commits to: what follows its last 'Answer:', else its last line, normalised."""
    hits = _FINAL.findall(text.replace("**", ""))
    raw = hits[-1] if hits else (text.strip().splitlines() or [""])[-1]
    raw = raw.strip().lower().replace(",", "").replace("$", "")
    m = re.fullmatch(r"\(?([a-j])\)?[.)]?", raw)
    if m:
        return m.group(1)
    n = re.findall(r"-?\d+(?:\.\d+)?", raw)
    if n:
        return str(float(n[0]))
    return re.sub(r"[^a-z0-9 ]+", "", raw).strip()


def answer_features(prompts, answers, second=None) -> np.ndarray:
    """Per request: hedges, hedge rate, answer length, prompt length, multiple-choice, has a committed
    answer line, and (with a second cheap sample) whether the two samples disagree."""
    rows = []
    for k, (p, a) in enumerate(zip(prompts, answers)):
        words = max(len(a.split()), 1)
        h = len(_HEDGE.findall(a))
        disagree = float(final_answer(a) != final_answer(second[k])) if second is not None else 0.0
        rows.append([
            np.log1p(h), h / words, np.log1p(words), np.log1p(len(p.split())), float(len(_OPTION.findall(p)) > 1),
            float(bool(_FINAL.search(a))), disagree,
        ])  # fmt: skip
    return np.asarray(rows, dtype=float)


def make_cascade_model(seed: int = 0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, class_weight="balanced", max_iter=2000, random_state=seed))


def out_of_fold_feature_scores(X: np.ndarray, y: np.ndarray, folds: int = 5, seed: int = 0) -> np.ndarray:
    from sklearn.model_selection import KFold, StratifiedKFold

    y = np.asarray(y)
    k = min(folds, int(y.sum()), int(len(y) - y.sum()))
    splitter = StratifiedKFold(k, shuffle=True, random_state=seed) if k >= 2 else KFold(folds, shuffle=True, random_state=seed)
    out = np.zeros(len(y))
    for tr, te in splitter.split(X, y):
        if y[tr].min() == y[tr].max():
            out[te] = y[tr].mean()
            continue
        out[te] = make_cascade_model(seed).fit(X[tr], y[tr]).predict_proba(X[te])[:, 1]
    return out


@dataclass
class LearnedCascade:
    model: object
    weak: str
    strong: str
    threshold: float
    samples: int = 1  # 2 = draw a second cheap answer and use disagreement
    meta: dict | None = None
    kind: str = "cascade"

    def score(self, prompt: str, answer: str, second: str | None = None) -> float:
        X = answer_features([prompt], [answer], [second] if second is not None else None)
        return float(self.model.predict_proba(X)[:, 1][0])

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path)

    @staticmethod
    def load(path: str | Path) -> LearnedCascade:
        return joblib.load(path)
