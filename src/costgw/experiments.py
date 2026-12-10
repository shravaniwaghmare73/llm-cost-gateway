"""Experiments: answer the benchmark with every tier, evaluate routers, train the serving router."""

from __future__ import annotations

import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from .benchmark import grade
from .gateway import AllTiersFailed, Gateway
from .providers import QuotaExhausted
from .routing import (
    LearnedCascade,
    LearnedRouter,
    answer_features,
    apgr,
    bootstrap_apgr,
    cpt,
    labels,
    make_cascade_model,
    make_pipeline,
    oracle_scores,
    out_of_fold_feature_scores,
    out_of_fold_scores,
    routing_curve,
)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text().splitlines() if x.strip()] if path.exists() else []


def collect(gw: Gateway, items: list[dict], tiers: list[str], out: Path, workers: int = 3, log=print) -> dict:
    """Answer every item with every tier (no fallback, no cache, no budget), appending to `out`.
    A tier written as "fast#2" is a second, independent answer from "fast" (for self-consistency).
    Rows already in `out` are skipped, so the command can be re-run after a quota stop."""
    done = {(r["id"], r["tier"]) for r in read_jsonl(out)}
    todo = [(it, t) for it in items for t in tiers if (it["id"], t) not in done]
    log(f"{len(done)} answers on disk, {len(todo)} to collect with tiers {tiers}")
    out.parent.mkdir(parents=True, exist_ok=True)
    lock, stop = threading.Lock(), threading.Event()
    counts = {"ok": 0, "failed": 0}
    t0 = time.time()

    def one(it, tier):
        if stop.is_set():
            return
        try:
            r = gw.complete([{"role": "user", "content": it["prompt"]}], route=tier.split("#")[0], api_key="benchmark",
                            use_cache=False, fallback=False, enforce_budget=False)  # fmt: skip
        except AllTiersFailed as e:
            if isinstance(e.__cause__, QuotaExhausted) or "quota" in str(e):
                stop.set()
            with lock:
                counts["failed"] += 1
            log(f"  {it['id']} [{tier}] failed: {str(e)[:160]}")
            return
        row = {
            "id": it["id"], "source": it["source"], "category": it["category"], "tier": tier, "correct": grade(it, r.text),
            "input_tokens": r.input_tokens, "output_tokens": r.output_tokens, "thinking_tokens": r.thinking_tokens,
            "cost_usd": r.cost_usd, "latency_ms": round(r.latency_ms), "attempts": r.attempts, "text": r.text,
        }  # fmt: skip
        with lock:
            with out.open("a") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
            counts["ok"] += 1
            n = counts["ok"]
        if n % 10 == 0 or n == len(todo):
            log(f"  {n}/{len(todo)} ({time.time() - t0:.0f}s)")

    with ThreadPoolExecutor(workers) as pool:
        for f in as_completed([pool.submit(one, it, t) for it, t in todo]):
            f.result()
    if stop.is_set():
        log("Daily quota used up: answers so far are saved. Run the same command again after the quota resets (midnight Pacific time).")
    return {**counts, "remaining": len(todo) - counts["ok"], "quota_stop": stop.is_set()}


def table(items: list[dict], rows: list[dict], weak: str, strong: str) -> dict:
    """Per-question arrays for questions answered by both tiers."""
    by = {(r["id"], r["tier"]): r for r in rows}
    keep = [it for it in items if (it["id"], weak) in by and (it["id"], strong) in by]
    get = lambda tier, k: np.array([by[(it["id"], tier)][k] for it in keep], dtype=float)  # noqa: E731
    return {
        "ids": [it["id"] for it in keep], "texts": [it["prompt"] for it in keep], "source": [it["source"] for it in keep],
        "fast_ok": get(weak, "correct"), "deep_ok": get(strong, "correct"),
        "fast_cost": get(weak, "cost_usd"), "deep_cost": get(strong, "cost_usd"),
        "fast_tokens": get(weak, "output_tokens") + get(weak, "thinking_tokens"),
        "deep_tokens": get(strong, "output_tokens") + get(strong, "thinking_tokens"),
        "fast_latency": get(weak, "latency_ms"), "deep_latency": get(strong, "latency_ms"),
        "fast_text": [by[(it["id"], weak)].get("text", "") for it in keep],
        # a second cheap sample, when every kept question has one
        "fast2_text": [by[(it["id"], weak + "#2")].get("text", "") for it in keep] if all((it["id"], weak + "#2") in by for it in keep) else None,
        "fast2_cost": np.array([by[(it["id"], weak + "#2")]["cost_usd"] for it in keep]) if all((it["id"], weak + "#2") in by for it in keep) else None,
    }  # fmt: skip


def cascade_costs(t: dict, samples: int) -> dict:
    """A cascade pays the cheap tier on every request (twice with self-consistency) and the
    expensive tier on top for escalated ones."""
    cheap = t["fast_cost"] + (t["fast2_cost"] if samples == 2 else 0)
    return {**t, "fast_cost": cheap, "deep_cost": cheap + t["deep_cost"], "all_deep_cost": t["deep_cost"].sum()}


def summarise(name: str, scores, t: dict, seed: int = 0) -> dict:
    args = (scores, t["fast_ok"], t["deep_ok"], t["fast_cost"], t["deep_cost"])
    c = routing_curve(*args, seed=seed)
    lo, hi = bootstrap_apgr(*args, n=500, seed=seed)
    out = {
        "router": name,
        "type": "cascade" if "all_deep_cost" in t else "router",
        "apgr": round(apgr(c), 4),
        "apgr_ci95": [round(lo, 4), round(hi, 4)],
    }
    for p in (0.5, 0.8, 0.95):
        share = cpt(c, p)
        out[f"cpt{int(p * 100)}"] = None if np.isnan(share) else round(share, 2)
        if not np.isnan(share):
            k = int(round(share * 100))
            ref = t.get("all_deep_cost", t["deep_cost"].sum())
            out[f"cost_at_cpt{int(p * 100)}_vs_all_deep"] = round(float(c["cost"][k] / max(ref, 1e-12)), 3)
    out["curve"] = {k: [round(float(x), 5) for x in c[k]] for k in ("share", "accuracy", "cost", "pgr")}
    return out


def evaluate_routers(
    items: list[dict], rows: list[dict], weak: str, strong: str, kinds=("logreg", "knn", "surface"), seed: int = 0
) -> dict:
    t = table(items, rows, weak, strong)
    n = len(t["ids"])
    if n < 20:
        raise SystemExit(f"only {n} questions have answers from both tiers: run `gw collect` first")
    y = labels(t["fast_ok"], t["deep_ok"])
    report = {
        "questions": n, "weak": weak, "strong": strong,
        "accuracy": {weak: round(float(t["fast_ok"].mean()), 4), strong: round(float(t["deep_ok"].mean()), 4)},
        "cost_usd": {weak: round(float(t["fast_cost"].sum()), 6), strong: round(float(t["deep_cost"].sum()), 6)},
        "mean_output_tokens": {weak: round(float(t["fast_tokens"].mean()), 1), strong: round(float(t["deep_tokens"].mean()), 1)},
        "median_latency_ms": {weak: float(np.median(t["fast_latency"])), strong: float(np.median(t["deep_latency"]))},
        "only_strong_right": int(y.sum()), "only_weak_right": int(((t["fast_ok"] == 1) & (t["deep_ok"] == 0)).sum()),
        "by_source": {},
        "routers": [],
    }  # fmt: skip
    src = np.array(t["source"])
    for s in sorted(set(t["source"])):
        m = src == s
        report["by_source"][s] = {
            "n": int(m.sum()),
            weak: round(float(t["fast_ok"][m].mean()), 4),
            strong: round(float(t["deep_ok"][m].mean()), 4),
        }
    rng = np.random.default_rng(seed)
    report["routers"].append(summarise("random", rng.random(n), t, seed))
    report["routers"].append(summarise("prompt length", np.array([len(x) for x in t["texts"]], float), t, seed))
    for kind in kinds:
        report["routers"].append(summarise(kind, out_of_fold_scores(t["texts"], y, kind, seed=seed), t, seed))
    report["routers"].append(summarise("oracle (hindsight)", oracle_scores(t["fast_ok"], t["deep_ok"]), t, seed))

    # cascades: the cheap answer is already there when the decision is made
    c1 = cascade_costs(t, 1)
    X1 = answer_features(t["texts"], t["fast_text"])
    hedges = X1[:, 0] + 1e-3 * X1[:, 2]  # hedge count, ties broken by answer length
    report["routers"].append(summarise("cascade: hedging", hedges, c1, seed))
    report["routers"].append(summarise("cascade: answer signals", out_of_fold_feature_scores(X1, y, seed=seed), c1, seed))
    if t["fast2_text"] is not None:
        c2 = cascade_costs(t, 2)
        X2 = answer_features(t["texts"], t["fast_text"], t["fast2_text"])
        report["self_consistency_disagreement_rate"] = round(float(X2[:, 6].mean()), 4)
        report["routers"].append(summarise("cascade: two samples disagree", X2[:, 6] + 1e-3 * hedges, c2, seed))
        report["routers"].append(summarise("cascade: answer signals + agreement", out_of_fold_feature_scores(X2, y, seed=seed), c2, seed))
    return report


def _threshold(fitted: np.ndarray, share: float) -> float:
    ranked = np.sort(fitted)[::-1]
    k = int(round(share * len(ranked)))  # send the top k to the strong tier: cut halfway between ranks k and k+1
    return float("inf") if k == 0 else float(ranked[-1]) if k >= len(ranked) else float((ranked[k - 1] + ranked[k]) / 2)


def train_cascade(items, rows, weak: str, strong: str, samples: int, target_pgr: float, out: Path, seed: int = 0) -> LearnedCascade:
    t = table(items, rows, weak, strong)
    if samples == 2 and t["fast2_text"] is None:
        raise SystemExit(f"no second '{weak}' sample for every question: run `gw collect --tiers {weak}#2` first, or use --samples 1")
    y = labels(t["fast_ok"], t["deep_ok"])
    X = answer_features(t["texts"], t["fast_text"], t["fast2_text"] if samples == 2 else None)
    oof = out_of_fold_feature_scores(X, y, seed=seed)
    c = cascade_costs(t, samples)
    curve = routing_curve(oof, c["fast_ok"], c["deep_ok"], c["fast_cost"], c["deep_cost"], seed=seed)
    share = cpt(curve, target_pgr)
    share = 0.5 if np.isnan(share) else share
    model = make_cascade_model(seed).fit(X, y)
    casc = LearnedCascade(model, weak, strong, _threshold(model.predict_proba(X)[:, 1], share), samples,
                          meta={"target_pgr": target_pgr, "expected_escalation_share": share, "oof_apgr": round(apgr(curve), 4), "questions": len(y)})  # fmt: skip
    if out is not None:
        casc.save(out)
    return casc


def train_router(
    items: list[dict], rows: list[dict], weak: str, strong: str, kind: str, target_pgr: float, out: Path, seed: int = 0
) -> LearnedRouter:
    """Fit on every question. The expensive-call share comes from out-of-fold scores (the smallest
    share that recovers `target_pgr` of the gap); the threshold is that quantile of the fitted scores."""
    t = table(items, rows, weak, strong)
    y = labels(t["fast_ok"], t["deep_ok"])
    oof = out_of_fold_scores(t["texts"], y, kind, seed=seed)
    curve = routing_curve(oof, t["fast_ok"], t["deep_ok"], t["fast_cost"], t["deep_cost"], seed=seed)
    share = cpt(curve, target_pgr)
    if np.isnan(share):
        share = 0.5
    pipe = make_pipeline(kind, seed).fit(t["texts"], y)
    fitted = pipe.predict_proba(t["texts"])[:, 1]
    router = LearnedRouter(kind, pipe, strong=strong, weak=weak, threshold=_threshold(fitted, share),
                           meta={"target_pgr": target_pgr, "expected_strong_share": share, "oof_apgr": round(apgr(curve), 4), "questions": len(y)})  # fmt: skip
    if out is not None:
        router.save(out)
    return router


def plot_routing(report: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    styles = {"random": ("#9aa0a6", "--"), "prompt length": ("#b48a3c", ":"), "oracle (hindsight)": ("#444", "-.")}
    from itertools import cycle

    palette = cycle(["#1a73e8", "#d93025", "#188038", "#9334e6", "#e37400", "#007b83"])
    for r in report["routers"]:
        color, ls = styles[r["router"]] if r["router"] in styles else (next(palette), "-" if r.get("type") != "cascade" else (0, (5, 2)))
        c = r["curve"]
        label = f"{r['router']} (APGR {r['apgr']:.2f})"
        axes[0].plot(np.array(c["share"]) * 100, np.array(c["accuracy"]) * 100, color=color, ls=ls, lw=2, label=label)
        axes[1].plot(np.array(c["cost"]) * 1000 / report["questions"], np.array(c["accuracy"]) * 100, color=color, ls=ls, lw=2, label=label)
    for ax in axes:
        for tier, acc in report["accuracy"].items():
            ax.axhline(acc * 100, color="#ccc", lw=1)
            ax.text(ax.get_xlim()[0], acc * 100, f" {tier} only", va="bottom", fontsize=8, color="#777")
        ax.set_ylabel("accuracy (%)")
        ax.grid(alpha=0.25)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_xlabel(f"share of requests sent to '{report['strong']}' (%)")
    axes[1].set_xlabel("list-price cost per 1,000 requests (USD)")
    axes[0].legend(fontsize=8, frameon=False, loc="lower right")
    fig.suptitle(
        f"Routing between '{report['weak']}' and '{report['strong']}' on {report['questions']} questions (out-of-fold)", fontsize=11
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
