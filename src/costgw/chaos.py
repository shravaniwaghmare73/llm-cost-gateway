"""Fault-injection test: the same traffic against a flaky primary and a backup, with and without
the gateway's protections. Runs offline in under a minute (mock providers, real threads and clocks).

The primary fails 10% of calls at random and is completely down for a window in the middle of
the run; the backup is slower but healthy. Each scenario switches on one more protection.
"""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .config import Config, Tier
from .gateway import Gateway, GatewayError
from .providers import MockProvider
from .store import Store

SCENARIOS = {
    "no protection": {"retries": False, "fallback": False, "breaker": False},
    "retries": {"retries": True, "fallback": False, "breaker": False},
    "retries + fallback": {"retries": True, "fallback": True, "breaker": False},
    "retries + fallback + breaker": {"retries": True, "fallback": True, "breaker": True},
}


def run_scenario(name: str, retries: bool, fallback: bool, breaker: bool, duration_s: float = 10.0, rate: float = 40.0,
                 outage: tuple[float, float] = (3.0, 7.0), error_rate: float = 0.1, seed: int = 0) -> dict:  # fmt: skip
    tiers = {
        "primary": Tier("primary", "primary", "model-a", price_in=1.0, price_out=4.0),
        "backup": Tier("backup", "backup", "model-b", price_in=3.0, price_out=12.0),
    }
    cfg = Config(
        tiers=tiers, fallback={"primary": ["backup"] if fallback else [], "backup": []}, default_route="primary",
        max_attempts=3 if retries else 1, base_delay_s=0.1, max_delay_s=0.4,
        breaker_window=20, breaker_min_calls=5, breaker_failure_rate=0.5 if breaker else 1.01, breaker_cooldown_s=1.0,
    ).validate()  # fmt: skip
    primary = MockProvider(latency_s=(0.02, 0.08), error_rate=error_rate, outages=[outage], seed=seed)
    backup = MockProvider(latency_s=(0.06, 0.15), error_rate=0.01, seed=seed + 1)
    gw = Gateway(cfg, providers={"primary": primary, "backup": backup}, router=None, store=Store(":memory:"), seed=seed)

    records, lock = [], threading.Lock()

    def one(i: int, sent_at: float):
        try:
            r = gw.complete([{"role": "user", "content": f"request {i}"}], route="primary", use_cache=False, enforce_budget=False)
            ok, tier = True, r.tier
        except GatewayError:
            ok, tier = False, None
        with lock:
            records.append({"t": sent_at, "latency": time.monotonic() - t0 - sent_at, "ok": ok, "tier": tier})

    n = int(duration_s * rate)
    primary.start()
    t0 = time.monotonic()
    with ThreadPoolExecutor(64) as pool:
        for i in range(n):  # open-loop arrivals at a fixed rate, as real traffic would arrive
            target = i / rate
            delay = target - (time.monotonic() - t0)
            if delay > 0:
                time.sleep(delay)
            pool.submit(one, i, target)
    lat = np.array([r["latency"] for r in records]) * 1000
    ok = np.array([r["ok"] for r in records])
    t = np.array([r["t"] for r in records])
    during = (t >= outage[0]) & (t < outage[1])
    bins = np.arange(0, duration_s + 0.5, 0.5)
    idx = np.digitize(t, bins) - 1
    timeline = [float(ok[idx == b].mean()) if (idx == b).any() else None for b in range(len(bins) - 1)]
    return {
        "scenario": name, "requests": len(records),
        "success_rate": round(float(ok.mean()), 4),
        "success_rate_during_outage": round(float(ok[during].mean()), 4) if during.any() else None,
        "p50_ms": round(float(np.percentile(lat, 50)), 1), "p95_ms": round(float(np.percentile(lat, 95)), 1),
        "p99_ms": round(float(np.percentile(lat, 99)), 1),
        "primary_calls": primary.calls, "backup_calls": backup.calls,
        "served_by_backup": int(sum(r["tier"] == "backup" for r in records)),
        "breaker_transitions": [(round(ts - t0, 2), s) for ts, s in gw.breakers["primary"].transitions],
        "timeline_bin_s": 0.5, "timeline_success": timeline,
    }  # fmt: skip


def run_all(duration_s: float = 10.0, rate: float = 40.0, seed: int = 0, log=print) -> dict:
    outage = (0.3 * duration_s, 0.7 * duration_s)
    out = {"duration_s": duration_s, "rate_per_s": rate, "outage_s": list(outage), "primary_error_rate": 0.1, "scenarios": []}
    for name, flags in SCENARIOS.items():
        r = run_scenario(name, **flags, duration_s=duration_s, rate=rate, outage=outage, seed=seed)
        out["scenarios"].append(r)
        log(f"  {name:<30} success {r['success_rate']:.1%} (during outage {r['success_rate_during_outage']:.1%})  "
            f"p95 {r['p95_ms']:.0f} ms  primary calls {r['primary_calls']}")  # fmt: skip
    return out


def plot(result: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [2, 1]})
    colors = ["#9aa0a6", "#b48a3c", "#1a73e8", "#188038"]
    o0, o1 = result["outage_s"]
    a.axvspan(o0, o1, color="#fce8e6", label="primary down")
    for s, c in zip(result["scenarios"], colors):
        x = np.arange(len(s["timeline_success"])) * s["timeline_bin_s"] + s["timeline_bin_s"] / 2
        y = [np.nan if v is None else v * 100 for v in s["timeline_success"]]
        a.plot(x, y, color=c, lw=2, label=s["scenario"])
    a.set_xlabel("seconds into the run")
    a.set_ylabel("requests succeeding (%)")
    a.set_ylim(-3, 103)
    a.legend(fontsize=8, frameon=False, loc="lower left")
    names = [s["scenario"].replace(" + ", "\n+ ") for s in result["scenarios"]]
    b.barh(names, [s["p95_ms"] for s in result["scenarios"]], color=colors)
    b.invert_yaxis()
    b.set_xlabel("p95 latency (ms)")
    for ax in (a, b):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(alpha=0.25, axis="x" if ax is b else "y")
    fig.suptitle(
        f"Fault injection: {result['rate_per_s']:.0f} req/s, primary fails 10% of calls and is down for {o1 - o0:.0f}s", fontsize=11
    )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
