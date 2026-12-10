"""The request path: route -> budget -> cache -> rate limit -> circuit breaker -> retries -> fallback -> ledger."""

from __future__ import annotations

import random
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .config import Config, Tier
from .providers import Completion, ProviderError, QuotaExhausted, build_providers
from .resilience import CircuitBreaker, RetryPolicy, TokenBucket, call_with_retry
from .store import Store, cache_key


class GatewayError(Exception):
    status = 503


class BudgetExceeded(GatewayError):
    status = 429


class UnknownRoute(GatewayError):
    status = 400


class AllTiersFailed(GatewayError):
    status = 503


@dataclass
class Result:
    text: str
    tier: str
    model: str
    cost_usd: float
    input_tokens: int
    output_tokens: int
    thinking_tokens: int
    latency_ms: float
    attempts: int
    cache_hit: bool
    route: str
    reason: str
    fallback_from: str | None = None
    skipped: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


class Metrics:
    """In-memory counters exported in Prometheus text format."""

    BUCKETS = (0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10, 30, 60, 120)

    def __init__(self):
        self.lock = threading.Lock()
        self.requests: dict[tuple[str, str], int] = {}
        self.cost: dict[str, float] = {}
        self.latency: dict[str, list[int]] = {}
        self.latency_sum: dict[str, float] = {}

    def observe(self, tier: str, status: str, cost: float = 0.0, latency_s: float | None = None) -> None:
        with self.lock:
            self.requests[(tier, status)] = self.requests.get((tier, status), 0) + 1
            self.cost[tier] = self.cost.get(tier, 0.0) + cost
            if latency_s is not None:
                b = self.latency.setdefault(tier, [0] * (len(self.BUCKETS) + 1))
                b[next((i for i, x in enumerate(self.BUCKETS) if latency_s <= x), len(self.BUCKETS))] += 1
                self.latency_sum[tier] = self.latency_sum.get(tier, 0.0) + latency_s

    def render(self, breakers: dict[str, CircuitBreaker]) -> str:
        lines = ["# TYPE gateway_requests_total counter"]
        with self.lock:
            for (tier, status), n in sorted(self.requests.items()):
                lines.append(f'gateway_requests_total{{tier="{tier}",status="{status}"}} {n}')
            lines.append("# TYPE gateway_cost_usd_total counter")
            for tier, c in sorted(self.cost.items()):
                lines.append(f'gateway_cost_usd_total{{tier="{tier}"}} {c:.8f}')
            lines.append("# TYPE gateway_latency_seconds histogram")
            for tier, counts in sorted(self.latency.items()):
                acc = 0
                for le, n in zip([*self.BUCKETS, "+Inf"], counts):
                    acc += n
                    lines.append(f'gateway_latency_seconds_bucket{{tier="{tier}",le="{le}"}} {acc}')
                lines.append(f'gateway_latency_seconds_sum{{tier="{tier}"}} {self.latency_sum[tier]:.4f}')
                lines.append(f'gateway_latency_seconds_count{{tier="{tier}"}} {acc}')
        lines.append("# TYPE gateway_circuit_open gauge")
        for tier, b in sorted(breakers.items()):
            lines.append(f'gateway_circuit_open{{tier="{tier}"}} {int(b.state != "closed")}')
        return "\n".join(lines) + "\n"


def last_user_text(messages: list[dict]) -> str:
    return next((m["content"] for m in reversed(messages) if m["role"] == "user"), "")


class Gateway:
    def __init__(self, cfg: Config, providers: dict | None = None, router=None, store: Store | None = None,
                 clock=time.monotonic, sleep=time.sleep, seed: int | None = None):  # fmt: skip
        self.cfg = cfg
        self.providers = providers if providers is not None else build_providers({t.provider for t in cfg.tiers.values()})
        self.store = store or Store(cfg.ledger_path)
        self.router = self._load_router() if router is None else (router or None)  # router=False: never route
        self.cascade = self._load_cascade() if router is None else None
        self.sleep = sleep
        self.policy = RetryPolicy(cfg.max_attempts, cfg.base_delay_s, cfg.max_delay_s)
        self.rng = random.Random(seed)
        self.buckets: dict[str, TokenBucket] = {}
        for t in cfg.tiers.values():  # tiers on the same provider model share one bucket
            if t.quota_key not in self.buckets:
                rpm = min((x.rpm for x in cfg.tiers.values() if x.quota_key == t.quota_key and x.rpm), default=0)
                self.buckets[t.quota_key] = TokenBucket(rpm, clock=clock, sleep=sleep)
        self.breakers = {
            n: CircuitBreaker(cfg.breaker_window, cfg.breaker_min_calls, cfg.breaker_failure_rate, cfg.breaker_cooldown_s, clock=clock)
            for n in cfg.tiers
        }
        self.exhausted: set[str] = set()  # quota keys whose daily quota is used up
        self.metrics = Metrics()

    def _load_router(self):
        p = Path(self.cfg.router_path)
        if not p.exists():
            return None
        from .routing import LearnedRouter

        return LearnedRouter.load(p)

    def _load_cascade(self):
        p = Path(self.cfg.cascade_path)
        if not p.exists():
            return None
        from .routing import LearnedCascade

        return LearnedCascade.load(p)

    # -- routing ---------------------------------------------------------------------------
    def choose(self, messages: list[dict], route: str) -> tuple[str, str]:
        if route != "auto":
            if route not in self.cfg.tiers:
                raise UnknownRoute(f"unknown tier {route!r}; known: auto, {', '.join(self.cfg.tiers)}")
            return route, "requested"
        if self.router is None:
            return self.cfg.without_router, "no router trained: default tier"
        p = float(self.router.score([last_user_text(messages)])[0])
        tier = self.router.strong if p >= self.router.threshold else self.router.weak
        return (
            tier,
            f"router p(needs {self.router.strong})={p:.2f} {'>=' if tier == self.router.strong else '<'} {self.router.threshold:.2f}",
        )

    # -- the request path ------------------------------------------------------------------
    def complete(self, messages: list[dict], route: str = "auto", api_key: str = "anonymous", use_cache: bool = True,
                 fallback: bool = True, enforce_budget: bool = True) -> Result:  # fmt: skip
        route = self.cfg.default_route if route in (None, "", "default") else route
        if route == "cascade":
            return self._cascade(messages, api_key, use_cache, enforce_budget)
        t0 = time.monotonic()
        tier_name, reason = self.choose(messages, route)
        requested = route or "auto"

        spent, budget = (self.store.spend_today(api_key), self.cfg.budget_for(api_key)) if enforce_budget else (0.0, 0.0)
        if enforce_budget and spent >= budget:
            if self.cfg.budget_mode == "reject":
                self.store.log(
                    api_key=api_key, route=requested, tier=tier_name, status="budget_rejected", reason=f"spent {spent:.4f} of {budget}"
                )
                self.metrics.observe(tier_name, "budget_rejected")
                raise BudgetExceeded(f"daily budget of ${budget:.2f} for key {api_key!r} is used up (spent ${spent:.4f})")
            if tier_name != self.cfg.cheapest:
                reason += f"; over daily budget (${spent:.4f} of ${budget:.2f}): downgraded {tier_name} -> {self.cfg.cheapest}"
                tier_name = self.cfg.cheapest

        chain = [tier_name, *(self.cfg.fallback.get(tier_name, []) if fallback else [])]
        skipped, last_err = [], None
        for i, name in enumerate(chain):
            tier = self.cfg.tiers[name]
            key = cache_key(name, tier.model, tier.params, messages)
            if use_cache and (hit := self.store.cache_get(key, self.cfg.cache_ttl_s)):
                lat = (time.monotonic() - t0) * 1000
                res = Result(hit["text"], name, tier.model, 0.0, 0, 0, 0, lat, 0, True, requested, reason, chain[0] if i else None, skipped)
                self._record(api_key, res, "ok")
                return res
            if tier.quota_key in self.exhausted:
                skipped.append(f"{name}: daily quota exhausted")
                continue
            breaker = self.breakers[name]
            if not breaker.allow():
                skipped.append(f"{name}: circuit open")
                continue
            try:
                comp, attempts = self._call(tier, messages, breaker)
            except QuotaExhausted as e:
                self.exhausted.add(tier.quota_key)
                skipped.append(f"{name}: daily quota exhausted")
                last_err = e
                continue
            except (ProviderError, TimeoutError) as e:
                skipped.append(f"{name}: {type(e).__name__}: {str(e)[:120]}")
                last_err = e
                self.store.log(api_key=api_key, route=requested, tier=name, model=tier.model, status="error",
                               attempts=getattr(e, "attempts", 1), reason=reason, error=str(e)[:500])  # fmt: skip
                self.metrics.observe(name, "error")
                continue
            cost = tier.cost(comp.input_tokens, comp.output_tokens, comp.thinking_tokens)
            lat = (time.monotonic() - t0) * 1000
            res = Result(comp.text, name, tier.model, cost, comp.input_tokens, comp.output_tokens, comp.thinking_tokens, lat,
                         attempts, False, requested, reason, chain[0] if i else None, skipped)  # fmt: skip
            if use_cache:
                self.store.cache_put(key, {"text": comp.text})
            self._record(api_key, res, "ok")
            return res
        self.metrics.observe(chain[0], "failed")
        raise AllTiersFailed(f"no tier could serve the request ({'; '.join(skipped)})") from last_err

    def _cascade(self, messages: list[dict], api_key: str, use_cache: bool, enforce_budget: bool) -> Result:
        """Cheap tier first; escalate when its answer looks unreliable. Each call is logged on its own;
        the returned cost is the total."""
        c = self.cascade
        if c is None:
            raise UnknownRoute("no cascade trained: run `gw train-router --kind cascade`")
        first = self.complete(messages, route=c.weak, api_key=api_key, use_cache=use_cache, enforce_budget=enforce_budget)
        second = None
        if c.samples == 2:  # an independent second sample: never from the cache
            second = self.complete(messages, route=c.weak, api_key=api_key, use_cache=False, enforce_budget=enforce_budget)
        p = c.score(last_user_text(messages), first.text, second.text if second else None)
        spent = first.cost_usd + (second.cost_usd if second else 0.0)
        if p < c.threshold:
            first.cost_usd, first.route = spent, "cascade"
            first.reason = f"cascade: kept {c.weak} answer, p(needs {c.strong})={p:.2f} < {c.threshold:.2f}"
            return first
        final = self.complete(messages, route=c.strong, api_key=api_key, use_cache=use_cache, enforce_budget=enforce_budget)
        final.cost_usd += spent
        final.latency_ms += first.latency_ms + (second.latency_ms if second else 0.0)
        final.route, final.fallback_from = "cascade", None
        final.reason = f"cascade: escalated, p(needs {c.strong})={p:.2f} >= {c.threshold:.2f}"
        return final

    def _call(self, tier: Tier, messages: list[dict], breaker: CircuitBreaker) -> tuple[Completion, int]:
        provider = self.providers[tier.provider]
        state = {"n": 0}

        def attempt():
            if state["n"] and breaker.state == "open":  # the circuit opened while we were retrying: stop
                raise ProviderError("circuit opened during retries", retryable=False)
            state["n"] += 1
            self.buckets[tier.quota_key].acquire()
            return provider.complete(tier.model, messages, tier.params, tier.timeout_s)

        def on_attempt(ok, err):
            if err is None or not isinstance(err, QuotaExhausted):
                breaker.record(ok)

        return call_with_retry(attempt, self.policy, on_attempt=on_attempt, sleep=self.sleep, rng=self.rng)

    def _record(self, api_key: str, r: Result, status: str) -> None:
        self.store.log(api_key=api_key, route=r.route, tier=r.tier, model=r.model, status=status, input_tokens=r.input_tokens,
                       output_tokens=r.output_tokens, thinking_tokens=r.thinking_tokens, cost_usd=r.cost_usd, latency_ms=r.latency_ms,
                       cache_hit=int(r.cache_hit), attempts=r.attempts, fallback_from=r.fallback_from, reason=r.reason)  # fmt: skip
        self.metrics.observe(r.tier, "cache_hit" if r.cache_hit else status, r.cost_usd, r.latency_ms / 1000)

    def health(self) -> dict:
        return {
            "tiers": {
                n: {"model": t.model, "circuit": self.breakers[n].state, "quota_exhausted": t.quota_key in self.exhausted}
                for n, t in self.cfg.tiers.items()
            },  # fmt: skip
            "cascade": None
            if self.cascade is None
            else {
                "weak": self.cascade.weak,
                "strong": self.cascade.strong,
                "samples": self.cascade.samples,
                "threshold": round(self.cascade.threshold, 4),
            },
            "router": None
            if self.router is None
            else {
                "strong": self.router.strong,
                "weak": self.router.weak,
                "threshold": round(self.router.threshold, 4),
                "kind": self.router.kind,
            },  # fmt: skip
        }
