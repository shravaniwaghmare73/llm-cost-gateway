"""Gateway configuration, read from gateway.yaml."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

import yaml


@dataclass
class Tier:
    name: str
    provider: str
    model: str
    params: dict = field(default_factory=dict)
    price_in: float = 0.0  # USD per million input tokens
    price_out: float = 0.0  # USD per million output tokens (thinking tokens are billed as output)
    rpm: int = 0
    timeout_s: float = 60.0

    def cost(self, input_tokens: int, output_tokens: int, thinking_tokens: int = 0) -> float:
        return (input_tokens * self.price_in + (output_tokens + thinking_tokens) * self.price_out) / 1e6

    @property
    def quota_key(self) -> str:
        """Tiers that share a provider model also share its rate limit."""
        return f"{self.provider}:{self.model}"


@dataclass
class Config:
    tiers: dict[str, Tier]
    fallback: dict[str, list[str]] = field(default_factory=dict)
    default_route: str = "auto"
    router_path: str = "models/router.joblib"
    cascade_path: str = "models/cascade.joblib"
    without_router: str | None = None
    default_daily_usd: float = 1.0
    budget_mode: str = "downgrade"
    budget_keys: dict[str, float] = field(default_factory=dict)
    cache_ttl_s: float = 86400
    max_attempts: int = 4
    base_delay_s: float = 1.0
    max_delay_s: float = 30.0
    breaker_window: int = 20
    breaker_min_calls: int = 5
    breaker_failure_rate: float = 0.5
    breaker_cooldown_s: float = 30.0
    ledger_path: str = "data/ledger.sqlite"

    def budget_for(self, key: str) -> float:
        return self.budget_keys.get(key, self.default_daily_usd)

    @property
    def cheapest(self) -> str:
        return min(self.tiers.values(), key=lambda t: (t.price_in + t.price_out, t.params.get("thinking_level") != "minimal")).name

    def validate(self) -> Config:
        for src, dests in self.fallback.items():
            for d in [src, *dests]:
                if d not in self.tiers:
                    raise ValueError(f"fallback refers to unknown tier {d!r}")
        if self.budget_mode not in ("downgrade", "reject"):
            raise ValueError("budgets.mode must be 'downgrade' or 'reject'")
        if self.default_route not in ("auto", "cascade") and self.default_route not in self.tiers:
            raise ValueError(f"routing.default must be 'auto', 'cascade' or a tier, not {self.default_route!r}")
        self.without_router = self.without_router or self.cheapest
        return self


def load_config(path: str | Path | None = None) -> Config:
    path = Path(path or os.environ.get("GATEWAY_CONFIG", "gateway.yaml"))
    raw = yaml.safe_load(path.read_text()) or {}
    tiers = {}
    for name, t in (raw.get("tiers") or {}).items():
        price = t.get("price_per_mtok", {})
        tiers[name] = Tier(
            name=name,
            provider=t["provider"],
            model=t["model"],
            params=dict(t.get("params") or {}),
            price_in=float(price.get("input", 0)),
            price_out=float(price.get("output", 0)),
            rpm=int(t.get("rpm", 0)),
            timeout_s=float(t.get("timeout_s", 60)),
        )
    if not tiers:
        raise ValueError(f"{path} defines no tiers")
    r, b, c, rt, br = (raw.get(k) or {} for k in ("routing", "budgets", "cache", "retry", "breaker"))
    return Config(
        tiers=tiers,
        fallback={k: list(v or []) for k, v in (raw.get("fallback") or {}).items()},
        default_route=r.get("default", "auto"),
        router_path=r.get("router_path", "models/router.joblib"),
        cascade_path=r.get("cascade_path", "models/cascade.joblib"),
        without_router=r.get("without_router"),
        default_daily_usd=float(b.get("default_daily_usd", 1.0)),
        budget_mode=b.get("mode", "downgrade"),
        budget_keys={k: float(v) for k, v in (b.get("keys") or {}).items()},
        cache_ttl_s=float(c.get("ttl_s", 86400)),
        max_attempts=int(rt.get("max_attempts", 4)),
        base_delay_s=float(rt.get("base_delay_s", 1.0)),
        max_delay_s=float(rt.get("max_delay_s", 30.0)),
        breaker_window=int(br.get("window", 20)),
        breaker_min_calls=int(br.get("min_calls", 5)),
        breaker_failure_rate=float(br.get("failure_rate", 0.5)),
        breaker_cooldown_s=float(br.get("cooldown_s", 30)),
        ledger_path=raw.get("ledger_path", "data/ledger.sqlite"),
    ).validate()
