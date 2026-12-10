import random

import pytest

from costgw.config import Config, Tier, load_config
from costgw.gateway import AllTiersFailed, BudgetExceeded, Gateway, UnknownRoute
from costgw.providers import MockProvider, ProviderError, QuotaExhausted, classify
from costgw.resilience import CircuitBreaker, RetryPolicy, TokenBucket, call_with_retry
from costgw.store import Store, start_of_utc_day


class FakeClock:
    def __init__(self, t=1000.0):
        self.t = t

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.t += s


def test_shipped_config_loads():
    cfg = load_config("gateway.yaml")
    assert set(cfg.tiers) == {"fast", "deep"} and cfg.cheapest == "fast" and cfg.without_router == "fast"
    assert cfg.tiers["fast"].quota_key == cfg.tiers["deep"].quota_key  # same model: one shared rate limit
    assert cfg.tiers["deep"].cost(1_000_000, 0, 1_000_000) == pytest.approx(0.30 + 2.50)


def test_config_validation():
    t = {"a": Tier("a", "mock", "m")}
    with pytest.raises(ValueError):
        Config(tiers=t, fallback={"a": ["nope"]}).validate()
    with pytest.raises(ValueError):
        Config(tiers=t, budget_mode="maybe").validate()


def test_token_bucket_paces_requests():
    c = FakeClock()
    b = TokenBucket(rpm=60, burst=2, clock=c, sleep=c.sleep)
    waits = [b.acquire() for _ in range(5)]
    assert waits[:2] == [0, 0] and all(w == pytest.approx(1.0) for w in waits[2:])
    b2 = TokenBucket(rpm=1, burst=1, clock=c, sleep=c.sleep)
    b2.acquire()
    with pytest.raises(TimeoutError):
        b2.acquire(timeout_s=5)


def test_circuit_breaker_opens_probes_and_closes():
    c = FakeClock()
    br = CircuitBreaker(window=10, min_calls=4, failure_rate=0.5, cooldown_s=30, clock=c)
    for ok in (True, False, True, False):
        assert br.allow()
        br.record(ok)
    assert br.state == "open" and not br.allow()
    c.t += 30
    assert br.allow() and br.state == "half_open"
    assert not br.allow()  # only one probe at a time
    br.record(False)
    assert br.state == "open"
    c.t += 30
    assert br.allow()
    br.record(True)
    assert br.state == "closed" and br.allow()
    assert [s for _, s in br.transitions] == ["open", "half_open", "open", "half_open", "closed"]


def test_retry_backoff_respects_retry_after_and_stops_on_fatal():
    sleeps, calls = [], {"n": 0}

    def flaky():
        calls["n"] += 1
        if calls["n"] < 3:
            raise ProviderError("429", retryable=True, retry_after=7.0)
        return "ok"

    out, attempts = call_with_retry(flaky, RetryPolicy(4, 1.0, 30.0), sleep=sleeps.append, rng=random.Random(0))
    assert out == "ok" and attempts == 3 and all(s >= 7.0 for s in sleeps)

    def fatal():
        raise ProviderError("400 bad request", retryable=False)

    with pytest.raises(ProviderError) as e:
        call_with_retry(fatal, RetryPolicy(4), sleep=sleeps.append)
    assert e.value.attempts == 1
    d = [RetryPolicy(10, 1.0, 8.0).delay(k, random.Random(k)) for k in range(1, 10)]
    assert max(d) <= 8.0


def test_error_classification():
    assert isinstance(classify(429, "Quota exceeded for metric: GenerateRequestsPerDayPerProjectPerModel"), QuotaExhausted)
    e = classify(429, "rate limited, retry in 12.5s")
    assert e.retryable and e.retry_after == 12.5
    assert classify(503, "unavailable").retryable and not classify(400, "invalid argument").retryable


def test_store_budget_day_and_cache_ttl():
    day = start_of_utc_day(1_800_000_000)
    c = FakeClock(day + 3600)
    s = Store(":memory:", clock=c)
    s.log(api_key="k", status="ok", cost_usd=0.4)
    c.t = day - 10  # yesterday
    s.log(api_key="k", status="ok", cost_usd=5.0)
    c.t = day + 7200
    assert s.spend_today("k") == pytest.approx(0.4) and s.spend_today("other") == 0
    s.cache_put("x", {"text": "hi"})
    assert s.cache_get("x", ttl_s=60) == {"text": "hi"}
    c.t += 61
    assert s.cache_get("x", ttl_s=60) is None
    assert s.usage("k")["requests"] == 2


def make_gateway(primary=None, backup=None, **cfg_kw):
    tiers = {
        "fast": Tier("fast", "p1", "small", params={"thinking_level": "minimal"}, price_in=1.0, price_out=2.0),
        "deep": Tier("deep", "p2", "big", params={"thinking_level": "high"}, price_in=1.0, price_out=2.0),
    }
    kw = {"fallback": {"deep": ["fast"], "fast": []}, "max_attempts": 2, "base_delay_s": 0.0, "breaker_min_calls": 2, **cfg_kw}
    cfg = Config(tiers=tiers, **kw).validate()
    providers = {"p1": primary or MockProvider(), "p2": backup or MockProvider(thinking_tokens=lambda p: 100)}
    return Gateway(cfg, providers=providers, router=False, store=Store(":memory:"), sleep=lambda s: None, seed=0)


MSG = [{"role": "user", "content": "two plus two"}]


def test_success_cost_includes_thinking_tokens_and_cache():
    gw = make_gateway()
    r = gw.complete(MSG, route="deep", api_key="k")
    assert r.tier == "deep" and r.thinking_tokens == 100
    assert r.cost_usd == pytest.approx((r.input_tokens * 1.0 + (r.output_tokens + 100) * 2.0) / 1e6)
    again = gw.complete(MSG, route="deep", api_key="k")
    assert again.cache_hit and again.cost_usd == 0 and again.text == r.text
    assert gw.store.usage("k")["requests"] == 2


def test_fallback_when_primary_tier_fails():
    gw = make_gateway(backup=MockProvider(error_rate=1.0))
    r = gw.complete(MSG, route="deep", use_cache=False)
    assert r.tier == "fast" and r.fallback_from == "deep" and "deep" in r.skipped[0]
    with pytest.raises(AllTiersFailed):
        gw.complete(MSG, route="deep", use_cache=False, fallback=False)


def test_open_circuit_skips_tier_without_calling_it():
    dead = MockProvider(error_rate=1.0)
    gw = make_gateway(backup=dead)
    gw.complete(MSG, route="deep", use_cache=False)  # 2 failed attempts open the circuit
    calls = dead.calls
    r = gw.complete(MSG, route="deep", use_cache=False)
    assert dead.calls == calls and r.skipped == ["deep: circuit open"] and r.tier == "fast"


def test_daily_quota_marks_model_and_moves_on():
    class Quota(MockProvider):
        def complete(self, *a, **k):
            self.calls += 1
            raise QuotaExhausted("429 per day")

    q = Quota()
    gw = make_gateway(backup=q)
    assert gw.complete(MSG, route="deep", use_cache=False).tier == "fast"
    gw.complete(MSG, route="deep", use_cache=False)
    assert q.calls == 1  # not called again once its daily quota is known to be gone
    assert gw.health()["tiers"]["deep"]["quota_exhausted"]


def test_budget_downgrade_and_reject():
    gw = make_gateway(default_daily_usd=0.0)
    r = gw.complete(MSG, route="deep", api_key="poor", use_cache=False)
    assert r.tier == "fast" and "downgraded" in r.reason
    gw2 = make_gateway(default_daily_usd=0.0, budget_mode="reject")
    with pytest.raises(BudgetExceeded):
        gw2.complete(MSG, route="deep", api_key="poor")
    assert gw2.complete(MSG, route="deep", api_key="poor", enforce_budget=False).tier == "deep"


def test_auto_routing_uses_router_threshold():
    class Stub:
        strong, weak, threshold, kind = "deep", "fast", 0.5, "stub"

        def score(self, texts):
            return [0.9 if "prove" in texts[0] else 0.1]

    gw = make_gateway()
    gw.router = Stub()
    assert gw.complete([{"role": "user", "content": "prove it"}], route="auto").tier == "deep"
    r = gw.complete([{"role": "user", "content": "hello"}], route="auto")
    assert r.tier == "fast" and "0.10 < 0.50" in r.reason
    gw.router = None
    assert gw.complete(MSG, route="auto").reason.startswith("no router")
    with pytest.raises(UnknownRoute):
        gw.complete(MSG, route="gpt-99")


def test_metrics_render():
    gw = make_gateway()
    gw.complete(MSG, route="fast")
    text = gw.metrics.render(gw.breakers)
    assert 'gateway_requests_total{tier="fast",status="ok"} 1' in text and 'gateway_circuit_open{tier="deep"} 0' in text


def test_gemini_adapter_builds_request_and_reads_usage():
    from types import SimpleNamespace

    from google.genai import errors

    from costgw.providers import GeminiProvider

    seen = {}

    class Models:
        def generate_content(self, model, contents, config):
            seen.update(model=model, contents=contents, config=config)
            usage = SimpleNamespace(prompt_token_count=11, candidates_token_count=3, thoughts_token_count=250)
            return SimpleNamespace(text="Answer: 391", usage_metadata=usage)

    g = GeminiProvider(api_key="test")
    g._client = SimpleNamespace(models=Models())
    msgs = [
        {"role": "system", "content": "be brief"},
        {"role": "user", "content": "17*23"},
        {"role": "assistant", "content": "?"},
        {"role": "user", "content": "go"},
    ]
    c = g.complete("gemini-x", msgs, {"thinking_level": "high", "temperature": 0}, timeout_s=30)
    assert (c.text, c.input_tokens, c.output_tokens, c.thinking_tokens) == ("Answer: 391", 11, 3, 250)
    cfg = seen["config"]
    assert cfg.system_instruction == "be brief" and cfg.temperature == 0 and cfg.http_options.timeout == 30000
    assert str(cfg.thinking_config.thinking_level).upper().endswith("HIGH")
    assert [x.role for x in seen["contents"]] == ["user", "model", "user"]

    class Failing:
        def generate_content(self, **kw):
            raise errors.APIError(
                429, {"error": {"message": "Quota exceeded for GenerateRequestsPerDayPerProjectPerModel", "status": "RESOURCE_EXHAUSTED"}}
            )

    g._client = SimpleNamespace(models=Failing())
    with pytest.raises(QuotaExhausted):
        g.complete("gemini-x", msgs, {}, timeout_s=30)
