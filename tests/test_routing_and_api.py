import json

import numpy as np
import pytest
import yaml
from fastapi.testclient import TestClient

from costgw.app import create_app
from costgw.benchmark import extract_letter, extract_number, grade
from costgw.chaos import run_scenario
from costgw.config import load_config
from costgw.experiments import collect, evaluate_routers, read_jsonl, train_router
from costgw.gateway import Gateway
from costgw.providers import MockProvider, QuotaExhausted
from costgw.routing import LearnedRouter, apgr, cpt, labels, oracle_scores, routing_curve
from costgw.store import Store

# --- grading -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "text,expected",
    [
        ("so 3 + 4 = 7\nAnswer: 7", 7.0),
        ("Answer: $1,250.50", 1250.5),
        ("**Answer:** -3", -3.0),
        ("the total is 42", 42.0),
        ("no idea", None),
    ],
)
def test_extract_number(text, expected):
    assert extract_number(text) == expected


@pytest.mark.parametrize(
    "text,expected", [("Answer: C", "C"), ("...\nAnswer: (J)", "J"), ("**Answer: B**", "B"), ("B", "B"), ("I think so", None)]
)
def test_extract_letter(text, expected):
    assert extract_letter(text) == expected


def test_grade():
    assert grade({"source": "gsm8k", "gold": "18"}, "Answer: 18.0")
    assert not grade({"source": "gsm8k", "gold": "18"}, "Answer: 19")
    assert grade({"source": "mmlu_pro", "gold": "D"}, "Answer: D")


# --- routing metrics ---------------------------------------------------------------------


def _toy(n=200, seed=0):
    rng = np.random.default_rng(seed)
    hard = rng.random(n) < 0.3
    fast_ok = (~hard) & (rng.random(n) < 0.95)
    deep_ok = rng.random(n) < 0.9
    return hard, fast_ok.astype(float), deep_ok.astype(float), np.full(n, 1.0), np.full(n, 10.0)


def test_curve_endpoints_and_oracle():
    _, f, d, fc, dc = _toy()
    c = routing_curve(np.zeros(len(f)), f, d, fc, dc)
    assert c["accuracy"][0] == pytest.approx(f.mean()) and c["accuracy"][-1] == pytest.approx(d.mean())
    assert c["cost"][0] == pytest.approx(fc.sum()) and c["cost"][-1] == pytest.approx(dc.sum())
    oracle = routing_curve(oracle_scores(f, d), f, d, fc, dc)
    assert apgr(oracle) > 0.9 and oracle["pgr"].max() > 1  # hindsight beats always-strong
    rand = np.mean([apgr(routing_curve(np.random.default_rng(s).random(len(f)), f, d, fc, dc)) for s in range(30)])
    assert abs(rand - 0.5) < 0.05
    assert cpt(oracle, 0.95) < 0.5


def test_learned_router_finds_signal_and_round_trips(tmp_path):
    rng = np.random.default_rng(1)
    n = 160
    hard = rng.random(n) < 0.35
    texts = [
        f"{'prove the integral of the series' if h else 'what colour is the'} item {i} {rng.choice(['x', 'y', 'z'])}"
        for i, h in enumerate(hard)
    ]
    items = [{"id": str(i), "prompt": t, "source": "s"} for i, t in enumerate(texts)]
    rows = []
    for i, h in enumerate(hard):
        rows.append(
            {"id": str(i), "tier": "fast", "correct": not h, "cost_usd": 1.0, "output_tokens": 5, "thinking_tokens": 0, "latency_ms": 10}
        )
        rows.append(
            {"id": str(i), "tier": "deep", "correct": True, "cost_usd": 9.0, "output_tokens": 5, "thinking_tokens": 50, "latency_ms": 90}
        )
    rep = evaluate_routers(items, rows, "fast", "deep", kinds=("logreg", "surface"))
    by = {r["router"]: r for r in rep["routers"]}
    # perfectly predictable: the learned router should match hindsight (APGR = 1 - 0.35/2 here)
    assert by["logreg"]["apgr"] >= 0.97 * by["oracle (hindsight)"]["apgr"] and by["random"]["apgr"] < 0.6
    assert rep["only_strong_right"] == int(hard.sum())
    r = train_router(items, rows, "fast", "deep", "logreg", 0.95, tmp_path / "router.joblib")
    loaded = LearnedRouter.load(tmp_path / "router.joblib")
    s = loaded.score(["prove the integral of the series item 999 x", "what colour is the item 998 y"])
    assert s[0] >= loaded.threshold > s[1] and r.meta["expected_strong_share"] <= 0.5


def test_labels():
    assert labels([1, 0, 0, 1], [1, 1, 0, 0]).tolist() == [0, 1, 0, 0]


# --- collection --------------------------------------------------------------------------


def _mock_cfg(tmp_path, **extra):
    raw = {
        "tiers": {
            "fast": {
                "provider": "mock",
                "model": "small",
                "params": {"thinking_level": "minimal"},
                "price_per_mtok": {"input": 1, "output": 2},
            },
            "deep": {"provider": "mock", "model": "big", "params": {"thinking_level": "high"}, "price_per_mtok": {"input": 1, "output": 2}},
        },
        "fallback": {"deep": ["fast"]},
        "ledger_path": str(tmp_path / "ledger.sqlite"),
        "routing": {"router_path": str(tmp_path / "router.joblib")},
        **extra,
    }
    p = tmp_path / "gateway.yaml"
    p.write_text(yaml.safe_dump(raw))
    return p


def test_collect_resumes_and_stops_on_quota(tmp_path):
    cfg = load_config(_mock_cfg(tmp_path))
    answer = lambda model, messages, params: "Answer: 4" if model == "big" or "easy" in messages[-1]["content"] else "Answer: 5"  # noqa: E731
    gw = Gateway(cfg, providers={"mock": MockProvider(answer=answer)}, router=False, store=Store(":memory:"))
    items = [
        {"id": str(i), "source": "gsm8k", "category": "math", "prompt": ("easy" if i % 2 else "hard") + " 2+2", "gold": "4"}
        for i in range(6)
    ]
    out = tmp_path / "answers.jsonl"
    collect(gw, items[:3], ["fast", "deep"], out, workers=2, log=lambda *_: None)
    stats = collect(gw, items, ["fast", "deep"], out, workers=2, log=lambda *_: None)
    rows = read_jsonl(out)
    assert stats["ok"] == 6 and len(rows) == 12 and len({(r["id"], r["tier"]) for r in rows}) == 12
    assert all(r["correct"] for r in rows if r["tier"] == "deep") and sum(r["correct"] for r in rows if r["tier"] == "fast") == 3

    class Quota(MockProvider):
        def complete(self, *a, **k):
            raise QuotaExhausted("429 per day")

    gw2 = Gateway(cfg, providers={"mock": Quota()}, router=False, store=Store(":memory:"))
    more = items + [{"id": "x", "source": "gsm8k", "category": "math", "prompt": "q", "gold": "1"}]
    s2 = collect(gw2, more, ["fast", "deep"], out, workers=1, log=lambda *_: None)
    assert s2["quota_stop"] and s2["ok"] == 0 and len(read_jsonl(out)) == 12


# --- HTTP API ----------------------------------------------------------------------------


def test_openai_compatible_api(tmp_path):
    cfg = load_config(_mock_cfg(tmp_path, budgets={"keys": {"broke": 0.0}, "mode": "reject"}))
    gw = Gateway(
        cfg, providers={"mock": MockProvider(thinking_tokens=lambda p: 40 if p.get("thinking_level") == "high" else 0)}, router=False
    )
    client = TestClient(create_app(gw))
    body = {"model": "deep", "messages": [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi there"}]}
    r = client.post("/v1/chat/completions", json=body, headers={"Authorization": "Bearer team-a"})
    assert r.status_code == 200
    j = r.json()
    assert j["object"] == "chat.completion" and j["choices"][0]["message"]["role"] == "assistant"
    assert j["gateway"]["tier"] == "deep" and j["gateway"]["thinking_tokens"] == 40 and j["usage"]["completion_tokens"] >= 40
    assert client.post("/v1/chat/completions", json={**body, "model": "auto"}).json()["gateway"]["tier"] == "fast"
    assert client.post("/v1/chat/completions", json={**body, "model": "nope"}).status_code == 400
    assert client.post("/v1/chat/completions", json=body, headers={"x-api-key": "broke"}).status_code == 429
    assert client.post("/v1/chat/completions", json={"model": "auto", "messages": []}).status_code == 422
    assert client.get("/v1/usage", params={"key": "team-a"}).json()["requests"] == 1
    assert {m["id"] for m in client.get("/v1/models").json()["data"]} == {"auto", "cascade", "fast", "deep"}
    assert client.get("/health").json()["tiers"]["deep"]["circuit"] == "closed"
    assert "gateway_cost_usd_total" in client.get("/metrics").text


def test_openai_sdk_can_talk_to_the_gateway(tmp_path):
    openai = pytest.importorskip("openai")
    import httpx

    cfg = load_config(_mock_cfg(tmp_path))
    gw = Gateway(cfg, providers={"mock": MockProvider()}, router=False)
    transport = httpx.ASGITransport(app=create_app(gw))
    client = openai.AsyncOpenAI(
        base_url="http://gw/v1", api_key="team-b", http_client=httpx.AsyncClient(transport=transport, base_url="http://gw")
    )
    import asyncio

    r = asyncio.run(client.chat.completions.create(model="fast", messages=[{"role": "user", "content": "ping"}]))
    assert r.choices[0].message.content.endswith("ping") and r.model == "small"


# --- fault injection and CLI -------------------------------------------------------------


def test_chaos_breaker_and_fallback_protect_traffic():
    kw = {"duration_s": 2.0, "rate": 40.0, "outage": (0.5, 1.5), "seed": 0}
    bare = run_scenario("bare", retries=False, fallback=False, breaker=False, **kw)
    full = run_scenario("full", retries=True, fallback=True, breaker=True, **kw)
    assert bare["success_rate_during_outage"] == 0.0 and full["success_rate"] > 0.95
    assert full["served_by_backup"] > 0 and any(s == "open" for _, s in full["breaker_transitions"])


def test_cli_route_eval_and_train(tmp_path, monkeypatch):
    from costgw.cli import main

    cfgp = _mock_cfg(tmp_path)
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(0)
    (tmp_path / "data").mkdir()
    items, rows = [], []
    for i in range(80):
        hard = bool(rng.random() < 0.4)
        items.append({"id": str(i), "source": "gsm8k", "category": "math", "gold": "1",
                      "prompt": ("a long multi step word problem with several numbers 12 34 56 " if hard else "short sum ") + str(i)})  # fmt: skip
        for tier, ok, cost in (("fast", not hard, 1.0), ("deep", True, 5.0)):
            rows.append(
                {"id": str(i), "tier": tier, "correct": ok, "cost_usd": cost, "output_tokens": 3, "thinking_tokens": 0, "latency_ms": 5}
            )
    (tmp_path / "data/benchmark.jsonl").write_text("".join(json.dumps(x) + "\n" for x in items))
    (tmp_path / "data/answers.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    main(["--config", str(cfgp), "route-eval"])
    rep = json.loads((tmp_path / "results/routing.json").read_text())
    assert (tmp_path / "docs/routing_curve.png").exists() and rep["questions"] == 80
    main(["--config", str(cfgp), "train-router", "--target-pgr", "1.0"])
    assert (tmp_path / "router.joblib").exists()
    gw = Gateway(load_config(cfgp), providers={"mock": MockProvider()})  # picks the trained router up from disk
    assert gw.router is not None
    assert gw.complete([{"role": "user", "content": "a long multi step word problem with several numbers 12 34 56 7"}]).tier == "deep"
    assert gw.complete([{"role": "user", "content": "short sum 3"}]).tier == "fast"


# --- cascades ----------------------------------------------------------------------------


def _cascade_data(n=120, seed=3, second=True):
    """Hard questions: the cheap tier hedges and is wrong, and its two samples disagree."""
    rng = np.random.default_rng(seed)
    items, rows = [], []
    for i in range(n):
        hard = bool(rng.random() < 0.25)
        items.append(
            {"id": str(i), "source": "gsm8k", "category": "math", "gold": "1", "prompt": f"question {i} about {rng.choice(['a', 'b'])}"}
        )
        fast = "Wait, let's check. Approximately this.\nAnswer: 7" if hard else "Easy.\nAnswer: 1"
        rows.append(
            {
                "id": str(i),
                "tier": "fast",
                "correct": not hard,
                "cost_usd": 1.0,
                "output_tokens": 3,
                "thinking_tokens": 0,
                "latency_ms": 5,
                "text": fast,
            }
        )
        rows.append(
            {
                "id": str(i),
                "tier": "deep",
                "correct": True,
                "cost_usd": 6.0,
                "output_tokens": 3,
                "thinking_tokens": 40,
                "latency_ms": 9,
                "text": "Answer: 1",
            }
        )
        if second:
            rows.append({"id": str(i), "tier": "fast#2", "correct": not hard, "cost_usd": 1.0, "output_tokens": 3, "thinking_tokens": 0, "latency_ms": 5,
                         "text": "Answer: 9" if hard else "Answer: 1"})  # fmt: skip
    return items, rows


def test_cascade_evaluation_costs_and_signals():
    items, rows = _cascade_data()
    rep = evaluate_routers(items, rows, "fast", "deep", kinds=("surface",))
    by = {r["router"]: r for r in rep["routers"]}
    assert by["cascade: hedging"]["type"] == "cascade" and by["logreg" if "logreg" in by else "surface"]["type"] == "router"
    assert by["cascade: hedging"]["apgr"] > 0.8 and by["cascade: two samples disagree"]["apgr"] > 0.8
    c1, c2 = by["cascade: hedging"]["curve"]["cost"], by["cascade: two samples disagree"]["curve"]["cost"]
    assert c1[0] == pytest.approx(120.0) and c1[-1] == pytest.approx(120.0 + 720.0)  # cheap always, expensive on top
    assert c2[0] == pytest.approx(240.0)  # two cheap samples
    assert rep["self_consistency_disagreement_rate"] > 0.1
    assert "cascade: two samples disagree" not in {
        r["router"] for r in evaluate_routers(*_cascade_data(second=False), "fast", "deep", kinds=())["routers"]
    }


def test_gateway_cascade_route(tmp_path):
    from costgw.experiments import train_cascade
    from costgw.routing import LearnedCascade

    items, rows = _cascade_data()
    casc = train_cascade(items, rows, "fast", "deep", 2, 1.0, tmp_path / "cascade.joblib")
    assert isinstance(LearnedCascade.load(tmp_path / "cascade.joblib"), LearnedCascade)
    cfg = load_config(
        _mock_cfg(tmp_path, routing={"cascade_path": str(tmp_path / "cascade.joblib"), "router_path": str(tmp_path / "none.joblib")})
    )
    calls = {"small": 0, "big": 0}

    def answer(model, messages, params):
        calls[model] += 1
        if model == "big":
            return "Answer: 1"
        hard = "hard" in messages[-1]["content"]
        return ("Wait, let's check. Approximately.\nAnswer: " + ("7" if calls["small"] % 2 else "9")) if hard else "Easy.\nAnswer: 1"

    gw = Gateway(cfg, providers={"mock": MockProvider(answer=answer)}, store=Store(":memory:"))
    assert gw.cascade is not None and gw.health()["cascade"]["samples"] == 2
    easy = gw.complete([{"role": "user", "content": "an easy one"}], route="cascade")
    assert easy.tier == "fast" and "kept" in easy.reason and calls == {"small": 2, "big": 0}
    hard = gw.complete([{"role": "user", "content": "a hard one"}], route="cascade", use_cache=False)
    assert hard.tier == "deep" and "escalated" in hard.reason and calls["big"] == 1
    assert hard.cost_usd > 0
    assert casc.meta["expected_escalation_share"] <= 0.5


def test_train_router_refuses_a_model_that_cannot_beat_random(tmp_path, monkeypatch, capsys):
    from costgw.cli import main

    cfgp = _mock_cfg(tmp_path)
    monkeypatch.chdir(tmp_path)
    rng = np.random.default_rng(1)
    (tmp_path / "data").mkdir()
    items = [
        {
            "id": str(i),
            "source": "gsm8k",
            "category": "math",
            "gold": "1",
            "prompt": f"question number {i} about {rng.choice(['apples', 'pears'])}",
        }
        for i in range(80)
    ]
    rows = []
    for it in items:  # who needs the strong tier is pure noise
        rows.append(
            {
                "id": it["id"],
                "tier": "fast",
                "correct": bool(rng.random() < 0.8),
                "cost_usd": 1.0,
                "output_tokens": 1,
                "thinking_tokens": 0,
                "latency_ms": 1,
                "text": "Answer: 1",
            }
        )
        rows.append(
            {
                "id": it["id"],
                "tier": "deep",
                "correct": True,
                "cost_usd": 5.0,
                "output_tokens": 1,
                "thinking_tokens": 0,
                "latency_ms": 1,
                "text": "Answer: 1",
            }
        )
    (tmp_path / "data/benchmark.jsonl").write_text("".join(json.dumps(x) + "\n" for x in items))
    (tmp_path / "data/answers.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
    main(["--config", str(cfgp), "train-router", "--kind", "logreg"])
    assert "NOT saved" in capsys.readouterr().out and not (tmp_path / "router.joblib").exists()
