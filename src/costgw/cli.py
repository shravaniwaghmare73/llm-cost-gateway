"""gw: run the gateway and its experiments.

gw check                      one tiny request per tier, to confirm keys and model settings work
gw serve                      OpenAI-compatible API on http://localhost:8000/v1
gw ask "question" [--route auto|fast|deep]
gw benchmark                  sample GSM8K + MMLU-Pro questions -> data/benchmark.jsonl
gw collect                    answer every question with every tier -> data/answers.jsonl (resumable)
gw collect --tiers fast#2     a second, independent cheap answer per question (for self-consistency cascades)
gw route-eval                 cross-validated routers vs baselines -> results/routing.json, docs/routing_curve.png
gw train-router               fit the best router or cascade -> models/router.joblib or models/cascade.joblib
gw chaos                      offline fault-injection test -> results/chaos.json, docs/chaos.png
gw usage [--key K]            spend and requests from the ledger
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

BENCH, ANSWERS = Path("data/benchmark.jsonl"), Path("data/answers.jsonl")


def _gateway(a, router=True):
    from dotenv import load_dotenv

    from .config import load_config
    from .gateway import Gateway

    load_dotenv(".env")
    cfg = load_config(a.config)
    return Gateway(cfg) if router else Gateway(cfg, router=False)


def _pair(cfg, a) -> tuple[str, str]:
    weak = a.weak or cfg.cheapest
    strong = a.strong or next(n for n in cfg.tiers if n != weak)
    return weak, strong


def cmd_check(a):
    gw = _gateway(a, router=False)
    for name, t in gw.cfg.tiers.items():
        try:
            r = gw.complete([{"role": "user", "content": "What is 17 * 23? Reply with the number only."}], route=name,
                            api_key="check", use_cache=False, fallback=False, enforce_budget=False)  # fmt: skip
            print(f"  {name:<8} {t.provider}/{t.model} {t.params}: {r.text.strip()[:40]!r}  "
                  f"tokens in/out/thinking {r.input_tokens}/{r.output_tokens}/{r.thinking_tokens}  {r.latency_ms:.0f} ms")  # fmt: skip
        except Exception as e:  # report every tier, even if one fails
            print(f"  {name:<8} {t.provider}/{t.model}: FAILED {type(e).__name__}: {str(e)[:300]}")


def cmd_serve(a):
    import uvicorn

    from .app import create_app

    uvicorn.run(create_app(_gateway(a)), host=a.host, port=a.port, log_level="info")


def cmd_ask(a):
    gw = _gateway(a)
    r = gw.complete([{"role": "user", "content": a.text}], route=a.route, api_key=a.key)
    print(r.text.strip())
    print(f"\n[{r.tier} · {r.model} · ${r.cost_usd:.6f} · {r.latency_ms:.0f} ms · {r.reason}{' · cache' if r.cache_hit else ''}]")


def cmd_benchmark(a):
    from .benchmark import build, save

    items = build(a.n_math, a.n_mcq, a.seed)
    save(items, BENCH)
    by = {}
    for it in items:
        by[it["source"]] = by.get(it["source"], 0) + 1
    print(f"wrote {len(items)} questions to {BENCH}: {by}")


def cmd_collect(a):
    from .benchmark import load
    from .experiments import collect

    if not BENCH.exists():
        raise SystemExit(f"{BENCH} not found: run `gw benchmark` first")
    gw = _gateway(a, router=False)
    tiers = a.tiers.split(",") if a.tiers else list(gw.cfg.tiers)
    items = load(BENCH)[: a.limit] if a.limit else load(BENCH)
    print(json.dumps(collect(gw, items, tiers, ANSWERS, workers=a.workers)))


def cmd_route_eval(a):
    from .benchmark import load
    from .config import load_config
    from .experiments import evaluate_routers, plot_routing, read_jsonl

    cfg = load_config(a.config)
    weak, strong = _pair(cfg, a)
    rep = evaluate_routers(load(BENCH), read_jsonl(ANSWERS), weak, strong, seed=a.seed)
    Path("results").mkdir(exist_ok=True)
    Path("results/routing.json").write_text(json.dumps(rep, indent=1))
    plot_routing(rep, Path("docs/routing_curve.png"))
    print(f"{rep['questions']} questions | accuracy {weak} {rep['accuracy'][weak]:.1%}, {strong} {rep['accuracy'][strong]:.1%} | "
          f"only {strong} right: {rep['only_strong_right']}, only {weak} right: {rep['only_weak_right']}")  # fmt: skip
    print(f"list-price cost: {weak} ${rep['cost_usd'][weak]:.4f}, {strong} ${rep['cost_usd'][strong]:.4f}; "
          f"mean output+thinking tokens {rep['mean_output_tokens']}")  # fmt: skip
    print("\n| Router | APGR | 95% CI | CPT(50%) | CPT(80%) | CPT(95%) | cost at CPT(95%) vs all-strong |")
    print("|---|---|---|---|---|---|---|")
    fmt = lambda v: "-" if v is None else f"{v:.0%}"  # noqa: E731
    for r in rep["routers"]:
        print(f"| {r['router']} | {r['apgr']:.3f} | [{r['apgr_ci95'][0]:.2f}, {r['apgr_ci95'][1]:.2f}] | {fmt(r['cpt50'])} | "
              f"{fmt(r['cpt80'])} | {fmt(r['cpt95'])} | {fmt(r.get('cost_at_cpt95_vs_all_deep'))} |")  # fmt: skip
    print("\nwrote results/routing.json and docs/routing_curve.png")


def cmd_train_router(a):
    from .benchmark import load
    from .config import load_config
    from .experiments import read_jsonl, train_cascade, train_router

    cfg = load_config(a.config)
    weak, strong = _pair(cfg, a)
    kind = a.kind
    if kind == "best":
        rp = Path("results/routing.json")
        if not rp.exists():
            raise SystemExit("run `gw route-eval` first, or pass --kind")
        names = {"logreg": "logreg", "knn": "knn", "surface": "surface", "cascade: answer signals": "cascade",
                 "cascade: answer signals + agreement": "cascade2"}  # fmt: skip
        learned = [r for r in json.loads(rp.read_text())["routers"] if r["router"] in names]
        kind = names[max(learned, key=lambda r: r["apgr"])["router"]]
        print(f"best learned option by out-of-fold APGR: {kind}")
    items, rows = load(BENCH), read_jsonl(ANSWERS)
    if kind in ("cascade", "cascade2"):
        model, path = (
            train_cascade(items, rows, weak, strong, 2 if kind == "cascade2" else a.samples, a.target_pgr, None, seed=a.seed),
            cfg.cascade_path,
        )
        use = 'model="cascade"'
    else:
        model, path = train_router(items, rows, weak, strong, kind, a.target_pgr, None, seed=a.seed), cfg.router_path
        use = 'model="auto"'
    oof = model.meta["oof_apgr"]
    if oof < a.min_apgr and not a.force:
        print(f"NOT saved: out-of-fold APGR {oof:.3f} is below --min-apgr {a.min_apgr} (random routing scores about 0.5). "
              f"A model that cannot beat random would only add cost; pass --force to save it anyway.")  # fmt: skip
        return
    model.save(path)
    print(f"saved {path} ({kind}, threshold {model.threshold:.3f}): used for {use}. {json.dumps(model.meta)}")


def cmd_chaos(a):
    from .chaos import plot, run_all

    res = run_all(a.duration, a.rate, a.seed)
    Path("results").mkdir(exist_ok=True)
    Path("results/chaos.json").write_text(json.dumps(res, indent=1))
    plot(res, Path("docs/chaos.png"))
    print("wrote results/chaos.json and docs/chaos.png")


def cmd_usage(a):
    from .config import load_config
    from .store import Store

    print(json.dumps(Store(load_config(a.config).ledger_path).usage(a.key), indent=1))


def main(argv=None):
    p = argparse.ArgumentParser(prog="gw", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", default=None, help="gateway.yaml (default: $GATEWAY_CONFIG or ./gateway.yaml)")
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("check").set_defaults(fn=cmd_check)
    s = sub.add_parser("serve")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.set_defaults(fn=cmd_serve)
    s = sub.add_parser("ask")
    s.add_argument("text")
    s.add_argument("--route", default="auto")
    s.add_argument("--key", default="cli")
    s.set_defaults(fn=cmd_ask)
    s = sub.add_parser("benchmark")
    s.add_argument("--n-math", type=int, default=80)
    s.add_argument("--n-mcq", type=int, default=120)
    s.add_argument("--seed", type=int, default=13)
    s.set_defaults(fn=cmd_benchmark)
    s = sub.add_parser("collect")
    s.add_argument("--tiers", help="comma-separated (default: all tiers)")
    s.add_argument("--workers", type=int, default=3)
    s.add_argument("--limit", type=int, help="only the first N questions (for a trial run)")
    s.set_defaults(fn=cmd_collect)
    for name, fn in (("route-eval", cmd_route_eval), ("train-router", cmd_train_router)):
        s = sub.add_parser(name)
        s.add_argument("--weak")
        s.add_argument("--strong")
        s.add_argument("--seed", type=int, default=0)
        if name == "train-router":
            s.add_argument(
                "--kind",
                default="best",
                choices=["best", "logreg", "knn", "surface", "cascade", "cascade2"],
                help="cascade2 = cascade with a second cheap sample (self-consistency)",
            )
            s.add_argument("--samples", type=int, default=1, choices=[1, 2], help="cheap samples per request for --kind cascade")
            s.add_argument("--min-apgr", type=float, default=0.6, help="refuse to save a model that does not beat this out-of-fold APGR")
            s.add_argument("--force", action="store_true")
            s.add_argument("--target-pgr", type=float, default=0.9, help="share of the accuracy gap to recover")
        s.set_defaults(fn=fn)
    s = sub.add_parser("chaos")
    s.add_argument("--duration", type=float, default=10.0)
    s.add_argument("--rate", type=float, default=40.0)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_chaos)
    s = sub.add_parser("usage")
    s.add_argument("--key")
    s.set_defaults(fn=cmd_usage)
    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
