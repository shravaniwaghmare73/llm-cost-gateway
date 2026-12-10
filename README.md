# llm-cost-gateway

An OpenAI-compatible LLM gateway that decides, request by request, whether a question is worth the expensive model, and keeps answering when a provider fails.

Any OpenAI client can point at it unchanged. Send `model="auto"` and a learned router chooses the tier, or name a tier to pin it. Behind that one endpoint the gateway also handles:
- daily budgets per API key;
- an exact-match response cache;
- per-model rate limits;
- retries with backoff;
- per-tier circuit breakers and a fallback chain;
- a SQLite ledger of every request's tokens, list-price cost, latency and routing reason.

```
client ──► /v1/chat/completions
             │
             ├─ route      learned router: p(only the expensive tier gets this right) vs threshold
             ├─ budget     over the key's daily cap → downgrade to the cheapest tier (or HTTP 429)
             ├─ cache      hit → answer at zero cost
             ├─ for each tier in [chosen, *fallback]:
             │     circuit open? → skip · token bucket (shared per provider model)
             │     retries: exponential backoff, full jitter, provider retry-after respected
             │     daily quota gone? → mark the model and move on
             └─ ledger + Prometheus metrics
```

## The routing question

The default pair of tiers is **one model at two reasoning settings**: `gemini-3.5-flash-lite` with thinking at `minimal` (`fast`) and at `high` (`deep`). Thinking tokens are billed as output, so `deep` costs more on every request, though only some questions need it. The router's job is to tell which ones from the prompt alone, before anything is spent. Any other pair can be swapped in through `gateway.yaml`, for example a cheap and a strong model, or two vendors.

**Data.** 200 questions with machine-checkable answers:
- 80 from GSM8K (arithmetic word problems);
- 120 from MMLU-Pro (ten-option multiple choice, stratified over its 14 subjects).

Each tier answers every question once, and the answers are graded automatically.

**Routers compared.** All learned routers are evaluated out-of-fold (5-fold cross-validation), so every question is scored by a router that never trained on it.

| Router | What it uses |
|---|---|
| random | baseline |
| prompt length | longer prompt → `deep` |
| `surface` | logistic regression on length, numbers, maths vocabulary and option count |
| `logreg` | logistic regression on word and character n-gram TF-IDF plus the surface features |
| `knn` | 15 nearest neighbours by TF-IDF cosine |
| oracle | hindsight upper bound |

**Training label.** A question counts as positive when only `deep` answers it correctly. Questions both tiers get wrong are not worth paying for.

**Metrics** (from RouteLLM, Ong et al. 2024):
- **PGR(c)**, the share of the accuracy gap between the two tiers recovered when a fraction *c* of requests go to `deep`;
- **APGR**, its average over all *c* (random routing scores 0.5), with a bootstrap 95% interval;
- **CPT(p)**, the smallest `deep` share that recovers *p* of the gap, with the list-price cost at that point.

The serving threshold is the one that recovers 90% of the gap out-of-fold.

### Results

<!-- results go here after the benchmark run -->

## Failure handling

`gw chaos` replays the same open-loop traffic, 40 requests/s for 10 s, against a primary that fails 10% of calls and is completely down for the middle 4 seconds, with a slower healthy backup. Each scenario adds one protection: none, then retries, then retries + fallback, then retries + fallback + circuit breaker. It uses mock providers, so it runs offline in under a minute and costs nothing.

<!-- chaos results go here -->

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,experiments]"
cp .env.example .env              # add GEMINI_API_KEY
python -m pytest -q               # 34 offline tests
gw check                          # one tiny request per tier
gw serve                          # http://127.0.0.1:8000
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="team-a")  # the key labels spend for budgets
r = client.chat.completions.create(model="auto", messages=[{"role": "user", "content": "Is 1001 prime?"}])
print(r.choices[0].message.content)
```

The response carries a `gateway` block with the chosen tier, list-price cost, thinking tokens, routing reason, attempts, any fallback and cache hits. `GET /v1/usage?key=team-a` shows spend, `/metrics` serves Prometheus counters and latency histograms, and `/health` shows circuit states.

## Reproduce

```bash
gw benchmark          # 80 GSM8K + 120 MMLU-Pro questions -> data/benchmark.jsonl
gw collect            # 400 requests; resumable, stops cleanly if the daily quota runs out
gw route-eval         # -> results/routing.json, docs/routing_curve.png
gw train-router       # -> models/router.joblib, used by `model="auto"` from then on
gw chaos              # -> results/chaos.json, docs/chaos.png
```

On the Gemini free tier, `collect` runs at the configured 12 requests per minute and takes about 35–45 minutes.

## Design notes

- **Shared rate limits.** Tiers that use the same provider model share one token bucket. With the default config, `fast` and `deep` draw from the same quota, so routing changes cost but not throughput.
- **Daily quota is not a failure.** A 429 that names a per-day quota marks that model as exhausted for the rest of the run and does not count against the circuit breaker. The request moves straight to the next tier instead of retrying for nothing.
- **What the cache key covers.** It includes the tier, model and generation parameters, so a `fast` answer is never served for a `deep` request.
- **Budgets act before the call.** Over-budget keys are downgraded to the cheapest tier by default, or rejected with HTTP 429 (`budgets.mode: reject`).
- **Keys are labels, not authentication.** Put the gateway behind your own auth.
- **Costs are list prices.** They come from `gateway.yaml`. On the free tier nothing is billed; the ledger shows what the same traffic would cost on a paid plan.

## Layout

```
src/costgw/
  config.py       tiers, prices, budgets, retry and breaker settings from gateway.yaml
  providers.py    Gemini, OpenAI and Anthropic adapters with one error model; a mock with injectable faults
  resilience.py   token bucket, circuit breaker, retry with backoff and jitter
  store.py        SQLite ledger, daily spend, response cache
  gateway.py      the request path; Prometheus metrics
  routing.py      router models, routing curves, APGR / CPT, bootstrap intervals
  benchmark.py    GSM8K + MMLU-Pro sampling and answer grading
  experiments.py  collection, router evaluation, router training, plots
  chaos.py        fault-injection scenarios
  app.py          FastAPI app (OpenAI-compatible)
  cli.py          gw command
```

## Limitations

- The router is trained on 200 questions from two benchmarks. It learns what makes *these* questions hard for *this* model pair, and should be retrained on real traffic before it is trusted elsewhere.
- Correctness is checked automatically, which only works for questions with one right answer. Open-ended requests would need a judge model.

## Licence

MIT. Benchmark data: GSM8K (MIT) and MMLU-Pro (MIT), downloaded at run time from Hugging Face.
