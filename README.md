# llm-cost-gateway

An OpenAI-compatible LLM gateway that decides, request by request, whether a question is worth the expensive model, and keeps answering when a provider fails.

Any OpenAI client can point at it unchanged. Send `model="auto"` for a learned router that picks the tier before anything is spent, `model="cascade"` to let the cheap tier answer first and escalate only when that answer looks unreliable, or name a tier to pin it. Behind that one endpoint the gateway also handles:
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

**Cascades.** A router has to decide from the prompt alone, before anything is spent. A cascade lets `fast` answer first and then decides from that answer whether to escalate. The signals are:
- hedging and self-correction in the answer ("wait", "approximately", "let's check");
- the length of the answer;
- optionally, whether two independent `fast` samples disagree.

Escalated requests pay for both tiers, and the cost curves include that.

**Deployment rule.** The serving threshold is the one that recovers 90% of the gap out-of-fold. `gw train-router` refuses to save any router or cascade whose out-of-fold APGR is below 0.6, since one that cannot beat random would only add cost. Without a saved model, `model="auto"` uses the cheap tier.

### Results

The run answered 194 questions with both tiers (80 GSM8K, 114 MMLU-Pro). It used `gemini-3.5-flash-lite` on the free tier, with list-price costs.

| | `fast` (thinking minimal) | `deep` (thinking high) |
|---|---|---|
| Accuracy | 89.7% | 94.8% |
| GSM8K / MMLU-Pro | 96.3% / 85.1% | 98.8% / 92.1% |
| Output + thinking tokens per answer | 257 | 1,192 |
| List-price cost for all 194 | $0.135 | $0.588 (4.4×) |

`deep` never got a question wrong that `fast` got right. But only **10 of the 194 questions** (5%) needed it, and all of the 5.1-point gap comes from those 10.

![routing curves](docs/routing_curve.png)

| Policy | APGR [95% CI] | `deep` share for 50% / 80% / 95% of the gap | Cost at 80% of the gap, vs always `deep` |
|---|---|---|---|
| random | 0.57 [0.34, 0.80] | 19% / 83% / 97% | 85% |
| prompt length | 0.67 [0.46, 0.85] | 22% / 44% / 94% | 66% |
| router: `logreg` (TF-IDF + surface features) | 0.46 [0.26, 0.67] | 46% / 88% / 97% | 93% |
| router: `knn` | 0.47 [0.29, 0.66] | 50% / 77% / 93% | 84% |
| router: `surface` | 0.41 [0.20, 0.64] | 56% / 93% / 99% | 94% |
| cascade: hedging in the `fast` answer | 0.71 [0.54, 0.84] | 25% / 34% / 90% | 86% |
| cascade: learned answer signals | 0.45 [0.24, 0.66] | 58% / 88% / 100% | 118% |
| oracle (hindsight) | 0.98 [0.96, 0.99] | 3% / 4% / 5% | 27% |

What this shows:
- **There is a lot to gain in principle.** Escalating just the right 5% would recover 95% of the gap for 28% of the always-`deep` cost.
- **The prompt doesn't reveal those 5%.** None of the learned routers beats random routing; every confidence interval overlaps 0.5. With 10 positive examples there is too little to learn from, and these questions don't look harder than the ones `fast` gets right. Routing literature finds the same when the two models are close.
- **The cheap answer itself is the better signal.** Hedging in `fast`'s answer is the strongest policy here (APGR 0.71; it reaches 80% of the gap with 34% escalations). Its interval still overlaps random, though. And because a cascade pays for both tiers when it escalates, it only saves money at low escalation rates.
- **The deployment rule behaved as intended.** No model passed it, so `model="auto"` stays on `fast`. For this traffic that is the right call: 89.7% accuracy at 23% of the always-`deep` cost.

The next experiment is set up but not run yet: `gw collect --tiers fast#2` adds a second `fast` answer to every question, and route-eval then scores self-consistency cascades. A larger set of harder questions would also give the routers more than 10 positive examples to learn from.

## Failure handling

`gw chaos` replays the same open-loop traffic, 40 requests/s for 10 s, against a primary that fails 10% of calls and is completely down for the middle 4 seconds, with a slower healthy backup. Each scenario adds one protection: none, then retries, then retries + fallback, then retries + fallback + circuit breaker. It uses mock providers, so it runs offline in under a minute and costs nothing.

![fault injection](docs/chaos.png)

| Protection | Success | Success while primary is down | p95 latency | Calls to the failing primary |
|---|---|---|---|---|
| none | 55.2% | 0% | 81 ms | 400 |
| retries | 61.5% | 3.8% | 274 ms | 738 |
| retries + fallback | 100% | 100% | 381 ms | 738 |
| retries + fallback + circuit breaker | 100% | 100% | 166 ms | 271 |

What this shows:
- **Retries alone barely help in an outage.** They add load to a provider that is already down: 738 calls instead of 400.
- **Fallback is what keeps requests succeeding.** Every request succeeded with it.
- **The circuit breaker adds the efficiency.** Once it opens, requests skip the dead provider and go straight to the backup. Calls to the primary drop by 63%, and p95 latency falls from 381 ms to 166 ms.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,experiments]"
cp .env.example .env              # add GEMINI_API_KEY
python -m pytest -q               # offline tests, including the OpenAI SDK talking to the gateway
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
gw route-eval         # routers and cascades -> results/routing.json, docs/routing_curve.png
gw train-router       # the best one, if it beats --min-apgr -> models/router.joblib or models/cascade.joblib
gw collect --tiers fast#2   # optional: a second cheap answer per question, enables self-consistency cascades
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
  routing.py      routers and cascades, routing curves, APGR / CPT, bootstrap intervals
  benchmark.py    GSM8K + MMLU-Pro sampling and answer grading
  experiments.py  collection, router evaluation, router training, plots
  chaos.py        fault-injection scenarios
  app.py          FastAPI app (OpenAI-compatible)
  cli.py          gw command
```

## Limitations

- 194 questions with 10 positive examples is too few to train or separate routers with confidence. The intervals above are wide, and the conclusions are about this model pair on these benchmarks.
- Any router or cascade learns what makes *these* questions hard for *this* model pair, so it should be retrained on real traffic before it is trusted elsewhere.
- Correctness is checked automatically, which only works for questions with one right answer. Open-ended requests would need a judge model.

## Licence

MIT. Benchmark data: GSM8K (MIT) and MMLU-Pro (MIT), downloaded at run time from Hugging Face.
