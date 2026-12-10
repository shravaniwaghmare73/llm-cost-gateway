"""Provider adapters behind one interface, plus a mock provider for tests and fault injection.

Every adapter returns a `Completion` with token counts (thinking tokens separately, since
they are billed as output but are not part of the answer) and raises `ProviderError` with a
`retryable` flag, so retry, circuit-breaking and fallback logic never has to know which
vendor SDK produced the error.
"""

from __future__ import annotations

import os
import random
import re
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass


@dataclass
class Completion:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    thinking_tokens: int = 0
    latency_s: float = 0.0


class ProviderError(Exception):
    def __init__(self, message: str, retryable: bool, status: int | None = None, retry_after: float | None = None):
        super().__init__(message)
        self.retryable, self.status, self.retry_after = retryable, status, retry_after


class QuotaExhausted(ProviderError):
    """A daily quota is used up: retrying today is pointless, but another tier may still work."""

    def __init__(self, message: str, status: int | None = 429):
        super().__init__(message, retryable=False, status=status)


_RETRY_IN = re.compile(r"retry(?:[ _-]?(?:in|after|delay))?\D{0,12}(\d+(?:\.\d+)?)\s*s", re.I)
_DAILY = re.compile(r"per ?day|PerDay|daily", re.I)


def classify(status: int | None, message: str) -> ProviderError:
    """Map an HTTP status and message to a ProviderError, the same way for every vendor."""
    m = _RETRY_IN.search(message)
    retry_after = float(m.group(1)) if m else None
    if status == 429 and _DAILY.search(message):
        return QuotaExhausted(message, status)
    retryable = status is None or status in (408, 409, 429) or status >= 500
    return ProviderError(message, retryable=retryable, status=status, retry_after=retry_after)


def split_messages(messages: list[dict]) -> tuple[str | None, list[dict]]:
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system") or None
    return system, [m for m in messages if m["role"] != "system"]


class GeminiProvider:
    name = "gemini"

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self._client = None

    def client(self):
        if self._client is None:
            if not self.api_key:
                raise ProviderError("GEMINI_API_KEY is not set (put it in .env)", retryable=False)
            from google import genai

            self._client = genai.Client(api_key=self.api_key)
        return self._client

    def complete(self, model: str, messages: list[dict], params: dict, timeout_s: float) -> Completion:
        from google.genai import errors, types

        system, turns = split_messages(messages)
        contents = [
            types.Content(role="model" if m["role"] == "assistant" else "user", parts=[types.Part(text=m["content"])]) for m in turns
        ]
        p = dict(params)
        thinking = {}
        if "thinking_level" in p:
            thinking["thinking_level"] = str(p.pop("thinking_level")).upper()
        if "thinking_budget" in p:
            thinking["thinking_budget"] = int(p.pop("thinking_budget"))
        cfg = types.GenerateContentConfig(
            system_instruction=system,
            thinking_config=types.ThinkingConfig(**thinking) if thinking else None,
            http_options=types.HttpOptions(timeout=int(timeout_s * 1000)),
            **p,
        )
        t0 = time.monotonic()
        try:
            r = self.client().models.generate_content(model=model, contents=contents, config=cfg)
        except errors.APIError as e:
            raise classify(e.code, str(e)) from e
        except Exception as e:  # network errors and timeouts from the HTTP layer
            raise ProviderError(f"{type(e).__name__}: {e}", retryable=True) from e
        u = r.usage_metadata
        return Completion(
            text=r.text or "",
            input_tokens=(u and u.prompt_token_count) or 0,
            output_tokens=(u and u.candidates_token_count) or 0,
            thinking_tokens=(u and u.thoughts_token_count) or 0,
            latency_s=time.monotonic() - t0,
        )


class OpenAIProvider:
    name = "openai"

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.environ.get("OPENAI_API_KEY")
        self._client = None

    def complete(self, model: str, messages: list[dict], params: dict, timeout_s: float) -> Completion:
        import openai

        if self._client is None:
            if not self.api_key:
                raise ProviderError("OPENAI_API_KEY is not set (put it in .env)", retryable=False)
            self._client = openai.OpenAI(api_key=self.api_key, max_retries=0)
        t0 = time.monotonic()
        try:
            r = self._client.chat.completions.create(model=model, messages=messages, timeout=timeout_s, **params)
        except openai.APIStatusError as e:
            raise classify(e.status_code, str(e)) from e
        except openai.APIError as e:
            raise ProviderError(str(e), retryable=True) from e
        u = r.usage
        details = getattr(u, "completion_tokens_details", None)
        reasoning = (details and details.reasoning_tokens) or 0
        return Completion(
            r.choices[0].message.content or "", u.prompt_tokens, u.completion_tokens - reasoning, reasoning, time.monotonic() - t0
        )


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, api_key: str | None = None):
        self.api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")
        self._client = None

    def complete(self, model: str, messages: list[dict], params: dict, timeout_s: float) -> Completion:
        import anthropic

        if self._client is None:
            if not self.api_key:
                raise ProviderError("ANTHROPIC_API_KEY is not set (put it in .env)", retryable=False)
            self._client = anthropic.Anthropic(api_key=self.api_key, max_retries=0)
        system, turns = split_messages(messages)
        p = {"max_tokens": 2048, **params}
        if system:
            p["system"] = system
        t0 = time.monotonic()
        try:
            r = self._client.messages.create(model=model, messages=turns, timeout=timeout_s, **p)
        except anthropic.APIStatusError as e:
            raise classify(e.status_code, str(e)) from e
        except anthropic.APIError as e:
            raise ProviderError(str(e), retryable=True) from e
        text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
        return Completion(text, r.usage.input_tokens, r.usage.output_tokens, 0, time.monotonic() - t0)


class MockProvider:
    """Deterministic stand-in with injectable latency, error rate and outages.

    `outages` are (start, end) windows in seconds after `start()`; during them every call
    fails with a 503. `answer` maps (model, messages, params) to a reply.
    """

    name = "mock"

    def __init__(
        self,
        answer: Callable[[str, list[dict], dict], str] | None = None,
        latency_s: tuple[float, float] = (0.0, 0.0),
        error_rate: float = 0.0,
        outages: list[tuple[float, float]] | None = None,
        thinking_tokens: Callable[[dict], int] | None = None,
        seed: int = 0,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.answer = answer or (lambda model, messages, params: f"[{model}] {messages[-1]['content']}")
        self.latency_s, self.error_rate, self.outages = latency_s, error_rate, outages or []
        self.thinking_tokens = thinking_tokens or (lambda params: 0)
        self.rng, self.lock = random.Random(seed), threading.Lock()
        self.clock, self.sleep = clock, sleep
        self.t0 = clock()
        self.calls = 0

    def start(self) -> None:
        self.t0 = self.clock()

    def complete(self, model: str, messages: list[dict], params: dict, timeout_s: float) -> Completion:
        with self.lock:
            self.calls += 1
            fail = self.rng.random() < self.error_rate
            delay = self.rng.uniform(*self.latency_s)
        t = self.clock() - self.t0
        if any(a <= t < b for a, b in self.outages):
            self.sleep(min(delay, 0.01))
            raise ProviderError("503 service unavailable (injected outage)", retryable=True, status=503)
        self.sleep(delay)
        if fail:
            raise ProviderError("503 service unavailable (injected)", retryable=True, status=503)
        text = self.answer(model, messages, params)
        words = sum(len(m["content"].split()) for m in messages)
        return Completion(text, words, len(text.split()), self.thinking_tokens(params), delay)


def build_providers(names: set[str]) -> dict:
    known = {"gemini": GeminiProvider, "openai": OpenAIProvider, "anthropic": AnthropicProvider, "mock": MockProvider}
    unknown = names - known.keys()
    if unknown:
        raise ValueError(f"unknown provider(s): {sorted(unknown)}")
    return {n: known[n]() for n in names}
