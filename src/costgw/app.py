"""OpenAI-compatible HTTP API. Point any OpenAI client at http://localhost:8000/v1 and use
model="auto" (routed before answering), model="cascade" (cheap answer first, escalated when it
looks unreliable), or a tier name to pin the tier."""

from __future__ import annotations

import time
import uuid

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import PlainTextResponse
from pydantic import BaseModel, Field

from .gateway import Gateway, GatewayError


class Message(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    model: str = "auto"
    messages: list[Message] = Field(min_length=1)
    cache: bool = True


def api_key_of(authorization: str | None, x_api_key: str | None) -> str:
    """Keys label spend for budgets; this gateway does not authenticate (put it behind your own auth)."""
    if x_api_key:
        return x_api_key
    if authorization and authorization.lower().startswith("bearer "):
        return authorization[7:].strip() or "anonymous"
    return "anonymous"


def create_app(gateway: Gateway) -> FastAPI:
    app = FastAPI(title="llm-cost-gateway", version="0.1.0")
    app.state.gateway = gateway

    @app.post("/v1/chat/completions")
    async def chat(req: ChatRequest, request: Request, authorization: str | None = Header(None), x_api_key: str | None = Header(None)):
        gw: Gateway = request.app.state.gateway
        key = api_key_of(authorization, x_api_key)
        msgs = [m.model_dump() for m in req.messages]
        try:
            r = await run_in_threadpool(gw.complete, msgs, req.model, key, req.cache)
        except GatewayError as e:
            raise HTTPException(status_code=e.status, detail={"error": type(e).__name__, "message": str(e)}) from e
        return {
            "id": f"chatcmpl-{uuid.uuid4().hex[:24]}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": r.model,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": r.text}, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": r.input_tokens,
                "completion_tokens": r.output_tokens + r.thinking_tokens,
                "total_tokens": r.input_tokens + r.output_tokens + r.thinking_tokens,
            },  # fmt: skip
            "gateway": {
                "tier": r.tier,
                "cost_usd": round(r.cost_usd, 8),
                "cache_hit": r.cache_hit,
                "route_reason": r.reason,
                "attempts": r.attempts,
                "fallback_from": r.fallback_from,
                "skipped": r.skipped,
                "thinking_tokens": r.thinking_tokens,
                "latency_ms": round(r.latency_ms, 1),
            },  # fmt: skip
        }

    @app.get("/v1/models")
    async def models(request: Request):
        gw: Gateway = request.app.state.gateway
        ids = ["auto", "cascade", *gw.cfg.tiers]
        return {"object": "list", "data": [{"id": i, "object": "model", "owned_by": "llm-cost-gateway"} for i in ids]}

    @app.get("/v1/usage")
    async def usage(request: Request, key: str | None = None):
        return request.app.state.gateway.store.usage(key)

    @app.get("/health")
    async def health(request: Request):
        return {"status": "ok", **request.app.state.gateway.health()}

    @app.get("/metrics", response_class=PlainTextResponse)
    async def metrics(request: Request):
        gw: Gateway = request.app.state.gateway
        return gw.metrics.render(gw.breakers)

    return app
