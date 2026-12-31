"""Optional OpenAI-compatible HTTP endpoint for the calibrated local service."""

from __future__ import annotations

import json
import os
import threading
import time
import uuid
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Literal

import httpx
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from llm_router_cache.metrics import make_service
from llm_router_cache.ollama import DEFAULT_URL, OllamaClient
from llm_router_cache.routers import FittedRouters, Service


class Message(BaseModel):
    """A single text-only user message."""

    role: Literal["user"]
    content: str = Field(min_length=1, max_length=6000)


class ChatRequest(BaseModel):
    """Restricted chat request; unsupported generation options are rejected explicitly."""

    model_config = ConfigDict(extra="forbid")

    model: str = "auto"
    messages: list[Message] = Field(min_length=1, max_length=1)
    stream: bool = False
    user: str = ""


def create_app(
    service: Service,
    default_router: str = "heuristic",
    alternative: dict[str, Service] | None = None,
) -> FastAPI:
    """Create an app around injected services so tests never need Ollama."""
    app = FastAPI(title="Local LLM Router and Semantic Cache", version="0.1.0")
    services = {default_router: service, **(alternative or {})}
    lock = threading.Lock()

    @app.get("/health")
    def health() -> dict[str, str]:
        """Report that the API process is running."""
        return {"status": "ok"}

    @app.get("/v1/models")
    def models() -> dict[str, Any]:
        """List logical routing policies rather than presenting them as separate models."""
        return {
            "object": "list",
            "data": [
                {"id": name, "object": "model", "owned_by": "local"} for name in ["auto", *services]
            ],
        }

    @app.post("/v1/chat/completions", response_model=None)
    def chat(request: ChatRequest) -> Response:
        """Check the caller's cache partition, then route a miss to a local model."""
        name = default_router if request.model == "auto" else request.model
        selected = services.get(name)
        if selected is None:
            raise HTTPException(status_code=400, detail=f"Unknown routing policy: {request.model}")
        if not request.messages[0].content.strip():
            raise HTTPException(status_code=422, detail="Message content must not be blank")
        try:
            # Services own mutable LRU caches; serialize access for this local CPU server.
            with lock:
                out = selected.serve(request.messages[0].content, namespace=request.user)
        except (httpx.HTTPError, ValueError, RuntimeError) as exc:
            raise HTTPException(
                status_code=502, detail=f"Local model request failed: {exc}"
            ) from exc
        if out.error:
            raise HTTPException(status_code=502, detail=f"Local model request failed: {out.error}")

        completion_id = f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())
        body = {
            "id": completion_id,
            "object": "chat.completion",
            "created": created,
            "model": out.model,
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": out.content},
                    "finish_reason": "stop" if out.cacheable or out.cache_hit else "length",
                }
            ],
            # Usage counts newly generated work; cache hits incur no LLM tokens.
            "usage": {
                "prompt_tokens": out.prompt_tokens,
                "completion_tokens": out.output_tokens,
                "total_tokens": out.prompt_tokens + out.output_tokens,
            },
            "routing": {
                "policy": name,
                "cache_hit": out.cache_hit,
                "used_big": out.used_big,
                "trace": out.trace,
            },
        }
        if not request.stream:
            return JSONResponse(body)

        def events() -> Iterator[str]:
            """Emit a buffered SSE response after routing and verification have completed."""
            chunk = {
                "id": completion_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": out.model,
                "choices": [
                    {
                        "index": 0,
                        "delta": {"role": "assistant", "content": out.content},
                        "finish_reason": None,
                    }
                ],
            }
            yield f"data: {json.dumps(chunk)}\n\n"
            chunk["choices"] = [{"index": 0, "delta": {}, "finish_reason": "stop"}]
            yield f"data: {json.dumps(chunk)}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(events(), media_type="text/event-stream")

    return app


def app_factory() -> FastAPI:
    """Load calibrated policies when starting Uvicorn with --factory."""
    path = Path(os.environ.get("ROUTER_CALIBRATION", "results/v1/calibration.json"))
    fitted = FittedRouters.from_dict(json.loads(path.read_text(encoding="utf-8")))
    client = OllamaClient(
        os.environ.get("OLLAMA_URL", DEFAULT_URL),
        small_model=fitted.small_model,
        big_model=fitted.big_model,
    )
    default = make_service(client, fitted)
    alternatives = {
        name: make_service(client, fitted, name)
        for name in fitted.configs
        if name != fitted.selected_router
    }
    return create_app(default, fitted.selected_router, alternatives)
