"""Test the optional HTTP API with a mocked backend."""

from __future__ import annotations

import pytest

from llm_router_cache.cache import SemanticCache
from llm_router_cache.models import Item
from llm_router_cache.routers import RouterConfig, Service
from tests.conftest import FakeBackend

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from llm_router_cache.api import create_app  # noqa: E402


def test_chat_cache_and_stream(items: list[Item], backend: FakeBackend) -> None:
    """Return compatible responses for initial requests, cache hits and streaming."""
    service = Service(backend, RouterConfig("cascade"), cache=SemanticCache())
    client = TestClient(create_app(service, "cascade"))
    body = {"model": "auto", "messages": [{"role": "user", "content": items[0].question}]}

    first = client.post("/v1/chat/completions", json=body)
    assert first.status_code == 200
    assert first.json()["routing"]["cache_hit"] is False

    body["messages"][0]["content"] = items[1].question
    second = client.post("/v1/chat/completions", json=body)
    assert second.json()["routing"]["cache_hit"] is True
    assert second.json()["usage"]["completion_tokens"] == 0

    body["stream"] = True  # type: ignore[assignment]
    streamed = client.post("/v1/chat/completions", json=body)
    assert streamed.status_code == 200
    assert "data: [DONE]\n\n" in streamed.text
    assert client.get("/v1/models").status_code == 200


def test_rejects_unsupported_requests(items: list[Item], backend: FakeBackend) -> None:
    """Reject conversations and options that would silently change benchmark behavior."""
    client = TestClient(create_app(Service(backend, RouterConfig("always_small")), "always_small"))
    message = {"role": "user", "content": items[0].question}
    assert (
        client.post("/v1/chat/completions", json={"messages": [message, message]}).status_code
        == 422
    )
    assert (
        client.post(
            "/v1/chat/completions", json={"messages": [message], "temperature": 1}
        ).status_code
        == 422
    )
    assert (
        client.post(
            "/v1/chat/completions", json={"model": "unknown", "messages": [message]}
        ).status_code
        == 400
    )
