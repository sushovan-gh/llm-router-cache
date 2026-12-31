"""Loopback-only Ollama client with resumable recording of real model calls."""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

from llm_router_cache.config import (
    ANSWER_SYSTEM,
    BIG_MODEL,
    EMBED_MODEL,
    SEED,
    SMALL_MODEL,
    VERIFY_SYSTEM,
)
from llm_router_cache.models import ChatResult, EmbedResult, digest

DEFAULT_URL = "http://127.0.0.1:11434"


class OllamaClient:
    """Call local Ollama only; there is no remote or paid fallback."""

    def __init__(
        self,
        base_url: str = DEFAULT_URL,
        *,
        small_model: str = SMALL_MODEL,
        big_model: str = BIG_MODEL,
        timeout_s: float = 600.0,
        transport: httpx.BaseTransport | None = None,
    ) -> None:
        """Reject non-local endpoints and ignore proxy settings to keep prompts local."""
        parsed = urlparse(base_url)
        if (
            parsed.scheme != "http"
            or parsed.hostname not in {"localhost", "127.0.0.1", "::1"}
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path not in {"", "/"}
            or parsed.query
            or parsed.fragment
        ):
            raise ValueError("Only a local loopback Ollama HTTP endpoint is allowed")
        self.small_model = small_model
        self.big_model = big_model
        self._http = httpx.Client(
            base_url=base_url,
            timeout=timeout_s,
            trust_env=False,
            follow_redirects=False,
            transport=transport,
        )

    def close(self) -> None:
        """Release HTTP connections."""
        self._http.close()

    def payload(self, model: str, question: str, candidate: str | None = None) -> dict[str, Any]:
        """Build deterministic requests; the same payload also identifies saved recordings."""
        system = ANSWER_SYSTEM
        user = question
        limit = 128
        if candidate is not None:
            system = VERIFY_SYSTEM
            user = f"Question:\n{question}\n\nCandidate answer:\n{candidate}"
            limit = 4
        payload: dict[str, Any] = {
            "model": model,
            "stream": False,
            "keep_alive": "30m",
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "options": {"temperature": 0.0, "seed": SEED, "num_predict": limit, "num_ctx": 2048},
        }
        if model == self.small_model and candidate is None:
            payload["logprobs"] = True
        return payload

    def _chat(self, payload: dict[str, Any]) -> ChatResult:
        """Measure wall time and retain failures as benchmark data."""
        start = time.perf_counter()
        try:
            response = self._http.post("/api/chat", json=payload)
            response.raise_for_status()
            data = response.json()
            logs = data.get("logprobs") or []
            values = [float(entry["logprob"]) for entry in logs]
            confidence = math.exp(sum(values) / len(values)) if values else None
            return ChatResult(
                content=str(data["message"]["content"]).strip(),
                latency_s=time.perf_counter() - start,
                prompt_tokens=int(data.get("prompt_eval_count", 0) or 0),
                output_tokens=int(data.get("eval_count", 0) or 0),
                confidence=confidence,
                done_reason=str(data.get("done_reason", "") or ""),
            )
        except (httpx.HTTPError, KeyError, TypeError, ValueError) as exc:
            return ChatResult(
                content="",
                latency_s=time.perf_counter() - start,
                done_reason="error",
                error=f"{type(exc).__name__}: {exc}",
            )

    def answer(self, model: str, question: str) -> ChatResult:
        """Generate one answer."""
        return self._chat(self.payload(model, question))

    def verify(self, question: str, answer: str) -> ChatResult:
        """Use the small model as a cheap verifier, without revealing ground truth."""
        return self._chat(self.payload(self.small_model, question, answer))

    def embed(self, question: str) -> EmbedResult:
        """Embed single requests so recorded latency reflects serving, not batching."""
        start = time.perf_counter()
        response = self._http.post("/api/embed", json=embedding_payload(question))
        response.raise_for_status()
        data = response.json()
        vectors = data.get("embeddings")
        if not isinstance(vectors, list) or len(vectors) != 1:
            raise ValueError("Ollama returned an unexpected embedding response")
        return EmbedResult(
            vector=[float(v) for v in vectors[0]],
            latency_s=time.perf_counter() - start,
            tokens=int(data.get("prompt_eval_count", 0) or 0),
        )

    def model_digests(self) -> dict[str, str]:
        """Check that all required models exist and record their exact local versions."""
        response = self._http.get("/api/tags")
        response.raise_for_status()
        available: dict[str, str] = {}
        for model in response.json().get("models", []):
            name = str(model.get("name", ""))
            value = str(model.get("digest", ""))
            available[name] = value
            if name.endswith(":latest"):
                available[name.removesuffix(":latest")] = value
        required = [self.small_model, self.big_model, EMBED_MODEL]
        missing = [name for name in required if name not in available]
        if missing:
            raise RuntimeError(f"Required local models are missing: {', '.join(missing)}")
        return {name: available[name] for name in required}


def embedding_payload(question: str) -> dict[str, Any]:
    """Use the same task prefix for every request because cache matching is symmetric."""
    return {
        "model": EMBED_MODEL,
        "input": f"search_query: {question}",
        "keep_alive": "30m",
    }


class Recorder:
    """Append-only record of measurements, kept separate from the serving cache.

    Reusing recorded calls lets every router be compared on identical outputs
    without multiplying CPU time. It also allows interrupted collection to resume.
    """

    def __init__(self, path: Path, client: OllamaClient | None = None) -> None:
        """Load completed records and optionally attach a live client for missing calls."""
        self.path = path
        self.client = client
        self.records: dict[str, dict[str, Any]] = {}
        if path.exists():
            raw = path.read_bytes()
            offset = 0
            for line in raw.splitlines(keepends=True):
                if not line.endswith(b"\n"):
                    # A crash during append can leave only the final line incomplete.
                    if client is not None:
                        with path.open("r+b") as handle:
                            handle.truncate(offset)
                    break
                record = json.loads(line)
                if record["data"].get("error") is None:
                    self.records[record["key"]] = record
                offset += len(line)

    def _save(self, key: str, kind: str, request: dict[str, Any], data: dict[str, Any]) -> None:
        """Persist successful calls; failed calls remain retryable on the next run."""
        record = {"key": key, "kind": kind, "request": request, "data": data}
        if data.get("error") is None:
            self.records[key] = record
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")

    def warmup(self) -> None:
        """Load every model before timing so cold starts are not charged to one question."""
        if self.client is None:
            raise RuntimeError("Warmup requires a live client")
        for model in (self.client.small_model, self.client.big_model):
            result = self.client.answer(model, "What is 1 + 1?")
            if result.error:
                raise RuntimeError(f"Warmup failed for {model}: {result.error}")
        self.client.embed("What is 1 + 1?")


class RecordedBackend:
    """Resolve calls from recordings, collecting missing ones only when allowed."""

    def __init__(
        self,
        recorder: Recorder,
        small_model: str = SMALL_MODEL,
        big_model: str = BIG_MODEL,
    ) -> None:
        """Build request definitions without opening a network connection."""
        self.recorder = recorder
        # httpx clients do not connect until the first request.
        self._template = OllamaClient(small_model=small_model, big_model=big_model)

    def close(self) -> None:
        """Close the request-template client."""
        self._template.close()

    def _chat(self, model: str, question: str, candidate: str | None = None) -> ChatResult:
        """Return a recorded measurement or collect it from the live client."""
        payload = self._template.payload(model, question, candidate)
        key = digest(["chat", payload])
        record = self.recorder.records.get(key)
        if record is not None:
            return ChatResult(**record["data"])
        client = self.recorder.client
        if client is None:
            raise RuntimeError(f"Missing recorded call for model {model}")
        result = (
            client.answer(model, question)
            if candidate is None
            else client.verify(question, candidate)
        )
        self.recorder._save(key, "chat", payload, asdict(result))
        return result

    def answer(self, model: str, question: str) -> ChatResult:
        """Get the recorded or newly measured answer."""
        return self._chat(model, question)

    def verify(self, question: str, answer: str) -> ChatResult:
        """Get the recorded or newly measured verification."""
        return self._chat(self._template.small_model, question, answer)

    def embed(self, question: str) -> EmbedResult:
        """Get the recorded or newly measured embedding."""
        payload = embedding_payload(question)
        key = digest(["embed", payload])
        record = self.recorder.records.get(key)
        if record is not None:
            return EmbedResult(**record["data"])
        client = self.recorder.client
        if client is None:
            raise RuntimeError("Missing recorded embedding")
        result = client.embed(question)
        self.recorder._save(key, "embed", payload, asdict(result))
        return result
