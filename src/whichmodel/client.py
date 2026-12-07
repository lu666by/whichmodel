"""A small OpenAI-compatible client that keeps what auditing needs.

Unlike the official SDK it records the raw response, every streamed event
with its arrival time, and the HTTP status of failures, and it never retries
silently in a way that would distort timings.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx


@dataclass
class Completion:
    """One chat or text completion, streamed or not."""

    text: str
    finish_reason: str | None
    prompt_tokens: int | None
    completion_tokens: int | None
    cached_tokens: int | None = None
    latency: float = 0.0  # seconds until the response was complete
    ttft: float | None = None  # seconds until the first content arrived (streaming)
    chunk_times: list[float] = field(default_factory=list)  # arrival time of each content chunk
    chunk_texts: list[str] = field(default_factory=list)
    events: list[Any] = field(default_factory=list)  # parsed SSE payloads, "[DONE]" included
    choices: list[dict[str, Any]] = field(default_factory=list)
    raw: dict[str, Any] | None = None


class APIError(Exception):
    def __init__(self, status: int, body: str) -> None:
        super().__init__(f"HTTP {status}: {body[:300]}")
        self.status = status
        self.body = body


def _usage(payload: dict[str, Any] | None) -> tuple[int | None, int | None, int | None]:
    usage = (payload or {}).get("usage") or {}
    details = usage.get("prompt_tokens_details") or {}
    return usage.get("prompt_tokens"), usage.get("completion_tokens"), details.get("cached_tokens")


class Client:
    """Async client for ``/v1/chat/completions``, ``/v1/completions`` and ``/v1/models``.

    ``max_concurrency`` bounds requests in flight; 429 and 5xx responses are
    retried with exponential backoff (``retries`` times).
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        *,
        timeout: float = 120.0,
        max_concurrency: int = 8,
        retries: int = 3,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._http = httpx.AsyncClient(headers=headers, timeout=timeout, transport=transport)
        self._limit = asyncio.Semaphore(max_concurrency)
        self.retries = retries
        self.requests_sent = 0

    async def __aenter__(self) -> Client:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await self._http.aclose()

    def _url(self, path: str) -> str:
        return f"{self.base_url}/{path.lstrip('/')}"

    async def models(self) -> list[str]:
        response = await self._http.get(self._url("models"))
        if response.status_code != 200:
            raise APIError(response.status_code, response.text)
        return [m.get("id") for m in response.json().get("data", [])]

    async def post_raw(self, path: str, body: Any) -> httpx.Response:
        """POST without any checks: for probing error handling."""
        self.requests_sent += 1
        content = body if isinstance(body, (bytes, str)) else json.dumps(body)
        return await self._http.post(
            self._url(path), content=content, headers={"Content-Type": "application/json"}
        )

    async def chat(
        self, messages: Sequence[dict[str, Any]], *, stream: bool = False, **params: Any
    ) -> Completion:
        body = {"model": self.model, "messages": list(messages), **params}
        return await self._request("chat/completions", body, stream, chat=True)

    async def complete(self, prompt: str, *, stream: bool = False, **params: Any) -> Completion:
        body = {"model": self.model, "prompt": prompt, **params}
        return await self._request("completions", body, stream, chat=False)

    async def _request(
        self, path: str, body: dict[str, Any], stream: bool, chat: bool
    ) -> Completion:
        if stream:
            body = {**body, "stream": True}
        delay = 1.0
        async with self._limit:
            for attempt in range(self.retries + 1):
                try:
                    if stream:
                        return await self._stream(path, body, chat)
                    return await self._once(path, body, chat)
                except APIError as exc:
                    retryable = exc.status == 429 or exc.status >= 500
                    if not retryable or attempt == self.retries:
                        raise
                await asyncio.sleep(delay)
                delay *= 2
        raise AssertionError("unreachable")

    async def _once(self, path: str, body: dict[str, Any], chat: bool) -> Completion:
        self.requests_sent += 1
        start = time.perf_counter()
        response = await self._http.post(self._url(path), json=body)
        latency = time.perf_counter() - start
        if response.status_code != 200:
            raise APIError(response.status_code, response.text)
        payload = response.json()
        choices = payload.get("choices") or []
        first = choices[0] if choices else {}
        text = (first.get("message") or {}).get("content") if chat else first.get("text")
        prompt, completion, cached = _usage(payload)
        return Completion(
            text=text or "",
            finish_reason=first.get("finish_reason"),
            prompt_tokens=prompt,
            completion_tokens=completion,
            cached_tokens=cached,
            latency=latency,
            choices=choices,
            raw=payload,
        )

    async def _stream(self, path: str, body: dict[str, Any], chat: bool) -> Completion:
        self.requests_sent += 1
        start = time.perf_counter()
        events: list[Any] = []
        times: list[float] = []
        texts: list[str] = []
        finish: str | None = None
        usage_payload: dict[str, Any] | None = None
        async with self._http.stream("POST", self._url(path), json=body) as response:
            if response.status_code != 200:
                raise APIError(response.status_code, (await response.aread()).decode())
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                now = time.perf_counter() - start
                if data == "[DONE]":
                    events.append("[DONE]")
                    continue
                try:
                    payload = json.loads(data)
                except json.JSONDecodeError:
                    events.append(data)
                    continue
                events.append(payload)
                if payload.get("usage"):
                    usage_payload = payload
                for choice in payload.get("choices") or []:
                    if choice.get("index", 0) != 0:
                        continue
                    piece = (
                        (choice.get("delta") or {}).get("content") if chat else choice.get("text")
                    )
                    if piece:
                        times.append(now)
                        texts.append(piece)
                    finish = choice.get("finish_reason") or finish
        prompt, completion, cached = _usage(usage_payload)
        return Completion(
            text="".join(texts),
            finish_reason=finish,
            prompt_tokens=prompt,
            completion_tokens=completion,
            cached_tokens=cached,
            latency=time.perf_counter() - start,
            ttft=times[0] if times else None,
            chunk_times=times,
            chunk_texts=texts,
            events=events,
        )
