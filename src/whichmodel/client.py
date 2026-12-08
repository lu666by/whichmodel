"""A small OpenAI-compatible client that keeps what auditing needs.

Unlike the official SDK it records the raw response, every streamed event
with its arrival time, and the HTTP status of failures.

It also copes with the ways real endpoints differ from the OpenAI reference,
without hiding them.  A parameter the endpoint rejects -- ``max_tokens`` and
any temperature but the default on a reasoning model, ``seed`` on an API
that validates strictly -- is renamed or dropped the first time an error
asks for it, every later request is sent the same way, and the change is
listed in ``Client.adaptations`` so that the report can say what could not
be tested.  Rate limits are waited out for as long as the server's
``Retry-After`` asks, and dropped connections are retried.
"""

from __future__ import annotations

import asyncio
import email.utils
import json
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

import httpx

MAX_RETRY_WAIT = 60.0  # seconds; a longer Retry-After is capped, as the OpenAI SDK does

# What the client may change when an endpoint rejects a parameter.  The others
# (stop, n, tools, ...) are what the checks test, so their rejection is reported.
RENAMES = {"max_tokens": "max_completion_tokens"}
DROPPABLE = frozenset(
    {
        "temperature",
        "top_p",
        "seed",
        "stream_options",
        "presence_penalty",
        "frequency_penalty",
        "logprobs",
        "top_logprobs",
        "user",
    }
)
REASONING_FIELDS = ("reasoning_content", "reasoning", "thinking")  # DeepSeek/vLLM, OpenRouter, ...
TRANSIENT = (
    httpx.ConnectError,
    httpx.ConnectTimeout,
    httpx.ReadError,
    httpx.WriteError,
    httpx.RemoteProtocolError,
)


@dataclass
class Completion:
    """One chat or text completion, streamed or not."""

    text: str
    finish_reason: str | None
    prompt_tokens: int | None
    completion_tokens: int | None  # reasoning tokens included, as billed
    cached_tokens: int | None = None
    reasoning_tokens: int | None = None  # usage.completion_tokens_details.reasoning_tokens
    reasoning: str = ""  # reasoning text, when the endpoint returns it
    latency: float = 0.0  # seconds until the response was complete
    ttft: float | None = None  # seconds until the first content arrived (streaming)
    chunk_times: list[float] = field(default_factory=list)  # arrival time of each content chunk
    chunk_texts: list[str] = field(default_factory=list)
    events: list[Any] = field(default_factory=list)  # parsed SSE payloads, "[DONE]" included
    choices: list[dict[str, Any]] = field(default_factory=list)
    raw: dict[str, Any] | None = None


class APIError(Exception):
    def __init__(self, status: int, body: str, retry_after: float | None = None) -> None:
        super().__init__(f"HTTP {status}: {body[:300]}")
        self.status = status
        self.body = body
        self.retry_after = retry_after  # seconds, from the response headers


def _usage(
    payload: dict[str, Any] | None,
) -> tuple[int | None, int | None, int | None, int | None]:
    """``(prompt, completion, cached, reasoning)`` tokens from a payload's usage."""
    usage = (payload or {}).get("usage") or {}
    prompt_details = usage.get("prompt_tokens_details") or {}
    completion_details = usage.get("completion_tokens_details") or {}
    return (
        usage.get("prompt_tokens"),
        usage.get("completion_tokens"),
        prompt_details.get("cached_tokens"),
        completion_details.get("reasoning_tokens"),
    )


def _reasoning(part: Mapping[str, Any]) -> str:
    for key in REASONING_FIELDS:
        value = part.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def retry_after(headers: Mapping[str, str]) -> float | None:
    """Seconds the server asks to wait, from ``retry-after-ms`` or ``retry-after``."""
    for key, scale in (("retry-after-ms", 0.001), ("retry-after", 1.0)):
        value = headers.get(key)
        if value is None:
            continue
        try:
            return max(0.0, float(value) * scale)
        except ValueError:
            pass
        try:  # an HTTP date
            return max(0.0, email.utils.parsedate_to_datetime(value).timestamp() - time.time())
        except (TypeError, ValueError):
            return None
    return None


_UNSUPPORTED = re.compile(r"unsupported (?:parameter|value):? *['\"`](\w+)", re.IGNORECASE)
_REFUSAL = re.compile(
    r"not supported|unsupported|not allowed|not permitted|unknown|unrecogni[sz]ed|extra",
    re.IGNORECASE,
)


def _error_parts(data: Any) -> tuple[str, Any]:
    """``(message, param)`` from an error body in the OpenAI, vLLM or Gemini shape."""
    if isinstance(data, list) and data:  # Gemini wraps the error object in a list
        data = data[0]
    if not isinstance(data, dict):
        return "", None
    err = data["error"] if isinstance(data.get("error"), dict) else data
    message = err.get("message", err.get("detail", ""))
    if not isinstance(message, str):
        message = json.dumps(message, ensure_ascii=False)
    return message, err.get("param")


def _extra_fields(data: Any) -> list[tuple[str, str]]:
    """``(field, message)`` for every pydantic ``extra_forbidden`` error in ``data``."""
    found, stack = [], [data]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            loc = item.get("loc")
            if item.get("type") in ("extra_forbidden", "value_error.extra") and (
                isinstance(loc, list) and loc
            ):
                found.append((str(loc[-1]), str(item.get("msg", "extra field"))))
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
    return found


def rejected_parameter(body: str, sent: Mapping[str, Any]) -> tuple[str, str] | None:
    """Which parameter of ``sent`` an error body says the endpoint refuses, and why.

    Understands OpenAI's ``param`` field and its "Unsupported parameter: 'x'"
    and "Unsupported value: 'x'" messages, pydantic's ``extra_forbidden``
    details (Mistral and other FastAPI servers), and messages that quote a
    parameter next to words like "not supported" or "not allowed".
    """
    try:
        data = json.loads(body)
    except ValueError:
        data = None
    message, param = _error_parts(data)
    message = message or body
    candidates = [(param, message)] if isinstance(param, str) else []
    candidates += _extra_fields(data)
    candidates += [(name, message) for name in _UNSUPPORTED.findall(message)]
    for name, why in candidates:
        if name in sent:
            return name, why
    if _REFUSAL.search(message):
        quoted = [k for k in sent if re.search(rf"['\"`]{re.escape(k)}['\"`]", message)]
        if len(quoted) == 1:
            return quoted[0], message
    return None


class Client:
    """Async client for ``/v1/chat/completions``, ``/v1/completions`` and ``/v1/models``.

    ``max_concurrency`` bounds requests in flight.  429 and 5xx responses and
    dropped connections are retried ``retries`` times, after the server's
    ``Retry-After`` or an exponential backoff starting at ``backoff`` seconds.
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
        backoff: float = 1.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.model = model
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._http = httpx.AsyncClient(headers=headers, timeout=timeout, transport=transport)
        self._limit = asyncio.Semaphore(max_concurrency)
        self.retries = retries
        self.backoff = backoff
        self.requests_sent = 0
        # parameter -> what was done about it and the endpoint's reason, for the report
        self.adaptations: dict[str, str] = {}
        self.tokens_used = {"responses": 0, "prompt": 0, "completion": 0, "reasoning": 0}
        self._renamed: dict[str, str] = {}
        self._dropped: set[str] = set()
        self._reasoning_seen = False

    @property
    def dropped(self) -> frozenset[str]:
        """Parameters the endpoint refused, which are no longer sent."""
        return frozenset(self._dropped)

    @property
    def reasoning(self) -> bool:
        """True once a response showed reasoning: reasoning tokens billed or reasoning text."""
        return self._reasoning_seen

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
        """POST without any checks or adaptation: for probing error handling."""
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

    def _adapt(self, body: Mapping[str, Any]) -> dict[str, Any]:
        return {self._renamed.get(k, k): v for k, v in body.items() if k not in self._dropped}

    def _learn(self, error_body: str, sent: Mapping[str, Any]) -> None:
        found = rejected_parameter(error_body, sent)
        if found is None:
            return
        param, why = found
        why = " ".join(why.split())[:200]
        if param in RENAMES and RENAMES[param] in why:
            self._renamed[param] = RENAMES[param]
            self.adaptations[param] = f'sent as `{RENAMES[param]}`; the endpoint said "{why}"'
        elif param in DROPPABLE:
            self._dropped.add(param)
            self.adaptations[param] = f'not sent; the endpoint said "{why}"'

    async def _request(
        self, path: str, body: dict[str, Any], stream: bool, chat: bool
    ) -> Completion:
        if stream:
            body = {**body, "stream": True}
        delay, failures = self.backoff, 0
        async with self._limit:
            while True:
                sent = self._adapt(body)
                try:
                    if stream:
                        out = await self._stream(path, sent, chat)
                    else:
                        out = await self._once(path, sent, chat)
                except APIError as exc:
                    if exc.status in (400, 422):
                        # Retry only if this error (or a concurrent one) taught the
                        # client something that changes the request; each parameter
                        # can be learned once, so this ends.
                        self._learn(exc.body, sent)
                        if self._adapt(body) != sent:
                            continue
                        raise
                    if (exc.status != 429 and exc.status < 500) or failures >= self.retries:
                        raise
                    wait = exc.retry_after if exc.retry_after is not None else delay
                except TRANSIENT:
                    if failures >= self.retries:
                        raise
                    wait = delay
                else:
                    self._record(out)
                    return out
                failures += 1
                delay *= 2
                await asyncio.sleep(min(wait, MAX_RETRY_WAIT))

    def _record(self, out: Completion) -> None:
        used = self.tokens_used
        used["responses"] += 1
        used["prompt"] += out.prompt_tokens or 0
        used["completion"] += out.completion_tokens or 0
        used["reasoning"] += out.reasoning_tokens or 0
        if out.reasoning or (out.reasoning_tokens or 0) > 0:
            self._reasoning_seen = True

    async def _once(self, path: str, body: dict[str, Any], chat: bool) -> Completion:
        self.requests_sent += 1
        start = time.perf_counter()
        response = await self._http.post(self._url(path), json=body)
        latency = time.perf_counter() - start
        if response.status_code != 200:
            raise APIError(response.status_code, response.text, retry_after(response.headers))
        payload = response.json()
        _raise_embedded_error(payload)
        choices = payload.get("choices") or []
        first = choices[0] if choices else {}
        message = first.get("message") or {}
        text = message.get("content") if chat else first.get("text")
        prompt, completion, cached, reasoning_tokens = _usage(payload)
        return Completion(
            text=text or "",
            finish_reason=first.get("finish_reason"),
            prompt_tokens=prompt,
            completion_tokens=completion,
            cached_tokens=cached,
            reasoning_tokens=reasoning_tokens,
            reasoning=_reasoning(message) if chat else "",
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
        thoughts: list[str] = []
        finish: str | None = None
        usage_payload: dict[str, Any] | None = None
        async with self._http.stream("POST", self._url(path), json=body) as response:
            if response.status_code != 200:
                text = (await response.aread()).decode(errors="replace")
                raise APIError(response.status_code, text, retry_after(response.headers))
            async for line in response.aiter_lines():
                if not line.startswith("data:"):
                    continue  # comments (": keep-alive"), event names, blank lines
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
                if not isinstance(payload, dict):
                    continue
                _raise_embedded_error(payload)
                if payload.get("usage"):
                    usage_payload = payload
                for choice in payload.get("choices") or []:
                    if choice.get("index", 0) != 0:
                        continue
                    delta = choice.get("delta") or {}
                    piece = delta.get("content") if chat else choice.get("text")
                    if piece:
                        times.append(now)
                        texts.append(piece)
                    if chat and (thought := _reasoning(delta)):
                        thoughts.append(thought)
                    finish = choice.get("finish_reason") or finish
        prompt, completion, cached, reasoning_tokens = _usage(usage_payload)
        return Completion(
            text="".join(texts),
            finish_reason=finish,
            prompt_tokens=prompt,
            completion_tokens=completion,
            cached_tokens=cached,
            reasoning_tokens=reasoning_tokens,
            reasoning="".join(thoughts),
            latency=time.perf_counter() - start,
            ttft=times[0] if times else None,
            chunk_times=times,
            chunk_texts=texts,
            events=events,
        )


def _raise_embedded_error(payload: Any) -> None:
    """Some gateways report a failure inside a 200 response or mid-stream."""
    if not isinstance(payload, dict) or payload.get("choices"):
        return
    error = payload.get("error")
    if not isinstance(error, dict):
        return
    code = error.get("code")
    status = code if isinstance(code, int) and 400 <= code < 600 else 502
    raise APIError(status, json.dumps(payload, ensure_ascii=False))
