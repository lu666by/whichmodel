"""A small client for LLM endpoints that keeps what auditing needs.

Unlike the official SDKs it records the raw response, every streamed event
with its arrival time, and the HTTP status of failures, and it speaks all
three API formats (see ``wire``) in the same words.

It also copes with the ways real endpoints differ from the reference,
without hiding them.  A parameter the endpoint rejects -- ``max_tokens`` and
any temperature but the default on a reasoning model, ``seed`` on an API
that validates strictly -- is renamed or dropped the first time an error
asks for it, every later request is sent the same way, and the change is
listed in ``Client.adaptations`` so that the report can say what could not
be tested.  Rate limits are waited out for as long as the server's
``Retry-After`` asks, and timeouts and dropped connections are retried.
"""

from __future__ import annotations

import asyncio
import contextlib
import email.utils
import html
import ipaddress
import json
import re
import ssl
import time
from collections.abc import Callable, Coroutine, Iterator, Mapping, Sequence
from functools import cache
from typing import Any, TypeVar

import httpx

from .language import say
from .wire import WIRES, Completion, Stream, Text, Wire, embedded_error

T = TypeVar("T")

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
        "store",  # not asked for by anybody: the Responses adapter sends it
    }
)
ROOM_TO_THINK = 1024  # the token limit for models that refuse a limit of one
ROOMY = 4096  # for an answer with reasoning before it; one that is done ends long before
TRANSIENT = (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError)


# GPT-5 answers with this 400, not with an empty completion, when reasoning uses up the limit.
_OUT_OF_BUDGET = re.compile(r"could not finish the message|output limit was reached", re.IGNORECASE)


def one_line(text: str) -> str:
    """Text from an endpoint without what could hide or rewrite the lines of a terminal.

    That is control characters, which move the cursor, and those that change the direction of
    writing.  All white space becomes single spaces.
    """
    kept = (c if c.isprintable() else " " if c.isspace() else "" for c in text)
    return " ".join("".join(kept).split())


def clean_key(key: str) -> str:
    """An API key without the space or line break that copying leaves around it.

    The error about one that no header can carry must not quote it, as httpx's would.
    """
    key = key.strip()
    if not re.fullmatch(r"[!-~]*", key):
        raise ValueError("an API key has only letters, digits and signs, and no spaces")
    return key


class APIError(Exception):
    def __init__(
        self,
        status: int,
        body: str,
        retry_after: float | None = None,
        should_retry: bool | None = None,
        moved_to: str | None = None,
    ) -> None:
        super().__init__(status, body)
        self.status = status
        self.body = body
        # From the response headers: seconds to wait, whether trying again can help at all, and
        # the address that a redirect names.
        self.retry_after = retry_after
        self.should_retry = should_retry
        self.moved_to = moved_to

    @classmethod
    def of(cls, response: httpx.Response, body: str) -> APIError:
        """The error that a response is, with what its headers say about trying again."""
        told = {"true": True, "false": False}.get(response.headers.get("x-should-retry", ""))
        # It is not followed: the key would go to a place that the user has not named.
        moved_to = str(response.next_request.url) if response.next_request else None
        return cls(response.status_code, body, retry_after(response.headers), told, moved_to)

    def __str__(self) -> str:
        return f"HTTP {self.status}: {self.reason}"

    @property
    def reason(self) -> str:
        """The error on one line: its message, or the title if the body is a web page."""
        try:
            message = _error_parts(json.loads(self.body))[0]
        except ValueError:
            title = re.search(r"<title[^>]*>(.*?)</title>", self.body, re.IGNORECASE | re.DOTALL)
            message = html.unescape(title[1]) if title else ""
        said = one_line(message.strip() or self.body)[:300]
        return said or httpx.codes.get_reason_phrase(self.status)

    @property
    def out_of_budget(self) -> bool:
        """The model reasoned until it hit the token limit, and the endpoint calls that an error."""
        return self.status == 400 and bool(_OUT_OF_BUDGET.search(self.body))


def describe(exc: BaseException) -> str:
    """An error on one line, whatever raised it."""
    text = one_line(str(exc))
    if isinstance(exc, APIError):
        return text
    return f"{type(exc).__name__}: {text}" if text else type(exc).__name__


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
_POSITIVE_TEMP = re.compile(
    r"greater than 0|>\s*0(?:\.0+)?\b|strictly positive|must be positive", re.IGNORECASE
)
_PARAM_REFUSAL_CODES = frozenset(
    {"unsupported_parameter", "unsupported_value", "unknown_parameter"}
)


def _error_parts(data: Any) -> tuple[str, Any]:
    """``(message, param)`` from an error body in the OpenAI, vLLM or Gemini shape."""
    if isinstance(data, list) and data:  # Gemini wraps the error object in a list
        data = data[0]
    if not isinstance(data, dict):
        return "", None
    if isinstance(data.get("error"), str):  # Ollama and many small servers
        return data["error"], None
    err = data["error"] if isinstance(data.get("error"), dict) else data
    message = err.get("message", err.get("detail", ""))
    if not isinstance(message, str):
        message = json.dumps(message, ensure_ascii=False)
    return message, err.get("param")


def _message(body: str) -> str:
    """What an error body says, whatever its shape."""
    try:
        return _error_parts(json.loads(body))[0] or body
    except ValueError:
        return body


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


def _zero_temp_errors(data: Any) -> list[str]:
    found, stack = [], [data]
    while stack:
        item = stack.pop()
        if isinstance(item, dict):
            loc = item.get("loc")
            if (
                item.get("type") in ("greater_than", "value_error.number.not_gt")
                and isinstance(loc, list)
                and loc
                and loc[-1] == "temperature"
            ):
                found.append(str(item.get("msg", "temperature must be greater than 0")))
            stack.extend(item.values())
        elif isinstance(item, list):
            stack.extend(item)
    return found


def rejects_zero_temperature(body: str, sent: Mapping[str, Any]) -> str | None:
    """Reason text when an error rejects ``temperature=0`` because it must be > 0."""
    temp = sent.get("temperature")
    if isinstance(temp, bool) or temp != 0:
        return None
    try:
        data = json.loads(body)
    except ValueError:
        data = None
    message, param = _error_parts(data)
    message = message or body
    pydantic = _zero_temp_errors(data)
    if pydantic:
        return pydantic[0]
    names_temp = param == "temperature" or bool(
        re.search(r"(?<![A-Za-z0-9_])temperature(?![A-Za-z0-9_])", message, re.IGNORECASE)
    )
    if names_temp and _POSITIVE_TEMP.search(message):
        return message
    return None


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
    err_obj = data[0] if isinstance(data, list) and data else data
    if isinstance(err_obj, dict) and isinstance(err_obj.get("error"), dict):
        err_obj = err_obj["error"]
    code = err_obj.get("code") if isinstance(err_obj, dict) else None
    candidates = []
    if isinstance(param, str) and (
        code in _PARAM_REFUSAL_CODES
        or _UNSUPPORTED.search(message)
        or _REFUSAL.search(message)
        or "only the default" in message.lower()
    ):
        candidates.append((param, message))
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


@cache
def _tls() -> ssl.SSLContext:
    """One context for all clients: reading the CA certificates can take most of a second."""
    return httpx.create_ssl_context()


def public(url: str) -> str:
    """An address for reports: without a user name, password or query, which may be secret."""
    return str(httpx.URL(url).copy_with(username=None, password=None, query=None, fragment=None))


def is_loopback(url: str) -> bool:
    """True for a server on this machine."""
    host = httpx.URL(url).host
    if host == "localhost" or host.endswith(".localhost"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


class Client:
    """Async client for one model at one endpoint, in the API format ``api``.

    ``max_concurrency`` bounds requests in flight.  429, 408, 409 and 5xx
    responses, timeouts and dropped connections are retried ``retries`` times,
    after the server's ``Retry-After`` or an exponential backoff starting at
    ``backoff`` seconds.  ``extra`` is added to the body of every request.
    """

    def __init__(
        self,
        base_url: str,
        model: str,
        api_key: str | None = None,
        *,
        api: str = "openai",
        extra: Mapping[str, Any] | None = None,
        timeout: float = 120.0,
        max_concurrency: int = 8,
        retries: int = 3,
        backoff: float = 1.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        if max_concurrency < 1:  # would wait forever
            raise ValueError("max_concurrency must be at least 1")
        self.wire = WIRES[api]
        self.base_url = base_url.rstrip("/")
        self._root = self.wire.root(base_url)
        self.model = model
        self.extra = dict(extra or {})
        self._key = clean_key(api_key or "")
        self._headers = self.wire.headers(self._key)
        self._refused: APIError | None = None  # what the endpoint said to the key in x-api-key
        self._http = httpx.AsyncClient(
            timeout=httpx.Timeout(timeout, connect=min(timeout, 10.0)),
            transport=transport,
            verify=_tls() if transport is None else True,
            # The semaphore below is the limit.  httpx's own would queue requests beyond 100 and
            # reconnect all but 20 of them every time, and both would end up in the latency.
            limits=httpx.Limits(max_connections=None, max_keepalive_connections=None),
            trust_env=not is_loopback(self.base_url),  # HTTP_PROXY is not meant for this machine
        )
        self._limit = asyncio.Semaphore(max_concurrency)
        self.retries = retries
        self.backoff = backoff
        self.requests_sent = 0
        self.retried = 0  # requests sent again after a rate limit, server error or lost connection
        # parameter -> what was done about it and the endpoint's reason, for the report
        self.adaptations: dict[str, str] = {}
        self.tokens_used = {"responses": 0, "prompt": 0, "completion": 0, "reasoning": 0}
        self._renamed: dict[str, str] = {}
        self._dropped: set[str] = set()
        self._no_zero_temperature = False
        self._reasoning_seen = False
        self._shortest = 1  # the smallest token limit that the endpoint accepts

    @property
    def dropped(self) -> frozenset[str]:
        """Parameters the endpoint refused, which are no longer sent."""
        return frozenset(self._dropped)

    @property
    def no_greedy(self) -> bool:
        """True when the endpoint refuses ``temperature=0`` or any non-default temperature."""
        return "temperature" in self._dropped or self._no_zero_temperature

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

    @contextlib.contextmanager
    def concurrency(self, limit: int) -> Iterator[None]:
        """Allow ``limit`` requests in flight, whatever ``max_concurrency`` says, for a while."""
        usual, self._limit = self._limit, asyncio.Semaphore(limit)
        try:
            yield
        finally:
            self._limit = usual

    def _url(self, path: str) -> str:
        return f"{self._root}/{path.lstrip('/')}"

    async def models(self) -> list[str]:
        response = await self._http.get(self._url("models"), headers=self._headers)
        if response.status_code != 200:
            raise APIError(response.status_code, response.text)
        return [m.get("id") for m in response.json().get("data", [])]

    async def post_raw(self, body: Any) -> httpx.Response:
        """POST without any checks or adaptation: for probing error handling."""
        content = body if isinstance(body, (bytes, str)) else json.dumps(body)
        async with self._limit:
            self.requests_sent += 1
            return await self._http.post(
                self._url(self.wire.path),
                content=content,
                headers={**self._headers, "Content-Type": "application/json"},
            )

    async def chat(
        self, messages: Sequence[dict[str, Any]], *, stream: bool = False, **params: Any
    ) -> Completion:
        return await self._complete(self.wire, self.wire.body(self.model, messages, params), stream)

    async def complete(self, prompt: str, *, stream: bool = False, **params: Any) -> Completion:
        """A text completion, from ``/v1/completions``."""
        return await self._complete(
            Text(), {"model": self.model, "prompt": prompt, **params}, stream
        )

    async def bill(self, messages: Sequence[dict[str, Any]]) -> Completion:
        """A request of which only the bill matters, with the shortest answer the model can give."""
        tried = self._shortest
        try:
            return await self.chat(messages, max_tokens=tried, temperature=0)
        except APIError as exc:
            # GPT-5 answers 400 when it can't finish thinking within the limit, and gateways
            # to the Responses API want a limit of at least 16.
            if tried != 1 or exc.status not in (400, 422) or "token" not in exc.body:
                raise
        self._shortest = ROOM_TO_THINK
        return await self.chat(messages, max_tokens=self._shortest, temperature=0)

    async def count_tokens(self, messages: Sequence[dict[str, Any]]) -> int:
        """Anthropic's free ``count_tokens``: how long the endpoint says a prompt is."""
        body = self.wire.body(self.model, messages, {})
        del body["max_tokens"]  # not a field of this request

        async def send(sent: dict[str, Any], headers: dict[str, str]) -> int:
            payload, _ = await self._post(f"{self.wire.path}/count_tokens", sent, headers)
            count = payload.get("input_tokens")
            if not isinstance(count, int):
                raise ValueError(say("count_tokens returned no input_tokens"))
            return count

        return await self._request(body, send)

    async def _complete(self, wire: Wire, body: dict[str, Any], stream: bool) -> Completion:
        if stream:
            body = {**body, "stream": True}

        async def send(sent: dict[str, Any], headers: dict[str, str]) -> Completion:
            return await (self._stream if stream else self._once)(wire, sent, headers)

        out = await self._request(body, send)
        used = self.tokens_used
        used["responses"] += 1
        used["prompt"] += out.prompt_tokens or 0
        used["completion"] += out.completion_tokens or 0
        used["reasoning"] += out.reasoning_tokens or 0
        self._reasoning_seen |= out.reasoned
        return out

    def _adapt(self, body: Mapping[str, Any]) -> dict[str, Any]:
        temp = body.get("temperature")
        drop_zero_temp = self._no_zero_temperature and not isinstance(temp, bool) and temp == 0
        return {
            self._renamed.get(k, k): v
            for k, v in body.items()
            if k not in self._dropped and not (drop_zero_temp and k == "temperature")
        } | self.extra

    def _learn(self, error_body: str, sent: Mapping[str, Any]) -> None:
        sent = {k: v for k, v in sent.items() if k not in self.extra}  # those are not ours to drop
        zero_temp = rejects_zero_temperature(error_body, sent)
        if zero_temp is not None:
            why = one_line(zero_temp)[:200]
            self._no_zero_temperature = True
            self.adaptations["temperature=0"] = say(
                'omitted for temperature=0 requests; the endpoint said "{why}"', why=why
            )
            return
        found = rejected_parameter(error_body, sent)
        if found is None and self.wire.name == "anthropic" and "temperature" in sent:
            # Newer Claude models take no temperature but 1, whatever words they refuse it in.
            message = _message(error_body)
            found = ("temperature", message) if re.search(r"\btemperature\b", message) else None
        if found is None:
            return
        param, message = found
        why = one_line(message)[:200]
        if param in RENAMES and RENAMES[param] in message:
            self._renamed[param] = RENAMES[param]
            self.adaptations[param] = say(
                'sent as `{name}`; the endpoint said "{why}"', name=RENAMES[param], why=why
            )
        elif param in DROPPABLE:
            self._dropped.add(param)
            self.adaptations[param] = say('not sent; the endpoint said "{why}"', why=why)

    def _other_key(self, error: APIError, used: dict[str, str]) -> bool:
        """After a 401 or 403: is there another way to send the key that is worth a try?

        The Claude API reads it from ``x-api-key``; relays for Claude Code often want
        ``Authorization: Bearer``.
        """
        if self._headers is not used:  # another request has found out in the meantime
            return True
        if "x-api-key" not in used:
            return False
        self._refused = error
        self._headers = {k: v for k, v in used.items() if k != "x-api-key"} | {
            "Authorization": f"Bearer {self._key}"
        }
        return True

    async def _request(
        self,
        body: dict[str, Any],
        send: Callable[[dict[str, Any], dict[str, str]], Coroutine[Any, Any, T]],
    ) -> T:
        delay, failures = self.backoff, 0
        async with self._limit:
            while True:
                sent, headers = self._adapt(body), self._headers
                try:
                    out = await _stoppable(send(sent, headers))
                except APIError as exc:
                    if self._key:  # an endpoint may repeat it, and the error ends up in a report
                        exc.body = exc.body.replace(self._key, "***")
                    if exc.out_of_budget:
                        self._reasoning_seen = True
                        raise
                    if exc.status in (400, 422):
                        # Retry only if this error (or a concurrent one) taught the
                        # client something that changes the request; each parameter
                        # can be learned once, so this ends.
                        self._learn(exc.body, sent)
                        if self._adapt(body) != sent:
                            continue
                        raise
                    if exc.status in (401, 403):
                        if self._other_key(exc, headers):
                            continue
                        raise self._refused or exc from None
                    again = exc.status in (408, 409, 429) or exc.status >= 500
                    if exc.should_retry is not None:
                        again = exc.should_retry
                    if not again or failures >= self.retries:
                        raise
                    wait = exc.retry_after if exc.retry_after is not None else delay
                except TRANSIENT:
                    if failures >= self.retries:
                        raise
                    wait = delay
                else:
                    if self._refused and headers is self._headers:
                        self.adaptations["x-api-key"] = say(
                            'the key is sent as `Authorization: Bearer`; the endpoint said "{why}"',
                            why=self._refused.reason[:200],
                        )
                    return out
                failures += 1
                self.retried += 1
                delay *= 2
                await asyncio.sleep(min(wait, MAX_RETRY_WAIT))

    async def _post(
        self, path: str, body: dict[str, Any], headers: dict[str, str]
    ) -> tuple[dict[str, Any], float]:
        """``(payload, seconds)`` of a successful request."""
        self.requests_sent += 1
        start = time.perf_counter()
        response = await self._http.post(self._url(path), json=body, headers=headers)
        latency = time.perf_counter() - start
        if response.status_code != 200:
            raise APIError.of(response, response.text)
        try:
            payload = response.json()
        except ValueError:
            payload = None
        if not isinstance(payload, dict):  # a web page, usually: this is not the API's address
            raise APIError(response.status_code, response.text)
        _raise_embedded_error(payload)
        return payload, latency

    async def _once(self, wire: Wire, body: dict[str, Any], headers: dict[str, str]) -> Completion:
        payload, latency = await self._post(wire.path, body, headers)
        out = wire.read(payload)
        out.latency = latency
        return out

    async def _stream(
        self, wire: Wire, body: dict[str, Any], headers: dict[str, str]
    ) -> Completion:
        self.requests_sent += 1
        start = time.perf_counter()
        events: list[Any] = []
        times: list[float] = []
        state = Stream()
        async with self._http.stream(
            "POST", self._url(wire.path), json=body, headers=headers
        ) as response:
            if response.status_code != 200:
                text = (await response.aread()).decode(errors="replace")
                raise APIError.of(response, text)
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
                if piece := wire.feed(state, payload):
                    times.append(now)
                    state.texts.append(piece)
        out = wire.finish(state)
        out.latency = time.perf_counter() - start
        out.ttft = times[0] if times else None
        out.chunk_times, out.chunk_texts, out.events = times, state.texts, events
        return out


async def _stoppable(request: Coroutine[Any, Any, T]) -> T:
    """The result of a request that really ends when it is cancelled.

    With anyio before 4.14, one that is cancelled together with others can go on waiting for a lock
    that nobody holds (https://github.com/agronholm/anyio/pull/1145).  Cancelled again, it ends.
    """
    task = asyncio.ensure_future(request)
    try:
        await asyncio.wait([task])
        return task.result()
    finally:
        while not task.done():
            task.cancel()
            await asyncio.wait([task], timeout=1)
        if not task.cancelled():
            task.exception()  # else asyncio complains that nobody looked at it


def _raise_embedded_error(payload: Any) -> None:
    """Some gateways report a failure inside a 200 response or mid-stream."""
    found = embedded_error(payload)
    if found:
        raise APIError(*found)
