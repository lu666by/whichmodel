"""Does the endpoint follow the OpenAI API contract, and bill honestly?

Every check sends a few small requests and returns PASS, WARN, FAIL or INFO
with the evidence it saw.  WARN marks behaviour that is allowed but worth
knowing (for example: temperature 0 is not deterministic); FAIL marks a
broken contract (``max_tokens`` exceeded, usage that doesn't add up, a
stream without ``[DONE]``, completion tokens billed above what the text
contains).

Real endpoints differ in ways that are not violations.  A reasoning model
spends part of every token budget thinking before it answers, so checks
that need visible text give it ``REASONING_ALLOWANCE`` more tokens, and the
billing check counts reasoning the endpoint reports or returns.  When the
endpoint refuses a parameter the client stops sending it (see
``Client.adaptations``), and the checks that depend on it say they were
skipped instead of failing.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from typing import Any

from .client import APIError, Client

PASS, WARN, FAIL, INFO, ERROR = "pass", "warn", "fail", "info", "error"

LONG = [
    {
        "role": "user",
        "content": "Write a long story about a lighthouse keeper. Use at least 400 words.",
    }
]
SHORT = [{"role": "user", "content": "Name three colours of the rainbow."}]

# Extra tokens for checks that need visible text from a model that reasons first.
REASONING_ALLOWANCE = 1024
# Tokens a response may spend on markup around returned reasoning (<think> tags).
REASONING_MARKUP = 8
NO_GREEDY = (
    "skipped: the endpoint accepts only its default temperature, so it cannot sample greedily"
)


@dataclass
class CheckResult:
    name: str
    status: str
    detail: str
    evidence: dict[str, Any] = field(default_factory=dict)


Check = Callable[[Client, "Context"], Awaitable[CheckResult]]
CHECKS: list[tuple[str, Check]] = []


@dataclass
class Context:
    counter: Callable[[str], int] | None = None  # the claimed model's tokenizer, if known


def check(name: str) -> Callable[[Check], Check]:
    def register(fn: Check) -> Check:
        CHECKS.append((name, fn))
        return fn

    return register


def result(name: str, status: str, detail: str, **evidence: Any) -> CheckResult:
    return CheckResult(name, status, detail, evidence)


def budget(c: Client, tokens: int) -> int:
    """A token budget for ``tokens`` of visible text, with room to think on reasoning models."""
    return tokens + REASONING_ALLOWANCE if c.reasoning else tokens


@check("max_tokens is honoured")
async def _max_tokens(c: Client, ctx: Context) -> CheckResult:
    name = "max_tokens is honoured"
    out = await c.chat(LONG, max_tokens=8, temperature=0.7)
    ev = {"completion_tokens": out.completion_tokens, "finish_reason": out.finish_reason}
    if out.completion_tokens is not None and out.completion_tokens > 8:
        return result(name, FAIL, f"asked for 8 tokens, billed {out.completion_tokens}", **ev)
    if out.finish_reason != "length":
        return result(
            name, WARN, f"finish_reason is {out.finish_reason!r}, expected 'length'", **ev
        )
    limit = "max_completion_tokens" if "max_tokens" in c.adaptations else "max_tokens"
    return result(name, PASS, f"stops at {limit} with finish_reason 'length'", **ev)


@check("usage is reported and adds up")
async def _usage(c: Client, ctx: Context) -> CheckResult:
    name = "usage is reported and adds up"
    out = await c.chat(SHORT, max_tokens=24, temperature=0)
    usage = (out.raw or {}).get("usage")
    if not usage:
        return result(name, FAIL, "the response has no usage object")
    p, k, t = usage.get("prompt_tokens"), usage.get("completion_tokens"), usage.get("total_tokens")
    if not all(isinstance(v, int) for v in (p, k, t)):
        return result(name, FAIL, "usage fields are missing or not integers", usage=usage)
    r, cached = out.reasoning_tokens, out.cached_tokens
    if p + k != t:
        if isinstance(r, int) and p + k + r == t:
            return result(
                name,
                WARN,
                f"total {t} includes {r} reasoning tokens that completion_tokens {k} leaves out",
                usage=usage,
            )
        return result(name, FAIL, f"prompt {p} + completion {k} != total {t}", usage=usage)
    if p <= 0 or (out.text and k <= 0):
        return result(
            name, FAIL, "zero tokens billed for a non-empty prompt or completion", usage=usage
        )
    if isinstance(r, int) and r > k:
        return result(name, FAIL, f"{r} reasoning tokens out of {k} completion tokens", usage=usage)
    if isinstance(cached, int) and cached > p:
        return result(name, FAIL, f"{cached} cached tokens out of {p} prompt tokens", usage=usage)
    detail = f"prompt {p} + completion {k} = total {t}"
    if r:
        detail += f" ({r} of the completion tokens are reasoning)"
    return result(name, PASS, detail, usage=usage)


@check("streaming follows the SSE protocol")
async def _stream(c: Client, ctx: Context) -> CheckResult:
    name = "streaming follows the SSE protocol"
    out = await c.chat(SHORT, stream=True, max_tokens=budget(c, 24), temperature=0)
    problems = []
    if not out.events or out.events[-1] != "[DONE]":
        problems.append("the stream does not end with [DONE]")
    payloads = [e for e in out.events if isinstance(e, dict)]
    if any(not isinstance(e, dict) for e in out.events[:-1]):
        problems.append("an event is not valid JSON")
    if payloads:
        objects = {p.get("object") for p in payloads}
        if objects - {"chat.completion.chunk"}:
            problems.append(f"unexpected object types {sorted(map(str, objects))}")
        if len({p.get("id") for p in payloads}) > 1:
            problems.append("chunks carry different ids")
        first = (payloads[0].get("choices") or [{}])[0].get("delta") or {}
        if first.get("role") != "assistant":
            problems.append("the first delta does not set role 'assistant'")
    if out.finish_reason is None:
        problems.append("no chunk carries a finish_reason")
    if not out.text and not (c.reasoning and out.finish_reason == "length"):
        problems.append("no content was streamed")
    ev = {"events": len(out.events), "content_chunks": len(out.chunk_texts)}
    if problems:
        return result(name, FAIL, "; ".join(problems), **ev)
    return result(name, PASS, f"{len(out.chunk_texts)} content chunks, then [DONE]", **ev)


@check("stream_options.include_usage")
async def _stream_usage(c: Client, ctx: Context) -> CheckResult:
    name = "stream_options.include_usage"
    try:
        out = await c.chat(
            SHORT, stream=True, max_tokens=16, temperature=0, stream_options={"include_usage": True}
        )
    except APIError as exc:
        return result(name, WARN, f"rejected: HTTP {exc.status}")
    if "stream_options" in c.dropped:
        return result(name, WARN, "the endpoint refuses stream_options: streams carry no usage")
    if out.completion_tokens is None:
        return result(name, WARN, "no usage chunk at the end of the stream")
    return result(name, PASS, f"usage chunk reports {out.completion_tokens} completion tokens")


@check("streamed and non-streamed outputs agree")
async def _stream_equals(c: Client, ctx: Context) -> CheckResult:
    name = "streamed and non-streamed outputs agree"
    if "temperature" in c.dropped:
        return result(name, INFO, NO_GREEDY)
    kw: dict[str, Any] = dict(max_tokens=budget(c, 32), temperature=0, seed=7)
    whole, streamed = await asyncio.gather(c.chat(SHORT, **kw), c.chat(SHORT, stream=True, **kw))
    if "temperature" in c.dropped:
        return result(name, INFO, NO_GREEDY)
    if whole.text == streamed.text:
        return result(name, PASS, "identical text at temperature 0")
    return result(
        name,
        WARN,
        "different text at temperature 0 (non-deterministic serving?)",
        non_streamed=whole.text,
        streamed=streamed.text,
    )


@check("temperature 0 is deterministic")
async def _greedy(c: Client, ctx: Context) -> CheckResult:
    name = "temperature 0 is deterministic"
    if "temperature" in c.dropped:
        return result(name, INFO, NO_GREEDY)
    kw: dict[str, Any] = dict(max_tokens=budget(c, 32), temperature=0)
    outs = await asyncio.gather(*(c.chat(SHORT, **kw) for _ in range(3)))
    if "temperature" in c.dropped:
        return result(name, INFO, NO_GREEDY)
    texts = {o.text for o in outs}
    if len(texts) == 1:
        return result(name, PASS, "three identical completions")
    return result(
        name,
        WARN,
        f"{len(texts)} different completions out of 3 (batch-dependent numerics are common)",
        texts=sorted(texts),
    )


@check("seed makes sampling reproducible")
async def _seed(c: Client, ctx: Context) -> CheckResult:
    name = "seed makes sampling reproducible"
    unsupported = "seed is not supported: the endpoint refuses it"
    if "seed" in c.dropped:
        return result(name, INFO, unsupported)
    kw: dict[str, Any] = dict(max_tokens=budget(c, 32), temperature=1.0, seed=1234)
    try:
        a, b = await asyncio.gather(c.chat(LONG, **kw), c.chat(LONG, **kw))
    except APIError as exc:
        return result(name, INFO, f"seed rejected: HTTP {exc.status}")
    if "seed" in c.dropped:
        return result(name, INFO, unsupported)
    if not (a.text or b.text):
        return result(name, INFO, "no visible text within the token budget to compare")
    if a.text == b.text:
        return result(name, PASS, "same seed, same completion")
    return result(name, INFO, "seed is accepted but not honoured")


@check("stop sequences are honoured")
async def _stop(c: Client, ctx: Context) -> CheckResult:
    name = "stop sequences are honoured"
    tokens = budget(c, 48)
    # With greedy decoding the stop sequence is taken from the middle of the
    # completion; text sampled at the default temperature can't be predicted,
    # but an English story without an "e" is very unlikely.
    stop = "e"
    if "temperature" not in c.dropped:
        base = await c.chat(LONG, max_tokens=tokens, temperature=0)
        if "temperature" not in c.dropped:
            if len(base.text) < 30:
                return result(name, INFO, "completion too short to pick a stop sequence")
            stop = base.text[20:24]
    try:
        out = await c.chat(LONG, max_tokens=tokens, temperature=0, stop=[stop])
    except APIError as exc:
        if exc.status in (400, 422):
            return result(name, INFO, f"the endpoint refuses stop sequences (HTTP {exc.status})")
        raise
    ev = {"stop": stop, "text": out.text, "finish_reason": out.finish_reason}
    if not out.text and out.finish_reason == "length":
        return result(name, INFO, "no visible text within the token budget", **ev)
    if stop in out.text:
        return result(name, FAIL, f"output contains the stop sequence {stop!r}", **ev)
    if out.finish_reason != "stop":
        return result(name, WARN, f"finish_reason is {out.finish_reason!r}, expected 'stop'", **ev)
    return result(name, PASS, f"stops before {stop!r}", **ev)


@check("n returns n choices")
async def _n(c: Client, ctx: Context) -> CheckResult:
    name = "n returns n choices"
    try:
        out = await c.chat(SHORT, max_tokens=8, temperature=1.0, n=2)
    except APIError as exc:
        return result(name, INFO, f"n > 1 is not supported (HTTP {exc.status})")
    indices = sorted(ch.get("index", -1) for ch in out.choices)
    if indices != [0, 1]:
        return result(name, FAIL, f"asked for 2 choices, got indices {indices}")
    return result(name, PASS, "two choices with indices 0 and 1")


@check("errors use the OpenAI format")
async def _errors(c: Client, ctx: Context) -> CheckResult:
    name = "errors use the OpenAI format"
    cases = {
        "malformed JSON": b"{not json",
        "negative max_tokens": {"model": c.model, "messages": SHORT, "max_tokens": -5},
        "missing messages": {"model": c.model},
    }
    bad = {}
    for label, body in cases.items():
        response = await c.post_raw("chat/completions", body)
        try:
            payload = response.json()
        except ValueError:
            payload = None
        has_error = isinstance(payload, dict) and isinstance(payload.get("error"), dict)
        if not 400 <= response.status_code < 500 or not has_error:
            bad[label] = response.status_code
    if bad:
        return result(
            name,
            WARN,
            "some invalid requests were not answered with a 4xx {'error': {...}} body",
            cases=bad,
        )
    return result(name, PASS, "invalid requests get 4xx with an error object")


@check("completion tokens are billed honestly")
async def _billing(c: Client, ctx: Context) -> CheckResult:
    """Billed completion tokens against what the responses account for.

    The visible text is counted with the claimed tokenizer.  Reasoning is
    accounted for by ``completion_tokens_details.reasoning_tokens`` when the
    endpoint reports it, and otherwise by counting the reasoning text it
    returns.  A few extra tokens are normal: re-tokenizing sampled text does
    not always give back the tokens the model generated, and a final
    end-of-sequence token is billed but never shown.  A markup is not: the
    check fails when the bill exceeds the account by more than 10% plus two
    tokens per response.  Reasoning that is billed but neither reported nor
    returned cannot be told apart from a markup, and fails too.
    """
    name = "completion tokens are billed honestly"
    if ctx.counter is None:
        return result(
            name, INFO, "skipped: no tokenizer for the claimed model (pass --claimed-tokenizer)"
        )
    count = ctx.counter
    tokens = budget(c, 64)
    outs = await asyncio.gather(
        *(c.chat(LONG, max_tokens=tokens, temperature=0.7) for _ in range(4))
    )
    rows = [o for o in outs if o.completion_tokens]
    if not rows:
        return result(name, WARN, "no usage reported")
    billed = sum(o.completion_tokens or 0 for o in rows)
    visible = sum(count(o.text) for o in rows)
    reported = sum(o.reasoning_tokens or 0 for o in rows)
    returned = [o for o in rows if o.reasoning and not o.reasoning_tokens]
    returned_tokens = sum(count(o.reasoning) for o in returned)
    accounted = visible + reported + returned_tokens
    slack = 2 * len(rows) + REASONING_MARKUP * len(returned)
    ratio = billed / max(1, accounted)
    ev = {
        "billed": billed,
        "visible": visible,
        "reasoning_reported": reported,
        "reasoning_returned": returned_tokens,
        "responses": len(rows),
        "ratio": round(ratio, 3),
    }
    if visible == 0 and (reported or returned_tokens):
        return result(
            name, INFO, "every token went to reasoning; no visible text to check the bill", **ev
        )
    parts = [f"the visible text counts {visible}"]
    if reported:
        parts.append(f"the endpoint reports {reported} reasoning tokens")
    if returned_tokens:
        parts.append(f"the returned reasoning counts {returned_tokens}")
    account = " and ".join(parts)
    if billed > 1.1 * accounted + slack:
        detail = f"billed {billed} completion tokens, but {account} ({ratio:.2f}x)"
        if not (reported or returned_tokens):
            detail += (
                "; nothing in the responses accounts for the rest (no reasoning text, "
                "no completion_tokens_details.reasoning_tokens)"
            )
        return result(name, FAIL, detail, **ev)
    return result(name, PASS, f"billed {billed}; {account}", **ev)


async def run_checks(client: Client, context: Context | None = None) -> list[CheckResult]:
    context = context or Context()
    # One request first teaches the client which parameters the endpoint
    # refuses and whether the model reasons, so the checks start out informed
    # instead of thirty requests failing at once.  Its errors are left to the
    # checks to report.
    with contextlib.suppress(Exception):
        await client.chat(SHORT, max_tokens=16, temperature=0)

    async def safe(name: str, fn: Check) -> CheckResult:
        try:
            return await fn(client, context)
        except APIError as exc:
            return CheckResult(name, ERROR, f"HTTP {exc.status}: {exc.body[:200]}")
        except Exception as exc:
            return CheckResult(name, ERROR, f"{type(exc).__name__}: {exc}")

    return list(await asyncio.gather(*(safe(n, f) for n, f in CHECKS)))
