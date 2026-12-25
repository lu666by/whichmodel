"""Does the endpoint keep to the API it speaks, and does it bill honestly?

Every check sends a few small requests and returns PASS, WARN, FAIL or INFO with the evidence it
saw.  FAIL marks a broken promise: a token limit that is not kept, usage that doesn't add up, a
stream that ends too early, completion tokens billed above what the text contains.  WARN marks
what is allowed but worth knowing, INFO what could not be tested or says nothing about honesty.

Real endpoints differ in ways that are not violations.  A reasoning model spends part of every
token budget thinking before it answers, so checks that need visible text give it
``REASONING_ALLOWANCE`` more tokens, and the billing check counts reasoning that the endpoint
reports or returns.  When the endpoint refuses a parameter the client stops sending it (see
``Client.adaptations``), and the checks that depend on it say they were skipped instead of failing.
"""

from __future__ import annotations

import asyncio
import contextlib
import copy
import json
import re
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field
from typing import Any

from .client import APIError, Client, describe
from .fingerprint import BASE, SEPARATOR
from .language import say
from .wire import Call, Completion

PASS, WARN, FAIL, INFO, ERROR = "pass", "warn", "fail", "info", "error"
CHAT, CLAUDE, RESPONSES = "openai", "anthropic", "responses"


def _user(text: str) -> list[dict[str, Any]]:
    return [{"role": "user", "content": text}]


LONG = _user("Write a long story about a lighthouse keeper. Use at least 400 words.")
SHORT = _user("Name three colours of the rainbow.")
PUZZLE = _user("How often does the letter e occur in 'the sleepless beekeeper'? Think it through.")
WEATHER = _user("How warm is it at the weather station K7 right now? Use the tool to find out.")

TOOL = "read_station"
TOOL_ABOUT = "Reads the current temperature at a weather station."
TOOL_PARAMETERS = {
    "type": "object",
    "properties": {"station": {"type": "string", "description": "The station's name, like B2"}},
    "required": ["station"],
    "additionalProperties": False,
}
TOOL_RESULT = "31.7 degrees Celsius"

# What makes no other model of a name: a date (gpt-4o-2024-08-06, grok-4-0709), a revision
# (gemini-2.0-flash-001), or a word that stands for one.  Anything else does, as in gpt-4o-mini.
DATE = re.compile(r"-(\d{4}-\d\d-\d\d|\d\d-\d{4}|\d\d-\d\d|\d{3,8}|latest|free)$")
LIMIT = 16  # tokens; the Responses API takes no less
# Extra tokens for checks that need visible text from a model that reasons first.
REASONING_ALLOWANCE = 1024
# Tokens a response may spend on markup around returned reasoning (<think> tags).
REASONING_MARKUP = 8


@dataclass
class CheckResult:
    name: str
    status: str
    detail: str
    evidence: dict[str, Any] = field(default_factory=dict)


Result = tuple[str, str, dict[str, Any]]  # what a check returns: status, detail, evidence
Check = Callable[[Client], Awaitable[Result]]
CHECKS: list[tuple[str, tuple[str, ...], Check]] = []


def check(name: str, *apis: str) -> Callable[[Check], Check]:
    """Register a check, for all API formats unless some are named."""

    def register(fn: Check) -> Check:
        CHECKS.append((name, apis or (CHAT, CLAUDE, RESPONSES), fn))
        return fn

    return register


def result(status: str, detail: str, **evidence: Any) -> Result:
    return status, detail, evidence


def budget(c: Client, tokens: int) -> int:
    """A token budget for ``tokens`` of visible text, with room to think on reasoning models."""
    return tokens + REASONING_ALLOWANCE if c.reasoning else tokens


def _no_greedy(c: Client) -> Result:
    if "temperature" in c.dropped:
        why = say(
            "skipped: the endpoint accepts only its default temperature, so it cannot sample "
            "greedily"
        )
    else:
        why = say("skipped: the endpoint rejects temperature 0, so it cannot sample greedily")
    return result(INFO, why)


def _odd_reason(out: Completion, expected: str, **evidence: Any) -> Result:
    text = say(
        "the reason for stopping is {reason!r}, expected {expected!r}",
        reason=out.finish_reason,
        expected=expected,
    )
    return result(WARN, text, **evidence)


def _refused(exc: APIError) -> bool:
    return exc.status in (400, 422)


# -- limits, usage and names ---------------------------------------------------------


@check("the token limit is honoured")
async def _max_tokens(c: Client) -> Result:
    try:
        out = await c.chat(LONG, max_tokens=LIMIT, temperature=1.0)
    except APIError as exc:
        if exc.out_of_budget:
            return result(PASS, say("HTTP 400 when reasoning uses up the limit, as GPT-5 does"))
        raise
    ev = {"completion_tokens": out.completion_tokens, "finish_reason": out.finish_reason}
    if out.completion_tokens is not None and out.completion_tokens > LIMIT:
        text = say("asked for {n} tokens, billed {billed}", n=LIMIT, billed=out.completion_tokens)
        return result(FAIL, text, **ev)
    if not out.cut_off:
        return _odd_reason(out, c.wire.cut_offs[0], **ev)
    text = say("stops at {n} tokens with the reason {reason!r}", n=LIMIT, reason=out.finish_reason)
    return result(PASS, text, **ev)


@check("usage is reported and adds up")
async def _usage(c: Client) -> Result:
    out = await c.chat(SHORT, max_tokens=budget(c, 24), temperature=0)
    usage = (out.raw or {}).get("usage")
    if not usage:
        return result(FAIL, say("the response has no usage object"))
    p, k, t = out.prompt_tokens, out.completion_tokens, usage.get("total_tokens")
    counted = isinstance(p, int) and isinstance(k, int)
    if not counted or not (isinstance(t, int) or c.wire.name == CLAUDE):  # Claude has no total
        return result(FAIL, say("usage fields are missing or not integers"), usage=usage)
    assert p is not None and k is not None
    r, cached = out.reasoning_tokens, out.cached_tokens
    counts = {"p": p, "k": k, "t": t, "r": r, "cached": cached}
    if t is not None and p + k != t:
        if isinstance(r, int) and p + k + r == t:
            text = say(
                "total {t} includes {r} reasoning tokens that completion_tokens {k} leaves out",
                **counts,
            )
            return result(WARN, text, usage=usage)
        return result(FAIL, say("prompt {p} + completion {k} != total {t}", **counts), usage=usage)
    if p <= 0 or (out.text and k <= 0):
        text = say("zero tokens billed for a prompt or an answer with text")
        return result(FAIL, text, usage=usage)
    if isinstance(r, int) and r > k:
        text = say("{r} reasoning tokens out of {k} completion tokens", **counts)
        return result(FAIL, text, usage=usage)
    if isinstance(cached, int) and cached > p:
        text = say("{cached} cached tokens out of {p} prompt tokens", **counts)
        return result(FAIL, text, usage=usage)
    detail = say("prompt {p} + completion {k}", **counts) + ("" if t is None else f" = {t}")
    if r:
        detail += say(" ({r} of the completion tokens are reasoning)", **counts)
    return result(PASS, detail, usage=usage)


@check("responses name the requested model")
async def _name(c: Client) -> Result:
    name = ((await c.bill(SHORT)).raw or {}).get("model")
    if not isinstance(name, str) or not name:
        return result(INFO, say("the response does not say which model answered"))

    def plain(model: str) -> str:
        return DATE.sub("", re.sub(r"[^a-z0-9]+", "-", model.lower().rpartition("/")[2]))

    if plain(c.model) == plain(name):
        return result(PASS, say("the response is signed {name}", name=name), model=name)
    text = say("asked for {asked}, the response is signed {name}", asked=c.model, name=name)
    return result(WARN, text, model=name)


# -- streams ---------------------------------------------------------------------------


def _chat_stream(out: Completion) -> list[str]:
    problems = []
    if not out.events or out.events[-1] != "[DONE]":
        problems.append(say("the stream does not end with {last}", last="[DONE]"))
    # Events without choices carry other things: the usage, or on Azure, first of all and
    # with an empty id, what the content filter made of the prompt.
    chunks = [e for e in out.events if isinstance(e, dict) and e.get("choices")]
    if chunks:
        objects = {e.get("object") for e in chunks}
        if objects - {"chat.completion.chunk"}:
            types = sorted(map(str, objects))
            problems.append(say("unexpected object types {types}", types=types))
        if len({e.get("id") for e in chunks}) > 1:
            problems.append(say("chunks carry different ids"))
        first = chunks[0]["choices"][0].get("delta") or {}
        if first.get("role") != "assistant":
            problems.append(say("the first delta does not set role 'assistant'"))
    return problems


def _claude_stream(out: Completion) -> list[str]:
    events = [e for e in out.events if isinstance(e, dict) and e.get("type") != "ping"]
    problems = []
    if not events or events[0].get("type") != "message_start":
        problems.append(say("the stream does not begin with {first}", first="message_start"))
    if not events or events[-1].get("type") != "message_stop":
        problems.append(say("the stream does not end with {last}", last="message_stop"))
    opened, closed = set(), set()
    for e in events:
        kind, index = e.get("type"), e.get("index")
        if kind == "content_block_start":
            opened.add(index)
        elif kind == "content_block_stop":
            closed.add(index)
        elif kind == "content_block_delta" and index not in opened - closed:
            problems.append(say("a delta arrives outside of its content block {n}", n=index))
            break
    if opened - closed:
        problems.append(say("a content block is never closed with content_block_stop"))
    return problems


def _responses_stream(out: Completion) -> list[str]:
    events = [e for e in out.events if isinstance(e, dict)]
    problems = []
    if not events or events[0].get("type") != "response.created":
        problems.append(say("the stream does not begin with {first}", first="response.created"))
    last = events[-1] if events else {}
    if last.get("type") not in ("response.completed", "response.incomplete"):
        ends = "response.completed / response.incomplete"
        problems.append(say("the stream does not end with {last}", last=ends))
    numbers = [e.get("sequence_number") for e in events]
    if numbers != sorted(numbers, key=lambda n: n if isinstance(n, int) else -1):
        problems.append(say("the events are not numbered in their order"))
    return problems


@check("streaming follows the protocol")
async def _stream(c: Client) -> Result:
    out = await c.chat(SHORT, stream=True, max_tokens=budget(c, 24), temperature=0)
    inspect = {CHAT: _chat_stream, CLAUDE: _claude_stream, RESPONSES: _responses_stream}
    problems = inspect[c.wire.name](out)
    if any(not isinstance(e, dict) and e != "[DONE]" for e in out.events):
        problems.append(say("an event is not valid JSON"))
    if out.finish_reason is None:
        problems.append(say("the stream does not say why it ended"))
    if not out.text and not out.cut_off:
        problems.append(say("no content was streamed"))
    ev = {"events": len(out.events), "content_chunks": len(out.chunk_texts)}
    if problems:
        return result(FAIL, say("; ").join(problems), **ev)
    return result(PASS, say("{content_chunks} pieces of text in {events} events", **ev), **ev)


@check("stream_options.include_usage", CHAT)
async def _stream_usage(c: Client) -> Result:
    try:
        out = await c.chat(
            SHORT,
            stream=True,
            max_tokens=budget(c, 16),
            temperature=0,
            stream_options={"include_usage": True},
        )
    except APIError as exc:
        return result(WARN, say("rejected: HTTP {status}", status=exc.status))
    if "stream_options" in c.dropped:
        return result(WARN, say("the endpoint refuses stream_options: streams carry no usage"))
    if out.completion_tokens is None:
        return result(WARN, say("no usage chunk at the end of the stream"))
    text = say("usage chunk reports {n} completion tokens", n=out.completion_tokens)
    return result(PASS, text)


@check("streaming changes neither the answer nor the bill")
async def _stream_equals(c: Client) -> Result:
    kw: dict[str, Any] = dict(max_tokens=budget(c, 32), temperature=0, seed=7)
    whole, streamed = await asyncio.gather(
        c.chat(SHORT, **kw),
        c.chat(SHORT, stream=True, stream_options={"include_usage": True}, **kw),
    )
    bills = whole.prompt_tokens, streamed.prompt_tokens
    if None not in bills and bills[0] != bills[1]:
        text = say(
            "the same prompt is billed as {whole} tokens, and as {streamed} when it is streamed",
            whole=bills[0],
            streamed=bills[1],
        )
        return result(FAIL, text)
    if c.no_greedy:
        return _no_greedy(c)
    if whole.text == streamed.text:
        return result(PASS, say("identical text at temperature 0"))
    text = say("different text at temperature 0 (non-deterministic serving?)")
    return result(WARN, text, non_streamed=whole.text, streamed=streamed.text)


# -- sampling parameters -----------------------------------------------------------------


@check("temperature 0 is deterministic")
async def _greedy(c: Client) -> Result:
    if c.no_greedy:
        return _no_greedy(c)
    kw: dict[str, Any] = dict(max_tokens=budget(c, 32), temperature=0)
    outs = await asyncio.gather(*(c.chat(SHORT, **kw) for _ in range(3)))
    if c.no_greedy:
        return _no_greedy(c)
    texts = {o.text for o in outs}
    if len(texts) == 1:
        return result(PASS, say("three identical completions"))
    text = say(
        "{n} different completions out of 3 (batch-dependent numerics are common)", n=len(texts)
    )
    return result(WARN, text, texts=sorted(texts))


@check("seed makes sampling reproducible", CHAT)
async def _seed(c: Client) -> Result:
    unsupported = result(INFO, say("seed is not supported: the endpoint refuses it"))
    if "seed" in c.dropped:
        return unsupported
    kw: dict[str, Any] = dict(max_tokens=budget(c, 32), temperature=1.0, seed=1234)
    try:
        a, b = await asyncio.gather(c.chat(LONG, **kw), c.chat(LONG, **kw))
    except APIError as exc:
        return result(INFO, say("rejected: HTTP {status}", status=exc.status))
    if "seed" in c.dropped:
        return unsupported
    if not (a.text or b.text):
        return result(INFO, say("no visible text within the token budget"))
    if a.text == b.text:
        return result(PASS, say("same seed, same completion"))
    return result(INFO, say("seed is accepted but not honoured"))


@check("stop sequences are honoured", CHAT, CLAUDE)
async def _stop(c: Client) -> Result:
    tokens = budget(c, 48)
    # With greedy decoding the stop sequence is taken from the middle of the completion; text
    # sampled at the default temperature can't be predicted, but an English story without an
    # "e" is very unlikely.
    stop = "e"
    if not c.no_greedy:
        base = await c.chat(LONG, max_tokens=tokens, temperature=0)
        if not c.no_greedy:
            if len(base.text) < 30:
                return result(INFO, say("completion too short to pick a stop sequence"))
            stop = base.text[20:24]
    try:
        out = await c.chat(LONG, max_tokens=tokens, temperature=0, stop=[stop])
    except APIError as exc:
        if _refused(exc):
            text = say("the endpoint refuses stop sequences (HTTP {status})", status=exc.status)
            return result(INFO, text)
        raise
    ev = {"stop": stop, "text": out.text, "finish_reason": out.finish_reason}
    if not out.text and out.cut_off:
        return result(INFO, say("no visible text within the token budget"), **ev)
    if stop in out.text:
        return result(FAIL, say("output contains the stop sequence {stop!r}", stop=stop), **ev)
    expected = "stop_sequence" if c.wire.name == CLAUDE else "stop"
    if out.finish_reason != expected:
        return _odd_reason(out, expected, **ev)
    return result(PASS, say("stops before {stop!r}", stop=stop), **ev)


@check("n returns n choices", CHAT)
async def _n(c: Client) -> Result:
    try:
        out = await c.chat(SHORT, max_tokens=budget(c, 8), temperature=1.0, n=2)
    except APIError as exc:
        return result(INFO, say("n > 1 is not supported (HTTP {status})", status=exc.status))
    indices = sorted(ch.get("index", -1) for ch in out.choices)
    if indices != [0, 1]:
        return result(FAIL, say("asked for 2 choices, got indices {indices}", indices=indices))
    return result(PASS, say("two choices with indices 0 and 1"))


def _call_problem(calls: Sequence[Call]) -> str:
    """What is wrong with the calls that should be one of ``TOOL`` for the station K7."""
    if not calls:
        return say("the model does not call it")
    name, text = calls[0].name, " ".join(calls[0].arguments.split())
    if name != TOOL:
        return say("the call is for {name!r}", name=name)
    try:
        arguments = json.loads(text)
    except ValueError:
        return say("its arguments are not JSON: {text!r}", text=text[:60])
    if not isinstance(arguments, dict) or "K7" not in str(arguments.get("station")).upper():
        return say("its arguments lack what was asked for: {text!r}", text=text[:60])
    return ""


@check("tools can be used")
async def _tools(c: Client) -> Result:
    """What every agent does all day: a call, whole and in a stream, and an answer to its result.

    Many things between a model and its user were made for chats only, and lose the tools, the
    calls or the results on the way.
    """
    tokens = budget(c, 256)
    kw: dict[str, Any] = {
        "tools": [c.wire.tool(TOOL, TOOL_ABOUT, TOOL_PARAMETERS)],
        "max_tokens": tokens if c.wire.name == CHAT else max(tokens, REASONING_ALLOWANCE),
        "temperature": 0,
    }
    try:
        whole, streamed = await asyncio.gather(
            c.chat(WEATHER, **kw), c.chat(WEATHER, stream=True, **kw)
        )
    except APIError as exc:
        if exc.status in (400, 404, 422, 501):
            return result(INFO, say("the endpoint refuses tools: {why}", why=describe(exc)))
        raise
    calls = c.wire.calls(whole.raw or {})
    if problem := _call_problem(calls):
        if not calls:
            problem += say(
                ", although it was told to: the endpoint loses the tools, or the model can't use "
                "any"
            )
        return result(WARN, say("offered a tool, {problem}", problem=problem), text=whole.text)
    if whole.finish_reason != c.wire.calls_tool:
        return _odd_reason(whole, c.wire.calls_tool)
    if problem := _call_problem(c.wire.streamed_calls(streamed.events)):
        text = say("the call arrives whole, but not in a stream: {problem}", problem=problem)
        return result(WARN, text)
    try:
        after = c.wire.answer_call(whole.raw or {}, calls[0], TOOL_RESULT)
        final = await c.chat([*WEATHER, *after], **kw)
    except APIError as exc:
        if not _refused(exc):
            raise
        return result(WARN, say("the result of the call is refused: {why}", why=describe(exc)))
    if TOOL_RESULT.split()[0] not in final.text.replace(",", "."):
        text = say("the model does not mention what the tool found out")
        return result(WARN, text, text=final.text)
    text = say("the model calls the tool, also in a stream, and uses its result")
    return result(PASS, text)


@check("errors use the documented format")
async def _errors(c: Client) -> Result:
    limit = "max_output_tokens" if c.wire.name == RESPONSES else "max_tokens"
    prompt = "input" if c.wire.name == RESPONSES else "messages"
    cases = {
        say("malformed JSON"): b"{not json",
        say("negative {name}", name=limit): {"model": c.model, prompt: SHORT, limit: -5},
        say("missing {name}", name=prompt): {"model": c.model, limit: 16},
    }
    bad = {}
    for label, body in cases.items():
        response = await c.post_raw(body)
        try:
            payload = response.json()
        except ValueError:
            payload = None
        has_error = isinstance(payload, dict) and isinstance(payload.get("error"), dict)
        if not 400 <= response.status_code < 500 or not has_error:
            bad[label] = response.status_code
    if bad:
        listed = say(", ").join(f"{label} (HTTP {status})" for label, status in bad.items())
        text = say("not answered with a 4xx status and an error object: {cases}", cases=listed)
        return result(WARN, text, cases=bad)
    return result(PASS, say("invalid requests get a 4xx status with an error object"))


# -- the bill for the answer ---------------------------------------------------------------


async def _recount(c: Client, texts: Sequence[str]) -> int:
    """How many tokens the endpoint itself counts in ``texts`` when they are part of a prompt."""
    texts = [t for t in texts if t]
    if not texts:
        return 0
    bare, full = await asyncio.gather(
        c.bill(_user(BASE)), c.bill(_user(SEPARATOR.join([BASE, *texts])))
    )
    if bare.prompt_tokens is None or full.prompt_tokens is None:
        raise ValueError(say("the API does not report how many tokens a prompt has"))
    return full.prompt_tokens - bare.prompt_tokens


@check("completion tokens are billed honestly")
async def _billing(c: Client) -> Result:
    """Billed completion tokens against what the endpoint counts in the same text.

    The text of a few completions is sent back as part of a prompt, and the endpoint's own bill
    for that prompt says how many tokens it has: no tokenizer is needed, whatever the model.
    Reasoning is accounted for by the number that the endpoint reports, and otherwise by counting
    the reasoning text it returns.

    A few extra tokens are normal: re-tokenizing sampled text does not always give back the
    tokens the model generated, and a final end-of-sequence token is billed but never shown.  A
    markup is not: the check fails when the bill exceeds the account by more than 10% plus two
    tokens per response.
    """
    tokens = budget(c, 64)
    outs = await asyncio.gather(
        *(c.chat(LONG, max_tokens=tokens, temperature=1.0) for _ in range(4))
    )
    rows = [o for o in outs if o.completion_tokens]
    if not rows:
        return result(WARN, say("no usage reported"))
    returned = [o for o in rows if o.reasoning and not o.reasoning_tokens]
    visible, returned_tokens = await asyncio.gather(
        _recount(c, [o.text for o in rows]), _recount(c, [o.reasoning for o in returned])
    )
    billed = sum(o.completion_tokens or 0 for o in rows)
    reported = sum(o.reasoning_tokens or 0 for o in rows)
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
        text = say("every token went to reasoning; no visible text to check")
        return result(INFO, text, **ev)
    account = say("the endpoint counts {n} in the same text", n=visible)
    if reported:
        account += say(" and reports {n} for reasoning", n=reported)
    if returned_tokens:
        account += say(" and counts {n} in the returned reasoning", n=returned_tokens)
    if billed <= 1.1 * accounted + slack:
        return result(PASS, say("billed {n}; {account}", n=billed, account=account), **ev)
    detail = say("billed {n} completion tokens, but {account}", n=billed, account=account)
    if any(o.reasoned and not o.reasoning and not o.reasoning_tokens for o in rows):
        detail += say(
            "; the model reasoned, and the endpoint does not say how many tokens that took"
        )
        return result(WARN, detail, **ev)
    detail += f" ({ratio:.2f}x)"
    if not (reported or returned_tokens):
        detail += say("; nothing in the responses accounts for the rest")
    return result(FAIL, detail, **ev)


# -- what only the Claude API has ------------------------------------------------------------


@check("count_tokens agrees with the bill", CLAUDE)
async def _count_tokens(c: Client) -> Result:
    """The API says for free how long a prompt is.  A bill far above that is for hidden text."""
    try:
        counted = await c.count_tokens(LONG)
    except (APIError, ValueError) as exc:
        return result(INFO, say("count_tokens does not work here: {why}", why=describe(exc)))
    billed = (await c.bill(LONG)).prompt_tokens
    if billed is None:
        return result(WARN, say("no usage reported"))
    ev = {"counted": counted, "billed": billed}
    detail = say("count_tokens says {counted}, billed {billed}", **ev)
    if billed > 1.1 * counted + 10:  # it is documented as an estimate
        return result(FAIL, detail + say(": the rest is text that you did not send"), **ev)
    return result(PASS, detail, **ev)


@check("thinking signatures are verified", CLAUDE)
async def _signatures(c: Client) -> Result:
    """Claude signs its thinking, and the real API refuses a block whose signature was changed.

    An endpoint that takes a changed one does not hand it to the Claude API.  This tells nothing
    about which Claude model answered.
    """
    content: list[dict[str, Any]] = []
    thinking: dict[str, Any] = {}
    # The first is for Claude 4.6 and later, the second for the models before.
    for thinking in ({"type": "adaptive"}, {"type": "enabled", "budget_tokens": 1024}):
        try:
            out = await c.chat(PUZZLE, max_tokens=4096, thinking=thinking)
        except APIError as exc:
            if _refused(exc):
                continue
            raise
        content = (out.raw or {}).get("content") or []
        if any(b.get("type") == "thinking" and b.get("signature") for b in content):
            break
    else:
        return result(INFO, say("the endpoint returned no signed thinking to test"))
    changed = copy.deepcopy(content)
    for block in changed:
        if block.get("signature"):
            middle = len(block["signature"]) // 2
            old = block["signature"][middle]
            block["signature"] = (
                block["signature"][:middle]
                + ("A" if old != "A" else "B")
                + block["signature"][middle + 1 :]
            )

    async def accepts(blocks: list[dict[str, Any]]) -> bool:
        reply = {"role": "assistant", "content": blocks}
        try:
            await c.chat([*PUZZLE, reply, *_user(BASE)], max_tokens=4096, thinking=thinking)
        except APIError as exc:
            if _refused(exc):
                return False
            raise
        return True

    genuine, forged = await asyncio.gather(accepts(content), accepts(changed))
    bad = WARN if "claude" in c.model.lower() else INFO
    if not genuine:
        text = say(
            "the endpoint refuses its own thinking when it is sent back, perhaps because it uses "
            "several accounts: long conversations with thinking will fail"
        )
        return result(bad, text)
    if forged:
        text = say(
            "a thinking block with a changed signature is accepted. The Claude API refuses these, "
            "so what is sent here probably never reaches it"
        )
        return result(bad, text)
    return result(PASS, say("a changed signature is refused, as the Claude API does"))


async def run_checks(client: Client) -> list[CheckResult]:
    """All checks for the client's API format."""
    # One request first teaches the client which parameters the endpoint refuses and whether the
    # model reasons, so the checks start out informed instead of thirty requests failing at
    # once.  Its errors are left to the checks to report.
    if not client.requests_sent:
        with contextlib.suppress(Exception):
            await client.chat(SHORT, max_tokens=16, temperature=0)

    async def safe(name: str, fn: Check) -> CheckResult:
        try:
            found = await fn(client)
        except Exception as exc:
            found = result(ERROR, describe(exc))
        return CheckResult(name, *found)

    mine = [(name, fn) for name, apis, fn in CHECKS if client.wire.name in apis]
    return list(await asyncio.gather(*(safe(name, fn) for name, fn in mine)))
