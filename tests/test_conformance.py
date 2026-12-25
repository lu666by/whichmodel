from __future__ import annotations

import asyncio

import pytest

from whichmodel import conformance
from whichmodel.client import Client
from whichmodel.conformance import run_checks

FORMATS = ("openai", "anthropic", "responses")
LIMIT = "the token limit is honoured"
USAGE = "usage is reported and adds up"
STREAM = "streaming follows the protocol"
SAME = "streaming changes neither the answer nor the bill"
BILL = "completion tokens are billed honestly"
TOOLS = "tools can be used"
SIGNED = "thinking signatures are verified"
COUNTED = "count_tokens agrees with the bill"


def audit(server, api="openai", model="fake-model"):
    async def run():
        async with Client(server.url, model, "key", api=api) as client:
            return await run_checks(client)

    return {r.name: r for r in asyncio.run(run())}


@pytest.mark.parametrize("api", FORMATS)
def test_an_honest_server_passes(serve, api):
    results = audit(serve(), api)
    bad = {name: (r.status, r.detail) for name, r in results.items() if r.status != "pass"}
    bad.pop(SIGNED, None)  # a model that does not think has nothing to sign
    assert not bad


@pytest.mark.parametrize("api", FORMATS)
@pytest.mark.parametrize("reported", [True, False])
def test_an_honest_reasoning_model_passes(serve, api, reported):
    server = serve(
        reasoning_tokens=20,
        reasoning_params=api != "anthropic",
        fixed_temperature=api == "anthropic",
        report_reasoning=reported,
        return_reasoning=True,
    )
    results = audit(server, api)
    alarms = {n: (r.status, r.detail) for n, r in results.items() if r.status not in "pass info"}
    assert not alarms
    assert results[BILL].status == "pass", results[BILL]


@pytest.mark.parametrize(
    ("api", "behaviour", "check", "status"),
    [
        ("openai", {"ignore_max_tokens": True}, LIMIT, "fail"),
        ("anthropic", {"ignore_max_tokens": True}, LIMIT, "fail"),
        ("responses", {"ignore_max_tokens": True}, LIMIT, "fail"),
        ("openai", {"bad_total": True}, USAGE, "fail"),
        ("responses", {"bad_total": True}, USAGE, "fail"),
        ("openai", {"no_usage": True}, USAGE, "fail"),
        ("openai", {"no_done": True}, STREAM, "fail"),
        ("openai", {"no_role": True}, STREAM, "fail"),
        ("anthropic", {"wrong_events": True}, STREAM, "fail"),
        ("responses", {"no_done": True}, STREAM, "fail"),
        ("openai", {"overbill": 1.5}, BILL, "fail"),
        ("anthropic", {"overbill": 1.5}, BILL, "fail"),
        ("responses", {"overbill": 1.5}, BILL, "fail"),
        ("openai", {"ignore_stop": True}, "stop sequences are honoured", "fail"),
        ("anthropic", {"ignore_stop": True}, "stop sequences are honoured", "fail"),
        ("openai", {"ignore_n": True}, "n returns n choices", "fail"),
        ("openai", {"plain_errors": True}, "errors use the documented format", "warn"),
        ("openai", {"nondeterministic": True}, "temperature 0 is deterministic", "warn"),
        ("openai", {"no_usage": True}, "stream_options.include_usage", "warn"),
        ("anthropic", {"count_tokens_off_by": -300}, COUNTED, "fail"),
        ("anthropic", {"no_count_tokens": True}, COUNTED, "info"),
        ("anthropic", {"reasoning_tokens": 9}, SIGNED, "pass"),
        ("openai", {"tools": "refused"}, TOOLS, "info"),
    ],
)
def test_violations_are_caught(serve, api, behaviour, check, status):
    results = audit(serve(**behaviour), api)
    assert results[check].status == status, results[check]


@pytest.mark.parametrize("api", FORMATS)
@pytest.mark.parametrize(
    ("fault", "said"),
    [
        ("ignored", "the model does not call it"),
        ("broken stream", "not in a stream: its arguments are not JSON"),
        ("no reason", "the reason for stopping is"),
        ("no way back", "the result of the call is refused"),
    ],
)
def test_tools_that_get_lost(serve, api, fault, said):
    found = audit(serve(tools=fault), api)[TOOLS]
    if (api, fault) == ("responses", "no reason"):  # this format has no word for it
        assert found.status == "pass"
    else:
        assert found.status == "warn" and said in found.detail


def test_a_signature_that_nobody_checks(serve):
    """Only a relay that sells Claude promises that the Claude API sees the thinking."""
    server = serve(reasoning_tokens=9, unsigned=True)
    found = audit(server, "anthropic", "claude-opus-5")[SIGNED]
    assert found.status == "warn" and "probably never reaches it" in found.detail
    assert audit(server, "anthropic")[SIGNED].status == "info"


def test_thinking_that_the_next_account_refuses(serve):
    server = serve(reasoning_tokens=9, accounts=500)
    found = audit(server, "anthropic", "claude-opus-5")[SIGNED]
    assert found.status == "warn" and "several accounts" in found.detail


@pytest.mark.parametrize(
    ("asked", "signed", "status"),
    [
        ("claude-opus-5", "fake-model", "warn"),
        # A name with a date, or without it, is the same one.
        ("openai/gpt-9", "gpt-9-2026-12-01", "pass"),
        ("claude-sonnet-4-5", "claude-sonnet-4-5-20250929", "pass"),
        ("claude-3-5-sonnet-latest", "claude-3-5-sonnet-20241022", "pass"),
        ("command-r-08-2024", "command-r", "pass"),
        ("x-ai/grok-4", "grok-4-0709", "pass"),
        ("gemini-2.0-flash", "models/gemini-2.0-flash-001", "pass"),
        # One word more, or a number, makes it a smaller model or an older one.
        ("gpt-4o", "gpt-4o-mini-2024-07-18", "warn"),
        ("grok-4", "grok-4-fast", "warn"),
        ("gpt-9-pro", "gpt-9", "warn"),
        ("claude-opus-4-8", "claude-opus-4", "warn"),
        ("qwen2.5:72b", "qwen2.5:7b", "warn"),
    ],
)
def test_the_name_that_a_response_is_signed_with(serve, asked, signed, status):
    server = serve()
    server.server.name = signed

    async def one():
        async with Client(server.url, asked) as client:
            return await conformance._name(client)

    assert asyncio.run(one())[0] == status


def test_a_stream_that_is_billed_otherwise(serve, monkeypatch):
    server = serve()
    usual = server.server.stream

    async def dearer(request, events, names=False):
        def padded():
            for payload, pause in events:
                if isinstance(payload, dict) and payload.get("usage"):
                    payload["usage"]["prompt_tokens"] += 50
                yield payload, pause

        return await usual(request, padded(), names)

    monkeypatch.setattr(server.server, "stream", dearer)
    found = audit(server)[SAME]
    assert found.status == "fail" and "when it is streamed" in found.detail
