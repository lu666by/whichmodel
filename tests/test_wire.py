"""The same request and the same answer in all three API formats."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

from whichmodel.client import APIError, Client
from whichmodel.conformance import SHORT
from whichmodel.wire import WIRES, embedded_error

APIS = tuple(WIRES)


def ask(url, api, messages=SHORT, key="secret", client_args=None, **params):
    async def run():
        async with Client(
            url, "fake-model", key, api=api, backoff=0.01, **(client_args or {})
        ) as client:
            return await client.chat(messages, **params), client

    return asyncio.run(run())


def answers(api, handler, **kw):
    """Ask an endpoint whose every response comes from ``handler(request)``."""
    transport = httpx.MockTransport(handler)
    return ask("https://api.example.com/v1", api, client_args={"transport": transport} | kw)


@pytest.mark.parametrize("api", APIS)
def test_streamed_or_not_the_completion_is_the_same(serve, api):
    server = serve(stop_probability=0.2, reasoning_tokens=5, return_reasoning=True, cache="on")
    params = dict(max_tokens=60, temperature=0, stream_options={"include_usage": True})
    whole, _ = ask(server.url, api, **params)
    streamed, _ = ask(server.url, api, stream=True, **params)
    assert whole.text == streamed.text != ""
    assert whole.reasoning and whole.reasoned and streamed.reasoned
    assert (whole.cut_off, whole.finish_reason) == (streamed.cut_off, streamed.finish_reason)
    assert whole.reasoning_tokens == streamed.reasoning_tokens == 5
    assert whole.prompt_tokens == streamed.prompt_tokens
    assert whole.completion_tokens == streamed.completion_tokens
    assert "".join(streamed.chunk_texts) == streamed.text
    assert streamed.ttft is not None and len(streamed.chunk_times) == len(streamed.chunk_texts)


def test_all_formats_bill_the_same_prompt(serve):
    server = serve(cache="on", cache_minimum=1)
    long = [{"role": "user", "content": [{"type": "text", "text": "sea " * 300}]}]
    long[0]["content"][0]["cache_control"] = {"type": "ephemeral"}
    sizes = set()
    for api in APIS:
        first, _ = ask(server.url, api, long, max_tokens=16)
        second, _ = ask(server.url, api, long, max_tokens=16)
        assert second.cached_tokens and not second.written_tokens
        sizes |= {first.prompt_tokens, second.prompt_tokens}
    assert len(sizes) == 1  # Anthropic's input_tokens leaves out what the cache had a part in


@pytest.mark.parametrize("api", APIS)
def test_cut_off(serve, api):
    server = serve()
    out, _ = ask(server.url, api, max_tokens=16)
    assert out.cut_off and out.finish_reason in ("length", "max_tokens", "max_output_tokens")
    out, _ = ask(serve(stop_probability=1.0).url, api, max_tokens=16)
    assert not out.cut_off and out.finish_reason in ("stop", "end_turn", "completed")


def test_each_format_gets_its_own_words(serve):
    server = serve()
    messages = [{"role": "system", "content": "Be brief."}, *SHORT]
    params = dict(max_tokens=20, temperature=1.0, stop=["e"], seed=7, n=1)
    for api in APIS:
        ask(server.url, api, messages, **params)
    chat, claude, responses = server.server.bodies
    assert chat == {"model": "fake-model", "messages": messages, **params}
    assert claude == {
        "model": "fake-model",
        "system": "Be brief.",
        "messages": SHORT,
        "max_tokens": 20,
        "stop_sequences": ["e"],
    }
    assert responses == {
        "model": "fake-model",
        "input": messages,
        "max_output_tokens": 20,
        "store": False,
    }


@pytest.mark.parametrize("api", APIS)
def test_the_address_may_be_pasted_in_any_form(api):
    seen = []

    def handler(request):
        seen.append(str(request.url))
        return httpx.Response(200, json={})

    bases = ["https://relay.example/v1", "https://relay.example/v1/"]
    bases.append(f"https://relay.example/v1/{WIRES[api].path}")
    if api == "anthropic":  # Claude Code's ANTHROPIC_BASE_URL
        bases += ["https://relay.example", "https://relay.example/v1/messages/"]
    for base in bases:
        ask(base, api, client_args={"transport": httpx.MockTransport(handler)})
    assert set(seen) == {f"https://relay.example/v1/{WIRES[api].path}"}


def test_claude_refuses_every_temperature_but_one(serve):
    server = serve(fixed_temperature=True)
    out, client = ask(server.url, "anthropic", max_tokens=16, temperature=0)
    assert out.text and client.no_greedy
    assert "deprecated for this model" in client.adaptations["temperature"]
    assert "temperature" not in server.server.bodies[-1]


def test_a_relay_that_wants_the_key_as_a_bearer_token(serve):
    server = serve(bearer_only=True)

    async def run():
        async with Client(server.url, "fake-model", "secret", api="anthropic") as client:
            await asyncio.gather(*(client.chat(SHORT, max_tokens=8) for _ in range(6)))
            before = client.requests_sent
            await client.chat(SHORT, max_tokens=8)
            return client.adaptations, client.requests_sent - before

    adaptations, sent = asyncio.run(run())
    assert sent == 1  # it remembers
    assert "invalid x-api-key" in adaptations["x-api-key"] and "Bearer" in adaptations["x-api-key"]
    assert "secret" not in str(adaptations)


def test_a_wrong_key_is_reported_in_the_words_of_the_first_refusal():
    seen = []

    def handler(request):
        seen.append(dict(request.headers))
        bearer = "authorization" in request.headers
        message = "no such token" if bearer else "invalid x-api-key"
        error = {"type": "authentication_error", "message": message}
        return httpx.Response(401, json={"type": "error", "error": error})

    with pytest.raises(APIError, match="invalid x-api-key"):
        answers("anthropic", handler)
    assert len(seen) == 2
    assert seen[0]["x-api-key"] == "secret" and seen[0]["anthropic-version"] == "2023-06-01"
    assert "x-api-key" not in seen[1] and seen[1]["authorization"] == "Bearer secret"
    seen.clear()
    with pytest.raises(APIError):
        answers("openai", handler)
    assert len(seen) == 1  # there is no second way to send it


def test_extra_parameters_go_into_every_request_and_are_never_dropped(serve):
    server = serve()
    extra = {"output_config": {"effort": "low"}, "temperature": 0.5}
    ask(server.url, "anthropic", client_args={"extra": extra}, max_tokens=8, temperature=1)
    assert server.server.bodies[-1].items() >= extra.items()
    with pytest.raises(APIError, match="`temperature` is deprecated"):
        refusing = serve(fixed_temperature=True)
        ask(refusing.url, "anthropic", client_args={"extra": extra}, max_tokens=8)


@pytest.mark.parametrize("api", APIS)
@pytest.mark.parametrize("count", ["12", 12.5, None, True, [], {}])
def test_a_count_that_is_no_number(api, count):
    """What does not count tokens is no count, and breaks nothing."""
    names = ("prompt_tokens", "completion_tokens", "input_tokens", "output_tokens")
    names += ("cache_creation_input_tokens", "cache_read_input_tokens")
    payload = {"usage": dict.fromkeys(names, count)}
    out, client = answers(api, lambda request: httpx.Response(200, json=payload))
    assert out.prompt_tokens is None and out.completion_tokens is None
    assert client.tokens_used["prompt"] == 0


def test_count_tokens_is_the_bill(serve):
    server = serve(hidden_prompt="Be brief.")

    async def run():
        async with Client(server.url, "fake-model", api="anthropic") as client:
            counted = await client.count_tokens(SHORT)
            return counted, (await client.chat(SHORT, max_tokens=8)).prompt_tokens

    counted, billed = asyncio.run(run())
    assert counted == billed > 0


@pytest.mark.parametrize(
    ("payload", "status", "words"),
    [
        ({"type": "error", "error": {"type": "overloaded_error", "message": "Overloaded"}}, 529, 0),
        ({"type": "error", "code": "server_error", "message": "Overloaded", "param": None}, 500, 0),
        ({"error": {"code": 503, "message": "Overloaded"}}, 503, 0),
        ({"error": "Overloaded"}, 502, 0),
        ({"error": {"type": ["odd"], "code": {}, "message": "Overloaded"}}, 502, 0),
        (
            {
                "type": "response.failed",
                "response": {
                    "status": "failed",
                    "error": {"code": "rate_limit_exceeded", "message": "Overloaded"},
                    "output": [],
                },
            },
            429,
            0,
        ),
    ],
)
def test_errors_inside_a_success(payload, status, words):
    found = embedded_error(payload)
    assert found is not None and found[0] == status
    assert str(APIError(*found)) == f"HTTP {status}: Overloaded"


def test_what_is_not_an_error():
    ok = {"object": "response", "error": None, "output": [{"type": "message"}]}
    for payload in (ok, {"choices": [{}], "error": {"code": 1}}, {"type": "ping"}, [], None):
        assert embedded_error(payload) is None


@pytest.mark.parametrize("api", APIS)
def test_an_error_in_mid_stream_is_retried(api):
    calls = []
    good = {
        "openai": [{"choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": None}]}],
        "anthropic": [
            {"type": "message_start", "message": {"usage": {"input_tokens": 3}}},
            {"type": "content_block_delta", "delta": {"type": "text_delta", "text": "hi"}},
            {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {}},
            {"type": "something_new", "delta": "to be ignored"},
        ],
        "responses": [{"type": "response.output_text.delta", "delta": "hi"}],
    }[api]
    bad = {
        "openai": {"error": {"message": "Overloaded", "code": 503}},
        "anthropic": {"type": "error", "error": {"type": "overloaded_error", "message": "Oh"}},
        "responses": {"type": "error", "code": "server_error", "message": "Oh"},
    }[api]

    def handler(request):
        calls.append(json.loads(request.content))
        events = good if len(calls) > 1 else [*good, bad]
        return httpx.Response(200, text="".join(f"data: {json.dumps(e)}\n\n" for e in events))

    async def run():
        async with Client(
            "https://api.example.com/v1",
            "m",
            api=api,
            backoff=0.01,
            transport=httpx.MockTransport(handler),
        ) as client:
            return await client.chat(SHORT, stream=True), client.retried

    out, retried = asyncio.run(run())
    assert out.text == "hi" and retried == 1 and all(c["stream"] is True for c in calls)
