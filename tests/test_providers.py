"""Real providers differ from the OpenAI reference; the audit must not mistake that for fraud.

The fake server reproduces their behaviour: OpenAI's reasoning models refuse
``max_tokens`` and any temperature but 1, and bill hidden reasoning tokens;
Mistral answers unknown fields with a pydantic 422; rate limits come with
``retry-after-ms``.  The error bodies are copied from the real APIs.
"""

from __future__ import annotations

import asyncio
import email.utils
import json
import time

import httpx
import pytest

from whichmodel.client import APIError, Client, rejected_parameter, retry_after
from whichmodel.conformance import SHORT, Context, run_checks
from whichmodel.equality import generated
from whichmodel.fingerprint import load_counter
from whichmodel.perf import summarize


def audit(server, counter=None):
    async def run():
        async with Client(server.url, "fake-model") as client:
            results = await run_checks(client, Context(counter=counter))
            return {r.name: r for r in results}, client

    return asyncio.run(run())


@pytest.fixture
def counter(tokenizer_file):
    return load_counter(f"file:{tokenizer_file}")


def test_a_reasoning_model_is_audited_without_false_alarms(serve, counter):
    results, client = audit(serve(reasoning_tokens=20, reasoning_params=True), counter)
    alarms = {
        n: (r.status, r.detail) for n, r in results.items() if r.status not in ("pass", "info")
    }
    assert not alarms
    assert set(client.adaptations) == {"max_tokens", "temperature"}
    assert client.adaptations["max_tokens"].startswith("sent as `max_completion_tokens`")
    assert "Only the default (1) value is supported" in client.adaptations["temperature"]
    for name in ("temperature 0 is deterministic", "streamed and non-streamed outputs agree"):
        assert results[name].status == "info" and "default temperature" in results[name].detail
    assert results["max_tokens is honoured"].detail.startswith("stops at max_completion_tokens")
    billing = results["completion tokens are billed honestly"]
    assert billing.status == "pass" and billing.evidence["reasoning_reported"] > 0
    assert "reasoning" in results["usage is reported and adds up"].detail
    assert results["stop sequences are honoured"].status == "pass"
    assert client.reasoning and client.tokens_used["reasoning"] > 0


def test_overbilling_is_still_caught_on_a_reasoning_model(serve, counter):
    results, _ = audit(serve(reasoning_tokens=20, reasoning_params=True, overbill=1.5), counter)
    billing = results["completion tokens are billed honestly"]
    assert billing.status == "fail", billing
    assert "reasoning tokens" in billing.detail


def test_reasoning_billed_but_never_reported_fails(serve, counter):
    results, client = audit(serve(reasoning_tokens=20, report_reasoning=False), counter)
    billing = results["completion tokens are billed honestly"]
    assert billing.status == "fail"
    assert "nothing in the responses accounts for the rest" in billing.detail
    assert not client.reasoning


def test_returned_reasoning_text_accounts_for_the_bill(serve, counter):
    server = serve(reasoning_tokens=20, report_reasoning=False, return_reasoning=True)
    results, client = audit(server, counter)
    billing = results["completion tokens are billed honestly"]
    assert billing.status == "pass", billing
    assert billing.evidence["reasoning_returned"] > 0
    assert client.reasoning
    assert results["streaming follows the SSE protocol"].status == "pass"


def test_strictly_validated_parameters_are_dropped(serve, counter):
    results, client = audit(serve(extra_forbidden=("seed", "stream_options")), counter)
    assert set(client.adaptations) == {"seed", "stream_options"}
    assert "Extra inputs are not permitted" in client.adaptations["seed"]
    assert results["seed makes sampling reproducible"].status == "info"
    assert results["stream_options.include_usage"].status == "warn"
    assert not [r for r in results.values() if r.status in ("fail", "error")]


def test_a_refused_stop_parameter_is_reported_not_dropped(serve):
    results, client = audit(serve(no_stop=True))
    stop = results["stop sequences are honoured"]
    assert stop.status == "info" and "refuses stop sequences" in stop.detail
    assert "stop" not in client.adaptations


def test_retry_after_is_honoured(serve):
    server = serve(rate_limited=2, retry_after_ms=150)

    async def run():
        async with Client(server.url, "fake-model", backoff=5.0) as client:
            start = time.perf_counter()
            out = await client.chat(SHORT, max_tokens=4)
            return out, time.perf_counter() - start, client.requests_sent

    out, elapsed, sent = asyncio.run(run())
    assert out.text and sent == 3
    # two waits of 150 ms as asked, not the 5 s + 10 s exponential backoff
    assert 0.25 <= elapsed < 3.0


def ok_response(content: str = "hi") -> httpx.Response:
    return httpx.Response(
        200,
        json={
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": content},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
        },
    )


def call(handler, **kw):
    async def run():
        transport = httpx.MockTransport(handler)
        async with Client("http://api.test/v1", "m", backoff=0.01, transport=transport, **kw) as c:
            return await c.chat(SHORT)

    return asyncio.run(run())


def test_dropped_connections_are_retried():
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) < 3:
            raise httpx.ConnectError("connection refused", request=request)
        return ok_response()

    assert call(handler).text == "hi" and len(calls) == 3


def test_retries_give_up_eventually():
    def handler(request):
        raise httpx.RemoteProtocolError("peer closed connection", request=request)

    with pytest.raises(httpx.RemoteProtocolError):
        call(handler, retries=2)


def test_an_error_inside_a_stream_is_raised_and_retried():
    calls = []

    def handler(request):
        calls.append(request)
        if len(calls) == 1:
            error = {"error": {"message": "Upstream provider error", "code": 502}}
            body = 'data: {"choices": [{"index": 0, "delta": {"content": "par"}}]}\n\n'
            body += f"data: {json.dumps(error)}\n\n"
            return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})
        body = 'data: {"choices": [{"index": 0, "delta": {"content": "fine"}}]}\n\n'
        body += 'data: {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}\n\n'
        body += "data: [DONE]\n\n"
        return httpx.Response(200, text=body, headers={"content-type": "text/event-stream"})

    async def run():
        transport = httpx.MockTransport(handler)
        async with Client("http://api.test/v1", "m", backoff=0.01, transport=transport) as c:
            return await c.chat(SHORT, stream=True)

    assert asyncio.run(run()).text == "fine" and len(calls) == 2


def test_an_error_with_status_200_is_an_error():
    def handler(request):
        return httpx.Response(200, json={"error": {"message": "invalid model", "code": 404}})

    with pytest.raises(APIError) as info:
        call(handler)
    assert info.value.status == 404


@pytest.mark.parametrize(
    ("body", "sent", "param"),
    [
        (  # OpenAI, reasoning models
            {
                "error": {
                    "message": "Unsupported parameter: 'max_tokens' is not supported with this "
                    "model. Use 'max_completion_tokens' instead.",
                    "type": "invalid_request_error",
                    "param": "max_tokens",
                    "code": "unsupported_parameter",
                }
            },
            {"max_tokens": 8},
            "max_tokens",
        ),
        (  # OpenAI, without the param field
            {"error": {"message": "Unsupported parameter: 'temperature' is not supported."}},
            {"temperature": 0},
            "temperature",
        ),
        (  # Mistral
            {
                "object": "error",
                "message": {
                    "detail": [
                        {
                            "type": "extra_forbidden",
                            "loc": ["body", "seed"],
                            "msg": "Extra inputs are not permitted",
                            "input": 7,
                        }
                    ]
                },
                "type": "invalid_request_error",
                "param": None,
                "code": None,
            },
            {"seed": 7, "temperature": 0},
            "seed",
        ),
        (  # Azure AI model inference
            {
                "error": {
                    "code": "Invalid input",
                    "message": "Extra parameters ['seed'] are not allowed when extra-parameters "
                    "is not set or set to be 'error'. Set extra-parameters to 'pass-through' to "
                    "pass to the model.",
                }
            },
            {"model": "m", "seed": 7},
            "seed",
        ),
        (  # Gemini wraps the error in a list
            [
                {
                    "error": {
                        "code": 400,
                        "message": 'Invalid JSON payload received. Unknown name "seed": '
                        "Cannot find field.",
                        "status": "INVALID_ARGUMENT",
                    }
                }
            ],
            {"seed": 7},
            "seed",
        ),
        ({"error": {"message": "Invalid API key"}}, {"seed": 7}, None),
        ("upstream connect error", {"seed": 7}, None),
    ],
)
def test_rejected_parameters_are_recognised(body, sent, param):
    text = body if isinstance(body, str) else json.dumps(body)
    found = rejected_parameter(text, sent)
    assert (found[0] if found else None) == param


def test_only_safe_changes_are_learned():
    client = Client("http://api.test/v1", "m")
    # max_tokens refused for its value: renaming it would lift the limit
    too_big = {"error": {"message": "max_tokens is too large: 99999", "param": "max_tokens"}}
    client._learn(json.dumps(too_big), {"max_tokens": 99999})
    # stop is what a check tests: it is reported, never silently dropped
    no_stop = {"error": {"message": "Unsupported parameter: 'stop'", "param": "stop"}}
    client._learn(json.dumps(no_stop), {"stop": ["x"]})
    assert client.adaptations == {}
    asyncio.run(client.aclose())


def test_retry_after_headers():
    assert retry_after({"retry-after-ms": "250", "retry-after": "9"}) == 0.25
    assert retry_after({"retry-after": "3"}) == 3.0
    when = email.utils.formatdate(time.time() + 30, usegmt=True)
    assert 25 < (retry_after({"retry-after": when}) or 0) <= 30
    assert retry_after({"retry-after": "soon"}) is None
    assert retry_after({}) is None


def test_reasoning_is_compared_where_the_model_starts():
    assert generated("Paris.", "The user asks") == "The user asks\n\nParis."
    assert generated("<think>\nThe user asks\n</think>\n\nParis.") == "The user asks\n\nParis."
    assert generated("<think>\nThe user asks, and") == "The user asks, and"
    assert generated("plain text") == "plain text"


def test_speed_counts_only_the_visible_answer():
    from whichmodel.client import Completion

    out = Completion(
        text="x" * 10,
        finish_reason="stop",
        prompt_tokens=5,
        completion_tokens=110,
        reasoning_tokens=100,
        latency=3.0,
        ttft=2.0,
        chunk_times=[2.0 + i / 10 for i in range(10)],
        chunk_texts=["x"] * 10,
    )
    level = summarize(1, [out], wall=3.0, failures=0)
    assert level.tokens_per_request_per_s["p50"] == pytest.approx(9.0)
    assert level.aggregate_tokens_per_s == pytest.approx(110 / 3.0)
