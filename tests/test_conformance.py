from __future__ import annotations

import asyncio

import pytest

from whichmodel.client import Client
from whichmodel.conformance import Context, run_checks
from whichmodel.fingerprint import load_counter


def audit(server, counter=None):
    async def run():
        async with Client(server.url, "fake-model") as client:
            return await run_checks(client, Context(counter=counter))

    return {r.name: r for r in asyncio.run(run())}


def test_an_honest_server_passes(serve, tokenizer_file):
    results = audit(serve(), load_counter(f"file:{tokenizer_file}"))
    bad = {name: (r.status, r.detail) for name, r in results.items() if r.status != "pass"}
    assert not bad


@pytest.mark.parametrize(
    ("behaviour", "check", "status"),
    [
        ({"ignore_max_tokens": True}, "max_tokens is honoured", "fail"),
        ({"bad_total": True}, "usage is reported and adds up", "fail"),
        ({"no_usage": True}, "usage is reported and adds up", "fail"),
        ({"no_done": True}, "streaming follows the SSE protocol", "fail"),
        ({"no_role": True}, "streaming follows the SSE protocol", "fail"),
        ({"overbill": 1.5}, "completion tokens are billed honestly", "fail"),
        ({"ignore_stop": True}, "stop sequences are honoured", "fail"),
        ({"ignore_n": True}, "n returns n choices", "fail"),
        ({"plain_errors": True}, "errors use the OpenAI format", "warn"),
        ({"nondeterministic": True}, "temperature 0 is deterministic", "warn"),
        ({"no_usage": True}, "stream_options.include_usage", "warn"),
    ],
)
def test_violations_are_caught(serve, tokenizer_file, behaviour, check, status):
    results = audit(serve(**behaviour), load_counter(f"file:{tokenizer_file}"))
    assert results[check].status == status, results[check]


def test_billing_check_needs_a_tokenizer(serve):
    assert audit(serve())["completion tokens are billed honestly"].status == "info"
