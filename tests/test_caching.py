from __future__ import annotations

import asyncio

import httpx
import pytest

from whichmodel.caching import REPEATS, WORDS, try_cache
from whichmodel.client import APIError, Client

URL = "http://x.example"


class Provider:
    """Answers like a provider with a prompt cache, spread over ``accounts`` accounts."""

    def __init__(self, api: str, accounts: int = 1, prefix: int = 0, tells: bool = True) -> None:
        self.api, self.accounts, self.prefix, self.tells = api, accounts, prefix, tells
        self.caches: list[set[str]] = [set() for _ in range(accounts)]
        self.bodies: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = request.content.decode()
        cache = self.caches[len(self.bodies) % self.accounts]
        self.bodies.append(body)
        long = WORDS + self.prefix
        read = long if body in cache else self.prefix
        cache.add(body)
        if self.api == "anthropic":
            usage = {"input_tokens": 9, "output_tokens": 1, "cache_read_input_tokens": read}
            usage["cache_creation_input_tokens"] = long - read
            content = [{"type": "text", "text": "OK"}]
            reply = {"type": "message", "role": "assistant", "model": "m", "content": content}
            return httpx.Response(200, json=reply | {"stop_reason": "end_turn", "usage": usage})
        usage = {"prompt_tokens": long + 9, "completion_tokens": 1}
        if self.tells:
            usage["prompt_tokens_details"] = {"cached_tokens": read}
        choice = {"message": {"role": "assistant", "content": "OK"}, "finish_reason": "stop"}
        return httpx.Response(200, json={"choices": [choice], "usage": usage})


def judge(handler, api="openai", **options):
    async def go():
        transport = httpx.MockTransport(handler)
        async with Client(URL, "m", api=api, transport=transport, **options) as client:
            return await try_cache(client, seed=1, pause=0)

    return asyncio.run(go())


@pytest.mark.parametrize("api", ["openai", "anthropic"])
def test_a_cache_that_works(api):
    provider = Provider(api)
    found = judge(provider, api)
    assert found.status == "pass" and len(provider.bodies) == 1 + REPEATS
    assert found.read == [0, WORDS, WORDS, WORDS] and found.prompt == [WORDS + 9] * 4
    if api == "anthropic":
        assert found.written == [WORDS, 0, 0, 0]
        assert all('"cache_control"' in body for body in provider.bodies)
    else:
        assert not any("cache_control" in body for body in provider.bodies)


def test_requests_that_wander_between_accounts():
    assert "only 1 of 3" in judge(Provider("openai", accounts=3)).detail
    found = judge(Provider("anthropic", accounts=9), "anthropic")
    assert found.status == "fail" and "none is ever read" in found.detail


def test_a_text_in_front_of_every_prompt_shows():
    found = judge(Provider("openai", prefix=1200))
    assert found.status == "warn" and "already read 1,200 tokens" in found.detail


def test_silence_is_not_held_against_the_endpoint():
    found = judge(Provider("openai", tells=False))
    assert found.status == "info" and "does not report" in found.detail


def test_a_context_that_is_too_small_for_the_test():
    def refuse(request: httpx.Request) -> httpx.Response:
        text = "This model's maximum context length is 4096 tokens"
        return httpx.Response(400, json={"error": {"message": text}})

    found = judge(refuse)
    assert found.status == "info" and "maximum context length" in found.detail
    assert found.prompt == []
    with pytest.raises(APIError):
        judge(lambda _: httpx.Response(401, json={"error": {"message": "no"}}), retries=0)
