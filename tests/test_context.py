from __future__ import annotations

import asyncio
import random

import pytest

from whichmodel.client import Client
from whichmodel.context import CODES, LENGTH, SHORT, judge, part, try_context, write

FORMATS = ("openai", "anthropic", "responses")
WORDS = 3000  # enough to tell parts apart, and quick to count


def look(server, api="openai", length=WORDS, seed=1):
    async def go():
        async with Client(server.url, "fake-model", "key", api=api) as client:
            return await try_context(client, length, seed=seed)

    return asyncio.run(go())


def test_the_codes_stand_where_they_should():
    text, codes = write(LENGTH, random.Random(1))
    words = text.split()
    assert LENGTH < len(words) < LENGTH + 200
    assert len(set(codes)) == CODES
    places = [words.index(f"{code}.") / len(words) for code in codes]
    assert places == pytest.approx([(i + 0.5) / CODES for i in range(CODES)], abs=0.01)


@pytest.mark.parametrize("api", FORMATS)
def test_a_prompt_that_arrives_whole(serve, api):
    server = serve()
    found = look(server, api)
    assert found.status == "pass" and "arrives whole" in found.detail
    assert found.found == [[True] * CODES] and server.server.requests == 2
    assert found.billed[0] is not None and found.billed[0] > WORDS


@pytest.mark.parametrize(
    ("keeps", "lost"),
    [
        ((0, 1000), "the first 70%"),
        ((1000, 0), "the last 70%"),
        ((1000, 1000), "the part between 30% and 70%"),
    ],
)
def test_a_prompt_that_is_cut_on_the_way(serve, keeps, lost):
    found = look(serve(keeps=keeps))
    assert found.status == "fail"
    assert lost in found.detail and "billed in full" in found.detail
    assert len(found.found) == 2 and found.found[0] == found.found[1]


def test_a_cut_that_shows_on_the_bill(serve):
    found = look(serve(keeps=(0, 500), bills_what_it_keeps=True))
    assert found.status == "fail" and "the first 80%" in found.detail
    assert found.billed[0] is not None and f"only {max(found.billed):,} tokens" in found.detail


def test_a_model_that_overlooks_some_codes_is_asked_again(serve):
    """Now and then something is overlooked, but not twice in the same place."""
    server = serve(overlooks=0.12)
    seen = [look(server, seed=seed) for seed in range(6)]
    assert all(found.status == "pass" for found in seen)
    assert any(len(found.found) == 2 for found in seen)


def test_a_model_that_cannot_read_that_much(serve):
    """Codes are missing here and there: that may be the model's fault."""
    found = judge(WORDS, 700, [3400, 3400], [[i in (2, 5) for i in range(CODES)]] * 2)
    assert found.status == "warn" and "only 2 of 10" in found.detail
    nothing = judge(WORDS, 700, [3400, 3400], [[False] * CODES] * 2)
    assert nothing.status == "warn"
    unknown = judge(WORDS, None, [None, None], [[i > 4 for i in range(CODES)]] * 2)
    assert unknown.status == "fail" and "bill" not in unknown.detail


def test_a_model_that_cannot_do_the_task_at_all(serve):
    server = serve(overlooks=0.9)
    found = look(server)
    assert found.status == "info" and f"{SHORT} words" in found.detail
    assert server.server.requests == 1 and found.found == []


def test_a_context_that_is_too_small(serve):
    found = look(serve(context=4000))
    assert found.status == "info" and "maximum context length is 4000" in found.detail


def test_parts():
    assert part([0, 1, 2]) == "the first 30%"
    assert part([9]) == "the last 10%"
    assert part([4, 5]) == "the part between 40% and 60%"
    assert part([1, 3]) == ""
