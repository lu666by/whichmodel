from __future__ import annotations

import asyncio
import random
import re
from dataclasses import replace

import pytest

from whichmodel.client import ROOMY, APIError, Client
from whichmodel.context import CODES, LENGTH, SHORT, aim, judge, part, try_context, write
from whichmodel.wire import Completion

FORMATS = ("openai", "anthropic", "responses")
WORDS = 3000  # enough to tell parts apart, and quick to count
MIDDLE = "the part between 40% and 60%"


def look(server, api="openai", length=WORDS, seed=1):
    async def go():
        async with Client(server.url, "fake-model", "key", api=api) as client:
            return await try_context(client, length, seed=seed)

    return asyncio.run(go())


class Reader:
    """A model that gets every prompt whole.  How well it reads a long one is up to ``names``:

    the numbers of the codes that it gives, when this is the ``n``-th long text and asks for the
    codes in ``asked`` by name (or for a list of all, and it is empty).
    """

    def __init__(self, names):
        self.names, self.texts = names, 0

    async def chat(self, messages, **params):
        text = messages[0]["content"]
        codes = re.findall(r"(?m)^The code of box \d+ is (\d+)\.$", text)
        assert len(codes) == CODES
        named = range(CODES)
        if len(text.split()) > 2 * SHORT:
            self.texts += 1
            asked = re.findall(r"of box (\d+)", text.partition("Give the code ")[2])
            named = self.names(self.texts, [int(box) - 1 for box in asked])
        return Completion("\n".join(codes[i] for i in named), "stop", len(text.split()), 80)


def read(names):
    return asyncio.run(try_context(Reader(names), WORDS, seed=1))


def row(*named, asked=None):
    return [i in named if asked is None or i in asked else None for i in range(CODES)]


def test_the_codes_stand_where_they_should():
    text, codes = write(LENGTH, random.Random(1))
    words = text.split()
    assert LENGTH < len(words) < LENGTH + 200
    assert len(set(codes)) == CODES
    places = [words.index(f"{code}.") / len(words) for code in codes]
    assert places == pytest.approx([(i + 0.5) / CODES for i in range(CODES)], abs=0.01)


def test_the_task_stands_on_both_sides():
    for only, task in (((), "ist the code"), ((3, 7), "ive the code of box 4 and of box 8")):
        text, codes = write(WORDS, random.Random(1), only)
        before, after = text.split(codes[0])[0], text.split(codes[-1])[1]
        assert before.count(task) == after.count(task) == 1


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
    first, second, by_name = found.found
    assert first == second
    lost_one, seen_one = sorted(aim([first, second]), key=lambda i: first[i])
    assert by_name == row(seen_one, asked=(lost_one, seen_one))


def test_a_cut_that_shows_on_the_bill(serve):
    found = look(serve(keeps=(0, 500), bills_what_it_keeps=True))
    assert found.status == "fail" and "the first 80%" in found.detail
    assert found.billed[0] is not None and f"only {max(found.billed):,} tokens" in found.detail
    assert len(found.found) == 2  # the bill is proof enough, without a third text
    assert found.notes() == []


def test_a_model_that_overlooks_some_codes_is_asked_again(serve):
    """Now and then something is overlooked, but rarely twice in the same place."""
    server = serve(overlooks=0.12)
    seen = [look(server, seed=seed) for seed in range(12)]
    assert "fail" not in {found.status for found in seen}
    assert sum(found.status == "pass" for found in seen) >= 9
    assert any(len(found.found) == 2 for found in seen if found.status == "pass")
    slips = read(lambda n, asked: set(range(CODES)) - {n})
    assert slips.status == "pass" and "9 and then 9 of 10 codes" in slips.detail


def test_a_model_that_leaves_the_same_codes_out_of_every_list():
    """It got them, as it shows when it is asked for one by name: nothing was cut."""
    found = read(lambda n, asked: asked or {0, 1, 2, 3, 6, 7, 8, 9})
    assert found.status == "warn" and len(found.found) == 3
    assert "arrives, but" in found.detail and MIDDLE in found.detail
    assert "cut" not in found.detail and "never" not in found.detail
    assert found.notes() == [found.third()] != [""]


def test_a_gap_can_be_the_models_own():
    """Everything arrives, and the model is blind to the middle.  A cut looks just the same."""
    found = read(lambda n, asked: {0, 1, 2, 3, 6, 7, 8, 9} & set(asked or range(CODES)))
    assert found.status == "fail" and f"does not see {MIDDLE}" in found.detail
    assert found.detail.endswith("cut on the way, or more than the model can take in")
    assert "on the model's own API (--only context)" in found.notes()[1]
    assert found.found[2] == row(6, asked=(5, 6))


def test_two_halves_do_not_make_a_whole():
    found = read(lambda n, asked: range(5) if n == 1 else range(5, CODES))
    assert found.status == "warn" and "5 and then 5 of 10 codes" in found.detail
    assert "some requests lose a part" in found.detail and len(found.found) == 2
    once = read(lambda n, asked: range(6) if n == 1 else range(CODES))
    assert once.status == "warn" and "6 and then 10 of 10 codes" in once.detail


def test_a_model_that_cannot_read_that_much():
    """Codes are missing here and there, or nearly everywhere: that may be the model's fault."""
    scattered = [row(2, 5), row(2, 5)]
    assert judge(WORDS, 700, [3400, 3400], scattered) is None  # that takes a third text
    third = row(5, asked=aim(scattered))
    found = judge(WORDS, 700, [3400] * 3, [*scattered, third])
    assert found.status == "warn" and "only 2 of 10" in found.detail
    nothing = [row(), row()]
    assert aim(nothing) == [5]  # there is no code that it would know for sure
    found = judge(WORDS, 700, [3400] * 3, [*nothing, row(asked=[5])])
    assert found.status == "warn" and "only 0 of 10" in found.detail
    lost = judge(WORDS, 700, [3400] * 3, [row(8, 9), row(8, 9), row(asked=(4, 8))])
    assert lost.status == "warn"  # by name it does not even know the one that it had listed twice
    unlike = judge(WORDS, 700, [3400] * 3, [row(7, 8, 9), row(8, 9), row(8, asked=(3, 8))])
    assert unlike.status == "warn"


def test_without_a_bill_nothing_is_said_about_it():
    half = row(*range(5, CODES))
    found = judge(WORDS, None, [None] * 3, [half, half, row(5, asked=(2, 5))])
    assert found.status == "fail" and "the first 50% of a prompt of 3,000 words" in found.detail
    assert "bill" not in found.detail


def test_a_list_that_breaks_off_at_the_token_limit_is_no_gap(serve):
    """A model that thinks longer about longer prompts leaves its list less and less room."""
    server = serve(thinks_about_length=0.16)
    found = look(server)
    assert found.status == "pass" and len(found.found) == 1
    assert [body["max_tokens"] for body in server.server.bodies] == [512, 512, ROOMY]
    endless = look(serve(thinks_about_length=2.0))
    assert endless.status == "info" and "don't end within 4,096 tokens" in endless.detail
    assert endless.found == []


@pytest.mark.parametrize(
    ("text", "billed", "status", "says"),
    [
        ("river candle orbit", None, "warn", "do not end within 4,096 tokens"),
        ("", None, "info", "not tested, because the model's answers don't end"),  # reasoning
        ("river candle orbit", WORDS // 2, "fail", "never gets parts of a prompt of 3,000 words"),
        ("", WORDS // 2, "fail", "only 1,500 tokens are billed for it"),
    ],
)
def test_an_answer_that_never_ends(text, billed, status, says):
    class Rambler(Reader):
        async def chat(self, messages, **params):
            out = await super().chat(messages, **params)
            if not self.texts:
                return out
            paid = billed or out.prompt_tokens
            return replace(out, text=f"{text} {out.text}", prompt_tokens=paid, cut_off=True)

    found = asyncio.run(try_context(Rambler(lambda n, asked: [0, 1] if text else []), WORDS))
    assert found.status == status and says in found.detail
    assert found.found == ([] if status == "info" else [row(0, 1) if text else row()])


def test_an_answer_that_never_ends_gets_a_second_chance():
    class Rambler(Reader):
        async def chat(self, messages, **params):
            out = await super().chat(messages, **params)
            return replace(out, cut_off=self.texts in (1, 2))  # it is asked twice for text 1

    named = [[0, 1], [0, 1], range(CODES)]
    found = asyncio.run(try_context(Rambler(lambda n, asked: named[n - 1]), WORDS))
    assert found.status == "pass" and found.found == [[True] * CODES]


def test_a_short_answer_that_never_ends_says_nothing_about_long_ones():
    class Rambler(Reader):
        async def chat(self, messages, **params):
            out = await super().chat(messages, **params)
            return replace(out, text="river candle orbit", cut_off=True)

    found = asyncio.run(try_context(Rambler(lambda n, asked: []), WORDS))
    assert found.status == "info" and "don't end within 4,096 tokens" in found.detail


@pytest.mark.parametrize(
    ("answers", "rooms", "status", "says"),
    [
        (["long"], [512], "info", "don't end within 512 tokens"),
        (["ends", "long", "long"], [512] * 3, "warn", "do not end within 512 tokens"),
        (["ends", "long", "ends"], [512] * 3, "pass", "arrives whole"),
        # Both went on past the smaller limit, but only one of them was asked for more.
        (["ends", "long", "brief", "brief"], [512] * 3 + [ROOMY], "warn", "within 512 tokens"),
    ],
)
def test_a_list_that_is_already_too_long_gets_no_more_room(answers, rooms, status, says):
    """It would go on past any limit, and a slow endpoint takes minutes to get there."""

    class Rambler(Reader):
        asked = ()

        async def chat(self, messages, **params):
            out = await super().chat(messages, **params)
            kind = answers[len(self.asked)]
            self.asked += (params["max_tokens"],)
            if kind == "ends":
                return out
            text = "The code of box 1 is 12345.\n" * (30 if kind == "long" else 3)
            return replace(out, text=text, cut_off=True)

    rambler = Rambler(lambda n, asked: range(CODES))
    found = asyncio.run(try_context(rambler, WORDS, seed=1))
    assert found.status == status and says in found.detail
    assert list(rambler.asked) == rooms


def test_a_model_that_thinks_aloud_gets_more_room_for_a_longer_text():
    """Without a parser for it on the server, all of its reasoning stands in front of the list."""

    class Thinker(Reader):
        async def chat(self, messages, **params):
            out = await super().chat(messages, **params)
            thought = "Okay, let me go through the text and look for the boxes. " * 20
            if self.texts and params["max_tokens"] < ROOMY:
                return replace(out, text=thought, cut_off=True)
            return replace(out, text=f"{thought}\n</think>\n\n{out.text}")

    found = asyncio.run(try_context(Thinker(lambda n, asked: range(CODES)), WORDS, seed=1))
    assert found.status == "pass" and len(found.found) == 1


def test_reasoning_that_uses_up_the_limit_is_no_refusal(serve):
    """GPT-5 answers that with a 400, like a prompt that is too long."""
    found = look(serve(budget_error=True, reasoning_tokens=600))
    assert found.status == "pass"
    with pytest.raises(APIError, match="ould not finish the message"):
        look(serve(budget_error=True, reasoning_tokens=ROOMY))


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
    assert part([1, 3]) == part([]) == part(range(CODES)) == ""


def test_the_third_text_asks_for_the_middle_of_the_gap_and_for_its_neighbour():
    assert aim([row(*range(7, CODES))] * 2) == [3, 7]
    assert aim([row(0, 1, 2, 3, 6, 7, 8, 9)] * 2) == [5, 6]
    assert aim([row(0, 1, 9), row(0, 1, 8, 9)]) == [1, 5]
