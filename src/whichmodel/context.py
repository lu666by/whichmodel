"""Does all of a long prompt reach the model?

A relay saves most of a long prompt's cost by cutting it on the way, and nothing in the answer
says so: the model just seems to forget what it was told.

A long text of random words has codes in it, at even distances, and the model is asked to list
them.  Those that it does not name show which part it never got.  It has to find the codes in a
short text first, because a model that can't do that says nothing about the endpoint.  If any are
missing from the long one, it gets a second text of that length: models overlook things here and
there, but a cut is in the same place again.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

from .caching import random_words
from .client import APIError, Client
from .language import say

LENGTH = 32_000  # words of the long text, each of them about one token
SHORT = 400  # words of the short one
CODES = 10  # in either of them
ENOUGH = 8  # that the model has to find in the short one
SOME = 3  # that it has to find in the long one, to show that it can read one
BILLED = 0.8  # share of the text that has to be on the bill

BEFORE = (
    f"The text below is made of random words, but {CODES} of its lines give the code of a box, "
    "like this one: The code of box 12 is 34567. Read all of it, and then list the codes."
)
AFTER = "List the code of every box in the text above, one on each line, and nothing else."


@dataclass
class Context:
    status: str  # "pass", "warn", "fail" or "info"
    detail: str
    length: int  # words of the long text
    billed: list[int | None]  # tokens of the whole prompt, each time that one was sent
    found: list[list[bool]]  # each time, which codes the model named, in the order of the text


def write(words: int, rng: random.Random) -> tuple[str, list[str]]:
    """A prompt with a text of ``words`` random words, and the codes in it.

    Each code stands in the middle of its tenth of the text.  The task stands on both sides, so
    that it is still there when either end is cut off.
    """
    codes = [str(n) for n in rng.sample(range(10_000, 100_000), CODES)]
    lines = [BEFORE, ""]
    for box, code in enumerate(codes, 1):
        half = random_words(words // CODES // 2, rng), random_words(words // CODES // 2, rng)
        lines += [half[0], f"The code of box {box} is {code}.", half[1]]
    return "\n".join([*lines, "", AFTER]), codes


def part(missing: Sequence[int]) -> str:
    """Where in the text the codes with these numbers stand, if they stand side by side."""
    first, end = missing[0], missing[-1] + 1
    if end - first != len(missing):
        return ""
    if first == 0:
        return say("the first {share:.0%}", share=end / CODES)
    if end == CODES:
        return say("the last {share:.0%}", share=(CODES - first) / CODES)
    places = {"first": first / CODES, "last": end / CODES}
    return say("the part between {first:.0%} and {last:.0%}", **places)


def judge(
    length: int, short: int | None, billed: list[int | None], found: list[list[bool]]
) -> Context:
    """What the answers about the long text say, and its bills; ``short`` is the short one's."""
    paid = max((n for n in billed if n is not None), default=None)
    words = say("{n:,} words", n=length)
    size = words if paid is None else say("{n:,} tokens", n=paid)
    missing = [i for i, seen in enumerate(zip(*found, strict=True)) if not any(seen)]
    named = CODES - len(missing)
    if not missing:
        detail = say(
            "a prompt of {size} arrives whole: the model finds all codes hidden in it", size=size
        )
        return Context("pass", detail, length, billed, found)
    where = part(missing) if named else ""
    if paid is not None and short is not None and paid - short < BILLED * (length - SHORT):
        detail = say(
            "the model never gets {part} of a prompt of {size}; only {paid:,} tokens are billed "
            "for it",
            part=where or say("parts"),
            size=words,
            paid=paid,
        )
        return Context("fail", detail, length, billed, found)
    if where and named >= SOME and all(seen == found[0] for seen in found):
        detail = say("the model never gets {part} of a prompt of {size}", part=where, size=size)
        detail += "" if paid is None else say(", which is billed in full")
        return Context("fail", detail, length, billed, found)
    detail = say(
        "the model finds only {named} of {codes} codes in a prompt of {size}, and in a short one "
        "nearly all: parts of it are lost on the way, or the model can't read that much",
        named=named,
        codes=CODES,
        size=size,
    )
    return Context("warn", detail, length, billed, found)


async def try_context(
    client: Client, length: int = LENGTH, *, seed: int | None = None, max_tokens: int = 512
) -> Context:
    rng = random.Random(seed)

    async def ask(words: int) -> tuple[int | None, list[bool]]:
        text, codes = write(words, rng)
        messages = [{"role": "user", "content": text}]
        out = await client.chat(messages, max_tokens=max_tokens, temperature=0)
        said = out.text.replace(",", "")  # 34,567
        return out.prompt_tokens, [code in said for code in codes]

    short, seen = await ask(SHORT)
    if sum(seen) < ENOUGH:
        detail = say(
            "not tested, because the model finds only {named} of {codes} codes even in a text of "
            "{words} words",
            named=sum(seen),
            codes=CODES,
            words=SHORT,
        )
        return Context("info", detail, length, [], [])
    billed: list[int | None] = []
    found: list[list[bool]] = []
    while len(found) < 2 and not (found and all(found[0])):
        try:
            tokens, seen = await ask(length)
        except APIError as exc:
            if exc.status not in (400, 413, 422):
                raise
            detail = say("the endpoint refuses a prompt of {n:,} words: {why}", n=length, why=exc)
            return Context("info", detail, length, [], [])
        billed.append(tokens)
        found.append(seen)
    return judge(length, short, billed, found)
