"""Does all of a long prompt reach the model?

A relay saves most of a long prompt's cost by cutting it on the way, and nothing in the answer
says so: the model just seems to forget what it was told.

A long text of random words has codes in it, at even distances, and the model is asked to list
them.  It has to find them in a short text first, because a model that can't do that says nothing
about the endpoint.  If any are missing from the long one, it gets a second text of that length:
models overlook things here and there, but a cut is in the same place again.

Some models overlook the same place again, too.  So a third text asks for two codes by name: one
that was missing both times, and the nearest that never was.  That is much easier than a list for
a model that has the text in front of it.  If it knows only the second one, the text was cut there
or is more than the model can take in.  From here the two look the same, and the verdict says so.
The bill is a proof: what was never counted never arrived.

A model that never got the end of the text never got the question there either, and small ones
then write on and on.  That is a warning if it happens twice, and the short text got an answer.

An answer has room for more tokens than a list takes, and gets a larger limit if reasoning used
them up.  One that is longer by then than all the codes would be does not: it would only go on, and
keep a slow endpoint busy for minutes.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass

from .caching import random_words
from .client import ROOMY, APIError, Client
from .equality import answer
from .language import say
from .wire import Completion

LENGTH = 32_000  # words of the long text, each of them about one token
SHORT = 400  # words of the short one
CODES = 10  # in either of them
SLIPS = 2  # codes of a text that a model may overlook here and there
BILLED = 0.8  # share of the text that has to be on the bill
ROOM = 512  # tokens for an answer; a list of all codes takes fewer, and fewer characters, too

BEFORE = (
    f"The text below is made of random words, but {CODES} of its lines give the code of a box, "
    "like this one: The code of box 12 is 34567. Read all of it, and then "
)
LIST = "List the code of every box in the text above, one on each line, and nothing else."

Seen = list[bool | None]  # which codes the model named; None for one that it was not asked for


@dataclass
class Context:
    status: str  # "pass", "warn", "fail" or "info"
    detail: str
    length: int  # words of the long text
    billed: list[int | None]  # tokens of the whole prompt, each time that one was sent
    found: list[Seen]  # each time, in the order of the text
    unclear: bool = False  # the endpoint can be the reason, and so can the model

    def notes(self) -> list[str]:
        """What a reader has to know about the texts, and what to do next."""
        next_step = say(
            "If the same check finds all codes on the model's own API (--only context), it is this "
            "endpoint's doing."
        )
        return [note for note in (self.third(), next_step if self.unclear else "") if note]

    def third(self) -> str:
        """What the third text was for, if it took one."""
        if len(self.found) < 3:
            return ""
        if self.found[2].count(None) == CODES - 1:
            return say("Text 3 asked by name for a code that was missing both times.")
        return say(
            "Text 3 asked by name for a code that was missing both times, and for the nearest one "
            "that never was."
        )


class _Endless(Exception):
    """The answer was still going on after ``room`` tokens, and more of them would be no use."""

    def __init__(self, out: Completion, seen: Seen, room: int) -> None:
        super().__init__("the answer does not end")
        self.out, self.seen, self.room = out, seen, room


def write(words: int, rng: random.Random, only: Sequence[int] = ()) -> tuple[str, list[str]]:
    """A prompt with a text of ``words`` random words, and the codes in it.

    It asks for all of the codes, or ``only`` for those with these numbers.  Each code stands in
    the middle of its tenth of the text.  The task stands on both sides, so that it is still there
    when either end is cut off.
    """
    before, after = "list the codes.", LIST
    if only:
        wanted = "the code " + " and ".join(f"of box {i + 1}" for i in only)
        before = f"give {wanted}."
        after = f"Give {wanted} in the text above, and nothing else. If one is not there, say so."
    codes = [str(n) for n in rng.sample(range(10_000, 100_000), CODES)]
    lines = [BEFORE + before, ""]
    for box, code in enumerate(codes, 1):
        half = random_words(words // CODES // 2, rng), random_words(words // CODES // 2, rng)
        lines += [half[0], f"The code of box {box} is {code}.", half[1]]
    return "\n".join([*lines, "", after]), codes


def part(missing: Sequence[int]) -> str:
    """Where in the text the codes with these numbers stand, if that is one part of it."""
    if len(missing) in (0, CODES) or missing[-1] - missing[0] >= len(missing):
        return ""
    first, end = missing[0], missing[-1] + 1
    if first == 0:
        return say("the first {share:.0%}", share=end / CODES)
    if end == CODES:
        return say("the last {share:.0%}", share=(CODES - first) / CODES)
    places = {"first": first / CODES, "last": end / CODES}
    return say("the part between {first:.0%} and {last:.0%}", **places)


def never(lists: Sequence[Seen]) -> list[int]:
    """The numbers of the codes that are in none of these lists."""
    return [i for i, seen in enumerate(zip(*lists, strict=True)) if not any(seen)]


def aim(lists: Sequence[Seen]) -> list[int]:
    """What to ask for by name: a code that is in no list, and the nearest that is in all."""
    missing = never(lists)
    lost = missing[len(missing) // 2]
    sure = [i for i, seen in enumerate(zip(*lists, strict=True)) if all(seen)]
    return sorted([lost, *sorted(sure, key=lambda i: abs(i - lost))[:1]])


def judge(
    length: int,
    short: int | None,
    billed: list[int | None],
    found: list[Seen],
    endless: int = 0,
) -> Context | None:
    """What the answers about the long texts say, and the bills; ``short`` is the short one's.

    ``None`` if that takes another answer: a second list if the first has gaps, and an answer to
    the direct question if both have the same.  If the answers don't end, the last of ``found`` is
    from one of these, and ``endless`` is the number of tokens after which they still went on.
    """
    lists = found[:2]
    gaps = [row.count(False) for row in lists]
    if not lists or (len(lists) == 1 and gaps[0] and not endless):
        return None
    paid = max((n for n in billed if n is not None), default=None)
    words = say("{n:,} words", n=length)
    size = words if paid is None else say("{n:,} tokens", n=paid)
    missing = never(lists)
    where = part(missing)
    counts = {"first": CODES - gaps[0], "second": CODES - gaps[-1], "codes": CODES, "size": size}

    def verdict(status: str, detail: str, unclear: bool = False) -> Context:
        return Context(status, detail, length, billed, found, unclear)

    if not any(gaps):
        detail = say(
            "a prompt of {size} arrives whole: the model finds all codes hidden in it", size=size
        )
        return verdict("pass", detail)
    uncounted = paid is not None and short is not None and paid - short < BILLED * (length - SHORT)
    if missing and uncounted:
        detail = say(
            "the model never gets {part} of a prompt of {size}; only {paid:,} tokens are billed "
            "for it",
            part=("" if endless else where) or say("parts"),
            size=words,
            paid=paid,
        )
        return verdict("fail", detail)
    if endless:
        detail = say(
            "the model finds the codes in a short text, but its answers to a prompt of {size} do "
            "not end within {n:,} tokens: the end of the prompt is lost on the way, with the "
            "question in it, or the model can't read that much",
            size=size,
            n=endless,
        )
        return verdict("warn", detail, unclear=True)
    if max(gaps) - len(missing) > SLIPS:
        detail = say(
            "the model finds {first} and then {second} of {codes} codes in prompts of {size}, not "
            "the same ones each time: some requests lose a part of the text, or the model "
            "overlooks much of it",
            **counts,
        )
        return verdict("warn", detail, unclear=True)
    if not missing:
        detail = say(
            "a prompt of {size} arrives whole: the model finds {first} and then {second} of "
            "{codes} codes hidden in it, and misses none of them twice",
            **counts,
        )
        return verdict("pass", detail)
    if len(found) == 2:
        return None
    if any(found[2][i] for i in missing):
        detail = say(
            "a prompt of {size} arrives, but the model overlooks {part} of it when it lists the "
            "codes: asked by name for one from there, it knows it",
            part=where or say("parts"),
            size=size,
        )
        return verdict("warn", detail)
    if where and lists[0] == lists[1] and any(found[2]):
        detail = say("the model does not see {part} of a prompt of {size}", part=where, size=size)
        detail += "" if paid is None else say(", which is billed in full")
        detail += say(": it is cut on the way, or more than the model can take in")
        return verdict("fail", detail, unclear=True)
    detail = say(
        "the model finds only {named} of {codes} codes in a prompt of {size}, and in a short one "
        "nearly all: parts of it are lost on the way, or the model can't read that much",
        named=CODES - len(missing),
        codes=CODES,
        size=size,
    )
    return verdict("warn", detail, unclear=True)


async def try_context(
    client: Client, length: int = LENGTH, *, seed: int | None = None, max_tokens: int = ROOM
) -> Context:
    rng = random.Random(seed)
    room = max_tokens

    async def ask(words: int, only: Sequence[int] = ()) -> tuple[int | None, Seen]:
        nonlocal room
        text, codes = write(words, rng, only)
        messages = [{"role": "user", "content": text}]
        while True:
            try:
                out = await client.chat(messages, max_tokens=room, temperature=0)
            except APIError as exc:
                if not exc.out_of_budget or room >= ROOMY:
                    raise
            else:
                said = out.text.replace(",", "")  # 34,567
                asked = only or range(CODES)
                seen = [code in said if i in asked else None for i, code in enumerate(codes)]
                if not out.cut_off or False not in seen:
                    if "</think>" in out.text:  # and it may think longer about a longer text
                        room = ROOMY
                    return out.prompt_tokens, seen
                if room >= ROOMY or len(answer(out.text)) >= ROOM:
                    raise _Endless(out, seen, room)
            room = ROOMY  # reasoning can use up the limit, and a list that breaks off has gaps

    def untested(detail: str) -> Context:
        return Context("info", detail, length, [], [])

    short: int | None = None
    billed: list[int | None] = []
    found: list[Seen] = []
    able = False  # to do the task at all
    endless: list[int] = []  # how long the answers got that did not end
    try:
        short, seen = await ask(SHORT)
        if seen.count(False) > SLIPS:
            detail = say(
                "not tested, because the model finds only {named} of {codes} codes even in a text "
                "of {words} words",
                named=seen.count(True),
                codes=CODES,
                words=SHORT,
            )
            return untested(detail)
        able = True
        while (verdict := judge(length, short, billed, found)) is None:
            try:
                tokens, seen = await ask(length, aim(found) if len(found) == 2 else ())
            except _Endless as exc:
                endless.append(exc.room)
                if len(endless) == 2 or not exc.out.text.strip():  # it only reasoned
                    raise
                continue
            except APIError as exc:
                if exc.status not in (400, 413, 422) or exc.out_of_budget:
                    raise
                why = {"n": length, "why": exc}
                return untested(say("the endpoint refuses a prompt of {n:,} words: {why}", **why))
            billed.append(tokens)
            found.append(seen)
    except _Endless as exc:
        verdict, limit = None, min([*endless, exc.room])
        if able:
            billed.append(exc.out.prompt_tokens)
            found.append(exc.seen)
            verdict = judge(length, short, billed, found, limit)
        # Reasoning alone can take that long, so without any text only the bill counts.
        if verdict is None or (verdict.status != "fail" and not exc.out.text.strip()):
            detail = say(
                "not tested, because the model's answers don't end within {n:,} tokens", n=limit
            )
            return untested(detail)
    return verdict
