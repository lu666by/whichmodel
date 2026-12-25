"""Do repeated prompts get the discount?

Providers keep the beginning of a prompt in a cache and charge a fraction of the price when it is
sent again, which is most of the bill of an agent or a long chat.  A relay loses that when it
spreads requests over several accounts or puts something new in front of every prompt, and keeps
it for itself when it does not pass the numbers on.

A long text that nobody has sent before, words drawn at random, is sent once and then three times
more, one after the other.  The usage of each response says what was read from the cache.  In the
Messages format the text carries a ``cache_control`` breakpoint, which Claude wants; elsewhere
caching needs no request.
"""

from __future__ import annotations

import asyncio
import random
from dataclasses import dataclass
from typing import Any

from .client import APIError, Client
from .fingerprint import TEMPLATE
from .language import say

WORDS = 4500  # enough for the largest minimum of a cached prompt, Claude Opus 4.6's 4,096 tokens
REPEATS = 3
PAUSE = 1.0  # seconds; an entry can be read as soon as the response that wrote it has begun
MOST = 0.5  # share of the text that must have been read, or written, to count

# Common words, each of them one token almost everywhere.
_VOCABULARY = (  # noqa: SIM905 -- easier to read than a hundred quoted strings
    "time year people way day man thing woman life child world school state family student group "
    "country problem hand part place case week company system program question work government "
    "number night point home water room mother area money story fact month lot right study book "
    "eye job word business issue side kind head house service friend father power hour game line "
    "end member law car city community name president team minute idea body information back "
    "parent face others level office door health person art war history party result change "
    "morning reason research girl moment air teacher force education"
).split()


def random_words(count: int, rng: random.Random) -> str:
    """A text that nobody has sent before, of about ``count`` tokens."""
    return " ".join(rng.choices(_VOCABULARY, k=count))


@dataclass
class Caching:
    status: str  # "pass", "warn", "fail" or "info"
    detail: str
    prompt: list[int | None]  # tokens of the whole prompt, for each request
    read: list[int | None]  # of them, read from the cache
    written: list[int | None]  # of them, written to it


def _messages(client: Client, text: str) -> list[dict[str, Any]]:
    question = "Reply with the single word OK."
    if client.wire.name != "anthropic":
        return [{"role": "user", "content": f"{text}\n\n{question}"}]
    marked = {"type": "text", "text": text, "cache_control": {"type": "ephemeral"}}
    return [{"role": "user", "content": [marked, {"type": "text", "text": question}]}]


def judge(
    prompt: list[int | None], read: list[int | None], written: list[int | None], own: int = WORDS
) -> Caching:
    """What the usage of the first request and its repeats says about a text of ``own`` tokens."""
    before = read[0] or 0  # nobody can have sent this text before
    hits = [(n or 0) - before >= MOST * own for n in read[1:]]
    if all(n is None for n in (*read, *written)):
        status = "info"
        detail = say("the endpoint does not report cached tokens, so nobody can see a discount")
    elif all(hits):
        status = "pass"
        detail = say("all {n} repeats read the prompt from the cache", n=len(hits))
    elif any(hits):
        status = "warn"
        detail = say(
            "only {hits} of {n} repeats read the prompt from the cache: requests go to several "
            "accounts or machines that do not share one",
            hits=sum(hits),
            n=len(hits),
        )
    elif all((n or 0) >= MOST * own for n in written):
        status = "fail"
        detail = say(
            "every request is billed as written to the cache, which costs extra, and none is "
            "ever read from it"
        )
    else:
        status = "warn"
        detail = say(
            "repeated prompts cost the full price: there is no cache, or its discount is not "
            "passed on"
        )
    if before > TEMPLATE:  # any less is how a chat template begins every prompt
        status = "warn" if status == "pass" else status
        detail += say(
            "; the very first request already read {n:,} tokens from a cache, which must be a "
            "text that is put in front of every prompt",
            n=before,
        )
    return Caching(status, detail, prompt, read, written)


async def try_cache(client: Client, *, seed: int | None = None, pause: float = PAUSE) -> Caching:
    messages = _messages(client, random_words(WORDS, random.Random(seed)))
    try:
        outs = [await client.bill(messages)]
    except APIError as exc:
        if exc.status not in (400, 413, 422):
            raise
        detail = say(
            "not tested, because the endpoint refuses a prompt of {n:,} tokens: {why}",
            n=WORDS,
            why=exc,
        )
        return Caching("info", detail, [], [], [])
    for _ in range(REPEATS):
        await asyncio.sleep(pause)
        outs.append(await client.bill(messages))
    return judge(
        [o.prompt_tokens for o in outs],
        [o.cached_tokens for o in outs],
        [o.written_tokens for o in outs],
    )
