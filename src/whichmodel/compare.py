"""Are the names that an endpoint sells different models?

Whoever pays for the large model and gets the small one can often buy the small one at the same
place, under its own name.  Whether the two answer alike needs no key for the real models: every
name is asked the same new questions, and every pair of names is put to the test of ``equality``.

Two names that answer differently may both be something else than they claim.  Two that answer
alike are most likely one model: with ten answers to each of 20 questions, the test tells 99.7% of
all pairs of 136 public models apart (``benchmarks/real_models.py``).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
from dataclasses import dataclass, field, replace
from itertools import combinations
from typing import Any

import httpx

from . import __version__
from .audit import Endpoint, Sampler, Unfinished, advice, ask_all, first_contact
from .client import APIError, describe, public
from .equality import LOOKS, SHARES, EqualityResult, Evidence, mmd_test
from .fingerprint import compare_bills
from .language import say
from .recording import now
from .report import DIFFERENT, SAME, billed, evidence_table, hundredths, line


@dataclass
class Pair:
    a: str
    b: str
    p_value: float  # corrected for the looks and for the number of pairs
    distance: float
    answers: int  # from each of the two
    different: bool
    bill: str  # how b's prompts are billed, compared with a's
    evidence: list[Evidence] = field(default_factory=list)


@dataclass
class Comparison:
    base_url: str
    api: str
    names: list[str]
    alpha: float
    pairs: list[Pair] = field(default_factory=list)
    errors: dict[str, str] = field(default_factory=dict)  # name -> why it could not be asked
    requests_sent: int = 0
    tokens_used: dict[str, int] = field(default_factory=dict)
    seed: int | None = None
    created: str = field(default_factory=now)
    version: str = __version__

    @property
    def alike(self) -> list[Pair]:
        return [p for p in self.pairs if not p.different]

    def groups(self) -> list[list[str]]:
        """Names that all answer like each other, the largest group first."""
        alike = {frozenset((p.a, p.b)) for p in self.alike}
        groups: list[list[str]] = []
        for name in self.names:
            for group in groups:
                if all(frozenset((name, other)) in alike for other in group):
                    group.append(name)
                    break
            else:
                groups.append([name])
        return sorted(groups, key=len, reverse=True)

    def to_json(self) -> str:
        return json.dumps(
            dataclasses.asdict(self) | {"groups": self.groups()}, indent=2, ensure_ascii=False
        )

    def to_markdown(self) -> str:
        lines = [say("# whichmodel: names at {host}", host=httpx.URL(self.base_url).host), ""]
        for group in self.groups():
            if len(group) > 1:
                text = say(
                    "**{verdict}** between {names}: probably one model.",
                    verdict=say(SAME),
                    names=say(", ").join(f"`{line(name)}`" for name in group),
                )
                lines += [text, ""]
        if self.pairs and not self.alike:
            different = say(DIFFERENT)
            lines += [say("**{verdict}**: no two of these names answer alike.", verdict=different)]
            lines.append("")
        if self.pairs:
            titles = (
                "p",
                say("distance"),
                say("answers of each"),
                say("prompts of the second are billed"),
            )
            lines += [
                f"| | | {' | '.join(titles)} |",
                "|---|---|---:|---:|---:|---|",
                *(
                    f"| `{line(p.a)}` | `{line(p.b)}` | {p.p_value:.2g} "
                    f"| {hundredths(p.distance)} | {p.answers} | {p.bill} |"
                    for p in self.pairs
                ),
                "",
                say(
                    "p counts all {n} comparisons; two names differ if it is at most {alpha:g}.",
                    n=len(self.pairs),
                    alpha=self.alpha,
                ),
                "",
            ]
        for name, why in self.errors.items():
            text = say("`{name}` could not be asked: {why}", name=line(name), why=line(why))
            lines += [text, ""]
        for p in self.pairs:
            if p.different and len(self.pairs) <= 3:
                lines += [say("## `{a}` and `{b}`", a=line(p.a), b=line(p.b)), ""]
                lines += evidence_table(p.evidence, p.a, p.b)
        used = self.tokens_used
        lines += [
            say(
                "Compared {created} with whichmodel {version}: {requests:,} requests ({prompt:,} "
                "prompt and {completion:,} completion tokens) to `{url}`.",
                created=self.created,
                version=self.version,
                requests=self.requests_sent,
                prompt=used.get("prompt", 0),
                completion=used.get("completion", 0),
                url=self.base_url,
            )
        ]
        return "\n".join(lines) + "\n"


def _bills(a: Sampler, b: Sampler) -> str:
    sides = ([(s.prompt_id, s.prompt_tokens) for s in x.samples] for x in (a, b))
    bill = compare_bills(*sides)
    if bill is None:
        return say("not at all")
    # The offset is the first one's prompt tokens minus the second one's.
    return billed(None if bill.offset is None else -bill.offset)


async def compare(args: argparse.Namespace) -> Comparison:
    names: list[str] = args.models
    endpoint: Endpoint = args.endpoint
    found = Comparison(public(endpoint.url), endpoint.api, names, args.alpha, seed=args.seed)
    options = argparse.Namespace(**vars(args))
    options.concurrency = max(1, args.concurrency // len(names))
    clients = {name: replace(endpoint, model=name).client(options) for name in names}
    samplers: dict[str, Sampler] = {}
    try:
        for i, (name, client) in enumerate(clients.items()):
            where = replace(endpoint, model=name)
            sampler = Sampler(
                client,
                args.questions,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
                seed=args.seed + i,
            )
            try:
                await first_contact(client, where, args)
                await sampler.settle()
            except Unfinished as exc:
                found.errors[name] = str(exc)
            except (APIError, httpx.HTTPError) as exc:
                found.errors[name] = describe(exc) + await advice(exc, where, args)
            else:
                samplers[name] = sampler
            state = found.errors.get(name) or say("answers")
            print(say("{name}: {state}", name=name, state=state), file=sys.stderr)
        if len(samplers) > 1:
            found.pairs = await _test(samplers, args)
    finally:
        for client in clients.values():
            found.requests_sent += client.requests_sent
            for kind, tokens in client.tokens_used.items():
                found.tokens_used[kind] = found.tokens_used.get(kind, 0) + tokens
            await client.aclose()
    return found


async def _test(samplers: dict[str, Sampler], args: argparse.Namespace) -> list[Pair]:
    """Every pair, as in ``staged_test``; names that differ from all others are asked no more."""
    pairs = list(combinations(samplers, 2))
    looks: tuple[int, ...] = LOOKS
    shares: tuple[float, ...] = SHARES
    if args.samples_per_prompt:
        looks, shares = (args.samples_per_prompt,), (1.0,)
    enough = math.ceil(2 * len(pairs) / (args.alpha * min(shares)))
    options: dict[str, Any] = {
        "alpha": args.alpha,
        "length": args.length,
        "num_permutations": max(args.num_permutations, enough),
        "questions": args.questions,
    }
    limit = max(s.max_tokens for s in samplers.values())
    for s in samplers.values():
        s.max_tokens = limit
    p_values = dict.fromkeys(pairs, 1.0)
    results: dict[tuple[str, str], EqualityResult] = {}
    undecided = pairs
    for k, (times, share) in enumerate(zip(looks, shares, strict=True)):
        busy = {name for pair in undecided for name in pair}
        await ask_all([samplers[name] for name in samplers if name in busy], times)
        for a, b in undecided:
            result = mmd_test(
                samplers[a].samples, samplers[b].samples, seed=args.seed + k, **options
            )
            results[a, b] = result
            p_values[a, b] = min(p_values[a, b], result.p_value / share * len(pairs))
        undecided = [pair for pair in undecided if p_values[pair] > args.alpha]
        alike = len(undecided)
        text = say("{times} answers to each question: {n} pairs alike", times=times, n=alike)
        print(text, file=sys.stderr)
        if not undecided:
            break
    return [
        Pair(
            a,
            b,
            p_values[a, b],
            results[a, b].statistic,
            min(results[a, b].n_audit, results[a, b].n_reference),
            p_values[a, b] <= args.alpha,
            _bills(samplers[a], samplers[b]),
            results[a, b].evidence,
        )
        for a, b in pairs
    ]
