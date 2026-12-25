"""The audit: what an endpoint is asked, in which order, and what is done when it refuses.

``run`` audits one endpoint section by section, ``record`` keeps the real model's answers in a
file, and ``sample_local`` gets them from the weights.  A section that fails is noted in the
report, and the others go on.
"""

from __future__ import annotations

import argparse
import difflib
import random
import sys
import time
import traceback
from collections.abc import Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import httpx

from . import context, known
from .caching import PAUSE, REPEATS, WORDS, try_cache
from .client import ROOM_TO_THINK, ROOMY, APIError, Client, describe, one_line, public
from .conformance import SHORT, run_checks
from .equality import LOOKS, PREDICTABLE, Sample, answer, collect, staged_test, together
from .fingerprint import (
    BASE,
    KNOWN_COUNTS,
    PROBES,
    SEPARATOR,
    Fingerprint,
    TokenCounter,
    bills,
    compare_bills,
    load_candidates,
    measure,
    score,
)
from .language import say
from .perf import profile
from .questions import Question
from .recording import Recording
from .report import Report
from .terminal import columns, fit
from .wire import WIRES

SECTIONS = {
    "tokenizer": "tokenizer fingerprint",
    "equality": "comparison with the reference",
    "known": "comparison with public models",
    "conformance": "API checks",
    "caching": "prompt caching",
    "context": "long prompts",
    "perf": "latency profile",
}

BRIEF = 64  # tokens: plenty for an answer of one or a few words
STARVED = 0.05  # share of answers that the limit ended before anything could be read

# Ways to ask for an answer without reasoning.  No endpoint knows all of them; those that it does
# not know are refused or ignored.
NO_REASONING: dict[str, list[dict[str, Any]]] = {
    "openai": [
        {"reasoning_effort": "none"},  # OpenAI, Gemini, Grok
        {"thinking": {"type": "disabled"}},  # DeepSeek, GLM, Kimi, Doubao
        {"enable_thinking": False},  # Qwen at Alibaba
        {"chat_template_kwargs": {"enable_thinking": False}},  # vLLM and SGLang
        {"reasoning": {"enabled": False}},  # OpenRouter
    ],
    "anthropic": [{"thinking": {"type": "disabled"}}],
    "responses": [{"reasoning": {"effort": "none"}}],
}


class Unfinished(Exception):
    """A part of the audit can't be completed; the message says why and what to do about it."""


@dataclass(frozen=True)
class Endpoint:
    """Where a model is served, and how to talk to it."""

    url: str
    model: str
    api: str = "openai"
    key: str | None = field(default=None, repr=False)
    key_env: str | None = None  # the environment variable that the key came from
    extra: Mapping[str, Any] = field(default_factory=dict)
    option: str = "--"  # how the command line's options for it begin

    def client(self, args: argparse.Namespace) -> Client:
        return Client(
            self.url,
            self.model,
            self.key,
            api=self.api,
            extra=self.extra,
            max_concurrency=args.concurrency,
            timeout=args.timeout,
            retries=args.retries,
            transport=args.transport,
        )


async def greet(client: Client) -> None:
    """One small request.  It also teaches the client which parameters the endpoint refuses."""
    try:
        await client.chat(SHORT, max_tokens=16, temperature=0)
    except APIError as exc:
        if exc.status not in (400, 422):
            raise
        # Some want room for reasoning, or refuse a parameter in words that nobody foresaw.
        await client.chat(SHORT, max_tokens=ROOM_TO_THINK)


async def advice(exc: BaseException, endpoint: Endpoint, args: argparse.Namespace) -> str:
    """What to try first, for errors that usually come from the command line."""
    if not isinstance(exc, APIError):
        return ""
    option = endpoint.option
    if exc.status in (401, 403):
        if endpoint.key:
            return say(" (check the key in {variable})", variable=endpoint.key_env)
        return say(
            " (no key was sent; name the variable that holds it with {option})",
            option=f"{option}api-key-env",
        )
    if endpoint.model.lower() in exc.body.lower() and (names := await offers(endpoint, args)):
        return say(" (it lists {names})", names=say(", ").join(names))
    address = "--base-url" if option == "--" else f"{option}url"
    if exc.moved_to:
        there = WIRES[endpoint.api].root(public(exc.moved_to))
        return say(" (it redirects to {url}: use that for {address})", url=there, address=address)
    if exc.status not in (200, 404, 405):
        return ""
    root = endpoint.url.rstrip("/")
    others = [(f"{option}api {api}", replace(endpoint, api=api)) for api in WIRES]
    if not httpx.URL(root).path.strip("/"):
        others.insert(0, (f"{address} {public(root)}/v1", replace(endpoint, url=f"{root}/v1")))
    for change, other in others:
        if other != endpoint and await works(other, args):
            return say(" (it does work with {change})", change=change)
    return say(
        " (check {model} and {address}, which usually ends in /v1)",
        model=f"{option}model",
        address=address,
    )


async def works(endpoint: Endpoint, args: argparse.Namespace) -> bool:
    async with endpoint.client(args) as client:
        client.retries = 0
        try:
            await greet(client)
        except (APIError, httpx.HTTPError):
            return False
        return True


async def offers(endpoint: Endpoint, args: argparse.Namespace) -> list[str]:
    """The names most like the one asked for that the endpoint lists."""
    async with endpoint.client(args) as client:
        try:
            names = [one_line(str(name)) for name in await client.models()]
        except (APIError, httpx.HTTPError, ValueError, AttributeError, TypeError):
            return []
    return difflib.get_close_matches(endpoint.model, names, 3, 0.4)


async def first_contact(client: Client, endpoint: Endpoint, args: argparse.Namespace) -> None:
    """Find out for the price of a request or two that nothing can work."""
    try:
        await greet(client)
    except (APIError, httpx.HTTPError) as exc:
        raise Unfinished(describe(exc) + await advice(exc, endpoint, args)) from exc


# -- answers to the questions ------------------------------------------------------


class Sampler:
    """Asks one endpoint the same questions again and again, as often as the test wants."""

    def __init__(
        self,
        client: Client,
        questions: Sequence[Question],
        *,
        max_tokens: int | None,  # None: find out what the answers need
        at_least: int = BRIEF,
        temperature: float = 1.0,
        seed: int = 0,
    ) -> None:
        self.client = client
        self.questions = questions
        self.fixed = max_tokens is not None
        self.max_tokens = max_tokens or at_least
        self.brief = all(q.about for q in questions)  # built-in ones want a word or two
        self.temperature = temperature
        self.seed = seed
        self.asked = 0  # times that every question was asked
        self.samples: list[Sample] = []
        self.failures: list[Exception] = []

    async def settle(self) -> None:
        """Ask one question, to find out early what can't work and how much room answers need."""
        reasons = False
        try:
            out = await self.client.chat(
                self.questions[0].messages, max_tokens=self.max_tokens, temperature=self.temperature
            )
            reasons = out.reasoned
        except APIError as exc:
            if exc.out_of_budget:
                if self.fixed:
                    raise Unfinished(
                        say(
                            "the model spends all of --max-tokens {n} on reasoning; rerun without "
                            "--max-tokens, or with a larger one",
                            n=self.max_tokens,
                        )
                    ) from exc
                reasons = True
            elif exc.status not in (400, 422):
                raise
            # Perhaps only this question is refused.  Sampling tolerates a few failures.
        refused = "temperature" in self.client.dropped and self.temperature != 1
        if refused or (self.client.no_greedy and self.temperature == 0):
            raise Unfinished(
                say(
                    "the endpoint refuses --temperature {value:g} and samples at its default, so "
                    "its answers would not be comparable: rerun with --temperature 1",
                    value=self.temperature,
                )
            )
        # The newest models of these two think whenever they like, even if not in this answer.
        may_reason = self.client.wire.name in ("anthropic", "responses") and self.brief
        if not self.fixed and (reasons or may_reason):
            self.max_tokens = max(self.max_tokens, ROOMY)

    @property
    def starved(self) -> bool:
        """The limit was found out automatically, and it is too small."""
        nothing = sum(s.cut_off and not s.text for s in self.samples)
        found_out = not self.fixed and self.max_tokens < ROOMY
        return found_out and nothing > STARVED * len(self.samples)

    def start_over(self) -> None:
        """Answers under different limits can't be compared."""
        self.max_tokens, self.asked, self.samples = ROOMY, 0, []

    async def up_to(self, times: int) -> list[Sample]:
        """All answers so far, ``times`` to every question if possible."""
        if times > self.asked:
            self.samples += await collect(
                self.client,
                self.questions,
                per_prompt=times - self.asked,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                order_seed=self.seed + times,
                failures=self.failures,
            )
            self.asked = times
        return self.samples


async def ask_all(samplers: Sequence[Sampler], times: int) -> list[list[Sample]]:
    """Let all of them get ``times`` answers to every question, within the same token limit."""
    answers = await together(*(s.up_to(times) for s in samplers))
    if any(s.starved for s in samplers):
        for s in samplers:
            s.start_over()
        answers = await together(*(s.up_to(times) for s in samplers))
    return answers


def check_answers(here: Sequence[Sample], there: Sequence[Sample] | None = None) -> None:
    for side, who in ((here, say("the endpoint")), (there, say("the reference"))):
        if side is not None and not any(s.text for s in side):
            raise Unfinished(
                say(
                    "all answers of {who} were empty, perhaps because reasoning uses up the token "
                    "limit; rerun with a larger --max-tokens, e.g. --max-tokens 8192",
                    who=who,
                )
            )


def sample_local(
    weights: str,
    questions: Sequence[Question],
    *,
    per_prompt: int,
    max_tokens: int,
    temperature: float,
    seed: int,
) -> Recording:
    """Let the real weights answer on this machine, with nanoserve."""
    from nanoserve import LLM, SamplingParams

    try:
        llm = LLM(weights)
    except Exception as exc:
        why = describe(exc)
        raise Unfinished(say("cannot load {weights}: {why}", weights=weights, why=why)) from exc
    chats = [q.messages for q in questions for _ in range(per_prompt)]
    params = [
        SamplingParams(max_tokens=max_tokens, temperature=temperature, seed=seed + i)
        for i in range(len(chats))
    ]
    samples = [
        Sample(
            i // per_prompt, answer(o.text), len(o.prompt_token_ids), o.finish_reason == "length"
        )
        for i, o in enumerate(llm.chat(chats, params))
    ]
    texts = [BASE, *(BASE + SEPARATOR + p.text for p in PROBES)]
    outs = llm.chat([Question(t).messages for t in texts], SamplingParams(max_tokens=1))
    base, *counts = (len(o.prompt_token_ids) for o in outs)
    added = {p.name: n - base for p, n in zip(PROBES, counts, strict=True)}
    return Recording(
        model=weights.replace("\\", "/").rstrip("/").rpartition("/")[2],
        host="local weights",
        api="openai",
        questions=list(questions),
        samples=samples,
        max_tokens=max_tokens,
        temperature=temperature,
        fingerprint=Fingerprint(added, True, base),
    )


async def record(args: argparse.Namespace) -> Recording:
    """Ask the real model, so that others can compare without a key for it."""
    if args.local:
        limit = args.max_tokens or BRIEF
        return sample_local(
            args.local,
            args.questions,
            per_prompt=args.samples_per_prompt,
            max_tokens=limit,
            temperature=args.temperature,
            seed=args.seed,
        )
    endpoint: Endpoint = args.endpoint
    async with endpoint.client(args) as client:
        await first_contact(client, endpoint, args)
        sampler = Sampler(
            client,
            args.questions,
            max_tokens=args.max_tokens,
            temperature=args.temperature,
            seed=args.seed,
        )
        await sampler.settle()
        [samples] = await ask_all([sampler], args.samples_per_prompt)
        check_answers(samples)
        fingerprint = await measure(client)
    return Recording(
        model=endpoint.model,
        host=httpx.URL(endpoint.url).host,
        api=endpoint.api,
        questions=list(args.questions),
        samples=samples,
        max_tokens=sampler.max_tokens,
        temperature=args.temperature,
        extra=dict(endpoint.extra),
        fingerprint=fingerprint,
    )


# -- the sections ------------------------------------------------------------------


async def without_reasoning(client: Client, question: Question) -> dict[str, Any] | None:
    """What to add to a request so that the model answers at once; None if nothing helps."""
    for switch in ({}, *NO_REASONING[client.wire.name]):
        try:
            out = await client.chat(
                question.messages, max_tokens=known.MAX_TOKENS, temperature=1.0, **switch
            )
        except APIError as exc:
            if exc.status in (400, 422):
                continue
            raise
        if answer(out.text) and not out.reasoned and not out.cut_off:
            return switch
    return None


class Audit:
    """One endpoint's audit.  Each section fills in its part of the report."""

    def __init__(self, args: argparse.Namespace, client: Client, report: Report) -> None:
        self.args = args
        self.client = client
        self.report = report
        self.counters: dict[str, TokenCounter] = {}
        # (prompt, tokens billed) here and at the reference, for all prompts that both were sent
        self.bills: tuple[list[tuple[Hashable, int | None]], ...] = ([], [])

    def load_tokenizers(self) -> None:
        """The candidates beyond the built-in ones, whose counts are known."""
        specs = dict(self.args.candidates)
        if self.args.claimed:
            name, spec = self.args.claimed
            self.report.claimed_tokenizer = name
            if name not in KNOWN_COUNTS:
                specs.setdefault(name, spec)
        self.counters, self.report.tokenizer_errors = load_candidates(specs)

    async def tokenizer(self) -> None:
        self.load_tokenizers()
        fingerprint = await measure(self.client)
        self.report.fingerprint = fingerprint
        self.report.matches = score(fingerprint, {**KNOWN_COUNTS, **self.counters})
        self.bills[0].extend(bills(fingerprint))

    async def equality(self) -> None:
        args, report = self.args, self.report
        fixed: Recording | None = args.recording
        settings: dict[str, Any] = {
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
        }
        if fixed:
            settings["at_least"] = fixed.max_tokens
        # Whatever can go wrong with the reference should do so before the endpoint is sampled.
        looks = [args.samples_per_prompt] if args.samples_per_prompt else LOOKS
        ours = Sampler(self.client, args.questions, seed=args.seed, **settings)
        await ours.settle()
        if args.reference_local:
            fixed = sample_local(
                args.reference_local,
                args.questions,
                per_prompt=2 * looks[-1],
                max_tokens=ours.max_tokens,
                temperature=args.temperature,
                seed=args.seed,
            )
        if fixed:
            report.reference = fixed.describe()
            await self.compare(ours, looks, None, fixed.samples)
            if fixed.fingerprint:
                self.bills[1].extend(bills(fixed.fingerprint))
            return
        source: Endpoint = args.reference
        host = httpx.URL(source.url).host
        report.reference = say("{model} at {host}", model=source.model, host=host)
        async with source.client(args) as client:
            theirs = Sampler(client, args.questions, seed=args.seed + 1, **settings)
            try:
                await theirs.settle()
                if "tokenizer" in args.sections:
                    self.bills[1].extend(bills(await measure(client)))
            except (APIError, httpx.HTTPError, Unfinished) as exc:
                why = str(exc) if isinstance(exc, Unfinished) else describe(exc)
                why += await advice(exc, source, args)
                raise Unfinished(say("the reference does not work: {why}", why=why)) from exc
            await self.compare(ours, looks, theirs)

    async def compare(
        self,
        ours: Sampler,
        looks: Sequence[int],
        theirs: Sampler | None,  # a reference that answers now
        answered: Sequence[Sample] = (),  # or one that has answered already
    ) -> None:
        args = self.args

        async def draw(times: int) -> tuple[Sequence[Sample], Sequence[Sample]]:
            if theirs is None:
                [here], there = await ask_all([ours], times), answered
            else:
                theirs.max_tokens = ours.max_tokens = max(theirs.max_tokens, ours.max_tokens)
                here, there = await ask_all([ours, theirs], times)
            check_answers(here, there)
            return here, there

        result = await staged_test(
            draw,
            looks=looks,
            alpha=args.alpha,
            seed=args.seed,
            length=args.length,
            num_permutations=args.num_permutations,
            questions=args.questions,
        )
        lost = len(theirs.failures) if theirs else 0
        result.failed = {"audit": len(ours.failures), "reference": lost}
        # A distance has the same meaning only for the same kind of question and of answers.
        same_kind = args.temperature == 1 and all(q.about for q in args.questions)
        result.calibrated = same_kind and result.self_similarity >= PREDICTABLE
        self.report.equality = result
        sides = ours.samples, theirs.samples if theirs else answered
        for bill, samples in zip(self.bills, sides, strict=True):
            bill.extend((args.questions[s.prompt_id].text, s.prompt_tokens) for s in samples)

    async def known(self) -> None:
        library = known.library()
        rng = random.Random(self.args.seed)
        numbers = sorted(rng.sample(range(len(library.questions)), known.ASKED))
        chosen = [library.questions[i] for i in numbers]
        switch = await without_reasoning(self.client, chosen[0])
        samples = await collect(
            self.client,
            chosen,
            per_prompt=known.TIMES,
            max_tokens=ROOMY if switch is None else known.MAX_TOKENS,
            order_seed=self.args.seed,
            failures=[],
            **(switch or {}),
        )
        self.report.identity = known.identify(
            [replace(s, prompt_id=numbers[s.prompt_id]) for s in samples],
            self.args.known or self.args.model,
            alpha=self.args.alpha,
            num_permutations=self.args.num_permutations,
            seed=self.args.seed,
        )

    async def conformance(self) -> None:
        self.report.checks = await run_checks(self.client)

    async def caching(self) -> None:
        pause = 0.0 if self.args.transport else PAUSE  # nothing to wait for in this process
        self.report.caching = await try_cache(self.client, seed=self.args.seed, pause=pause)

    async def context(self) -> None:
        thinks = self.client.reasoning or self.client.wire.name != "openai"
        self.report.context = await context.try_context(
            self.client,
            self.args.context,
            seed=self.args.seed,
            **({"max_tokens": ROOMY} if thinks else {}),
        )

    async def perf(self) -> None:
        levels, tokens = self.args.levels, self.args.perf_max_tokens
        self.report.perf = await profile(self.client, levels, max_tokens=tokens)

    async def section(self, name: str) -> None:
        errors = self.report.errors
        print(f"{say(SECTIONS[name])} ...", end=" ", file=sys.stderr, flush=True)
        start = time.perf_counter()
        try:
            await getattr(self, name)()
        except (APIError, httpx.HTTPError) as exc:
            errors[name] = describe(exc)
        except (Unfinished, ValueError) as exc:
            errors[name] = str(exc)
        except Exception as exc:  # a bug: say where, but keep what the others found
            traceback.print_exc()
            errors[name] = describe(exc)
        took = time.perf_counter() - start
        failed = say("not completed ({n:.0f} s)", n=took)
        print(failed if name in errors else say("done ({n:.0f} s)", n=took), file=sys.stderr)


async def run(args: argparse.Namespace) -> Report:
    """Audit ``args.endpoint``."""
    endpoint: Endpoint = args.endpoint
    report = Report(public(endpoint.url), endpoint.model, endpoint.api, seed=args.seed)
    async with endpoint.client(args) as client:
        audit = Audit(args, client, report)
        try:
            await first_contact(client, endpoint, args)
        except Unfinished as exc:
            report.errors["endpoint"] = str(exc)
        else:
            for name in SECTIONS:
                if name in args.sections:
                    await audit.section(name)
        report.bill = compare_bills(*audit.bills)
        report.requests_sent = client.requests_sent
        report.tokens_used = dict(client.tokens_used)
        report.adaptations = dict(client.adaptations)
    return report


# -- what it would cost ------------------------------------------------------------


# Requests of the API checks, and the tokens of their prompts and answers, by format.  Claude adds
# some 290 tokens of its own to a prompt with tools, and thinks in three requests.
CHECKS_COST = {
    "openai": (28, 1100, 800),
    "anthropic": (28, 3000, 2500),
    "responses": (22, 1000, 700),
}


def _rough(text: str) -> float:
    """About how many tokens a message has, chat template included."""
    return 8 + sum(0.25 if c < "\x80" else 0.5 if c < "\u2e80" else 1 for c in text)


def plan(args: argparse.Namespace) -> str:
    """What the audit would send, as a table."""
    asked = args.samples_per_prompt or LOOKS[-1]
    library = known.library().questions
    usual = sum(_rough(q.system + q.text) for q in library) / len(library)
    probes = [BASE, BASE, *(BASE + SEPARATOR + p.text for p in PROBES)]
    streams = sum(max(2 * level, 4) for level in args.levels)
    costs: dict[str, tuple[float, ...]] = {
        "tokenizer": (len(probes), sum(map(_rough, probes)), len(probes)),
        "equality": (
            asked * len(args.questions),
            asked * sum(_rough(q.text) for q in args.questions),
            asked * len(args.questions) * 5,
        ),
        "known": (
            known.ASKED * known.TIMES + 1,
            known.ASKED * known.TIMES * usual,
            known.ASKED * known.TIMES * 4,
        ),
        "conformance": CHECKS_COST[args.endpoint.api],
        "caching": (1 + REPEATS, (1 + REPEATS) * WORDS, 1 + REPEATS),
        "context": (2, context.SHORT + args.context + 2 * 150, 2 * 100),
        "perf": (streams, streams * 25, streams * args.perf_max_tokens),
    }
    rows = [(say(SECTIONS[name]), costs[name]) for name in args.sections]
    rows.append((say("in all"), tuple(map(sum, zip(*(cost for _, cost in rows), strict=True)))))
    host = httpx.URL(args.endpoint.url).host
    titles = (say("requests"), say("prompt tokens"), say("answer tokens"))

    def row(name: str, cells: Iterable[str]) -> str:
        return fit(name, 32) + "".join(" " * (16 - columns(cell)) + cell for cell in cells)

    lines = [
        say("{model} at {host} would get about:", model=args.endpoint.model, host=host),
        "",
        row("", titles),
        *(row(name, (f"{n:,.0f}" for n in cost)) for name, cost in rows),
        "",
    ]
    if "equality" in args.sections:
        if args.samples_per_prompt:
            text = say("The comparison asks every question as often as --samples-per-prompt says.")
        else:
            text = say(
                "The comparison ends after 30% of its requests if the difference is clear by then."
            )
        lines.append(text)
        if args.reference:
            lines.append(say("The reference gets as many of its requests."))
    if "context" in args.sections:
        lines.append(
            say(
                "The long prompt is sent up to three times if the model leaves out parts of it, "
                "and up to five times if some of its answers don't end either."
            )
        )
    lines.append(say("A model that reasons before it answers uses many more answer tokens."))
    return "\n".join(lines)
