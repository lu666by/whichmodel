"""Model equality testing: do two endpoints sample from the same distribution?

The question "is this API serving model X?" becomes a two-sample test.  Ask
the endpoint under audit and a trusted source of model X the same questions,
several times each, and compare the answers.  If both are the same model, run
the same way, then it does not matter which side an answer came from.

The comparison follows Gao, Liang & Guestrin, *Model Equality Testing: Which
Model Is This API Serving?* (ICLR 2025).  The statistic is a maximum mean
discrepancy (MMD): answers to the same question are more alike within a side
than between the sides if the sides differ.  Two answers are as alike as the
share of positions, out of the longer one's, that hold the same character.
The p-value comes from shuffling the two sides' answers within each question,
which is exact under the null hypothesis whatever the similarity.

A substituted model, a quantized one, a different system prompt or sampling
temperature all shift the distribution of the answers.  How much they do is
the *distance*, the part of the MMD that is not due to chance.
"""

from __future__ import annotations

import asyncio
import random
from collections import Counter
from collections.abc import Awaitable, Callable, Coroutine, Sequence
from dataclasses import dataclass, field
from typing import Any, TypeVar

import httpx
import numpy as np

from .client import APIError, Client, describe
from .language import say
from .questions import Question

T = TypeVar("T")

# The test is run as soon as every question has this many answers, and ends the audit if it finds
# a difference.  Each look may use up its share of alpha, so that all of them together raise a
# false alarm no more often than alpha says.
LOOKS = (3, 6, 10)
SHARES = (0.2, 0.3, 0.5)
# Characters compared, about as many as 64 tokens have.  Most answers are a word or two, but a
# small model may ramble: SmolLM2-360M in the place of SmolLM2-135M was found in 44% of audits
# with 50 characters, and in 82% with 200.
LENGTH = 200
# A few lost samples cost a little power; more mean that something is wrong.
MAX_FAILED = 0.2
# Distances measured on 136 public models (benchmarks/real_models.py): a model and its own
# recording were farther apart than the first in 0.4% of audits, and 92% of all pairs of models
# were farther apart than the second.
NEAR, FAR = 0.06, 0.2
# How alike two answers of a model to the same question have to be, on average, for these to mean
# something.  They were 0.17 for the least predictable of 167 public models and 0.59 for the
# median one, and 0.03 for a model of 135 million parameters that does not do what it is told.
PREDICTABLE = 0.1


@dataclass(frozen=True)
class Sample:
    prompt_id: int
    text: str
    prompt_tokens: int | None = None  # billed for the question
    cut_off: bool = False  # the token limit ended it
    reasoned: bool = False  # the model thought before it answered


@dataclass
class Look:
    """The test, once every question had ``answers`` answers from the endpoint."""

    answers: int
    n_audit: int
    n_reference: int
    p_value: float
    alpha: float  # this look's share

    @property
    def reject(self) -> bool:
        return self.p_value <= self.alpha


@dataclass
class Null:
    """What the statistic looks like when the sides are shuffled, and what it really was."""

    counts: list[int]  # a histogram from ``low`` to ``high``
    low: float
    high: float
    observed: float


@dataclass
class Evidence:
    """One question and how often each side gave which answer, most frequent first."""

    question: str
    about: str
    distance: float
    audit: list[tuple[str, int]]
    reference: list[tuple[str, int]]


@dataclass
class EqualityResult:
    statistic: float  # the distance: mean over questions of the unbiased MMD^2 between the sides
    p_value: float
    alpha: float
    n_audit: int
    n_reference: int
    num_prompts: int
    length: int
    num_permutations: int
    per_prompt: dict[int, float] = field(default_factory=dict)  # distance on each question
    # For "audit" and "reference": the share of answers without any text, the share of answers
    # that came after reasoning, and the number of requests that failed while sampling.
    empty_rate: dict[str, float] = field(default_factory=dict)
    reasoned_rate: dict[str, float] = field(default_factory=dict)
    failed: dict[str, int] = field(default_factory=dict)
    looks: list[Look] = field(default_factory=list)
    null: Null | None = None
    evidence: list[Evidence] = field(default_factory=list)  # the most different question first
    self_similarity: float = 1.0  # of two answers of the reference to the same question, on average
    # The questions are of the kinds, and the settings those, that the distances of real models
    # were measured with.
    calibrated: bool = False

    @property
    def reject(self) -> bool:
        """True when the samples are unlikely to come from the same model."""
        return self.p_value <= self.alpha

    def summary(self) -> str:
        verdict = (
            "DIFFERENT: the endpoint does not answer like the reference"
            if self.reject
            else "no difference found"
        )
        return f"{verdict} (p = {self.p_value:.2g}, distance {self.statistic:.3f})"


def answer(text: str) -> str:
    """The answer alone, without the reasoning that some endpoints leave in front of it.

    Whether the reasoning is returned, and where, is a matter of how a model is served.  The
    chat template may already have written the opening ``<think>``.
    """
    before, closed, after = text.partition("</think>")
    if closed:
        return after.strip()
    return "" if before.lstrip().startswith("<think>") else before.strip()


def similarity(texts: Sequence[str], length: int = LENGTH) -> np.ndarray:
    """How alike any two texts are: positions with the same character / the longer one's length."""
    points = [[ord(c) for c in text[:length]] for text in texts]
    chars = np.full((len(texts), max(map(len, points), default=0)), -1, dtype=np.int32)
    for row, line in enumerate(points):
        chars[row, : len(line)] = line
    size = (chars >= 0).sum(axis=1)
    same = np.zeros((len(texts), len(texts)))
    for column in chars.T:
        same += (column[:, None] == column[None, :]) & (column[:, None] >= 0)
    longer = np.maximum(size[:, None], size[None, :])
    return np.where(longer > 0, same / np.maximum(longer, 1), 1.0)  # two empty texts are alike


def _mmd2(gram: np.ndarray, labels: np.ndarray, biased: bool) -> np.ndarray:
    """MMD^2 for each row of ``labels`` ([B, N], 1 = audit).

    Without bias it is zero on average when the sides are the same.  The biased one, which counts
    every text as like itself, is steadier when one side is small, and makes the better test.
    """
    x = labels.astype(np.float64)
    n = x.sum(axis=1)
    m = labels.shape[1] - n
    k1 = gram.sum(axis=1)  # K @ 1
    xk = x @ gram
    xkx = (xk * x).sum(axis=1)
    xk1 = x @ k1
    xky = xk1 - xkx
    yky = k1.sum() - 2 * xk1 + xkx
    if biased:
        xx, yy = xkx / n**2, yky / m**2
    else:
        diag = np.diag(gram)
        xx = (xkx - x @ diag) / (n * (n - 1))
        yy = (yky - (1 - x) @ diag) / (m * (m - 1))
    return np.asarray(xx + yy - 2 * xky / (n * m))


def mmd_test(
    audit: Sequence[Sample],
    reference: Sequence[Sample],
    *,
    length: int = LENGTH,
    num_permutations: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
    questions: Sequence[Question] = (),
) -> EqualityResult:
    """Two-sample MMD test with permutations within each question.

    Answers are compared only with answers to the same question, and the statistic is the average
    over questions.  Its null distribution comes from shuffling the audit/reference labels within
    each question, which is exact under the null for any similarity.  Questions with fewer than
    two answers on either side are left out.
    """
    sides: dict[int, tuple[list[str], list[str]]] = {}
    for s in audit:
        sides.setdefault(s.prompt_id, ([], []))[0].append(s.text)
    for s in reference:
        sides.setdefault(s.prompt_id, ([], []))[1].append(s.text)
    usable = {p: v for p, v in sorted(sides.items()) if len(v[0]) >= 2 and len(v[1]) >= 2}
    if not usable:
        raise ValueError(say("need at least two answers on each side to at least one question"))

    rng = np.random.default_rng(seed)
    per_prompt: dict[int, float] = {}
    evidence = []
    observed, null, alike = 0.0, np.zeros(num_permutations), 0.0
    for p, (a, r) in usable.items():
        gram = similarity([*a, *r], length)
        own = gram[len(a) :, len(a) :]
        alike += float(own.sum() - np.trace(own)) / (len(r) * (len(r) - 1)) / len(usable)
        labels = np.zeros(len(a) + len(r), dtype=np.int8)
        labels[: len(a)] = 1
        per_prompt[p] = float(_mmd2(gram, labels[None, :], biased=False)[0])
        observed += float(_mmd2(gram, labels[None, :], biased=True)[0]) / len(usable)
        # In portions, so that thousands of answers don't fill the memory.
        for start in range(0, num_permutations, 1000):
            rows = min(1000, num_permutations - start)
            shuffled = rng.permuted(np.tile(labels, (rows, 1)), axis=1)
            null[start : start + rows] += _mmd2(gram, shuffled, biased=True) / len(usable)
        about = questions[p] if p < len(questions) else Question("")
        tallies = [Counter(side).most_common() for side in (a, r)]
        evidence.append(Evidence(about.text, about.about, per_prompt[p], *tallies))
    p_value = float((1 + np.sum(null >= observed - 1e-9)) / (1 + num_permutations))
    low, high = float(np.min(null)), float(np.max(null))
    high = max(high, low + 1e-6)  # if all answers are the same, so are all shuffles
    counts, _ = np.histogram(null, bins=24, range=(low, high))

    def rates(of: Callable[[Sample], bool]) -> dict[str, float]:
        both = {"audit": audit, "reference": reference}
        return {name: sum(map(of, side)) / max(1, len(side)) for name, side in both.items()}

    return EqualityResult(
        statistic=float(np.mean(list(per_prompt.values()))),
        p_value=p_value,
        alpha=alpha,
        n_audit=len(audit),
        n_reference=len(reference),
        num_prompts=len(usable),
        length=length,
        num_permutations=num_permutations,
        per_prompt=per_prompt,
        empty_rate=rates(lambda s: not s.text.strip()),
        reasoned_rate=rates(lambda s: s.reasoned),
        self_similarity=alike,
        null=Null(counts.tolist(), low, high, observed),
        evidence=sorted(evidence, key=lambda e: -e.distance),
    )


Draw = Callable[[int], Awaitable[tuple[Sequence[Sample], Sequence[Sample]]]]


async def staged_test(
    draw: Draw,
    *,
    looks: Sequence[int] = LOOKS,
    alpha: float = 0.01,
    seed: int = 0,
    **options: Any,
) -> EqualityResult:
    """Test after every look, and stop as soon as one of them finds a difference.

    ``draw(n)`` returns all answers so far, at least ``n`` of the endpoint's to every question.
    The p-value of the result counts all the looks: it is at most ``alpha`` exactly if one of
    them found a difference, which happens with a probability of at most ``alpha`` if there is
    none (the union bound over the looks).
    """
    shares = SHARES if len(looks) == len(SHARES) else (1 / len(looks),) * len(looks)
    seen: list[Look] = []
    adjusted = 1.0
    for k, (answers, share) in enumerate(zip(looks, shares, strict=True)):
        audit, reference = await draw(answers)
        result = mmd_test(audit, reference, alpha=alpha, seed=seed + k, **options)
        seen.append(Look(answers, len(audit), len(reference), result.p_value, alpha * share))
        adjusted = min(adjusted, result.p_value / share)
        if seen[-1].reject:
            adjusted = min(adjusted, alpha)  # whatever the rounding
            break
    result.p_value, result.looks = adjusted, seen
    return result


# -- collecting samples -------------------------------------------------------


async def together(*jobs: Coroutine[Any, Any, T]) -> list[T]:
    """All of them at once.  If one fails, the others are stopped before they cost more."""
    tasks = [asyncio.ensure_future(job) for job in jobs]
    try:
        return await asyncio.gather(*tasks)
    finally:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)


async def collect(
    client: Client,
    questions: Sequence[Question],
    *,
    per_prompt: int,
    max_tokens: int = 64,
    temperature: float = 1.0,
    order_seed: int = 0,
    failures: list[Exception] | None = None,
    **params: Any,
) -> list[Sample]:
    """Ask every question ``per_prompt`` times, in a shuffled order.

    A request that fails is an error, unless ``failures`` is given: then it costs
    one sample, and its exception is appended to that list.  Sampling still stops
    when more than ``MAX_FAILED`` of all requests have failed.  ``params`` are
    added to every request.
    """
    jobs = [i for i in range(len(questions)) for _ in range(per_prompt)]
    random.Random(order_seed).shuffle(jobs)  # spread the questions over time and batches
    failed = 0

    async def one(i: int) -> Sample | None:
        nonlocal failed
        try:
            out = await client.chat(
                questions[i].messages, max_tokens=max_tokens, temperature=temperature, **params
            )
        except (APIError, httpx.HTTPError) as exc:
            if failures is None:
                raise
            failures.append(exc)
            failed += 1
            if failed > MAX_FAILED * len(jobs):
                raise ValueError(
                    say(
                        "stopped sampling: {failed} of {count} requests had already failed, the "
                        "last one with {why}",
                        failed=failed,
                        count=len(jobs),
                        why=describe(exc),
                    )
                ) from exc
            return None
        return Sample(i, answer(out.text), out.prompt_tokens, out.cut_off, out.reasoned)

    return [s for s in await together(*map(one, jobs)) if s is not None]
