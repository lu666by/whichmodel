"""Public models: how they answer, and what they bill.  An audit without a key for the real one.

``known.json.gz`` holds what 167 public models answered to 60 questions, about 30 times each, and
how many tokens 434 hosts billed for these questions.  The data are Tomáš Bruckner's (2026,
https://doi.org/10.5281/zenodo.21278557, CC BY 4.0); ``benchmarks/build_known.py`` packs them.

Whoever asks an endpoint some of the same questions learns two things:

* Which of these models it answers like.  They are ranked by how likely its answers are for each
  of them; the best ones, and the model that the endpoint claims to be, are put to the same exact
  test as a reference (see ``equality``).
* Which tokenizer counts its prompts, because the chat template adds the same to every question.
  This works for Claude, Gemini and Grok too, whose tokenizers nobody else has.  What is billed
  on top of the usual count is text that somebody added.

The limits: the questions are public, so an endpoint could send just these to the real model; the
answers are from July 2026, without reasoning; and models that came later are not among them.
"""

from __future__ import annotations

import gzip
import json
import math
import re
import statistics
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache, cached_property
from importlib import resources

from .equality import EqualityResult, Sample, mmd_test
from .questions import Question

ASKED, TIMES = 30, 2  # questions of the library that an audit asks, and how often each
MAX_TOKENS = 16  # as in the study, which left out what this limit cut off
FEWEST = 20  # usable answers, or bills, below which nothing is said
# The bills of two hosts with the same tokenizer differ by the same number for nearly all questions,
# with different tokenizers for 75% at most and usually for less than half.
SAME_TOKENIZER = 0.9
SHOWN = 5  # models in the ranking
SMOOTHING = 2.0
# Names that stand for whatever their vendor makes them stand for.  The library knows what that
# was at OpenRouter in July 2026, which says little about the same name elsewhere.
MOVING = frozenset({"deepseek-chat", "gpt-5-chat", "mistral-large", "qwen-plus", "qwen3-max"})


def _plain(name: str) -> str:
    """``anthropic/claude-opus-4.8:beta`` -> ``claude-opus-4-8``."""
    return re.sub(r"[._ ]+", "-", name.lower().rpartition("/")[2].partition(":")[0])


@dataclass(frozen=True)
class Model:
    name: str  # as at OpenRouter: vendor/model
    answers: tuple[Counter[str], ...]  # to each question
    bills: tuple[tuple[int, int], ...]  # (tokenizer, tokens added to each question) at its hosts

    @property
    def vendor(self) -> str:
        return self.name.partition("/")[0]

    @cached_property
    def samples(self) -> list[Sample]:
        return [Sample(q, text) for q, c in enumerate(self.answers) for text in c.elements()]


@dataclass(frozen=True)
class Library:
    collected: tuple[str, str]  # first and last day
    questions: list[Question]
    tokenizers: list[dict[int, int]]  # question -> tokens billed for it
    models: dict[str, Model]

    def find(self, name: str) -> Model | None:
        """The model that an endpoint calls ``name``, however it spells it."""
        if name in self.models:
            return self.models[name]
        plain = _plain(name)
        undated = re.sub(r"-(\d{8}|\d{4}-\d{2}-\d{2})$", "", plain)
        names = {_plain(m): m for m in reversed(self.models)}
        hit = names.get(plain) or names.get(undated)
        return self.models[hit] if hit and _plain(hit) not in MOVING else None

    def vendors(self, name: str) -> set[str]:
        """Who makes the models that are called like ``name``: ``claude-opus-9`` -> anthropic."""
        makers: dict[str, set[str]] = {}
        for model in self.models.values():
            if word := re.match(r"[a-z]{2,}", _plain(model.name)):
                makers.setdefault(word[0], set()).add(model.vendor)
        found = [(m.start(), w) for w in makers if (m := re.search(rf"\b{w}", _plain(name)))]
        return makers[min(found)[1]] if found else set()

    def users(self, tokenizer: int) -> list[Model]:
        """The models whose prompts at least one host counted with this tokenizer."""
        return [m for m in self.models.values() if tokenizer in dict(m.bills)]


@cache
def library() -> Library:
    packed = resources.files(__package__).joinpath("known.json.gz").read_bytes()
    data = json.loads(gzip.decompress(packed))
    return Library(
        collected=(data["collected"][0], data["collected"][1]),
        questions=[Question(q["text"], q["about"], q["system"]) for q in data["questions"]],
        tokenizers=[
            {q: n for q, n in enumerate(counts) if n is not None} for counts in data["tokenizers"]
        ],
        models={
            name: Model(
                name,
                tuple(Counter(a) for a in m["answers"]),
                tuple((number, added) for number, added in m["bills"]),
            )
            for name, m in data["models"].items()
        },
    )


# -- the answers -----------------------------------------------------------------


def likelihoods(samples: Sequence[Sample], known: Library) -> dict[str, float]:
    """How likely these answers are for every model, as a logarithm.

    A model may well give an answer that it did not give in 30 tries.  So every model's shares are
    mixed with those of all models together: an answer that others give too counts against it less
    than one that nobody ever gave.
    """
    asked = Counter((s.prompt_id, s.text) for s in samples)
    shares: Counter[tuple[int, str]] = Counter()
    for model in known.models.values():
        for q, text in asked:
            answers = model.answers[q]
            shares[q, text] += answers[text] / max(1, answers.total())  # type: ignore[assignment]
    usual = {cell: (share + 0.05) / (len(known.models) + 1) for cell, share in shares.items()}

    def of(model: Model) -> float:
        total = 0.0
        for (q, text), times in asked.items():
            answers = model.answers[q]
            expected = SMOOTHING * usual[q, text]
            total += times * math.log((answers[text] + expected) / (answers.total() + SMOOTHING))
        return total

    return {name: of(model) for name, model in known.models.items()}


# -- the bill --------------------------------------------------------------------


@dataclass
class Bill:
    """Which tokenizers explain what was billed for the questions."""

    compared: int  # questions with a bill
    fits: dict[int, int]  # tokenizer -> tokens billed on top of it for every question
    mixed: int = 0  # questions that were billed sometimes one way and sometimes another

    def added(self, model: Model) -> int | None:
        """Tokens that the model's own hosts do not bill, or None if they count differently."""
        gaps = [self.fits[t] - usual for t, usual in model.bills if t in self.fits]
        return min(gaps, key=abs) if gaps else None


def usual_gap(
    here: Mapping[int, int], there: Mapping[int, int], questions: Sequence[Question]
) -> tuple[float, int]:
    """``(share of the questions it holds for, tokens that every question costs more here)``.

    A chat template adds the same to every question, but where the system prompt meets the
    question a token more or less can come out of it.  So each system prompt has its own gap.
    """
    gaps: dict[str, Counter[int]] = {}
    for q in here.keys() & there.keys():
        gaps.setdefault(questions[q].system, Counter())[here[q] - there[q]] += 1
    usual = [c.most_common(1)[0] for c in gaps.values()]
    if not usual:
        return 0.0, 0
    explained = sum(times for _, times in usual) / sum(c.total() for c in gaps.values())
    return explained, statistics.median_low(gap for gap, times in usual for _ in range(times))


def read_bill(samples: Sequence[Sample], known: Library) -> Bill | None:
    billed: dict[int, Counter[int]] = {}
    for s in samples:
        if s.prompt_tokens is not None:
            billed.setdefault(s.prompt_id, Counter())[s.prompt_tokens] += 1
    usual = {q: tokens.most_common(1)[0][0] for q, tokens in billed.items()}
    if len(usual) < FEWEST:
        return None
    fits = {}
    for number, counts in enumerate(known.tokenizers):
        explained, added = usual_gap(usual, counts, known.questions)
        if explained >= SAME_TOKENIZER:
            fits[number] = added
    return Bill(len(usual), fits, sum(len(tokens) > 1 for tokens in billed.values()))


# -- both together ------------------------------------------------------------------


@dataclass
class Candidate:
    name: str
    p_value: float  # of the test whether the endpoint answers like this model
    distance: float
    behind: float  # how much less likely the answers are than for the best model, as a logarithm
    added: int | None  # tokens billed on top of what its hosts bill; None: counted differently


@dataclass
class Identity:
    """What the library says about an endpoint."""

    asked: int  # answers that were asked for
    answers: int  # those that could be compared
    reasoned: int  # of them, given after reasoning, which the study had switched off
    claimed: str | None  # the library's name of the model that the endpoint claims to be
    vendors: list[str]  # who makes models with names like the claimed one
    ranking: list[Candidate] = field(default_factory=list)  # best first
    test: EqualityResult | None = None  # against the claimed model, or else the best one
    bill: Bill | None = None
    alpha: float = 0.01
    collected: tuple[str, str] = ("", "")

    def candidate(self, name: str | None) -> Candidate | None:
        return next((c for c in self.ranking if c.name == name), None)

    def fitting(self) -> list[Candidate]:
        """The models that the answers do not speak against, best first."""
        return [c for c in self.ranking if c.p_value > self.alpha]


def identify(
    samples: Sequence[Sample],
    claims: str,
    *,
    known: Library | None = None,
    alpha: float = 0.01,
    num_permutations: int = 10_000,
    seed: int = 0,
) -> Identity:
    """Compare the answers to questions of the library with those of its models."""
    known = known or library()
    claimed = known.find(claims)
    usable = [s for s in samples if s.text and not s.cut_off]  # as in the study
    found = Identity(
        asked=len(samples),
        answers=len(usable),
        reasoned=sum(s.reasoned for s in usable),
        claimed=claimed.name if claimed else None,
        vendors=sorted({claimed.vendor} if claimed else known.vendors(claims)),
        bill=read_bill(samples, known),
        alpha=alpha,
        collected=known.collected,
    )
    if len(usable) < FEWEST:
        return found
    likely = likelihoods(usable, known)
    ranked = sorted(likely, key=lambda name: -likely[name])
    chosen = ranked[:SHOWN]
    if claimed and claimed.name not in chosen:
        chosen.append(claimed.name)
    asked = {s.prompt_id for s in usable}
    tests = {}
    for name in chosen:
        model = known.models[name]
        theirs = [s for s in model.samples if s.prompt_id in asked]
        tests[name] = test = mmd_test(
            usable,
            theirs,
            alpha=alpha,
            num_permutations=num_permutations,
            seed=seed,
            questions=known.questions,
        )
        found.ranking.append(
            Candidate(
                name,
                test.p_value,
                test.statistic,
                likely[ranked[0]] - likely[name],
                found.bill.added(model) if found.bill else None,
            )
        )
    found.test = tests[claimed.name if claimed else ranked[0]]
    return found
