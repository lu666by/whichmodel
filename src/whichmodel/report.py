"""What the audit found: the verdict, the findings, and Markdown and JSON reports of them."""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Sequence
from typing import Any

import httpx

from . import __version__
from .caching import Caching
from .client import one_line
from .conformance import CheckResult
from .context import Context
from .equality import FAR, NEAR, PREDICTABLE, EqualityResult, Evidence, Null
from .fingerprint import TEMPLATE, BillCheck, Fingerprint, Match, unexplained
from .known import Candidate, Identity, library
from .language import say
from .perf import LevelResult
from .questions import label
from .recording import now
from .wire import WIRES

ICONS = {"pass": "✅", "warn": "⚠️", "fail": "❌", "info": "ℹ️", "error": "💥"}
ORDER = ("fail", "error", "warn", "pass", "info")

# What the sections are about, for those that could not be completed.
TOPICS = {
    "tokenizer": "Tokenizer",
    "equality": "Answers",
    "known": "Known models",
    "conformance": "API",
    "caching": "Caching",
    "context": "Long prompts",
    "perf": "Speed",
}

DIFFERENT, SAME, NOTHING = "DIFFERENT", "NO DIFFERENCE FOUND", "NO VERDICT"


@dataclasses.dataclass
class Finding:
    status: str  # "pass", "warn", "fail", "info" or "error"
    topic: str
    text: str
    counts: bool = True  # for --strict; that a section broke off is told by the exit status 1


def line(text: str) -> str:
    """Text that may come from the endpoint, on one line and without markup of its own."""
    return one_line(text).replace("|", "\\|").replace("<", "&lt;")


def shorten(text: str, most: int = 32) -> str:
    text = one_line(text)
    return text if len(text) <= most else text[: most - 1] + "…"


def _code(text: str) -> str:
    """An answer as code, whatever it contains."""
    if not text.strip():
        return say("(empty)")
    return f"`{shorten(text).replace('`', 'ˋ').replace('|', '¦')}`"


def _names(names: Sequence[str], most: int = 3) -> str:
    """``a, b and c``, or ``a, b, c and 4 more``."""
    shown, comma = list(names[:most]), say(", ")
    if len(names) > most:
        return say("{names} and {n} more", names=comma.join(shown), n=len(names) - most)
    if len(shown) < 2:
        return "".join(shown)
    return say("{names} and {last}", names=comma.join(shown[:-1]), last=shown[-1])


def _short(model: str) -> str:
    """The name without the vendor's, which no two models in the library share."""
    return model.rpartition("/")[2]


def _tokens(count: int) -> str:
    return say("1 token") if count == 1 else say("{n:,} tokens", n=count)


def hundredths(distance: float) -> str:
    """Two decimals, and never ``-0.00``."""
    return f"{round(distance, 2) + 0.0:.2f}"


def how_far(distance: float) -> str:
    """What a distance means, by the measurements in ``benchmarks/real_models.py``."""
    if distance >= FAR:
        return say("as far apart as different models usually are")
    if distance >= NEAR:
        return say(
            "less than between most models: the same one run differently (quantised, another chat "
            "template, other settings), or another one behind a part of the requests"
        )
    return say("a small difference, like that between two ways to run the same model")


@dataclasses.dataclass
class Report:
    base_url: str
    model: str
    api: str = "openai"
    claimed_tokenizer: str | None = None
    fingerprint: Fingerprint | None = None
    matches: list[Match] | None = None
    tokenizer_errors: dict[str, str] | None = None
    equality: EqualityResult | None = None
    reference: str | None = None
    bill: BillCheck | None = None  # the same prompts, billed here and at the reference
    identity: Identity | None = None
    checks: list[CheckResult] | None = None
    caching: Caching | None = None
    context: Context | None = None
    perf: list[LevelResult] | None = None
    requests_sent: int = 0
    tokens_used: dict[str, int] | None = None
    # parameter -> what the client changed because the endpoint refused it
    adaptations: dict[str, str] | None = None
    # section -> why it could not be completed
    errors: dict[str, str] = dataclasses.field(default_factory=dict)
    seed: int | None = None  # draws the same questions again
    notes: list[str] = dataclasses.field(default_factory=list)  # printed above the findings
    created: str = dataclasses.field(default_factory=now)
    version: str = __version__

    @property
    def host(self) -> str:
        return httpx.URL(self.base_url).host

    # -- what it means ----------------------------------------------------------------

    def findings(self) -> list[Finding]:
        """Everything worth knowing, the worst first."""
        found = [*self._judged(), *self._unfinished()]
        clean = [dataclasses.replace(f, topic=say(f.topic), text=one_line(f.text)) for f in found]
        return sorted(clean, key=lambda f: ORDER.index(f.status))

    def problems(self) -> list[Finding]:
        """The findings that ``--strict`` is about: failures, and checks that broke."""
        return [f for f in self.findings() if f.status in ("fail", "error") and f.counts]

    def _judged(self) -> list[Finding]:
        return [
            *self._answers(),
            *self._library_answers(),
            *self._prompt_bill(),
            *self._tokenizer(),
            *self._checks(),
            *self._measured("Caching", self.caching),
            *self._measured("Long prompts", self.context),
            *self._speed(),
        ]

    def _unfinished(self) -> list[Finding]:
        return [
            Finding(
                "error",
                TOPICS.get(name, "Endpoint"),
                say("not completed: {why}", why=why),
                counts=False,
            )
            for name, why in self.errors.items()
        ]

    def verdict(self) -> tuple[str, str]:
        """``(DIFFERENT, NO DIFFERENCE FOUND or NO VERDICT, one sentence)`` about the model."""
        library_says = {f.status for f in self._library_answers()}
        if self.equality is not None:
            whom = {"reference": self.reference}
            if self.equality.reject:
                return DIFFERENT, say("it does not answer like the reference, {reference}", **whom)
            return SAME, say("it answers like the reference, {reference}", **whom)
        if self.identity and "fail" in library_says:
            fits = [_short(c.name) for c in self.identity.fitting()]
            claimed = _short(self.identity.claimed or self.model)
            if fits:
                names = _names(fits)
                why = say("it answers like {names}, not like {model}", names=names, model=claimed)
                return DIFFERENT, why
            return DIFFERENT, say("it does not answer like {model}", model=claimed)
        if self.identity and "pass" in library_says:
            claimed = _short(self.identity.claimed or self.model)
            when = self.when()
            return SAME, say("it answers like {model} did in {when}", model=claimed, when=when)
        if "error" in self.errors or "endpoint" in self.errors:
            return NOTHING, say("the endpoint could not be audited")
        return NOTHING, say("there was nothing to hold its answers against")

    def evidence(self) -> tuple[str, list[Evidence]] | None:
        """``(whom the endpoint is compared with, the questions that differ most first)``."""
        if self.equality is not None:
            return say("the reference"), self.equality.evidence
        found = self.identity
        if found is None or found.test is None:
            return None
        return _short(found.claimed or found.ranking[0].name), found.test.evidence

    def when(self) -> str:
        """The month of the library's data."""
        months = "January February March April May June July August September October November"
        year, month, _ = (self.identity or Identity(0, 0, 0, None, [])).collected[1].split("-")
        name = [*months.split(), "December"][int(month) - 1]
        return say("{month} {year}", month=name, year=year, number=int(month))

    def _answers(self) -> list[Finding]:
        eq = self.equality
        if eq is None:
            return []
        parts = {
            "reference": self.reference,
            "p": eq.p_value,
            "distance": hundredths(eq.statistic),
            "n": eq.n_audit,
        }
        rambles = eq.self_similarity < PREDICTABLE
        if not eq.reject:
            text = say(
                "no difference to {reference} (p = {p:.2g}, distance {distance}, {n} answers)",
                **parts,
            )
            if rambles:
                text += say(
                    ". It hardly ever gives the same answer twice, which makes differences hard to "
                    "see: raise --samples-per-prompt"
                )
            return [Finding("pass", "Answers", text)]
        text = say(
            "unlike those of {reference} (p = {p:.2g}, distance {distance}, {n} answers)", **parts
        )
        if eq.calibrated:
            text += say("; {meaning}", meaning=how_far(eq.statistic))
        elif rambles:
            text += say(
                "; the distance is small whatever the model, because it hardly ever gives the same "
                "answer twice"
            )
        here, there = (eq.reasoned_rate.get(side, 0.0) for side in ("audit", "reference"))
        if abs(here - there) > 0.5:
            text += say(
                ". It reasoned before {here:.0%} of its answers and the reference before "
                "{there:.0%}: rerun with the same reasoning effort on both sides (--param)",
                here=here,
                there=there,
            )
        return [Finding("fail", "Answers", text)]

    def _closest(self) -> str:
        found = self.identity
        assert found is not None
        fits, best = found.fitting(), found.ranking[0]
        count = len(library().models)
        if fits:
            names = _names([_short(c.name) for c in fits])
            if len(fits) == 1:
                return say("of {count} public models, {names} fits", count=count, names=names)
            return say("of {count} public models, {names} fit", count=count, names=names)
        return say(
            "none of {count} public models fits; the closest is {name} (distance {distance})",
            count=count,
            name=_short(best.name),
            distance=hundredths(best.distance),
        )

    def _library_answers(self) -> list[Finding]:
        found = self.identity
        if found is None:
            return []
        if not found.ranking:
            text = say(
                "only {answers} of {asked} answers to the questions of the library can be "
                "compared; the others were empty or cut off",
                answers=found.answers,
                asked=found.asked,
            )
            return [Finding("warn" if found.claimed else "info", "Known models", text)]
        reasoned = found.reasoned > 0.5 * found.answers
        note = say(" (it reasoned before it answered, and the models in the library did not)")
        claimed = found.candidate(found.claimed)
        if claimed is None:
            text = say(
                "{model} is not in the library from {when}; {closest}",
                model=self.model,
                when=self.when(),
                closest=self._closest(),
            )
            impostor = self._impostor()
            if impostor and not reasoned:
                text += say(
                    ", and it is billed with that model's tokenizer, which no model of {vendors} "
                    "uses",
                    vendors=_names(found.vendors),
                )
                return [Finding("fail", "Known models", text)]
            return [Finding("info", "Known models", text + (note if reasoned else ""))]
        parts = {"model": _short(claimed.name), "when": self.when(), "p": claimed.p_value}
        if claimed.p_value > found.alpha:
            text = say("it answers like {model} did in {when} (p = {p:.2g})", **parts)
            return [Finding("pass", "Known models", text)]
        text = say(
            "unlike {model} in {when} (p = {p:.2g}, distance {distance}); {closest}",
            distance=hundredths(claimed.distance),
            closest=self._closest(),
            **parts,
        )
        certain = claimed.distance >= FAR or found.ranking[0].p_value > found.alpha
        if certain and not reasoned:
            return [Finding("fail", "Known models", text)]
        return [Finding("warn", "Known models", text + (note if reasoned else ""))]

    def _impostor(self) -> Candidate | None:
        """A model of another vendor whose answers and tokenizer both fit.

        Answers alone don't suffice for a model that the library does not know: in a fifth of all
        cases the best fit is somebody else's model.
        """
        found = self.identity
        if not (found and found.vendors and found.bill and found.ranking):
            return None
        best, known = found.ranking[0], library()
        fits = best.p_value > found.alpha and best.added is not None
        others = {m.vendor for t in found.bill.fits for m in known.users(t)}
        own = others & set(found.vendors)
        return best if fits and not own else None

    def _prompt_bill(self) -> list[Finding]:
        """What the prompts were billed as, by the best thing there is to compare them with."""
        out: list[Finding] = []
        judged = self._reference_bill(out) if self.bill else self._library_bill(out)
        if not judged and self.fingerprint and (hidden := unexplained(self.fingerprint)) > TEMPLATE:
            text = say(
                "a message of six words is billed as {tokens}: about {hidden:,} of them are text "
                "that you did not write",
                tokens=_tokens(self.fingerprint.base_tokens),
                hidden=hidden,
            )
            out.append(Finding("fail", "Hidden prompt", text))
        return out

    def _library_bill(self, out: list[Finding]) -> bool:
        """Returns whether it can tell how many tokens are added to every prompt."""
        found = self.identity
        if found is None or found.bill is None:
            return False
        bill, known, topic = found.bill, library(), "Prompt bill"
        if bill.mixed:
            out.append(self._mixed(bill.mixed, bill.compared, ()))
        users = list({m.name: m for t in bill.fits for m in known.users(t)}.values())
        if found.claimed:
            relatives = [known.models[found.claimed]]
        else:
            relatives = [m for m in users if m.vendor in found.vendors]
        vendors = _names(found.vendors)
        gaps = [gap for m in relatives if (gap := bill.added(m)) is not None]
        if gaps:
            usual = _short(found.claimed or "") or say("other models of {vendors}", vendors=vendors)
            out.append(self._added(min(gaps, key=abs), usual, sure=found.claimed is not None))
            return True
        if not users:
            status = "warn" if found.claimed else "info"
            text = say("its prompts are counted with a tokenizer that no model in the library uses")
            out.append(Finding(status, topic, text))
            return False
        names = _names([_short(m.name) for m in users])
        if found.claimed or found.vendors:
            whose = _short(found.claimed or "") or say("the models of {vendors}", vendors=vendors)
            text = say(
                "its prompts are counted like those of {names}, not like those of {whose}: another "
                "model, or a relay that counts by itself",
                names=names,
                whose=whose,
            )
            agrees = any(f.status == "pass" for f in self._library_answers())
            out.append(Finding("warn" if agrees else "fail", topic, text))
        else:
            text = say("its prompts are counted like those of {names}", names=names)
            out.append(Finding("info", topic, text))
        by_answers = [c.name for c in found.ranking]
        users.sort(key=lambda m: by_answers.index(m.name) if m.name in by_answers else 99)
        if (added := bill.added(users[0]) or 0) > TEMPLATE:
            out.append(self._added(added, _short(users[0].name), sure=True))
        return True

    def _added(self, tokens: int, usual: str, *, sure: bool) -> Finding:
        """Every prompt costs the same number of tokens more, or fewer, than usual."""
        topic, parts = "Prompt bill", {"tokens": _tokens(abs(tokens)), "usual": usual}
        if tokens > TEMPLATE:
            text = say(
                "every request is billed {tokens} more than at {usual}: text that you did not "
                "write, and pay for",
                **parts,
            )
            return Finding("fail", "Hidden prompt", text)
        if tokens > 0 and sure:
            text = say(
                "every request is billed {tokens} more than at {usual}: another chat template, or "
                "a short text in front of your prompt",
                **parts,
            )
            return Finding("warn", topic, text)
        if tokens == 0:
            text = say("prompts are billed exactly like those of {usual}", usual=usual)
        elif tokens > 0:
            text = say("prompts are counted like those of {usual}, {tokens} more each", **parts)
        else:
            text = say("prompts are counted like those of {usual}, {tokens} less each", **parts)
        return Finding("pass", topic, text)

    def _mixed(self, mixed: int, compared: int, example: tuple[int, ...]) -> Finding:
        parts = {"mixed": mixed, "compared": compared}
        if example:
            text = say(
                "{mixed} of {compared} prompts were billed sometimes one way and sometimes "
                "another, for example {bills} tokens: different backends answer under one name",
                bills=_names([str(n) for n in example]),
                **parts,
            )
        else:
            text = say(
                "{mixed} of {compared} prompts were billed sometimes one way and sometimes "
                "another: different backends answer under one name",
                **parts,
            )
        return Finding("warn", "Prompt bill", text)

    def _reference_bill(self, out: list[Finding]) -> bool:
        bill = self.bill
        assert bill is not None
        if bill.mixed:
            out.append(self._mixed(bill.mixed, bill.compared, bill.example))
        if bill.offset is None:
            text = say(
                "{differ} of {compared} prompts are counted differently than at the reference: "
                "another tokenizer, so another model, or a relay that counts by itself",
                differ=bill.differ,
                compared=bill.compared,
            )
            out.append(Finding("fail", "Prompt bill", text))
            return False
        out.append(self._added(bill.offset, say("the reference"), sure=True))
        return True

    def _tokenizer(self) -> list[Finding]:
        fp, topic = self.fingerprint, "Tokenizer"
        if fp is None:
            return []
        out = []
        if not fp.stable:
            text = say("the same message was billed differently twice")
            out.append(Finding("fail", topic, text))
        matching = _names([m.name.split(" (")[0] for m in self.matches or [] if m.consistent])
        name = self.claimed_tokenizer
        claimed = next((m for m in self.matches or [] if m.name == name), None)
        if failed := (self.tokenizer_errors or {}).get(name or ""):
            text = say("could not load the claimed tokenizer {name}: {why}", name=name, why=failed)
            out.append(Finding("error", topic, text))
        elif claimed is not None and claimed.consistent:
            text = say("the bill matches the claimed tokenizer on all {n} probes", n=claimed.total)
            out.append(Finding("pass", topic, text))
        elif claimed is not None:
            text = say(
                "the bill does not match the claimed tokenizer on {wrong} of {total} probes",
                wrong=claimed.total - claimed.exact,
                total=claimed.total,
            )
            if matching:
                text += say(", but {names} on all of them", names=matching)
            out.append(Finding("fail", topic, text))
        elif self.bill is None and (self.identity is None or self.identity.bill is None):
            # Nothing else has said yet whose tokenizer this is.
            text = say("the bill matches none of the built-in tokenizers")
            if matching:
                count = len(fp.measured)
                text = say("the bill matches {names} on all {n} probes", names=matching, n=count)
            out.append(Finding("info", topic, text))
        return out

    def _checks(self) -> list[Finding]:
        if not self.checks:
            return []
        out = [
            Finding(c.status, "API", say("{check}: {detail}", check=say(c.name), detail=c.detail))
            for c in self.checks
            if c.status in ("fail", "error", "warn")
        ]
        text = say(
            "{passed} of {total} checks passed ({format} format)",
            passed=sum(c.status == "pass" for c in self.checks),
            total=len(self.checks),
            format=WIRES[self.api].title,
        )
        return [*out, Finding("info" if out else "pass", "API", text)]

    def _measured(self, topic: str, found: Caching | Context | None) -> list[Finding]:
        return [Finding(found.status, topic, found.detail)] if found else []

    def _speed(self) -> list[Finding]:
        parts = [
            say(
                "{n} at a time: first token after {wait:,.0f} ms, {speed:.0f} tokens/s in all",
                n=r.concurrency,
                wait=1000 * r.ttft["p50"],
                speed=r.aggregate_tokens_per_s,
            )
            for r in self.perf or []
            if "p50" in r.ttft
        ]
        return [Finding("info", "Speed", say("; ").join(parts))] if parts else []

    # -- JSON and HTML ----------------------------------------------------------------

    def to_html(self) -> str:
        from .page import render

        return render(self)

    def to_json(self) -> str:
        """The verdict is one of the three English ones, whatever the report's language."""
        verdict, why = self.verdict()
        data = dataclasses.asdict(self)
        for name in ("matches", "equality", "identity"):
            data[name] = _plain(getattr(self, name))
        head = {
            "verdict": verdict,
            "summary": why,
            "findings": [dataclasses.asdict(f) for f in self.findings()],
        }
        return json.dumps(head | data, indent=2, ensure_ascii=False)

    # -- Markdown ---------------------------------------------------------------------

    def to_markdown(self) -> str:
        verdict, why = self.verdict()
        lines = [
            say("# whichmodel: `{model}` at {host}", model=line(self.model), host=self.host),
            "",
            *(f"*{note}*\n" for note in self.notes),
            say("**{verdict}**: {why}.", verdict=say(verdict), why=line(why)),
            "",
            "| | | |",
            "|---|---|---|",
            *(f"| {ICONS[f.status]} | {f.topic} | {line(f.text)} |" for f in self.findings()),
            "",
            say(
                "Audited {created} with whichmodel {version}: {requests:,} requests{tokens} to "
                "`{url}`.",
                created=self.created,
                version=self.version,
                requests=self.requests_sent,
                tokens=self._tokens_note(),
                url=self.base_url,
            )
            + self.asks_again(),
            "",
        ]
        if verdict == NOTHING and not self.errors:
            lines += [say(HOW_TO_COMPARE), ""]
        for section in (
            self._equality_section,
            self._known_section,
            self._tokenizer_section,
            self._caching_section,
            self._context_section,
            self._checks_section,
            self._perf_section,
            self._adaptations_section,
        ):
            lines += section()
        return "\n".join(lines).rstrip() + "\n"

    def asks_again(self) -> str:
        """How to ask the same questions once more."""
        if self.seed is None:
            return ""
        return say(" `--seed {seed}` asks the same questions again.", seed=self.seed)

    def _tokens_note(self) -> str:
        used = self.tokens_used
        if not used or not used.get("responses"):
            return ""
        if used.get("reasoning"):
            return say(
                " ({prompt:,} prompt and {completion:,} completion tokens, {reasoning:,} of them "
                "reasoning)",
                **used,
            )
        return say(" ({prompt:,} prompt and {completion:,} completion tokens)", **used)

    def _adaptations_section(self) -> list[str]:
        if not self.adaptations:
            return []
        return [
            say("## Endpoint quirks"),
            "",
            say(
                "The endpoint refused some standard parameters. whichmodel changed its requests "
                "and carried on; checks that depend on a changed parameter say so."
            ),
            "",
            *(f"- `{param}`: {line(what)}" for param, what in self.adaptations.items()),
            "",
        ]

    def _equality_section(self) -> list[str]:
        eq = self.equality
        if eq is None:
            return []
        lines = [
            say("## Compared with the reference"),
            "",
            say(
                "{questions} questions; {here} answers from the endpoint, {there} from the "
                "reference ({reference}).",
                questions=eq.num_prompts,
                here=eq.n_audit,
                there=eq.n_reference,
                reference=line(self.reference or ""),
            ),
            "",
        ]
        if eq.null:
            lines += [
                say(
                    "If both were the same model, a value like the endpoint's (◆) would come up "
                    "with a probability of {p:.2g}:",
                    p=eq.p_value,
                ),
                "",
                "```text",
                *histogram(eq.null),
                "```",
                "",
            ]
        if len(eq.looks) > 1:
            looks = (say("{p:.2g} after {n} answers", p=k.p_value, n=k.n_audit) for k in eq.looks)
            text = say(
                "The test was made {times} times: p = {looks}.",
                times=len(eq.looks),
                looks=say(", ").join(looks),
            )
            lines += [text, ""]
        lines += evidence_table(eq.evidence)
        empty = eq.empty_rate
        if max(empty.values(), default=0) > 0.1:
            lines += [
                say(
                    "Note: {here:.0%} of the endpoint's answers and {there:.0%} of the reference's "
                    "are empty. If the model reasons before it answers, raise `--max-tokens`: with "
                    "too few, the test compares how often each side ran out of them.",
                    here=empty["audit"],
                    there=empty["reference"],
                ),
                "",
            ]
        if any(eq.failed.values()):
            lines += [
                say(
                    "Requests that failed and were left out: {here} to the endpoint, {there} to "
                    "the reference.",
                    here=eq.failed["audit"],
                    there=eq.failed["reference"],
                ),
                "",
            ]
        return lines

    def _known_section(self) -> list[str]:
        found = self.identity
        if found is None or not found.ranking:
            return []
        lines = [
            say("## Compared with public models"),
            "",
            say(
                "{answers} answers to questions that {count} public models were asked in {when} "
                "({source}). A model fits if p is above {alpha:g}; the most likely comes first.",
                answers=found.answers,
                count=len(library().models),
                when=self.when(),
                source=say(SOURCE),
                alpha=found.alpha,
            ),
            "",
            _row("model", "p", "distance", "its prompts are billed"),
            "|---|---:|---:|---|",
        ]
        for c in found.ranking:
            bill = "–" if found.bill is None else billed(c.added)
            fits = f"**{c.p_value:.2g}**" if c.p_value > found.alpha else f"{c.p_value:.2g}"
            claimed = say(" (claimed)") if c.name == found.claimed else ""
            lines.append(f"| {c.name}{claimed} | {fits} | {hundredths(c.distance)} | {bill} |")
        lines.append("")
        if found.test and not self.equality:
            other = _short(found.claimed or found.ranking[0].name)
            lines += evidence_table(found.test.evidence, there=other)
        return lines

    def _tokenizer_section(self) -> list[str]:
        fp = self.fingerprint
        if fp is None:
            return []
        lines = [
            say("## Tokenizer fingerprint"),
            "",
            say(
                "What each of {n} probes adds to the bill of a short message, compared with public "
                "tokenizers.",
                n=len(fp.measured) + len(fp.failed),
            ),
            "",
            _row("tokenizer", "probes that match", "tokens off in all"),
            "|---|---:|---:|",
            *(f"| {m.name} | {m.exact}/{m.total} | {m.abs_error} |" for m in self.matches or []),
            "",
        ]

        def reasons(failures: dict[str, str]) -> str:
            return ", ".join(f"{name} ({line(why)})" for name, why in failures.items())

        if self.tokenizer_errors:
            why = reasons(self.tokenizer_errors)
            lines += [say("Tokenizers that could not be loaded: {why}", why=why), ""]
        if fp.failed:
            lines += [say("Probes that could not be billed: {why}", why=reasons(fp.failed)), ""]
        summary = say(
            "The bill: {n} tokens for the message alone, and for each probe", n=fp.base_tokens
        )
        return [
            *lines,
            f"<details><summary>{summary}</summary>",
            "",
            _row("probe", "tokens"),
            "|---|---:|",
            *(f"| {name} | {added} |" for name, added in fp.measured.items()),
            "",
            "</details>",
            "",
        ]

    def _caching_section(self) -> list[str]:
        if self.caching is None or not self.caching.prompt:
            return []
        rows = zip(self.caching.prompt, self.caching.read, self.caching.written, strict=True)

        def cell(tokens: int | None) -> str:
            return "–" if tokens is None else f"{tokens:,}"

        return [
            say("## Prompt caching"),
            "",
            say("The same new text, sent four times in a row, as billed:"),
            "",
            _row("request", "prompt tokens", "read from the cache", "written to it"),
            "|---:|---:|---:|---:|",
            *(f"| {i} | " + " | ".join(map(cell, row)) + " |" for i, row in enumerate(rows, 1)),
            "",
        ]

    def _context_section(self) -> list[str]:
        if self.context is None or not self.context.found:
            return []
        rows = zip(self.context.billed, self.context.found, strict=True)
        return [
            say("## Long prompts"),
            "",
            say(
                "{codes} codes stood at even distances in a text of {words:,} random words, and "
                "the model was asked to list them:",
                codes=len(self.context.found[0]),
                words=self.context.length,
            ),
            "",
            _row("text", "prompt tokens", "codes that the model found (■), from first to last"),
            "|---:|---:|---|",
            *(
                f"| {i} | {'–' if tokens is None else f'{tokens:,}'} "
                f"| {' '.join('·' if seen is None else '■' if seen else '□' for seen in codes)} |"
                for i, (tokens, codes) in enumerate(rows, 1)
            ),
            "",
            *(line for note in self.context.notes() for line in (note, "")),
        ]

    def _checks_section(self) -> list[str]:
        if self.checks is None:
            return []
        return [
            say("## API checks ({format})", format=WIRES[self.api].title),
            "",
            _row("", "check", "result"),
            "|---|---|---|",
            *(f"| {ICONS[c.status]} | {say(c.name)} | {line(c.detail)} |" for c in self.checks),
            "",
        ]

    def _perf_section(self) -> list[str]:
        if self.perf is None:
            return []
        lines = [
            say("## Latency and throughput"),
            "",
            _row(
                "at a time",
                "first token p50 / p90",
                "between pieces p50 / p90",
                "tokens/s per request",
                "tokens/s in all",
                "characters per piece",
                "failures",
            ),
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]

        def ms(d: dict[str, float], key: str) -> str:
            return f"{1000 * d[key]:.0f} ms" if key in d else "–"

        for r in self.perf:
            speed = r.tokens_per_request_per_s.get("p50")
            cells = [
                str(r.concurrency),
                f"{ms(r.ttft, 'p50')} / {ms(r.ttft, 'p90')}",
                f"{ms(r.inter_chunk, 'p50')} / {ms(r.inter_chunk, 'p90')}",
                f"{speed:.1f}" if speed is not None else "–",
                f"{r.aggregate_tokens_per_s:.1f}",
                f"{r.chars_per_chunk:.1f}",
                str(r.failures),
            ]
            lines.append("| " + " | ".join(cells) + " |")
        lines.append("")
        for r in self.perf:
            notes = []
            if r.errors:
                why = say(", ").join(f"{n} × {why}" for why, n in r.errors.items())
                notes.append(say("failed: {why}", why=why))
            if r.retries:
                notes.append(
                    say(
                        "{n} requests were sent again after a rate limit, server error or lost "
                        "connection, and the waiting counts in the tokens/s in all",
                        n=r.retries,
                    )
                )
            if r.requests and not r.ttft:
                notes.append(
                    say("no visible text within the token budget; raise `--perf-max-tokens`")
                )
            if notes:
                said = say("; ").join(notes)
                lines += [say("With {n} at a time: {notes}.", n=r.concurrency, notes=said), ""]
        return lines


SOURCE = "[data](https://doi.org/10.5281/zenodo.21278557) by Tomáš Bruckner, CC BY 4.0"
HOW_TO_COMPARE = (
    "For a verdict, compare with the real model: `whichmodel record` keeps its answers in a file "
    "for `--reference FILE`, `--reference-url` asks a second endpoint, and `--reference-local` "
    "runs the weights."
)


def _row(*titles: str) -> str:
    """The first row of a table."""
    return "| " + " | ".join(say(title) if title else "" for title in titles) + " |"


def billed(added: int | None) -> str:
    """How the prompts of one model are billed, compared with those of another."""
    if added is None:
        return say("differently")
    return say("alike, {n:+d} tokens", n=added) if added else say("alike")


def _plain(obj: Any) -> Any:
    """Dataclasses as dictionaries, with what they conclude from their numbers."""
    if isinstance(obj, list):
        return [_plain(x) for x in obj]
    if not dataclasses.is_dataclass(obj) or isinstance(obj, type):
        return obj
    data = dataclasses.asdict(obj)
    if isinstance(obj, Match):
        data["consistent"] = obj.consistent
    if isinstance(obj, EqualityResult):
        data["reject"] = obj.reject
    if isinstance(obj, Identity):
        data["test"] = _plain(obj.test)
    return data


def shares(answers: Sequence[tuple[str, int]]) -> list[tuple[str, str]]:
    """How often each answer came, in words that do not promise more than there is."""
    total = sum(n for _, n in answers)
    if total < 10:
        return [(text, f"×{n}") for text, n in answers]
    return [(text, f"{n / total:.0%}") for text, n in answers]


def told(answers: Sequence[tuple[str, int]], most: int = 3) -> str:
    """The most frequent answers, with their shares."""
    return ", ".join(f"{_code(text)} {n}" for text, n in shares(answers)[:most]) or "–"


def evidence_table(evidence: Sequence[Evidence], here: str = "", there: str = "") -> list[str]:
    """The questions on which the two sides differ most, and what each side said."""
    sides = here or say("the endpoint"), there or say("the reference")
    titles = [say("asked for"), *(say("{who} said", who=line(who)) for who in sides)]
    return [
        "| " + " | ".join(titles) + " |",
        "|---|---|---|",
        *(
            f"| {line(shorten(label(e.about) or e.question, 60))} "
            f"| {told(e.audit)} | {told(e.reference)} |"
            for e in evidence[:6]
        ),
        "",
    ]


def histogram(null: Null, width: int = 64) -> list[str]:
    """What shuffling the two sides gives (bars), and what they really gave (◆)."""
    low, high = null.low, max(null.high, null.observed)
    step = (high - low) / (width - 1)
    heights = [0.0] * width
    bin_width = (null.high - null.low) / len(null.counts)
    for i, count in enumerate(null.counts):
        first = (null.low + i * bin_width - low) / step
        last = (null.low + (i + 1) * bin_width - low) / step
        # A bin may cover several columns, or several bins one column.
        columns = range(min(width - 1, math.floor(first)), min(width - 1, math.ceil(last - 1)) + 1)
        for column in columns:
            heights[column] += count / len(columns)
    tallest = max(heights) or 1.0
    bars = "".join(" ▁▂▃▄▅▆▇█"[math.ceil(8 * h / tallest)] for h in heights)
    place = min(width - 1, max(0, round((null.observed - low) / step)))
    marks = " " * place + "◆"
    scale = f"{low:.3f}".ljust(width - 6) + f"{high:.3f}"
    return [bars.rstrip(), marks, scale]
