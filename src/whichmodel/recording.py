"""Recordings: how the real model answers, kept in a file.

Comparing an endpoint with the real model takes a key for the real model, which
the people who need the comparison most do not have.  A recording needs that key
once.  It holds the questions, how often the model gave which answer, and what it
billed for them and for the tokenizer probes; whoever has the file can audit any
endpoint against it.

The file is JSON, small enough to read, and meant to be passed on: of the
endpoint it names the host, never the path, the key or a header.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from . import __version__
from .client import one_line
from .equality import Sample
from .fingerprint import PROBES, Fingerprint
from .language import say
from .questions import Question
from .wire import WIRES

FORMAT = 1
CLOCK = "%Y-%m-%d %H:%M UTC"
# A recording may come from a stranger, and its settings go into requests that somebody pays for.
OWN_FIELDS = frozenset(
    {"model", "messages", "input", "system", "stream", "temperature"}
    | {"max_tokens", "max_completion_tokens", "max_output_tokens"}
)
MOST = 100_000  # answers, or tokens of a prompt: more than any honest recording has
MOST_QUESTIONS = 1_000  # each of them is asked up to ten times ...
MOST_ROOM = 32_000  # ... and may be answered with so many tokens


class BadRecording(ValueError):
    """The file is not a recording that can be used; the message says why."""


def check_size(questions: int, answers: int, max_tokens: int) -> None:
    """Raise a ``ValueError`` if a recording is larger than any that can be used."""
    if questions > MOST_QUESTIONS:
        raise ValueError(f"more than {MOST_QUESTIONS:,} questions")
    if answers > MOST:
        raise ValueError(f"more than {MOST:,} answers")
    if max_tokens > MOST_ROOM:
        raise ValueError(f"answers of more than {MOST_ROOM:,} tokens")


def now() -> str:
    return time.strftime(CLOCK, time.gmtime())


@dataclass
class Recording:
    model: str
    host: str
    api: str
    questions: list[Question]
    samples: list[Sample]
    max_tokens: int
    temperature: float = 1.0
    extra: dict[str, Any] = field(default_factory=dict)  # body fields added with --param
    fingerprint: Fingerprint | None = None
    recorded: str = field(default_factory=now)
    version: str = __version__

    @property
    def age(self) -> int:
        """Days since it was made.  Models change behind their names."""
        made = datetime.strptime(self.recorded, CLOCK).replace(tzinfo=timezone.utc)
        return max(0, (datetime.now(timezone.utc) - made).days)

    def describe(self) -> str:
        parts = {"model": self.model, "host": say(self.host)}  # which may be "local weights"
        if self.age == 0:
            return say("{model} at {host}, recorded today", **parts)
        if self.age == 1:
            return say("{model} at {host}, recorded yesterday", **parts)
        return say("{model} at {host}, recorded {days} days ago", days=self.age, **parts)

    # -- the file -------------------------------------------------------------------

    def to_json(self) -> str:
        fp = self.fingerprint
        head = {
            "whichmodel_recording": FORMAT,
            "model": self.model,
            "host": self.host,
            "api": self.api,
            "recorded": self.recorded,
            "version": self.version,
            "settings": {
                "max_tokens": self.max_tokens,
                "temperature": self.temperature,
                "extra": self.extra,
            },
            "tokenizer": fp and {"base": fp.base_tokens, "added": fp.measured},
        }
        answers: list[Counter[str]] = [Counter() for _ in self.questions]
        billed: list[Counter[int]] = [Counter() for _ in self.questions]
        reasoned = Counter(s.prompt_id for s in self.samples if s.reasoned)
        for s in self.samples:
            answers[s.prompt_id][s.text] += 1
            if s.prompt_tokens is not None:
                billed[s.prompt_id][s.prompt_tokens] += 1
        questions = [
            {
                "question": q.text,
                "about": q.about,
                "prompt_tokens": tokens.most_common(1)[0][0] if tokens else None,
                "reasoned": reasoned[i],
                "answers": dict(counts.most_common()),
            }
            for i, (q, counts, tokens) in enumerate(
                zip(self.questions, answers, billed, strict=True)
            )
        ]
        # One line for each setting and each question, so that people can read it.
        lines = [f"  {_dump(key)}: {_dump(value)}" for key, value in head.items()]
        rows = ",\n".join(f"    {_dump(q)}" for q in questions)
        lines.append(f'  "questions": [\n{rows}\n  ]')
        return "{\n" + ",\n".join(lines) + "\n}\n"

    @classmethod
    def from_json(cls, text: str) -> Recording:
        try:
            data = json.loads(text)
        except (ValueError, RecursionError) as exc:
            raise BadRecording(f"not JSON: {exc}") from None
        if not isinstance(data, dict) or "whichmodel_recording" not in data:
            raise BadRecording("not a recording made by `whichmodel record`")
        if data["whichmodel_recording"] != FORMAT:
            raise BadRecording("made by another version of whichmodel, whose format is different")
        try:
            return cls._read(data)
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise BadRecording(f"damaged: {type(exc).__name__}: {exc}") from None

    @classmethod
    def _read(cls, data: Mapping[str, Any]) -> Recording:
        settings, tokenizer = data["settings"], data["tokenizer"]
        extra = dict(settings["extra"])
        if taken := OWN_FIELDS & extra.keys():
            raise ValueError(f"it sets {', '.join(sorted(taken))}")
        if data["api"] not in WIRES:
            raise ValueError(f"unknown API format {data['api']!r}")
        max_tokens = _count(settings["max_tokens"])
        questions: list[Question] = []
        samples: list[Sample] = []
        for i, q in enumerate(data["questions"]):
            answers = sum(map(_count, q["answers"].values()))
            check_size(i + 1, len(samples) + answers, max_tokens)
            questions.append(Question(_text(q["question"]), one_line(_text(q["about"]))))
            tokens = None if q["prompt_tokens"] is None else _count(q["prompt_tokens"])
            reasoned = _count(q["reasoned"])  # only their number is known, not which ones
            for answer, times in q["answers"].items():
                for _ in range(times):
                    samples.append(Sample(i, answer, tokens, reasoned=reasoned > 0))
                    reasoned -= 1
        if not samples:
            raise ValueError("it holds no answers")
        fingerprint = None
        if tokenizer:
            names = {p.name for p in PROBES}  # a later version may know other probes
            added = {k: _count(v) for k, v in tokenizer["added"].items() if k in names}
            fingerprint = Fingerprint(added, True, _count(tokenizer["base"]))
        datetime.strptime(data["recorded"], CLOCK)
        return cls(
            model=one_line(_text(data["model"])),  # they are printed to the terminal
            host=one_line(_text(data["host"])),
            api=data["api"],
            questions=questions,
            samples=samples,
            max_tokens=max_tokens,
            temperature=float(settings["temperature"]),
            extra=extra,
            fingerprint=fingerprint,
            recorded=data["recorded"],
            version=one_line(_text(data["version"])),
        )

    @classmethod
    def load(cls, path: Path) -> Recording:
        try:
            return cls.from_json(path.read_text(encoding="utf-8-sig"))
        except (OSError, UnicodeDecodeError) as exc:
            raise BadRecording(str(exc)) from None


def _dump(value: object) -> str:
    return json.dumps(value, ensure_ascii=False)


def _text(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError(f"expected a text, got {value!r}")
    return value


def _count(value: object) -> int:
    if not isinstance(value, int) or not 0 <= value <= MOST:
        raise ValueError(f"expected a count, got {value!r}")
    return value
