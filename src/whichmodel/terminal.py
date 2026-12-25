"""The report's findings for a terminal: the verdict first, in colour, on one screen."""

from __future__ import annotations

import os
import re
import sys
import unicodedata
from collections.abc import Sequence
from pathlib import Path

from .language import say
from .questions import label
from .report import DIFFERENT, NOTHING, Report, shares, shorten

COLOURS = {"fail": 31, "error": 35, "warn": 33, "pass": 32, "info": 36}
WIDEST = 100  # columns; longer lines are hard to read
# What a line can end after: a word, or a Chinese character with the punctuation that belongs to it.
_PIECES = re.compile(r"\s+|[（“]*(?:[^\s\u2e80-\uffff“”]+|[\u2e80-\uffff])[，。；：、）”]*|.")


def colours() -> bool:
    """Whether standard output shows them."""
    if os.environ.get("NO_COLOR") or not sys.stdout.isatty():
        return False
    if sys.platform == "win32":  # the console that came before Windows Terminal has to be asked
        import ctypes

        kernel, mode = ctypes.windll.kernel32, ctypes.c_ulong()
        console = kernel.GetStdHandle(-11)
        if not kernel.GetConsoleMode(console, ctypes.byref(mode)):
            return "TERM" in os.environ  # not a console, but something like Git Bash
        return bool(kernel.SetConsoleMode(console, mode.value | 4))
    return os.environ.get("TERM") != "dumb"


def columns(text: str) -> int:
    """How wide a text is.  Chinese, Japanese and Korean characters take two columns."""
    return sum(
        0 if unicodedata.combining(c) else 1 + (unicodedata.east_asian_width(c) in "WF")
        for c in text
    )


def fit(text: str, width: int) -> str:
    """``text``, cut or filled up to exactly ``width`` columns."""
    text = shorten(text, width)
    while columns(text) > width:
        text = text[:-2] + "…"
    return text + " " * (width - columns(text))


def wrap(text: str, width: int) -> list[str]:
    """Lines of at most ``width`` columns.  A name like ``claude-haiku-4.5`` stays in one piece."""
    lines = [""]
    for piece in _PIECES.findall(text):
        if lines[-1] and columns(lines[-1] + piece.rstrip()) > width:
            lines.append("")
        lines[-1] += piece if lines[-1] else piece.lstrip()
    return [line.rstrip() for line in lines]


def render(report: Report, width: int, colour: bool, saved: Sequence[Path] = ()) -> str:
    width = max(60, min(width, WIDEST)) - 2

    def paint(text: str, code: int | str) -> str:
        return f"\x1b[{code}m{text}\x1b[0m" if colour else text

    verdict, why = report.verdict()
    look = "1;37;41" if verdict == DIFFERENT else "1;30;47" if verdict == NOTHING else "1;30;42"
    lines = [
        "",
        "  " + say("{model} at {host}", model=paint(report.model, 1), host=report.host),
        *(f"  {paint(row, 2)}" for note in report.notes for row in wrap(note, width)),
        "",
    ]
    # The verdict's label is a block of colour, and the text goes on under itself.
    verdict = say(verdict)
    room = columns(verdict) + 3
    first, *others = wrap(why, width - room)
    lines += [f"  {paint(f' {verdict} ', look)} {first}", *(" " * (room + 2) + o for o in others)]
    lines.append("")
    findings = report.findings()
    topics = 2 + max((columns(f.topic) for f in findings), default=0)
    for f in findings:
        text = wrap(f.text, max(20, width - topics - 7))
        status = paint(fit(say(f.status.upper()), 5), COLOURS[f.status])
        head = f"  {status}  {fit(f.topic, topics)}"
        lines.append(head + text[0])
        lines += [" " * (9 + topics) + rest for rest in text[1:]]
    if evidence := report.evidence():
        other, rows = evidence
        cell = (width - 6) // 3
        said = (say("{who} said", who=who) for who in (say("the endpoint"), other))
        titles = (paint(fit(title, cell), 2) for title in (say("asked for"), *said))
        lines += ["", "  " + "   ".join(titles).rstrip()]
        for e in rows[:4]:
            told = (
                ", ".join(f"{shorten(a, 14) or say('(empty)')} {n}" for a, n in shares(side)[:3])
                for side in (e.audit, e.reference)
            )
            cells = (fit(text, cell) for text in (label(e.about) or e.question, *told))
            lines.append(f"  {'   '.join(cells)}".rstrip())
    lines.append("")
    if saved:
        lines += [f"  {paint(say('report:'), 2)} {', '.join(map(str, saved))}", ""]
    else:
        hint = say("the whole report: --html FILE, --out FILE or --json FILE")
        lines += [f"  {paint(hint, 2)}", ""]
    return "\n".join(lines)
