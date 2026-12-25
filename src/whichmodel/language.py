"""The language of the reports.

Texts are written in English where they are needed, with names in braces for what varies:
``say("{n} of {total} checks passed", n=12, total=13)``.  Another language is a catalogue with its
own wording for each of them.  What a catalogue lacks comes out in English, and a test finds it.
"""

from __future__ import annotations

import contextlib
import re
import string
from collections.abc import Iterator, Mapping
from contextvars import ContextVar

from . import chinese

CATALOGUES: dict[str, Mapping[str, str]] = {"en": {}, "zh": chinese.TEXTS}
_language: ContextVar[str] = ContextVar("language", default="en")
_WIDE = re.compile(r"[\u2e80-\u9fff\uff00-\uffef]")  # Chinese characters and their punctuation


@contextlib.contextmanager
def speaking(language: str) -> Iterator[None]:
    """Everything that is said in this block is said in ``language``."""
    before = _language.set(language)
    try:
        yield
    finally:
        _language.reset(before)


def spoken() -> str:
    """The language in use: ``en`` or ``zh``."""
    return _language.get()


def say(text: str, /, **parts: object) -> str:
    """``text`` in the language in use, with ``parts`` in the places of their names."""
    words = CATALOGUES[spoken()].get(text)
    if words is None:
        return text.format(**parts) if parts else text
    return _filled(words, parts) if parts else words


def _filled(words: str, parts: Mapping[str, object]) -> str:
    """``words.format(**parts)``, with no space left between two Chinese characters."""
    said, form = "", string.Formatter()
    for text, name, how, conversion in form.parse(words):
        said = _joined(said, text)
        if name is not None:
            value = form.convert_field(parts[name], conversion)
            said = _joined(said, format(value, how or ""))
    return said


def _joined(before: str, after: str) -> str:
    if before.endswith(" ") and _WIDE.match(before[-2:]) and _WIDE.match(after):
        return before[:-1] + after
    if after.startswith(" ") and _WIDE.match(before[-1:]) and _WIDE.match(after[1:]):
        return before + after[1:]
    return before + after
