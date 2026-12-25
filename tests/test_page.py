from __future__ import annotations

import re
from html.parser import HTMLParser

import pytest

from whichmodel.caching import judge
from whichmodel.conformance import CheckResult
from whichmodel.context import Context
from whichmodel.equality import EqualityResult, Evidence, Look, Null
from whichmodel.fingerprint import Fingerprint, Match
from whichmodel.known import Bill, Candidate, Identity
from whichmodel.language import speaking
from whichmodel.perf import LevelResult
from whichmodel.report import Report

NASTY = "</style></script><script>alert(1)</script>\"'><img src=x onerror=alert(2)>{0}&lt;"


def everything(text: str = "a text") -> Report:
    """A report with every section, and ``text`` wherever an endpoint could put its own."""
    evidence = [
        Evidence("Name an animal.", "random animal", 0.9, [("cat", 9), (text, 1)], [("dog", 20)]),
        Evidence(text, "", 0.4, [("", 10)], [("7", 12), ("42", 8)]),
    ]
    null = Null([1, 40, 90, 60, 20, 4, 1], 0.01, 0.05, 0.31)
    looks = [Look(3, 20, 40, 0.001, 0.002)]
    equality = EqualityResult(0.3, 0.001, 0.01, 20, 40, 2, 50, 1000, looks=looks, calibrated=True)
    equality.evidence, equality.null = evidence, null
    equality.empty_rate = {"audit": 0.5, "reference": 0.0}
    good, bad = "anthropic/claude-haiku-4.5", "anthropic/claude-opus-4.8"
    ranking = [Candidate(good, 0.5, 0.01, 0, 312), Candidate(bad, 0.001, 0.4, 9, None)]
    identity = Identity(60, 60, 0, bad, ["anthropic"], ranking, bill=Bill(30, {}))
    identity.collected = ("2026-07-06", "2026-07-08")
    level = {"p50": 0.2, "p90": 0.4}
    return Report(
        "http://x.example/v1",
        text,
        equality=equality,
        reference=text,
        identity=identity,
        fingerprint=Fingerprint({"p": 1, text: 2}, True, 9),
        matches=[Match("a", 2, 2, 0), Match(text, 1, 2, 3, {text: (2, 5)})],
        checks=[CheckResult("one", "pass", text), CheckResult("two", "error", text)],
        caching=judge([5000] * 4, [0, 4500, 4500, None], [4500, 0, 0, None]),
        context=Context("warn", text, 32000, [32500, None], [[False, True], [True, True]]),
        perf=[LevelResult(1, 4, 1.0, level, level, level, 10.0, 4.0, 0)],
        errors={"perf": text},
        adaptations={"seed": text},
        notes=[text],
        requests_sent=7,
        seed=3,
    )


class Tags(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.open: list[str] = []
        self.seen: list[tuple[str, dict]] = []

    def handle_starttag(self, tag, attrs):
        self.seen.append((tag, dict(attrs)))
        if tag not in ("meta", "path", "circle"):
            self.open.append(tag)

    def handle_endtag(self, tag):
        if tag not in ("path", "circle"):
            assert self.open.pop() == tag


def read(page: str) -> Tags:
    tags = Tags()
    tags.feed(page)
    assert not tags.open, tags.open
    return tags


@pytest.mark.parametrize("text", ["a text", NASTY])
def test_the_page_is_sound_and_loads_nothing(text):
    page = everything(text).to_html()
    tags = read(page)
    assert [t for t, _ in tags.seen].count("script") == 1
    assert not [t for t, _ in tags.seen if t in ("img", "link", "iframe")]
    for tag, attrs in tags.seen:
        assert not any(name.startswith("on") for name in attrs), attrs
        assert "src" not in attrs and (tag == "a" or "href" not in attrs)
    assert "url(" not in page and "@import" not in page
    if text == NASTY:
        assert "alert(1)</script>" not in page and page.count("&lt;img src=x") > 8


def test_the_verdict_comes_first():
    page = everything().to_html()
    text = re.sub(r"<(style|script).*?</\1>|<[^>]+>", " ", page, flags=re.DOTALL)
    order = ["DIFFERENT", "distance between", "What it answers", "Could it be chance?"]
    order += ["Which model answers", "Is the cache", "keep to the API", "Whose tokenizer"]
    order += ["How fast", "quirks", "7 requests"]
    places = [text.index(part) for part in order]
    assert places == sorted(places)


def test_an_audit_that_found_nothing_out_has_a_page_too():
    page = Report("http://x/v1", "m", errors={"endpoint": "HTTP 401"}).to_html()
    read(page)
    assert "NO VERDICT" in page and "HTTP 401" in page


def test_a_third_long_text_shows_what_it_asked_for():
    row = [False] * 7 + [True] * 3
    by_name = [None, None, None, False, None, None, None, True, None, None]
    two = Report("http://x/v1", "m", context=Context("fail", "cut", 9, [9] * 2, [row, row]))
    three = Report(
        "http://x/v1", "m", context=Context("fail", "cut", 9, [9] * 3, [row, row, by_name])
    )
    for made, extra in ((two, 0), (three, 1)):
        page = made.to_html()
        read(page)
        cells = page[page.index('<div class="requests long">') :]
        assert cells.count('class="off"') == 8 * extra
        assert page.count("the nearest one that never was") == extra
        assert page.count("one that it was not asked for") == extra
    with speaking("zh"):
        assert "。第 3 篇点名问了两个编码" in three.to_html()
