from __future__ import annotations

import json

import pytest

from whichmodel.caching import judge
from whichmodel.client import APIError, describe
from whichmodel.conformance import CheckResult
from whichmodel.context import Context
from whichmodel.equality import EqualityResult, Evidence, Null
from whichmodel.fingerprint import BillCheck, Fingerprint, Match
from whichmodel.perf import LevelResult
from whichmodel.report import Report, histogram, shares, told
from whichmodel.terminal import columns, render


def report(**fields) -> Report:
    return Report("http://x/v1", "m", **fields)


def comparison(p_value: float = 0.5, distance: float = 0.0, **fields) -> EqualityResult:
    result = EqualityResult(distance, p_value, 0.01, 200, 400, 20, 50, 1000, **fields)
    result.empty_rate = {"audit": 0.0, "reference": 0.0}
    return result


def test_text_from_the_endpoint_cannot_break_the_report():
    nasty = "HTTP 500: a | b\r\n<img src=x>\n\nc"
    text = report(
        checks=[CheckResult("a check", "error", nasty), CheckResult("another", "pass", "fine")],
        adaptations={"seed": f'not sent; the endpoint said "{nasty}"'},
        errors={"equality": nasty},
        equality=comparison(
            0.001, evidence=[Evidence("a|b?", "", 0.5, [("`|<b>\n# x", 9)], [(nasty, 1)])]
        ),
        reference="ref",
    ).to_markdown()
    clean = "HTTP 500: a \\| b &lt;img src=x> c"
    assert f"| 💥 | a check | {clean} |\n| ✅ | another | fine |" in text
    assert f"| 💥 | Answers | not completed: {clean} |" in text
    assert f'the endpoint said "{clean}"' in text
    assert "| a\\|b? | `ˋ¦<b> # x` ×9 | `HTTP 500: a ¦ b <img src=x> c` ×1 |" in text


def test_the_verdict_comes_first_and_the_worst_finding_next():
    caching = judge([5000] * 4, [0] * 4, [4500] * 4)
    checks = [CheckResult("one", "pass", "x"), CheckResult("two", "warn", "y")]
    made = report(equality=comparison(0.001, 0.4), reference="r", caching=caching, checks=checks)
    text = made.to_markdown()
    assert text.index("**DIFFERENT**") < text.index("| ❌ |") < text.index("| ⚠️ |")
    statuses = [f.status for f in made.findings()]
    assert statuses == ["fail", "fail", "warn", "info"]
    assert [f.topic for f in made.problems()] == ["Answers", "Caching"]
    data = json.loads(made.to_json())
    made.errors = {"perf": "HTTP 500"}  # the exit status 1 tells of these
    assert [f.topic for f in made.problems()] == ["Answers", "Caching"]
    assert data["verdict"] == "DIFFERENT" and data["equality"]["reject"] is True
    assert [f["status"] for f in data["findings"]] == statuses and data["errors"] == {}


@pytest.mark.parametrize(
    ("distance", "said"),
    [(0.03, "two ways to run the same model"), (0.1, "quantised"), (0.5, "different models")],
)
def test_a_distance_is_put_into_words(distance, said):
    made = report(equality=comparison(0.001, distance, calibrated=True), reference="r")
    assert said in made.findings()[0].text
    made = report(equality=comparison(0.001, distance), reference="r")  # other questions
    assert said not in made.findings()[0].text


def test_answers_that_never_repeat_are_pointed_out():
    seen = [
        report(equality=comparison(0.5, self_similarity=s), reference="r").findings()[0].text
        for s in (0.05, 0.5)
    ]
    assert ["raise --samples-per-prompt" in text for text in seen] == [True, False]


def test_reasoning_on_one_side_only_is_pointed_out():
    result = comparison(0.001, 0.3, reasoned_rate={"audit": 1.0, "reference": 0.0})
    text = report(equality=result, reference="r").findings()[0].text
    assert "reasoned before 100% of its answers and the reference before 0%" in text


@pytest.mark.parametrize(
    ("bill", "status", "said"),
    [
        (BillCheck(40, 0, 0, 0), "pass", "exactly like"),
        (BillCheck(40, 40, 30, 0), "warn", "30 tokens more"),
        (BillCheck(40, 40, 400, 0), "fail", "text that you did not write"),
        (BillCheck(40, 40, -4, 0), "pass", "4 tokens less"),
        (BillCheck(40, 25, None, 0), "fail", "25 of 40 prompts are counted differently"),
        (BillCheck(40, 0, 0, 3, (50, 57)), "warn", "for example 50 and 57 tokens"),
    ],
)
def test_the_prompt_bill(bill, status, said):
    found = report(bill=bill).findings()
    assert any(f.status == status and said in f.text for f in found), found


def test_every_tokenizer_that_fits_the_bill_is_named():
    fits = [Match("a (A 1)", 2, 2, 0), Match("b", 2, 2, 0), Match("c", 1, 2, 3)]
    fp = Fingerprint({"p": 1, "q": 2}, True, 9, failed={"r": "HTTP 400: filtered"})
    text = report(fingerprint=fp, matches=fits).to_markdown()
    assert "the bill matches a and b on all 2 probes" in text
    assert "could not be billed: r (HTTP 400: filtered)" in text
    text = report(fingerprint=fp, matches=fits[2:]).to_markdown()
    assert "matches none of the built-in tokenizers" in text and "| c | 1/2 | 3 |" in text


@pytest.mark.parametrize(("claimed", "status"), [("a", "pass"), ("c", "fail"), ("d", "error")])
def test_the_claimed_tokenizer(claimed, status):
    matches = [Match("a", 2, 2, 0), Match("c", 1, 2, 3)]
    fp, failed = Fingerprint({"p": 1, "q": 2}, True, 9), {"d": "no such file"}
    made = report(
        fingerprint=fp, matches=matches, claimed_tokenizer=claimed, tokenizer_errors=failed
    )
    assert [(f.topic, f.status) for f in made.findings()] == [("Tokenizer", status)]


def test_empty_answers_and_lost_requests_are_noted():
    result = comparison()
    text = report(equality=result, reference="r").to_markdown()
    assert "empty" not in text and "left out" not in text
    result.empty_rate["audit"], result.failed = 0.4, {"audit": 10, "reference": 0}
    text = report(equality=result, reference="r").to_markdown()
    assert "40% of the endpoint's answers and 0% of the reference's are empty" in text
    assert "left out: 10 to the endpoint, 0 to the reference" in text


def test_the_latency_table_explains_itself():
    good = LevelResult(1, 4, 1.0, {"p50": 0.1, "p90": 0.2}, {}, {}, 10.0, 4.0, 0)
    bad = LevelResult(16, 30, 9.0, {}, {}, {}, 1.0, 0.0, 2, retries=7, errors={"HTTP 429": 2})
    text = report(perf=[good, bad]).to_markdown()
    assert "With 1 at a time:" not in text
    note = next(line for line in text.splitlines() if line.startswith("With 16 at a time:"))
    assert "2 × HTTP 429" in note and "7 requests were sent again" in note
    assert "raise `--perf-max-tokens`" in note


@pytest.mark.parametrize(
    ("read", "written", "status", "said"),
    [
        ([0, 4500, 4500, 4500], [4500, 0, 0, 0], "pass", "all 3 repeats"),
        ([0, 0, 4500, 0], [4500, 4500, 0, 4500], "warn", "only 1 of 3"),
        ([0, 0, 0, 0], [4500, 4500, 4500, 4500], "fail", "none is ever read"),
        ([0, 0, 0, 0], [None] * 4, "warn", "cost the full price"),
        ([None] * 4, [None] * 4, "info", "does not report"),
        ([2000, 6500, 6500, 6500], [None] * 4, "warn", "already read 2,000 tokens"),
        ([16, 4528, 4528, 4528], [None] * 4, "pass", "all 3 repeats"),  # a chat template's start
    ],
)
def test_what_the_cache_numbers_mean(read, written, status, said):
    found = judge([5000] * 4, read, written)
    assert found.status == status and said in found.detail


def test_the_table_of_long_prompts():
    found = Context("fail", "cut", 32000, [32500, None], [[False, True], [False, True]])
    text = report(context=found).to_markdown()
    assert "| ❌ | Long prompts | cut |" in text
    assert "| 1 | 32,500 | □ ■ |\n| 2 | – | □ ■ |" in text
    assert "Text 3" not in text
    row = [False] * 7 + [True] * 3
    by_name = [None, None, None, False, None, None, None, True, None, None]
    text = report(context=Context("fail", "cut", 9, [9] * 3, [row, row, by_name])).to_markdown()
    assert "| 3 | 9 | · · · □ · · · ■ · · |" in text
    assert "missing both times, and for the nearest one that never was." in text
    alone = [None] * 5 + [False] + [None] * 4
    text = report(
        context=Context("warn", "?", 9, [9] * 3, [[False] * 10] * 2 + [alone])
    ).to_markdown()
    assert "Text 3 asked by name for a code that was missing both times.\n" in text
    refused = Context("info", "refused", 32000, [], [])
    assert "## Long prompts" not in report(context=refused).to_markdown()


def test_shares_do_not_promise_more_than_there_is():
    assert shares([("a", 2)]) == [("a", "×2")]
    assert shares([("a", 15), ("b", 5)]) == [("a", "75%"), ("b", "25%")]
    assert told([("a", 6), ("", 6)]) == "`a` 50%, (empty) 50%" and told([]) == "–"


def test_the_histogram_marks_the_observed_value():
    bars, mark, scale = histogram(Null([1, 5, 9, 5, 1], 0.1, 0.2, 0.4), width=40)
    assert mark.index("◆") == 39 and len(bars) < 20  # far outside of what chance does
    assert scale.startswith("0.100") and scale.endswith("0.400")
    bars, mark, _ = histogram(Null([4], 0.0, 1e-6, 0.0), width=40)
    assert mark == "◆" and "█" in bars


def test_an_endpoint_cannot_write_to_the_terminal():
    clear, backwards = "\x1b[2J", "\u202e"
    answers = [(f"{clear}all\rfine{backwards}", 30)]
    made = report(
        equality=comparison(0.001, 0.4, evidence=[Evidence("q", "animal", 0.9, answers, answers)]),
        reference="real-model at api.example.com",
        checks=[CheckResult("a check", "warn", f"the endpoint says{clear} {backwards}no")],
        errors={"perf": describe(APIError(500, f"{clear}busy\n::error::{backwards}"))},
    )
    for text in (made.to_markdown(), render(made, 80, colour=False), made.to_html()):
        assert "\x1b" not in text and "\r" not in text and backwards not in text
        assert "all fine" in text and "the endpoint says" in text and "busy ::error::" in text


def test_the_terminal_summary():
    evidence = [Evidence("说一种动物", "animal (Chinese)", 0.9, [("熊猫", 30)], [("老虎", 30)])]
    made = report(
        equality=comparison(0.001, 0.4, evidence=evidence),
        reference="real-model at api.example.com",
        checks=[CheckResult("a check", "fail", "a long explanation " * 9)],
    )
    plain = render(made, 80, colour=False)
    assert "DIFFERENT  it does not answer like the reference" in plain and "\x1b" not in plain
    assert max(map(columns, plain.splitlines())) <= 80
    assert "熊猫 100%" in plain and "老虎 100%" in plain
    assert "\x1b[31mFAIL" in render(made, 80, colour=True)
    assert "report.html" in render(made, 80, False, ["report.html"])
