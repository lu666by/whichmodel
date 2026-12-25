"""The reports in Chinese: every text has a translation, and a whole report shows no other."""

from __future__ import annotations

import ast
import json
import re
import string
from pathlib import Path

import pytest

import whichmodel.__main__ as cli
from whichmodel import report
from whichmodel.audit import SECTIONS
from whichmodel.chinese import TEXTS
from whichmodel.conformance import CHECKS
from whichmodel.known import library
from whichmodel.language import say, speaking
from whichmodel.page import WORDS
from whichmodel.questions import _LABELS, LANGUAGES, THINGS, ask, label
from whichmodel.terminal import columns, wrap

SOURCES = [p for p in Path(cli.__file__).parent.glob("*.py") if p.stem not in ("chinese",)]
# What is said by another name than its own text.
NAMED = {
    *(report.DIFFERENT, report.SAME, report.NOTHING, report.SOURCE, report.HOW_TO_COMPARE),
    *(*report.TOPICS.values(), "Endpoint", "Prompt bill", "Hidden prompt"),
    *(*WORDS.values(), *(status.upper() for status in WORDS)),
    *(*SECTIONS.values(), *(name for name, _, _ in CHECKS), "local weights"),
    *(words for _, words in _LABELS),
    *(*THINGS, "coin flip", "letter", "number", "password", "secret password"),
    *(*(language.name for language in LANGUAGES), "Arabic"),
}


def fields(text: str) -> set[str]:
    return {name for _, name, _, _ in string.Formatter().parse(text) if name}


def said() -> dict[str, set[str] | None]:
    """Every text in a call of ``say``, with the names of its parts (None: they are not listed)."""
    found: dict[str, set[str] | None] = {}
    for path in SOURCES:
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
                continue
            if node.func.id not in ("say", "_row"):
                continue
            for arg in node.args if node.func.id == "_row" else node.args[:1]:
                if isinstance(arg, ast.Constant) and arg.value:
                    names = {k.arg for k in node.keywords}
                    found[arg.value] = None if None in names else names  # type: ignore[assignment]
    return found


def test_every_text_has_a_translation_and_every_translation_a_text():
    texts = said()
    assert len(texts) > 300
    assert set(texts) | NAMED == set(TEXTS)


def test_translations_use_the_parts_that_they_get():
    for text, names in said().items():
        for wording in (text, TEXTS[text]):
            assert names is None or fields(wording) <= names, wording
        assert fields(TEXTS[text]) - {"number"} <= fields(text), text  # "July" has a number too


def test_there_is_no_space_between_two_chinese_characters():
    with speaking("zh"):
        text = "{who} said"
        assert say(text, who="claude-opus-4.8") == "claude-opus-4.8 的回答"
        assert say(text, who=say("the endpoint")) == "被测接口的回答"
        assert say(
            "the model does not see {part} of a prompt of {size}", part="前 70%", size="5"
        ) == ("5 的提示词，模型看不到前 70%")
    assert say(text, who=say("the endpoint")) == "the endpoint said"
    assert not [t for t in TEXTS.values() if re.search(r"[\u4e00-\u9fff] [\u4e00-\u9fff]", t)]


def test_every_question_has_a_name_in_chinese():
    asked = [question.about for seed in range(40) for question in ask(60, seed)]
    for about in {*asked, *(question.about for question in library().questions)}:
        assert label(about) == about
        with speaking("zh"):
            assert re.fullmatch("[^a-zA-Z ]{3,}|[0-9]+ 到 [0-9]+ 的数字（.+）", label(about)), about
    with speaking("zh"):
        assert label("something of one's own") == "something of one's own"


def test_lines_of_chinese_are_cut_by_their_width():
    text = "它的回答像 claude-haiku-4.5，不像 claude-opus-4.8：请用 --param 重设（再测一次）。"
    for width in range(20, 90):
        lines = wrap(text, width)
        assert "".join(lines).replace(" ", "") == text.replace(" ", "")
        assert all(columns(line) <= width for line in lines)
        assert not any(line[0] in "，。：）" or line[-1] in "（" for line in lines)
        assert sum("claude-haiku-4.5" in line for line in lines) == 1
    assert wrap("a b", 80) == ["a b"] and wrap("", 80) == [""]
    long = "it answers like claude-haiku-4.5, not like claude-opus-4.8"
    assert wrap(long, 30) == ["it answers like", "claude-haiku-4.5, not like", "claude-opus-4.8"]


ENGLISH = re.compile(r"(?:\b[a-z]{2,}\b[ ,]+){3,}[a-z]+")  # four words in a row


def test_a_whole_report_in_chinese(tmp_path, capsys):
    out, js, page = tmp_path / "d.md", tmp_path / "d.json", tmp_path / "d.html"
    argv = ["demo", "--lang", "zh", "--out", str(out), "--json", str(js), "--html", str(page)]
    assert cli.main(argv) == 0
    text = out.read_text(encoding="utf-8")
    assert "**不一致**：它的回答像 claude-haiku-4.5，不像 claude-opus-4.8。" in text
    assert "模型看不到前 70%，却按全部长度收费：要么半路被截断，要么模型读不了这么长" in text
    assert "第 3 篇点名问了两个编码" in text
    data = json.loads(js.read_text(encoding="utf-8"))
    assert data["verdict"] == "DIFFERENT"  # for programs, it is the same word in every language
    assert "claude-haiku-4.5" in data["summary"] and "它的回答像" in data["summary"]
    html = page.read_text(encoding="utf-8")
    assert '<html lang="zh-CN">' in html and "<strong>不一致</strong>" in html
    html = re.sub(r"<(script|style)>.*?</\1>", "", html, flags=re.DOTALL)
    html = re.sub(r"<[^>]*?>", " ", re.sub(r'data-tip="([^"]*)"', r">\1<", html))
    said = capsys.readouterr()
    assert "分词器指纹 ... 完成" in said.err and "[whichmodel] 隐藏提示词：" in said.err
    for words in (text, html, said.err, *(f["text"] for f in data["findings"])):
        assert not ENGLISH.findall(words)


def test_the_language_can_be_set_for_good(monkeypatch, capsys):
    monkeypatch.setenv("WHICHMODEL_LANG", "zh")
    known = ["audit", "--base-url", "http://127.0.0.1:9/v1", "--model", "m", "--dry-run"]
    assert cli.main(known) == 0 and "大约会收到" in capsys.readouterr().out
    assert cli.main([*known, "--lang", "en"]) == 0 and "would get" in capsys.readouterr().out
    assert say("the endpoint") == "the endpoint"  # and nothing is left of it
    monkeypatch.setenv("WHICHMODEL_LANG", "de")
    with pytest.raises(SystemExit):
        cli.main(known)
    assert "WHICHMODEL_LANG must be one of en, zh, not 'de'" in capsys.readouterr().err
    monkeypatch.delenv("WHICHMODEL_LANG")
    assert cli.main(known) == 0 and "would get" in capsys.readouterr().out
