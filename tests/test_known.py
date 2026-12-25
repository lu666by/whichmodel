"""The library of public models: finding them, and recognising one by its answers and its bill."""

from __future__ import annotations

import random

import pytest

from whichmodel.equality import Sample
from whichmodel.known import ASKED, TIMES, Bill, Identity, identify, library, usual_gap
from whichmodel.report import Report

HAIKU, OPUS = "anthropic/claude-haiku-4.5", "anthropic/claude-opus-4.8"


def answers_of(name: str, *, seed: int = 0, added: int = 0, billed_as: str | None = None):
    """What an endpoint with this model behind it would answer, and bill."""
    known, rng = library(), random.Random(seed)
    model, biller = known.models[name], known.models[billed_as or name]
    tokenizer, usual = biller.bills[0]
    samples = []
    for q in rng.sample(range(len(known.questions)), ASKED):
        count = known.tokenizers[tokenizer].get(q)
        bill = None if count is None else count + usual + added
        for text in rng.choices([*model.answers[q].elements()], k=TIMES):
            samples.append(Sample(q, text, bill))
    return samples


def test_the_library_is_complete():
    known = library()
    assert len(known.models) == 167 and len(known.questions) == 60
    for model in known.models.values():
        assert len(model.answers) == len(known.questions) and model.bills
        assert all(0 <= tokenizer < len(known.tokenizers) for tokenizer, _ in model.bills)
    assert {q.system for q in known.questions} and all(q.about for q in known.questions)


@pytest.mark.parametrize(
    ("said", "meant"),
    [
        ("claude-opus-4-8", OPUS),
        ("anthropic/claude-opus-4.8", OPUS),
        ("Claude-Opus-4.8", OPUS),
        ("claude-haiku-4-5-20251001", HAIKU),
        ("claude-opus-4-8:beta", OPUS),
        ("claude-opus-9", None),
        ("deepseek-chat", None),  # stands for whatever is current
        ("my-model", None),
    ],
)
def test_names_are_found_however_they_are_spelled(said, meant):
    found = library().find(said)
    assert (found and found.name) == meant


def test_the_vendor_of_a_name():
    known = library()
    assert known.vendors("claude-opus-9") == {"anthropic"}
    assert known.vendors("gpt-7.1-mini") == {"openai"}
    assert known.vendors("relay/claude-fable-5-2") == {"anthropic"}
    assert known.vendors("SmolLM2-135M-Instruct") == set()


def test_a_genuine_model_is_recognised():
    found = identify(answers_of(HAIKU), "claude-haiku-4-5")
    assert found.claimed == HAIKU and found.answers == ASKED * TIMES
    claimed = found.candidate(HAIKU)
    assert claimed and claimed.p_value > 0.01 and claimed.added == 0
    assert found.ranking[0].name == HAIKU and claimed in found.fitting()


def test_a_sibling_is_noticed():
    found = identify(answers_of(HAIKU), "claude-opus-4.8")
    claimed = found.candidate(OPUS)
    assert claimed and claimed.p_value < 0.001 and claimed.distance > 0.2
    assert claimed.added is None  # and counted with another tokenizer
    assert found.ranking[0].name == HAIKU
    assert found.test and found.test.evidence[0].distance > 0.5


def test_hidden_text_shows_in_the_bill():
    found = identify(answers_of(HAIKU, added=300), HAIKU)
    claimed = found.candidate(HAIKU)
    assert claimed and claimed.added == 300 and claimed.p_value > 0.01


def test_answers_that_the_study_would_have_left_out():
    """It dropped empty answers and those that the limit cut off."""
    samples = answers_of(HAIKU)
    samples += [Sample(0, ""), Sample(1, "I would be happy to pick an", 30, cut_off=True)]
    found = identify(samples, HAIKU)
    assert (found.asked, found.answers) == (len(samples), len(samples) - 2)
    assert not identify(samples[:9], HAIKU).ranking  # too few to say anything


def test_a_question_that_is_billed_in_two_ways():
    known = library()
    samples = answers_of(HAIKU)
    odd = [Sample(s.prompt_id, s.text, (s.prompt_tokens or 0) + 7) for s in samples[::10]]
    bill = identify([*samples, *odd], HAIKU).bill
    assert bill and bill.mixed == len({s.prompt_id for s in odd})
    assert bill.added(known.models[HAIKU]) == 0


def test_a_model_is_named_once_however_many_hosts_count_like_the_endpoint():
    model = next(m for m in library().models.values() if len(dict(m.bills)) > 1)
    users = {u.name for tokenizer, _ in model.bills for u in library().users(tokenizer)}
    bill = Bill(ASKED, {tokenizer: 0 for tokenizer, _ in model.bills})
    report = Report("http://x/v1", "m", identity=Identity(60, 60, 0, None, [], bill=bill))
    [text] = [f.text for f in report.findings() if f.topic == "Prompt bill"]
    assert text.count(model.name.partition("/")[2]) <= 1
    assert text.count(",") + 1 == len(users) or f"and {len(users) - 3} more" in text


def test_each_system_prompt_has_its_own_gap():
    """One token may be saved or lost where the system prompt meets the question."""
    questions = library().questions
    systems = sorted({q.system for q in questions})
    there = {q: 100 for q in range(len(questions))}
    here = {q: 110 + systems.index(questions[q].system) for q in there}
    assert usual_gap(here, there, questions)[0] == 1.0
    assert usual_gap({}, there, questions) == (0.0, 0)
