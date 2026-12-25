from __future__ import annotations

import json
from collections import Counter

import pytest

from whichmodel.equality import Sample
from whichmodel.fingerprint import Fingerprint
from whichmodel.questions import Question
from whichmodel.recording import BadRecording, Recording

QUESTIONS = [Question("Nenne ein Tier.", "animal (German)"), Question("说一种颜色。", "colour")]


def example(**changes) -> Recording:
    samples = [Sample(0, "Hund", 9, reasoned=True)] * 3
    samples += [Sample(0, "Katze", 9), Sample(1, "蓝色"), Sample(1, "")]
    fields = {
        "model": "some-model",
        "host": "api.example.com",
        "api": "anthropic",
        "questions": QUESTIONS,
        "samples": samples,
        "max_tokens": 4096,
        "extra": {"output_config": {"effort": "low"}},
        "fingerprint": Fingerprint({"digits": 30, "hindi": 41}, True, 14),
    }
    return Recording(**{**fields, **changes})


def test_a_recording_survives_the_file(tmp_path):
    path = tmp_path / "r.json"
    path.write_text(example().to_json(), encoding="utf-8")
    back = Recording.load(path)
    assert back.questions == QUESTIONS and back.max_tokens == 4096 and back.temperature == 1.0
    assert Counter(back.samples) == Counter(example().samples)
    assert back.fingerprint == Fingerprint({"digits": 30, "hindi": 41}, True, 14)
    assert back.extra == {"output_config": {"effort": "low"}} and back.api == "anthropic"
    assert back.age == 0 and back.describe().startswith("some-model at api.example.com, recorded t")
    # and people can read it: what was asked is on one line with what was answered
    line = next(row for row in path.read_text(encoding="utf-8").splitlines() if "Tier" in row)
    row = json.loads(line.strip().rstrip(","))
    assert row["answers"] == {"Hund": 3, "Katze": 1} and row["reasoned"] == 3


def test_the_age_of_a_recording():
    assert example(recorded="2024-01-01 00:00 UTC").age > 700
    assert example(recorded="2024-01-01 00:00 UTC").describe().endswith(" days ago")


TOO_MANY = {"question": "?", "about": "", "prompt_tokens": 1, "reasoned": 0}
TOO_MANY["answers"] = {"a": 10**9}
NONE = {**TOO_MANY, "answers": {}}
ROOM = {"max_tokens": 50_000, "temperature": 1, "extra": {}}


def spoil(**changes) -> str:
    return json.dumps({**json.loads(example().to_json()), **changes})


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("{", "not JSON"),
        ("[1, 2]", "not a recording"),
        ('{"model": "x"}', "not a recording"),
        (spoil(whichmodel_recording=2), "another version"),
        (spoil(questions=[]), "no answers"),
        (spoil(questions=[{"question": "?"}]), "damaged"),
        (spoil(questions="?"), "damaged"),
        (spoil(api="smoke signals"), "unknown API format"),
        (spoil(recorded="yesterday"), "damaged"),
        (spoil(settings=None), "damaged"),
        (spoil(model=None), "expected a text"),
        (spoil(questions=[TOO_MANY]), "expected a count"),
        ("[" * 100_000, "not JSON"),
        # what a stranger's file must not decide
        (spoil(questions=[NONE] * 1001), "more than 1,000 questions"),
        (spoil(questions=[{**NONE, "answers": {"a": 60_000, "b": 60_000}}]), "100,000 answers"),
        (spoil(settings=ROOM), "answers of more than 32,000 tokens"),
        (
            spoil(settings={"max_tokens": 1, "temperature": 1, "extra": {"model": "x"}}),
            "sets model",
        ),
    ],
    ids=lambda text: text[:30],  # some of the files are long
)
def test_bad_files_are_refused_with_a_reason(text, message):
    with pytest.raises(BadRecording, match=message):
        Recording.from_json(text)


def test_names_in_a_recording_cannot_write_to_the_terminal():
    recording = Recording.from_json(spoil(model="real\x1b[2J\x1b[H fake", host="a\nb"))
    assert (recording.model, recording.host) == ("real[2J[H fake", "a b")
