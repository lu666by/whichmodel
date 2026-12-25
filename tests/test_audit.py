"""Whole audits of stand-ins that answer like public models, and what the report makes of them."""

from __future__ import annotations

import asyncio
import json

import httpx
import pytest

import whichmodel.__main__ as cli
from whichmodel.audit import run
from whichmodel.demo import StandIn
from whichmodel.report import Report

HAIKU, OPUS = "anthropic/claude-haiku-4.5", "anthropic/claude-opus-4.8"


URL = "https://relay.example/v1"


def audit(stand_in, model: str, *options: str, sections=("known",), url=URL) -> Report:
    argv = ["audit", "--base-url", url, "--model", model]
    argv += ["--api-key-env", "", "--seed", "3", "--only", *sections, *options]
    args = cli.parser().parse_args(argv)
    args.transport = httpx.MockTransport(stand_in)
    cli.check_audit(args, args.error)
    return asyncio.run(run(args))


def found(report: Report) -> dict[tuple[str, str], str]:
    return {(f.topic, f.status): f.text for f in report.findings()}


def test_a_genuine_model_passes():
    report = audit(StandIn(HAIKU), "claude-haiku-4-5")
    assert report.verdict()[0] == "NO DIFFERENCE FOUND" and not report.problems()
    said = found(report)
    assert "answers like claude-haiku-4.5 did in July 2026" in said["Known models", "pass"]
    assert "billed exactly like those of" in said["Prompt bill", "pass"]


def test_a_cheaper_sibling_is_named():
    report = audit(StandIn(HAIKU), "claude-opus-4-8")
    verdict, why = report.verdict()
    assert verdict == "DIFFERENT"
    assert why == "it answers like claude-haiku-4.5, not like claude-opus-4.8"
    said = found(report)
    assert "claude-haiku-4.5 fits" in said["Known models", "fail"]
    assert "another model, or a relay that counts by itself" in said["Prompt bill", "fail"]


def test_a_name_of_the_endpoints_own():
    assert audit(StandIn(HAIKU), "smart").verdict()[0] == "NO VERDICT"
    assert audit(StandIn(HAIKU), "smart", "--known", "claude-opus-4.8").verdict()[0] == "DIFFERENT"
    with pytest.raises(SystemExit):
        audit(StandIn(HAIKU), "smart", "--known", "claude-opus-99")


def test_a_model_too_new_for_the_library():
    """Its vendor is known: another vendor's answers and tokenizer together give it away."""
    report = audit(StandIn("meta-llama/llama-3.3-70b-instruct"), "claude-opus-9")
    verdict, _ = report.verdict()
    said = found(report)
    assert verdict == "DIFFERENT" and "no model of anthropic uses" in said["Known models", "fail"]
    # An older model of the vendor could be a relative, and is no proof of anything.
    report = audit(StandIn(HAIKU), "claude-opus-9")
    assert report.verdict()[0] == "NO VERDICT" and not report.problems()
    assert "not in the library" in found(report)["Known models", "info"]


@pytest.mark.parametrize(
    ("hidden", "topic", "status"),
    [(0, "Prompt bill", "pass"), (40, "Prompt bill", "warn"), (400, "Hidden prompt", "fail")],
)
def test_text_in_front_of_every_prompt(hidden, topic, status):
    report = audit(StandIn(HAIKU, hidden=hidden), HAIKU)
    said = found(report)
    assert ("Known models", "pass") in said and (topic, status) in said
    if hidden:
        assert f"{hidden} tokens more" in said[topic, status]


def test_hidden_text_without_anything_to_compare_with():
    report = audit(StandIn(HAIKU, hidden=900), "my-model", sections=("tokenizer",))
    assert "are text that you did not write" in found(report)["Hidden prompt", "fail"]
    assert not audit(StandIn(HAIKU), "my-model", sections=("tokenizer",)).problems()


def test_a_password_in_the_address_stays_out_of_the_report():
    url = "https://me:secret@relay.example/v1"
    report = audit(StandIn(HAIKU), "my-model", "--seed", "0", sections=("tokenizer",), url=url)
    assert not report.errors
    for text in (report.to_markdown(), report.to_html(), report.to_json()):
        assert URL in text and "secret" not in text
    assert "`--seed 0` asks the same questions again" in report.to_markdown()


def test_a_redirect_is_told_and_not_followed():
    asked = []

    def moved(request):
        asked.append(request.url.scheme)
        there = str(request.url.copy_with(scheme="https", query=b"token=1"))
        return httpx.Response(308, headers={"Location": there})

    report = audit(moved, "my-model", url="http://relay.example/v1")
    assert report.errors["endpoint"] == (
        "HTTP 308: Permanent Redirect (it redirects to https://relay.example/v1: use that for "
        "--base-url)"
    )
    assert set(asked) == {"http"}


class Thinks(StandIn):
    """A model that reasons unless it is told not to, in its own words."""

    switch: tuple[str, object] | None = None

    def respond(self, body, limit):
        if any(key not in ALLOWED for key in body):
            error = {"message": "Unknown parameter", "type": "invalid_request_error"}
            return httpx.Response(400, json={"error": error})
        thinks = not self.switch or body.get(self.switch[0]) != self.switch[1]
        if thinks and limit <= 200:
            choice = {"index": 0, "finish_reason": "length"}
            choice["message"] = {"role": "assistant", "content": "", "reasoning": "Hm, let me see"}
            usage = {"prompt_tokens": 30, "completion_tokens": limit, "total_tokens": 30 + limit}
            return httpx.Response(200, json={"id": "1", "choices": [choice], "usage": usage})
        response = super().respond(body, limit)
        if thinks:
            data = json.loads(response.content)
            data["choices"][0]["message"]["reasoning"] = "Hm, let me see"
            response = httpx.Response(200, json=data)
        return response


ALLOWED = {"model", "messages", "max_tokens", "temperature", "thinking", "stream"}


def test_reasoning_is_switched_off_where_that_is_possible():
    stand_in = Thinks(HAIKU)
    stand_in.switch = ("thinking", {"type": "disabled"})
    report = audit(stand_in, HAIKU)
    assert report.identity and report.identity.reasoned == 0
    assert report.verdict()[0] == "NO DIFFERENCE FOUND"
    assert stand_in.requests[-1]["thinking"] == {"type": "disabled"}


def test_a_model_that_cannot_stop_reasoning_gets_room_and_the_benefit_of_the_doubt():
    report = audit(Thinks(HAIKU), "claude-opus-4.8")
    assert report.identity and report.identity.reasoned == report.identity.answers == 60
    assert "models in the library did not" in found(report)["Known models", "warn"]
    assert report.verdict()[0] == "NO VERDICT"


def test_too_few_answers_are_no_answer():
    class Silent(StandIn):
        def answer(self, body, prompt, place):
            return "" if place is not None else super().answer(body, prompt, place)

    report = audit(Silent(HAIKU), HAIKU)
    assert "only 0 of 60 answers" in found(report)["Known models", "warn"]
    assert report.verdict()[0] == "NO VERDICT" and not report.errors
    assert ("Known models", "info") in found(audit(Silent(HAIKU), "my-model"))
