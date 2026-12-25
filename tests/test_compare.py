from __future__ import annotations

import json

import whichmodel.__main__ as cli

from .fake_api import FakeModel


def compare(server, *names, out=None, args=()):
    argv = ["compare", "--base-url", server.url, "--models", *names, "--api-key-env", ""]
    argv += ["--num-permutations", "1000", "--seed", "1", *args]
    return cli.main([*argv, "--json", str(out)] if out else argv)


def test_one_model_under_two_names(serve, tmp_path, capsys):
    server, out = serve(), tmp_path / "c.json"
    # "large" and "small" are what the server really is; "other" is another model
    server.server.models = {"other": FakeModel(seed=7), "small": server.server.model}
    assert compare(server, "large", "small", "other", out=out, args=("--strict",)) == 2
    text = capsys.readouterr().out
    assert "**NO DIFFERENCE FOUND** between `large`, `small`: probably one model." in text
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["groups"] == [["large", "small"], ["other"]]
    pairs = {(p["a"], p["b"]): p for p in data["pairs"]}
    assert not pairs["large", "small"]["different"] and pairs["large", "other"]["different"]
    assert pairs["large", "small"]["answers"] == 200 and pairs["large", "small"]["bill"] == "alike"
    assert data["requests_sent"] == server.server.requests


def test_names_that_all_differ_are_asked_no_more(serve, capsys):
    server = serve()
    server.server.models = {"other": FakeModel(seed=7)}
    assert compare(server, "one", "other", args=("--strict",)) == 0
    assert "no two of these names answer alike" in capsys.readouterr().out
    assert server.server.requests < 2 * 200


def test_a_name_that_does_not_work_is_left_out(serve, capsys, monkeypatch):
    server = serve()
    usual = server.server.chat

    async def chat(request, body, number):
        if body["model"] == "gone":
            return server.server.error(404, "The model `gone` does not exist")
        return await usual(request, body, number)

    monkeypatch.setattr(server.server, "chat", chat)
    assert compare(server, "a", "gone", "b") == 1
    out = capsys.readouterr().out
    assert "`gone` could not be asked: HTTP 404" in out and "between `a`, `b`" in out
