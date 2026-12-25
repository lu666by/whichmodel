from __future__ import annotations

import json

import whichmodel.__main__ as cli


def test_the_demo_shows_what_it_promises(tmp_path, capsys):
    out, js, page = tmp_path / "d.md", tmp_path / "d.json", tmp_path / "d.html"
    assert cli.main(["demo", "--out", str(out), "--json", str(js), "--html", str(page)]) == 0
    data = json.loads(js.read_text(encoding="utf-8"))
    assert data["verdict"] == "DIFFERENT" and not data["errors"]
    assert "claude-haiku-4.5, not like claude-opus-4.8" in data["summary"]
    failed = [f["topic"] for f in data["findings"] if f["status"] == "fail"]
    assert failed == ["Known models", "Prompt bill", "Hidden prompt", "Long prompts"]
    assert all(c["status"] == "pass" for c in data["checks"])
    text = out.read_text(encoding="utf-8")
    assert (
        "A demonstration without a network: relay.example is made up" in text
        and "412 tokens more" in text
    )
    assert page.stat().st_size > 0


def test_the_demo_is_always_the_same(tmp_path, capsys):
    def findings(name):
        cli.main(["demo", "--json", str(tmp_path / name)])
        return json.loads((tmp_path / name).read_text(encoding="utf-8"))["findings"]

    assert findings("a.json") == findings("b.json")
