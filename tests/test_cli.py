from __future__ import annotations

import json

import pytest

import whichmodel.__main__ as cli


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    """Built-in candidates would be downloaded; tests use local tokenizers only."""
    monkeypatch.setattr(cli, "KNOWN_TOKENIZERS", {})


def test_full_audit_against_a_substituted_model(serve, tokenizer_file, tmp_path, capsys):
    target, reference = serve(seed=3, overbill=1.4), serve(seed=0)
    out, js = tmp_path / "report.md", tmp_path / "report.json"
    code = cli.main(
        [
            "audit",
            "--base-url",
            target.url,
            "--model",
            "fake-model",
            "--candidate",
            f"fake-bpe=file:{tokenizer_file}",
            "--claimed-tokenizer",
            f"file:{tokenizer_file}",
            "--reference-url",
            reference.url,
            "--samples-per-prompt",
            "4",
            "--levels",
            "1",
            "2",
            "--perf-max-tokens",
            "8",
            "--out",
            str(out),
            "--json",
            str(js),
            "--strict",
        ]
    )
    assert code == 2
    report = out.read_text(encoding="utf-8")
    for heading in (
        "Tokenizer fingerprint",
        "Model equality test",
        "API conformance",
        "Latency and throughput",
    ):
        assert f"## {heading}" in report
    assert "DIFFERENT" in report
    assert "matches **fake-bpe** on all" in report
    data = json.loads(js.read_text(encoding="utf-8"))
    assert data["equality"]["reject"] is True
    err = capsys.readouterr().err
    assert "check failed: completion tokens are billed honestly" in err
    assert "the equality test rejected the reference model" in err


def test_clean_audit_exits_zero(serve, tokenizer_file, tmp_path):
    server = serve()
    code = cli.main(
        [
            "audit",
            "--base-url",
            server.url,
            "--model",
            "fake-model",
            "--only",
            "conformance",
            "tokenizer",
            "--claimed-tokenizer",
            f"file:{tokenizer_file}",
            "--out",
            str(tmp_path / "r.md"),
            "--strict",
        ]
    )
    assert code == 0


def test_a_reasoning_model_audits_clean(serve, tokenizer_file, tmp_path):
    server = serve(reasoning_tokens=12, reasoning_params=True)
    out, js = tmp_path / "r.md", tmp_path / "r.json"
    code = cli.main(
        [
            "audit",
            "--base-url",
            server.url,
            "--model",
            "fake-model",
            "--candidate",
            f"fake-bpe=file:{tokenizer_file}",
            "--claimed-tokenizer",
            f"file:{tokenizer_file}",
            "--levels",
            "1",
            "--perf-max-tokens",
            "24",
            "--out",
            str(out),
            "--json",
            str(js),
            "--strict",
        ]
    )
    assert code == 0
    report = out.read_text(encoding="utf-8")
    assert "## Endpoint quirks" in report and "`max_completion_tokens`" in report
    assert "matches **fake-bpe** on all" in report
    data = json.loads(js.read_text(encoding="utf-8"))
    assert set(data["adaptations"]) == {"max_tokens", "temperature"}
    assert data["tokens_used"]["reasoning"] > 0


def test_equality_refuses_a_temperature_the_endpoint_ignores(serve, tmp_path):
    server = serve(reasoning_tokens=4, reasoning_params=True)
    args = ["audit", "--base-url", server.url, "--model", "fake-model", "--only", "equality"]
    args += ["--reference-url", server.url, "--samples-per-prompt", "2"]
    with pytest.raises(SystemExit, match="rerun with --temperature 1"):
        cli.main([*args, "--temperature", "0.7", "--out", str(tmp_path / "r.md")])
    assert cli.main([*args, "--out", str(tmp_path / "r.md")]) == 0


def test_custom_prompts(serve, tmp_path):
    server = serve()
    prompts = tmp_path / "prompts.json"
    prompts.write_text('["first private prompt", "second private prompt"]', encoding="utf-8")
    code = cli.main(
        [
            "audit",
            "--base-url",
            server.url,
            "--model",
            "fake-model",
            "--only",
            "equality",
            "--reference-url",
            server.url,
            "--prompts",
            str(prompts),
            "--samples-per-prompt",
            "3",
            "--json",
            str(tmp_path / "r.json"),
            "--out",
            str(tmp_path / "r.md"),
        ]
    )
    assert code == 0
    data = json.loads((tmp_path / "r.json").read_text(encoding="utf-8"))
    assert data["equality"]["num_prompts"] == 2 and data["equality"]["n_audit"] == 6
    lines = tmp_path / "prompts.txt"
    lines.write_text("one\n\ntwo\nthree\n", encoding="utf-8")
    assert cli.load_prompts(lines) == ["one", "two", "three"]


def test_tokenizers_listing(monkeypatch, capsys):
    monkeypatch.setattr(cli, "KNOWN_TOKENIZERS", {"demo (Demo 1)": "hf:org/demo"})
    assert cli.main(["tokenizers"]) == 0
    assert "hf:org/demo" in capsys.readouterr().out


def test_claimed_tokenizer_resolution(monkeypatch):
    monkeypatch.setattr(
        cli, "KNOWN_TOKENIZERS", {"qwen (Qwen2.5)": "hf:Qwen/x", "llama-3": "hf:meta/y"}
    )
    assert cli.resolve_tokenizer("qwen") == ("qwen (Qwen2.5)", "hf:Qwen/x")
    assert cli.resolve_tokenizer("file:/t.json") == ("file:/t.json", "file:/t.json")
    with pytest.raises(SystemExit):
        cli.resolve_tokenizer("mistral")
