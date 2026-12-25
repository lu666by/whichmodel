from __future__ import annotations

import io
import json
import sys

import pytest

import whichmodel.__main__ as cli
import whichmodel.audit as audits
from whichmodel.conformance import CheckResult
from whichmodel.recording import Recording

FAST = ("--num-permutations", 1000)
EQUALITY = ("--only", "equality", *FAST)


@pytest.fixture(autouse=True)
def no_keys(monkeypatch):
    for name in ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def audit(capsys):
    """``audit(server or URL, *args) -> (exit status, report, messages)``

    The questions are the same in every run, and so are the servers' answers: a test of an honest
    endpoint must not fail once in a hundred times, which is what the level of 1% promises.
    """

    def call(endpoint, *args, seed=1):
        url = endpoint if isinstance(endpoint, str) else endpoint.url
        argv = ["audit", "--base-url", url, "--model", "fake-model", *map(str, args)]
        code = cli.main(argv if seed is None else [*argv, "--seed", str(seed)])
        return code, *capsys.readouterr()

    return call


def test_full_audit_against_a_substituted_model(serve, audit, tokenizer_file, tmp_path):
    target, reference = serve(seed=3, overbill=1.4), serve(seed=0)
    out, js, page = (tmp_path / name for name in ("report.md", "report.json", "report.html"))
    code, printed, err = audit(
        target,
        *("--candidate", f"fake-bpe=file:{tokenizer_file}"),
        *("--claimed-tokenizer", f"file:{tokenizer_file}"),
        *("--reference-url", reference.url, *FAST),
        *("--levels", 1, 2, "--perf-max-tokens", 8),
        *("--out", out, "--json", js, "--html", page, "--strict"),
    )
    assert code == 2 and not printed  # it is in the files
    report = out.read_text(encoding="utf-8")
    for heading in (
        "Compared with the reference",
        "Tokenizer fingerprint",
        "Prompt caching",
        "API checks (OpenAI Chat Completions)",
        "Latency and throughput",
    ):
        assert f"## {heading}\n" in report
    assert "**DIFFERENT**: it does not answer like the reference, fake-model at 127.0.0.1" in report
    assert "| fake-bpe | 24/24 | 0 |" in report
    data = json.loads(js.read_text(encoding="utf-8"))
    assert data["verdict"] == "DIFFERENT" and data["equality"]["reject"] is True
    assert "<!doctype html>" in page.read_text(encoding="utf-8").lower()
    assert "API: completion tokens are billed honestly: billed" in err
    assert "Answers: unlike those of fake-model at 127.0.0.1" in err


def test_a_clean_audit_exits_zero(serve, audit, tokenizer_file):
    server, reference = serve(cache="on"), serve()
    code, report, err = audit(
        server,
        *("--claimed-tokenizer", f"file:{tokenizer_file}"),
        *("--reference-url", reference.url, *FAST),
        *("--levels", 1, "--perf-max-tokens", 8, "--strict"),
    )
    assert code == 0, err
    assert "**NO DIFFERENCE FOUND**: it answers like the reference" in report
    assert "the bill matches the claimed tokenizer on all 24 probes" in report
    assert "prompts are billed exactly like those of the reference" in report
    assert "all 3 repeats read the prompt from the cache" in report
    assert "❌" not in report and "💥" not in report


@pytest.mark.parametrize("api", ["anthropic", "responses"])
def test_the_other_formats(serve, audit, api):
    """Any format can be compared with any other: only the answers and the bill count."""
    server, reference = serve(cache="on"), serve()
    options = ("--api", api, "--reference-url", reference.url, *FAST, "--skip", "perf")
    code, report, err = audit(server, *options, "--strict")
    assert code == 0, err
    code, report, _ = audit(serve(seed=5), *options, "--strict")
    assert code == 2 and "**DIFFERENT**" in report


def test_a_reasoning_model_audits_clean(serve, audit, tokenizer_file, tmp_path):
    server, js = serve(reasoning_tokens=12, reasoning_params=True), tmp_path / "r.json"
    code, report, err = audit(
        server,
        *("--claimed-tokenizer", f"file:{tokenizer_file}", "--levels", 1),
        *("--perf-max-tokens", 24, "--json", js, "--strict"),
    )
    assert code == 0, err
    assert "## Endpoint quirks" in report and "`max_completion_tokens`" in report
    data = json.loads(js.read_text(encoding="utf-8"))
    assert set(data["adaptations"]) == {"max_tokens", "temperature"}
    assert data["tokens_used"]["reasoning"] > 0


# -- settings of the comparison ------------------------------------------------------


def test_a_temperature_that_the_endpoint_ignores(serve, audit):
    server = serve(reasoning_tokens=4, reasoning_params=True)
    options = (*EQUALITY, "--reference-url", server.url, "--samples-per-prompt", 2)
    code, report, err = audit(server, *options, "--temperature", 0.7)
    assert code == 1 and "rerun with --temperature 1" in err
    assert "Answers | not completed: the endpoint refuses" in report
    assert "**NO VERDICT**" in report
    assert audit(server, *options)[0] == 0


def test_temperature_zero_where_only_zero_is_refused(serve, audit):
    """The client leaves a refused 0 out, and the endpoint then samples at its default."""
    server = serve(positive_temperature=True)
    options = (*EQUALITY, "--reference-url", serve().url, "--samples-per-prompt", 2)
    code, report, err = audit(server, *options, "--temperature", 0)
    assert code == 1 and "refuses --temperature 0" in err and "DIFFERENT" not in report
    assert server.server.requests < 5  # found out before the sampling was paid for
    assert audit(server, *options, "--temperature", 0.5)[0] == 0


def test_the_token_limit_is_found_out(serve, audit):
    def limits(server):
        return {b.get("max_tokens", b.get("max_completion_tokens")) for b in server.server.bodies}

    plain, thinker = serve(stop_probability=0.5), serve(stop_probability=0.5, reasoning_tokens=9)
    options = (*EQUALITY, "--samples-per-prompt", 2)
    audit(plain, *options, "--reference-url", plain.url)
    assert limits(plain) == {16, 64}  # the first contact, and the answers
    # Both sides get the larger limit if one of them needs it.
    plain = serve(stop_probability=0.5)
    audit(plain, *options, "--reference-url", thinker.url)
    assert limits(plain) == {16, 64, 4096} and limits(thinker) == {64, 4096}
    audit(plain, *options, "--reference-url", plain.url, "--max-tokens", 30)
    assert 30 in limits(plain)


def test_answers_that_never_come(serve, audit):
    """Hidden reasoning can use up --max-tokens: on both sides, or on one of them."""
    hidden, plain = serve(reasoning_tokens=64), serve()
    options = (*EQUALITY, "--samples-per-prompt", 2, "--max-tokens", 8)
    for endpoint, reference in ((hidden, hidden), (hidden, plain), (plain, hidden)):
        code, report, err = audit(endpoint, *options, "--reference-url", reference.url)
        assert code == 1 and "larger --max-tokens" in err and "DIFFERENT" not in report


def test_custom_prompts(serve, audit, tmp_path):
    server, js = serve(), tmp_path / "r.json"
    prompts = tmp_path / "prompts.json"
    prompts.write_text('["first private prompt", "second private prompt"]', encoding="utf-8")
    options = (*EQUALITY, "--reference-url", server.url, "--samples-per-prompt", 3)
    assert audit(server, *options, "--prompts", prompts, "--json", js)[0] == 0
    data = json.loads(js.read_text(encoding="utf-8"))
    assert data["equality"]["num_prompts"] == 2 and data["equality"]["n_audit"] == 6
    assert not data["equality"]["calibrated"]
    asked = [b["messages"][0]["content"] for b in server.server.bodies]
    assert asked.count("second private prompt") == 6  # word for word
    lines = tmp_path / "prompts.txt"
    lines.write_text("one\n\ntwo\nthree\n", encoding="utf-8")
    assert cli.load_prompts(lines) == ["one", "two", "three"]


def test_questions_are_new_every_time_but_can_be_repeated(serve, audit):
    def asked(seed=None):
        server = serve()
        options = (*EQUALITY, "--samples-per-prompt", 2, "--reference-url", server.url)
        audit(server, *options, seed=seed)
        return {b["messages"][0]["content"] for b in server.server.bodies}

    first, second = asked(), asked()
    assert len(first) == len(second) == 21 and len(first & second) < 10
    assert asked(seed=5) == asked(seed=5)


def test_parameters_for_every_request(serve, audit):
    server, reference = serve(), serve()
    options = (*EQUALITY, "--samples-per-prompt", 2, "--reference-url", reference.url)
    options += ("--param", "reasoning_effort=none", "--param", "a.b=[1, 2]")
    assert audit(server, *options, "--reference-param", "a.c=x")[0] == 0
    assert all(b["reasoning_effort"] == "none" for b in server.server.bodies)
    assert server.server.bodies[0]["a"] == {"b": [1, 2]}
    assert reference.server.bodies[0]["reasoning_effort"] == "none"
    assert reference.server.bodies[0]["a"] == {"c": "x"}
    # but not in another format, where they would mean something else or nothing
    other = serve()
    audit(server, *EQUALITY, *options[2:-6], "--reference-url", other.url)
    assert all("a" not in b for b in other.server.bodies)


# -- recordings ----------------------------------------------------------------------


def test_record_once_and_audit_without_a_key(serve, audit, tmp_path, capsys):
    file, real = tmp_path / "real.json", serve()
    record = ["record", "--base-url", real.url, "--model", "real-model", "--seed", "1"]
    assert cli.main([*record, "--param", "top_k=5", "--out", str(file)]) == 0
    assert "whichmodel audit" in capsys.readouterr().out
    recording = Recording.load(file)
    assert len(recording.questions) == 20 and len(recording.samples) == 400
    assert recording.model == "real-model" and recording.fingerprint

    same, other = serve(), serve(seed=1)
    code, report, _ = audit(same, *EQUALITY, "--reference", file, "--strict")
    assert code == 0 and "answers like the reference, real-model at 127.0.0.1, recorded" in report
    assert all(b["top_k"] == 5 for b in same.server.bodies)  # asked as it was recorded
    code, report, _ = audit(other, *EQUALITY, "--reference", file, "--strict")
    assert code == 2 and "**DIFFERENT**" in report
    assert other.server.requests < 2 + 200  # it stopped as soon as the difference was clear

    with pytest.raises(SystemExit):
        audit(same, "--reference", file, "--temperature", 0.5)
    assert "recorded" not in (err := capsys.readouterr().err) and "was made at 1" in err
    with pytest.raises(SystemExit):
        audit(same, "--reference", tmp_path / "no.json")


def test_a_recording_that_nobody_could_use_is_not_made(tmp_path, capsys):
    prompts, out = tmp_path / "p.txt", tmp_path / "r.json"
    prompts.write_text("\n".join(f"Name {n} birds." for n in range(1001)), encoding="utf-8")
    argv = ["record", "--base-url", "http://127.0.0.1:9/v1", "--model", "m", "--out", str(out)]
    for option, said in (
        (("--prompts", str(prompts)), "more than 1,000 questions"),
        (("--samples-per-prompt", "9999"), "more than 100,000 answers"),
        (("--max-tokens", "64000"), "answers of more than 32,000 tokens"),
    ):
        with pytest.raises(SystemExit):
            cli.main([*argv, *option])
        assert f"too large for a recording: {said}" in capsys.readouterr().err


def test_a_recording_of_nothing(serve, tmp_path, capsys):
    out = tmp_path / "r.json"
    url = serve(unauthorized=True).url
    assert cli.main(["record", "--base-url", url, "--model", "m", "--out", str(out)]) == 1
    assert "not recorded: HTTP 401" in capsys.readouterr().err and not out.exists()


def test_a_bill_with_another_tokenizer(serve, audit, tokenizer_file, tmp_path, monkeypatch):
    file, real = tmp_path / "real.json", serve()
    cli.main(["record", "--base-url", real.url, "--model", "m", "--seed", "1", "--out", str(file)])
    relay = serve()
    monkeypatch.setattr(relay.server, "count", lambda text: len(text.split()))
    _, report, _ = audit(relay, "--reference", file, "--only", "tokenizer", "equality", *FAST)
    assert "prompts are counted differently than at the reference" in report
    relay = serve(hidden_prompt="be brief " * 90)
    _, report, _ = audit(relay, "--reference", file, "--only", "tokenizer", "equality", *FAST)
    assert "more than at the reference: text that you did not write" in report


# -- one failure does not cost the whole audit ---------------------------------------


def test_an_unreachable_endpoint_is_an_unfinished_audit(audit):
    code, report, err = audit("http://127.0.0.1:9/v1", "--retries", 0, "--strict")
    assert code == 1
    assert "endpoint not completed: Connect" in err and "Endpoint | not completed: Con" in report


def test_a_wrong_key_costs_one_request_and_no_traceback(serve, audit, monkeypatch):
    server = serve(unauthorized=True)
    monkeypatch.setenv("RELAY_KEY", "sk-wrong")
    code, report, err = audit(server, "--api-key-env", "RELAY_KEY")
    assert code == 1 and server.server.requests == 1
    assert "HTTP 401: Incorrect API key provided (check the key in RELAY_KEY)" in err
    assert "Incorrect API key provided" in report


@pytest.mark.parametrize("api", ["openai", "anthropic"])
def test_a_key_never_gets_into_the_report(serve, audit, monkeypatch, capsys, api):
    """Reports are there to be shown around.  An error message may quote what was sent."""
    server, options = serve(), ("--api", api, "--api-key-env", "RELAY_KEY", "--only", "tokenizer")
    monkeypatch.setenv("RELAY_KEY", " sk-secret\r\n")  # as copying leaves it
    assert audit(server, *options)[0] == 0

    async def repeats(request):
        key = request.headers.get("x-api-key") or request.headers["Authorization"]
        return server.server.error(401, f"Invalid token ({key})")

    monkeypatch.setattr(server.server, "answer", repeats)
    code, report, err = audit(server, *options)
    assert code == 1 and "***)" in report and "***)" in err and "sk-secret" not in report + err
    for unusable in ("sk-sec\nret", "sk-sec ret", "密钥sk-secret"):
        monkeypatch.setenv("RELAY_KEY", unusable)
        with pytest.raises(SystemExit):
            audit(server, *options)
        err = capsys.readouterr().err
        assert "variable RELAY_KEY does not hold a key" in err and "sk-" not in err


def test_a_web_page_is_not_an_endpoint(serve, audit):
    code, _, err = audit(serve(web_page=True), "--strict")
    assert code == 1
    assert "HTTP 200: Example AI | Home (check --model and --base-url, which usually ends" in err


def test_the_other_format_or_address_is_found(serve, audit, monkeypatch):
    server = serve()
    code, _, err = audit(server.url.removesuffix("/v1"))
    assert code == 1 and f"(it does work with --base-url {server.url})" in err

    async def missing(request):
        from aiohttp import web

        return web.json_response({"error": {"message": "Not found"}}, status=404)

    monkeypatch.setattr(server.server, "chat", lambda request, body, number: missing(request))
    code, _, err = audit(server)
    assert code == 1 and "(it does work with --api anthropic)" in err


def test_a_name_that_the_endpoint_does_not_know(serve, audit, monkeypatch):
    server = serve()
    server.server.name = "fake-model-large"

    async def unknown(request, body, number):
        return server.server.error(503, f"No available channel for model {body['model']}")

    monkeypatch.setattr(server.server, "chat", unknown)
    _, _, err = audit(server, "--retries", 0)
    assert "(it lists fake-model-large)" in err


def test_a_broken_reference_is_found_before_the_endpoint_is_sampled(serve, audit):
    server = serve()
    options = ("--only", "tokenizer", "equality", "--reference-url", serve(unauthorized=True).url)
    code, report, err = audit(server, *options)
    assert code == 1 and "the reference does not work: HTTP 401" in err
    assert "--reference-api-key-env" in err
    assert "## Tokenizer fingerprint" in report  # the finished section is kept
    assert server.server.requests == 1 + 26 + 1


def test_a_few_refused_requests_cost_a_few_samples(serve, audit, tmp_path):
    server, js = serve(filter_every=20), tmp_path / "r.json"
    options = (*EQUALITY, "--reference-url", serve().url, "--samples-per-prompt", 4)
    code, report, _ = audit(server, *options, "--json", js)
    assert code == 0
    assert "left out: 4 to the endpoint, 0 to the reference" in report
    equality = json.loads(js.read_text(encoding="utf-8"))["equality"]
    assert (equality["n_audit"], equality["n_reference"]) == (76, 80)
    # but not when so many fail that something else must be wrong
    server = serve(filter_every=2)
    code, _, err = audit(server, *options)
    assert code == 1 and "stopped sampling: 17 of 80 requests" in err
    assert server.server.requests < 70


def test_strict_fails_on_checks_that_broke(serve, audit, monkeypatch):
    async def broken(client):
        return [CheckResult("n returns n choices", "error", "HTTP 500: oops")]

    monkeypatch.setattr(audits, "run_checks", broken)
    assert audit(serve(), "--only", "conformance")[0] == 0
    code, _, err = audit(serve(), "--only", "conformance", "--strict")
    assert code == 2 and "API: n returns n choices: HTTP 500: oops" in err


def test_a_claimed_tokenizer_that_does_not_load(serve, audit, tmp_path):
    missing = f"file:{tmp_path / 'missing.json'}"
    code, report, err = audit(
        serve(), "--only", "tokenizer", "--claimed-tokenizer", missing, "--strict"
    )
    assert code == 2 and "could not load the claimed tokenizer" in err
    assert "no such file" in report
    with pytest.raises(SystemExit, match="NAME=SPEC"):
        audit(serve(), "--candidate", "not_a_spec")


def test_a_bug_in_one_section_keeps_the_others(serve, audit, monkeypatch):
    async def bug(*args, **kw):
        raise KeyError("oops")

    monkeypatch.setattr(audits, "measure", bug)
    code, report, err = audit(serve(), "--only", "tokenizer", "conformance")
    assert code == 1 and "KeyError" in err and "Traceback" in err
    assert "## API checks" in report


# -- the command line -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("args", "message"),
    [
        (["--samples-per-prompt", "1"], "must be at least 2"),
        (["--alpha", "0.0001"], "use --num-permutations 50000"),
        (["--alpha", "5"], "between 0 and 1"),
        (["--levels", "0"], "must be at least 1"),
        (["--concurrency", "0"], "must be at least 1"),
        (["--concurrency", "many"], "invalid int value"),
        (["--temperature", "nan"], "must be 0 or more"),
        (["--timeout", "0"], "must be more than 0"),
        (["--reference-local", "weights"], "not allowed with"),
        (["--api-key-env", "NO_SUCH_VARIABLE"], "NO_SUCH_VARIABLE is not set"),
        (["--reference-api-key-env", "NO_SUCH_VARIABLE"], "NO_SUCH_VARIABLE is not set"),
        (["--out", "."], "is a folder"),
        (["--skip", *cli.SECTIONS], "nothing left"),
        (["--base-url", "api.example.com/v1"], "must start with http"),
        (["--base-url", "https://api.example.com/v1?key=secret"], "must end before the ?"),
        (["--param", "model=x"], "sets this field itself"),
        (["--param", "temperature=0"], "sets this field itself"),
        (["--param", "effort"], "must be KEY=VALUE"),
        (["--param", "a=1", "--param", "a.b=2"], "already has a value"),
        (["--known", "no-such-model"], "whichmodel known"),
    ],
)
def test_mistakes_are_found_before_anything_is_paid_for(serve, audit, capsys, args, message):
    server = serve()
    with pytest.raises(SystemExit) as info:
        audit(server, "--reference-url", server.url, *args)
    assert info.value.code == 2 and message in capsys.readouterr().err
    assert server.server.requests == 0


def test_the_comparison_needs_a_reference(serve, audit, capsys):
    server = serve()
    with pytest.raises(SystemExit):
        audit(server, "--only", "tokenizer", "equality")
    assert "--reference-url" in capsys.readouterr().err and server.server.requests == 0


def test_a_dry_run_sends_nothing_and_does_not_promise_too_little(serve, audit, monkeypatch):
    for api in ("openai", "anthropic", "responses"):
        server, reference = serve(cache="on"), serve()
        options = ("--api", api, "--reference-url", reference.url, *FAST, "--levels", 1, 2)
        code, planned, _ = audit(server, *options, "--dry-run")
        assert code == 0 and server.server.requests == reference.server.requests == 0
        expected = int(planned.split("in all")[1].split()[0].replace(",", ""))
        audit(server, *options)
        assert 0.85 * expected <= server.server.requests <= 1.05 * expected, api


def test_keys_go_only_where_they_belong(monkeypatch, capsys):
    official = "sk-proj-" + "A" * 20 + "T3BlbkFJ" + "B" * 20

    def keys_for(url, *args):
        sent = []

        async def run(args):
            sent.append((args.endpoint.key, args.reference and args.reference.key))
            raise KeyboardInterrupt

        monkeypatch.setattr(cli, "run", run)
        with pytest.raises(SystemExit) as info:
            cli.main(["audit", "--base-url", url, "--model", "m", *args])
        assert info.value.code == 130
        return sent[0]

    monkeypatch.setenv("OPENAI_API_KEY", official)
    with pytest.raises(SystemExit):
        cli.main(["audit", "--base-url", "https://relay.example/v1", "--model", "m"])
    err = capsys.readouterr().err
    assert "relay.example is not OpenAI" in err and official not in err
    relay = "https://relay.example/v1"
    assert keys_for(relay, "--api-key-env", "OPENAI_API_KEY") == (official, None)
    assert keys_for(relay, "--api-key-env", "") == (None, None)
    assert keys_for("https://eu.api.openai.com/v1") == (official, None)
    assert keys_for("http://localhost:4000/v1") == (official, None)  # a gateway on this machine
    # The real API as the reference gets its own key, any other reference none unless told to.
    monkeypatch.setenv("RELAY_KEY", "sk-issued-by-the-relay")
    named = ("--api-key-env", "RELAY_KEY", "--reference-url")
    assert keys_for(relay, *named, "https://api.openai.com/v1") == (
        "sk-issued-by-the-relay",
        official,
    )
    assert keys_for(relay, *named, "https://other.example/v1")[1] is None
    # Claude Code's variables serve the anthropic format, with the same care.
    monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "sk-issued-by-the-relay")
    assert keys_for(relay, "--api", "anthropic")[0] == "sk-issued-by-the-relay"
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-api03-secret")
    with pytest.raises(SystemExit):
        cli.main(["audit", "--base-url", relay, "--api", "anthropic", "--model", "m"])
    assert "is not Anthropic" in capsys.readouterr().err
    assert keys_for("https://api.anthropic.com")[0] == "sk-ant-api03-secret"


def test_the_address_may_name_the_format():
    def api(url):
        return cli.format_of(cli.check_url(url, "--base-url", pytest.fail))

    assert api("https://relay.example/v1/messages") == "anthropic"
    assert api("https://relay.example/v1/responses/") == "responses"
    assert api("https://api.anthropic.com") == "anthropic"
    assert api("https://relay.example/v1") == "openai"


def test_listings(capsys):
    assert cli.main(["tokenizers"]) == 0
    assert "tiktoken:o200k_base" in capsys.readouterr().out
    assert cli.main(["known", "claude-opus"]) == 0
    out, err = capsys.readouterr()
    assert "anthropic/claude-opus-4.8\n" in out and "of 167 models" in err
    assert cli.main(["known", "no-such-model"]) == 1


def test_claimed_tokenizer_resolution():
    name = "qwen (Qwen2.5, Qwen3)"
    assert cli.resolve_tokenizer("qwen") == (name, cli.KNOWN_TOKENIZERS[name])
    assert cli.resolve_tokenizer("file:/t.json") == ("file:/t.json", "file:/t.json")
    with pytest.raises(SystemExit):
        cli.resolve_tokenizer("mistral")


# -- output -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("encoding", "language", "used", "said"),
    [
        ("gbk", "en", "gbk", "| PASS | the token limit is honoured |"),
        ("gbk", "zh", "gbk", "| 通过 | 遵守 token 上限 |"),
        ("cp1252", "en", "cp1252", "| PASS | the token limit is honoured |"),
        ("cp1252", "zh", "utf-8", "| ✅ | 遵守 token 上限 |"),  # it has no Chinese at all
    ],
)
def test_the_report_survives_any_output(serve, monkeypatch, encoding, language, used, said):
    """Windows redirects to a file in the code page of its language, which has no check mark."""
    raw = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(raw, encoding=encoding))
    argv = ["audit", "--base-url", serve().url, "--model", "m", "--only", "conformance"]
    code = cli.main([*argv, "--lang", language])
    sys.stdout.flush()
    assert code == 0 and said in raw.getvalue().decode(used)


def test_reports_go_into_new_folders(serve, audit, tmp_path):
    out, js = tmp_path / "new" / "a" / "r.md", tmp_path / "new" / "b" / "r.json"
    assert audit(serve(), "--only", "conformance", "--out", out, "--json", js)[0] == 0
    data = json.loads(js.read_text(encoding="utf-8"))
    said = f"Audited {data['created']} with whichmodel {data['version']}"
    assert said in out.read_text(encoding="utf-8")


def test_levels_are_not_held_back_by_concurrency(serve, audit):
    server = serve(chunk_delay=0.1)
    args = ["--only", "perf", "--perf-max-tokens", 4, "--concurrency", 2]
    assert audit(server, *args)[0] == 0
    assert server.server.peak == 1  # of the default levels, only those --concurrency allows
    assert audit(server, *args, "--levels", 12)[0] == 0
    assert server.server.peak == 12  # what was asked for is what is measured
