"""whichmodel: does an LLM endpoint serve the model it sells, and bill it honestly?

    whichmodel audit    --base-url URL --model NAME       check an endpoint
    whichmodel compare  --base-url URL --models A B ...   are these names different models?
    whichmodel record   --base-url URL --model NAME       keep the real model's answers in a file
    whichmodel demo                                       an audit without a key or an endpoint
    whichmodel known                                      public models that it can recognise
    whichmodel tokenizers                                 tokenizers that it can recognise

API keys are read from environment variables (--api-key-env), never passed as arguments.

Exit status: 0 if everything was done, 1 if a part of it could not be, and with --strict 2 if a
problem was found.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib.util
import io
import json
import math
import os
import random
import shutil
import sys
from collections.abc import Callable, Coroutine, Sequence
from pathlib import Path
from typing import Any, NoReturn, TypeVar

import httpx

from . import __version__, context, known, terminal
from .audit import SECTIONS, Endpoint, Unfinished, plan, record, run
from .client import clean_key, describe, is_loopback
from .compare import compare
from .equality import LENGTH, SHARES
from .fingerprint import KNOWN_TOKENIZERS
from .language import CATALOGUES, say, speaking
from .questions import Question, ask
from .recording import OWN_FIELDS, BadRecording, Recording, check_size
from .report import ICONS, Report
from .wire import WIRES

T = TypeVar("T")
Error = Callable[[str], NoReturn]

LEVELS = (1, 4, 16)
QUESTIONS = 20
RECORDED = 20  # answers to each question in a recording
# Where to look for a key if none is named, for each API format.
KEYS = {
    "openai": ("OPENAI_API_KEY",),
    "responses": ("OPENAI_API_KEY",),
    "anthropic": ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"),
}
# A mark in every key of the providers' own APIs, whose they are, and where they belong.
OWN_KEYS = (("T3BlbkFJ", "OpenAI", "openai.com"), ("sk-ant-", "Anthropic", "anthropic.com"))


# -- arguments -----------------------------------------------------------------------


def resolve_tokenizer(value: str) -> tuple[str, str]:
    """``qwen`` -> (known name, spec); a spec (``hf:``, ``file:``, ``tiktoken:``) -> itself."""
    if value.split(":", 1)[0] in ("hf", "file", "tiktoken"):
        return value, value
    hits = [name for name in KNOWN_TOKENIZERS if value.lower() in name.lower()]
    if len(hits) != 1:
        options = ", ".join(KNOWN_TOKENIZERS)
        raise SystemExit(
            f"--claimed-tokenizer {value!r} matches {len(hits)} known tokenizers; "
            f"use one of: {options}, or a spec like hf:org/repo"
        )
    return hits[0], KNOWN_TOKENIZERS[hits[0]]


def candidate_specs(items: Sequence[str]) -> dict[str, str]:
    specs = {}
    for item in items:
        name, _, spec = item.partition("=")
        if not name or not spec:
            raise SystemExit(f"--candidate must be NAME=SPEC, got {item!r}")
        specs[name] = spec
    return specs


def load_prompts(path: Path) -> list[str]:
    """A JSON list of strings (``.json``), or one prompt per non-empty line."""
    try:
        text = path.read_text(encoding="utf-8-sig")
        prompts = json.loads(text) if path.suffix == ".json" else text.splitlines()
    except (OSError, ValueError) as exc:  # missing, not UTF-8, not JSON
        raise SystemExit(f"{path}: {describe(exc)}") from None
    if not isinstance(prompts, list) or not all(isinstance(p, str) for p in prompts):
        raise SystemExit(f"{path}: expected a JSON list of strings")
    prompts = [p for p in prompts if p.strip()]
    if not prompts:
        raise SystemExit(f"{path}: no prompts")
    return prompts


def parse_params(items: Sequence[str], option: str, error: Error) -> dict[str, Any]:
    """``reasoning.effort=low`` -> ``{"reasoning": {"effort": "low"}}``.

    A value is read as JSON if it is some, and as text otherwise.
    """
    out: dict[str, Any] = {}
    for item in items:
        path, equals, text = item.partition("=")
        keys = path.split(".")
        if not equals or not all(keys):
            error(f"{option} must be KEY=VALUE, got {item!r}")
        if keys[0] in OWN_FIELDS:
            error(f"{option} {keys[0]}: whichmodel sets this field itself")
        try:
            value = json.loads(text)
        except ValueError:
            value = text
        inner = out
        for key in keys[:-1]:
            inner = inner.setdefault(key, {})
            if not isinstance(inner, dict):
                error(f"{option} {path}: {key} already has a value")
        inner[keys[-1]] = value
    return out


def check_url(url: str, option: str, error: Error) -> httpx.URL:
    try:
        parsed = httpx.URL(url)
    except httpx.InvalidURL as exc:
        error(f"{option} is not a URL: {exc}")
    if parsed.scheme not in ("http", "https") or not parsed.host:
        error(f"{option} must start with http:// or https://")
    if parsed.query or parsed.fragment:  # the paths of the API are added to its end
        error(f"{option} must end before the ? or #")
    return parsed


def format_of(url: httpx.URL, usual: str = "openai") -> str:
    """The API format that an address names itself, or else the usual one."""
    path = url.path.rstrip("/")
    named = (name for name, wire in WIRES.items() if path.endswith(f"/{wire.path}"))
    return next(named, "anthropic" if _is_at(url.host, "anthropic.com") else usual)


def _is_at(host: str, domain: str) -> bool:
    return host == domain or host.endswith(f".{domain}")


def read_key(
    url: httpx.URL, api: str, named: str | None, option: str, error: Error
) -> tuple[str | None, str | None]:
    """``(key, the variable it came from)``; the option set to ``""`` sends none."""

    def held_by(variable: str) -> str:
        try:
            return clean_key(os.environ.get(variable, ""))
        except ValueError as exc:
            error(f"the environment variable {variable} does not hold a key: {exc}")

    if named is not None:
        key = held_by(named) if named else None
        if named and not key:
            error(f"{option}: the environment variable {named} is not set")
        return key, named or None
    name = next((n for n in KEYS[api] if held_by(n)), None)
    if name is None:
        return None, None
    key = held_by(name)
    if option != "--api-key-env" and not any(_is_at(url.host, at) for _, _, at in OWN_KEYS):
        return None, None  # the usual key is for the endpoint, not for the reference
    # Endpoints get audited because they are not trusted: none should be handed the key of
    # somebody else's API by default.
    for mark, owner, domain in OWN_KEYS:
        if mark in key and not _is_at(url.host, domain) and not is_loopback(str(url)):
            error(
                f"{name} holds a key for {owner}'s own API, and {url.host} is not {owner}. Name "
                f"the variable that holds this endpoint's key with {option} "
                f"({option} {name} sends it anyway)"
            )
    return key, name


def at_least(lowest: int) -> Callable[[str], int]:
    def parse(text: str) -> int:
        value = int(text)
        if value < lowest:
            raise argparse.ArgumentTypeError(f"must be at least {lowest}, not {value}")
        return value

    parse.__name__ = "int"  # argparse names the type in "invalid int value"
    return parse


def number(accepts: Callable[[float], bool], wanted: str) -> Callable[[str], float]:
    def parse(text: str) -> float:
        value = float(text)
        if not accepts(value):  # NaN fails every comparison
            raise argparse.ArgumentTypeError(f"must be {wanted}, not {text}")
        return value

    parse.__name__ = "float"
    return parse


# -- mistakes that can be found before the first request is paid for ---------------------


def check_endpoint(args: argparse.Namespace, error: Error, model: str) -> Endpoint:
    url = check_url(args.base_url, "--base-url", error)
    api = args.api or format_of(url)
    key, key_env = read_key(url, api, args.api_key_env, "--api-key-env", error)
    return Endpoint(args.base_url, model, api, key, key_env, args.extra)


def check_reference(args: argparse.Namespace, error: Error) -> Endpoint | None:
    if not args.reference_url:
        return None
    url = check_url(args.reference_url, "--reference-url", error)
    api = args.reference_api or format_of(url)
    named = args.reference_api_key_env
    key, key_env = read_key(url, api, named, "--reference-api-key-env", error)
    shared = args.extra if api == args.endpoint.api else {}
    extra = {**shared, **parse_params(args.reference_param, "--reference-param", error)}
    model = args.reference_model or args.model
    return Endpoint(args.reference_url, model, api, key, key_env, extra, "--reference-")


def check_recording(args: argparse.Namespace, error: Error) -> Recording | None:
    """What a recording asked, and how, is what the audit asks."""
    if not args.reference:
        return None
    try:
        recording = Recording.load(args.reference)
    except BadRecording as exc:
        error(f"--reference {args.reference}: {exc}")
    if args.prompts:
        error("--prompts: the questions are those of the recording")
    if args.temperature not in (None, recording.temperature):
        error(f"--temperature: the recording was made at {recording.temperature:g}")
    if args.max_tokens and args.max_tokens < recording.max_tokens:
        error(f"--max-tokens: the recording was made with {recording.max_tokens}")
    args.temperature, args.questions = recording.temperature, recording.questions
    args.model = args.model or recording.model
    args.api = args.api or format_of(httpx.URL(args.base_url), recording.api)
    made = json.dumps(recording.extra)
    if args.api != recording.api and recording.extra:
        print(
            f"[whichmodel] the recording was made with {made} in another API format; use --param "
            "to ask for the same here",
            file=sys.stderr,
        )
    elif any(args.extra.setdefault(k, v) != v for k, v in recording.extra.items()):
        error(f"--param: the recording was made with {made}")
    return recording


def check_questions(args: argparse.Namespace) -> None:
    """What is asked, if no recording has said so."""
    args.seed = random.randrange(2**31) if args.seed is None else args.seed
    if args.temperature is None:
        args.temperature = 1.0
    if getattr(args, "questions", None) is None:
        if args.prompts:
            args.questions = [Question(text) for text in load_prompts(args.prompts)]
        else:
            args.questions = ask(QUESTIONS, seed=args.seed)


def check_test(args: argparse.Namespace, error: Error) -> None:
    """Can the test find anything at all?"""
    share = 1.0 if args.samples_per_prompt else min(SHARES)
    if args.alpha * share * (1 + args.num_permutations) < 1:
        enough = math.ceil(1 / (args.alpha * share))
        error(
            f"--alpha {args.alpha:g} can never be reached with {args.num_permutations} "
            f"permutations; use --num-permutations {enough}"
        )


def check_outputs(args: argparse.Namespace, error: Error, *names: str) -> None:
    for path in filter(None, (getattr(args, name) for name in names)):
        if path.is_dir():
            error(f"{path} is a folder")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            error(f"cannot create {path.parent}: {exc}")


def check_audit(args: argparse.Namespace, error: Error) -> None:
    args.sections = [s for s in SECTIONS if s in (args.only or SECTIONS) and s not in args.skip]
    args.extra = parse_params(args.param, "--param", error)
    check_url(args.base_url, "--base-url", error)
    args.recording = check_recording(args, error)
    if not args.model:
        error("--model is required, unless --reference names a recording")
    args.endpoint = check_endpoint(args, error, args.model)
    args.reference = check_reference(args, error)
    if args.known:
        hit = known.library().find(args.known)
        if hit is None:
            error(f"--known {args.known}: not in the library; `whichmodel known` lists its models")
        args.known = hit.name
    args.claimed = resolve_tokenizer(args.claimed_tokenizer) if args.claimed_tokenizer else None
    args.candidates = candidate_specs(args.candidate)
    args.levels = args.levels or [n for n in LEVELS if n <= args.concurrency]
    if "equality" in args.sections:
        if not (args.recording or args.reference or args.reference_local):
            if args.only:
                error(
                    "the comparison needs the real model: --reference FILE, --reference-url or "
                    "--reference-local"
                )
            args.sections.remove("equality")
        elif args.reference_local and importlib.util.find_spec("nanoserve") is None:
            error("--reference-local needs nanoserve: pip install nanoserve")
        check_test(args, error)
    if not args.sections:
        error("nothing left to audit")
    check_questions(args)
    check_outputs(args, error, "out", "json", "html")


# -- commands ---------------------------------------------------------------------------


def _wait_for(job: Coroutine[Any, Any, T]) -> T:
    try:
        return asyncio.run(job)
    except KeyboardInterrupt:
        print(f"\n[whichmodel] {say('interrupted')}", file=sys.stderr)
        raise SystemExit(130) from None


def _printable(text: str) -> str:
    """Spell the icons out when the output's encoding has none, like GBK on Chinese Windows."""
    try:
        text.encode(sys.stdout.encoding or "utf-8")
    except UnicodeEncodeError:
        for status, icon in ICONS.items():
            text = text.replace(icon, say(status.upper()))
    return text


def _save(path: Path, text: str) -> bool:
    try:
        path.write_text(text, encoding="utf-8")
    except OSError as exc:
        problem = say("cannot write {path}: {why}", path=path, why=exc)
        print(f"[whichmodel] {problem}", file=sys.stderr)
        return False
    return True


def deliver(report: Report, args: argparse.Namespace) -> int:
    """Save and print the report; returns the exit status."""
    saved = [
        path
        for path, text in (
            (args.out, report.to_markdown),
            (args.html, report.to_html),
            (args.json, report.to_json),
        )
        if path and _save(path, text())
    ]
    if sys.stdout.isatty():
        width = shutil.get_terminal_size().columns
        print(terminal.render(report, width, terminal.colours(), saved))
    elif args.out not in saved:
        print(_printable(report.to_markdown()))
    found = report.problems()
    if not sys.stdout.isatty():
        told = [say("{check}: {detail}", check=f.topic, detail=f.text) for f in found]
        for name, why in report.errors.items():
            section = say(SECTIONS.get(name, name))
            told.append(say("{section} not completed: {why}", section=section, why=why))
        for text in told:
            print(f"[whichmodel] {text}", file=sys.stderr)
    if args.strict and found:
        return 2
    return 1 if report.errors else 0


def audit_command(args: argparse.Namespace, error: Error) -> int:
    check_audit(args, error)
    if args.dry_run:
        print(plan(args))
        return 0
    return deliver(_wait_for(run(args)), args)


def record_command(args: argparse.Namespace, error: Error) -> int:
    args.extra = parse_params(args.param, "--param", error)
    if args.local:
        if importlib.util.find_spec("nanoserve") is None:
            error("--local needs nanoserve: pip install nanoserve")
    elif not args.model:
        error("--model is required")
    else:
        args.endpoint = check_endpoint(args, error, args.model)
    check_questions(args)
    questions = len(args.questions)
    try:
        check_size(questions, questions * args.samples_per_prompt, args.max_tokens or 0)
    except ValueError as exc:
        error(f"too large for a recording: {exc}")
    check_outputs(args, error, "out")
    try:
        made = _wait_for(record(args))
    except (Unfinished, ValueError, httpx.HTTPError) as exc:
        why = describe(exc) if isinstance(exc, httpx.HTTPError) else exc
        print(f"[whichmodel] {say('not recorded: {why}', why=why)}", file=sys.stderr)
        return 1
    if not _save(args.out, made.to_json()):
        return 1
    print(
        say(
            "{file}: {answers} answers of {model} at {host} to {questions} questions.\n"
            "Anybody can now check an endpoint against it:\n"
            "  whichmodel audit --base-url URL --model NAME --reference {file}\n"
            "Whoever sees this file knows its questions. Record a new one from time to time.",
            file=args.out,
            answers=len(made.samples),
            model=made.model,
            host=say(made.host),
            questions=len(made.questions),
        )
    )
    return 0


def compare_command(args: argparse.Namespace, error: Error) -> int:
    args.extra = parse_params(args.param, "--param", error)
    args.models = list(dict.fromkeys(args.models))
    if len(args.models) < 2:
        error("--models needs at least two different names")
    args.endpoint = check_endpoint(args, error, args.models[0])
    check_questions(args)
    check_outputs(args, error, "out", "json")
    found = _wait_for(compare(args))
    markdown = found.to_markdown()
    if args.json:
        _save(args.json, found.to_json())
    if not (args.out and _save(args.out, markdown)):
        print(_printable(markdown))
    if args.strict and found.alike:
        return 2
    return 1 if found.errors else 0


def demo_command(args: argparse.Namespace, error: Error) -> int:
    from . import demo

    argv = ["audit", "--base-url", demo.URL, "--model", demo.SOLD, "--api-key-env", ""]
    made_up = parser().parse_args([*argv, "--skip", "perf", "--seed", "2"])
    made_up.transport = demo.relay()
    for name in ("out", "html", "json"):
        setattr(made_up, name, getattr(args, name))
    check_audit(made_up, error)
    report = _wait_for(run(made_up))
    report.notes.append(demo.note())
    deliver(report, made_up)
    return 0


def known_command(args: argparse.Namespace, error: Error) -> int:
    library = known.library()
    shown = [name for name in sorted(library.models) if args.filter.lower() in name.lower()]
    for name in shown:
        print(name)
    first, last = library.collected
    print(
        f"{len(shown)} of {len(library.models)} models, asked {first} to {last} "
        "(https://doi.org/10.5281/zenodo.21278557)",
        file=sys.stderr,
    )
    return 0 if shown else 1


def tokenizers_command(args: argparse.Namespace, error: Error) -> int:
    width = max(map(len, KNOWN_TOKENIZERS), default=0)
    for name, spec in KNOWN_TOKENIZERS.items():
        print(f"{name:<{width}}  {spec}")
    return 0


# -- the command line -------------------------------------------------------------------


def _endpoint_options(p: argparse.ArgumentParser, *, optional: bool = False) -> None:
    g = p.add_argument_group("the endpoint")
    if not optional:
        g.add_argument(
            "--base-url", required=True, metavar="URL", help="e.g. https://api.example.com/v1"
        )
    g.add_argument(
        "--api",
        choices=WIRES,
        help="its format: openai (Chat Completions, the default), anthropic (Messages, as Claude "
        "Code uses it) or responses (as Codex uses it)",
    )
    g.add_argument(
        "--api-key-env",
        metavar="VARIABLE",
        help="environment variable that holds the API key (default: OPENAI_API_KEY, or "
        "ANTHROPIC_API_KEY for the anthropic format, but never a key of OpenAI's or Anthropic's "
        "own for somebody else)",
    )
    g.add_argument(
        "--param",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="add a field to every request, e.g. reasoning_effort=low or "
        "output_config.effort=low (repeatable)",
    )


def _question_options(p: argparse.ArgumentParser, per_prompt: int | None, times: str) -> None:
    g = p.add_argument_group("the questions")
    g.add_argument(
        "--prompts",
        type=Path,
        metavar="FILE",
        help="ask your own: a JSON list of strings, or one per line "
        f"(default: {QUESTIONS} short questions, drawn anew every time)",
    )
    g.add_argument(
        "--samples-per-prompt", type=at_least(2), default=per_prompt, metavar="N", help=times
    )
    g.add_argument(
        "--max-tokens",
        type=at_least(1),
        metavar="N",
        help="token limit of an answer (default: found out with a trial question)",
    )
    g.add_argument(
        "--temperature",
        type=number(lambda t: 0 <= t < math.inf, "0 or more"),
        metavar="T",
        help="(default: 1)",
    )
    g.add_argument("--seed", type=int, metavar="N", help="draw the same questions again")


def _request_options(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("requests")
    g.add_argument(
        "--concurrency",
        type=at_least(1),
        default=16,
        metavar="N",
        help="most requests in flight, except in the latency profile (default: 16)",
    )
    g.add_argument(
        "--timeout",
        type=number(lambda t: t > 0, "more than 0"),
        default=120.0,
        metavar="SECONDS",
        help="how long to wait for the endpoint to send something (default: 120)",
    )
    g.add_argument(
        "--retries",
        type=at_least(0),
        default=3,
        metavar="N",
        help="times to repeat a request after a rate limit, server error or lost connection "
        "(default: 3)",
    )
    p.set_defaults(transport=None)


def _test_options(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("the test")
    g.add_argument(
        "--alpha",
        type=number(lambda x: 0 < x < 1, "between 0 and 1"),
        default=0.01,
        help="how often a genuine model may be called different (default: 0.01)",
    )
    g.add_argument(
        "--num-permutations",
        type=at_least(1),
        default=10_000,
        metavar="N",
        help="shuffles that the p-value is computed from (default: 10000)",
    )
    g.add_argument(
        "--length",
        type=at_least(1),
        default=LENGTH,
        metavar="N",
        help=f"characters of an answer that are compared (default: {LENGTH})",
    )


def _language_option(p: Any) -> None:
    p.add_argument(
        "--lang",
        choices=CATALOGUES,
        default=os.environ.get("WHICHMODEL_LANG") or "en",
        help="language of the report: en or zh (default: the variable WHICHMODEL_LANG, or en)",
    )


def _output_options(p: argparse.ArgumentParser, *, html: bool = True, strict: str = "") -> None:
    g = p.add_argument_group("output")
    _language_option(g)
    if html:
        g.add_argument("--html", type=Path, metavar="FILE", help="write the report as a web page")
    g.add_argument("--out", type=Path, metavar="FILE", help="write the report as Markdown")
    g.add_argument("--json", type=Path, metavar="FILE", help="write everything as JSON")
    if strict:
        g.add_argument("--strict", action="store_true", help=strict)
    else:
        p.set_defaults(strict=False)


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="whichmodel", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--version", action="version", version=f"whichmodel {__version__}")
    sub = ap.add_subparsers(metavar="COMMAND", required=True)

    def command(name: str, run: Callable[..., int], text: str) -> argparse.ArgumentParser:
        sentence = text[0].upper() + text[1:] + ("" if text.endswith("?") else ".")
        p = sub.add_parser(name, help=text, description=sentence)
        p.set_defaults(run=run, error=p.error)
        return p

    a = command("audit", audit_command, "check an endpoint")
    _endpoint_options(a)
    a.add_argument("--model", metavar="NAME", help="the model name that the endpoint sells")
    a.add_argument(
        "--known",
        metavar="NAME",
        help="its name in `whichmodel known`, if --model is a name of the endpoint's own",
    )
    a.add_argument("--only", nargs="+", choices=SECTIONS, help="run only these sections")
    a.add_argument("--skip", nargs="+", choices=SECTIONS, default=[], help="skip these sections")
    a.add_argument(
        "--dry-run", action="store_true", help="show what would be sent, and send nothing"
    )
    g = a.add_argument_group("the real model, to compare with")
    source = g.add_mutually_exclusive_group()
    source.add_argument(
        "--reference", type=Path, metavar="FILE", help="its answers, kept by `whichmodel record`"
    )
    source.add_argument("--reference-url", metavar="URL", help="a trusted endpoint that serves it")
    source.add_argument(
        "--reference-local",
        metavar="WEIGHTS",
        help="its weights: a directory or a Hugging Face repo id (needs nanoserve)",
    )
    g.add_argument("--reference-model", metavar="NAME", help="its name at the reference")
    g.add_argument("--reference-api", choices=WIRES, help="the reference's format")
    g.add_argument(
        "--reference-api-key-env",
        metavar="VARIABLE",
        help="environment variable that holds the reference's key (default: the usual one, if the "
        "reference is OpenAI or Anthropic)",
    )
    g.add_argument(
        "--reference-param",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="like --param, for the reference only",
    )
    times = "times that every question is asked (default: up to 10, fewer if it differs before)"
    _question_options(a, None, times)
    _test_options(a)
    g = a.add_argument_group("the tokenizer")
    g.add_argument(
        "--claimed-tokenizer",
        metavar="NAME",
        help="the model's, from `whichmodel tokenizers`, or a spec (hf:org/repo, "
        "tiktoken:o200k_base, file:path)",
    )
    g.add_argument(
        "--candidate",
        action="append",
        default=[],
        metavar="NAME=SPEC",
        help="another tokenizer to compare the bill with (repeatable)",
    )
    g = a.add_argument_group("the latency profile")
    g.add_argument(
        "--levels",
        type=at_least(1),
        nargs="+",
        metavar="N",
        help="requests in flight at once (default: those of 1, 4 and 16 that --concurrency allows)",
    )
    g.add_argument(
        "--perf-max-tokens",
        type=at_least(1),
        default=128,
        metavar="N",
        help="token limit (default: 128)",
    )
    g = a.add_argument_group("long prompts")
    g.add_argument(
        "--context",
        type=at_least(1000),
        default=context.LENGTH,
        metavar="N",
        help="words of the long prompt, each about a token, to see whether all of it reaches the "
        f"model (default: {context.LENGTH})",
    )
    _request_options(a)
    _output_options(a, strict="exit with status 2 if the audit finds a problem")

    c = command(
        "compare", compare_command, "are the names that an endpoint sells different models?"
    )
    _endpoint_options(c)
    c.add_argument(
        "--models", nargs="+", required=True, metavar="NAME", help="two names or more to compare"
    )
    times = "times that every question is asked (default: up to 10, fewer if all names differ)"
    _question_options(c, None, times)
    _test_options(c)
    _request_options(c)
    _output_options(c, html=False, strict="exit with status 2 if two names answer alike")

    r = command("record", record_command, "keep the real model's answers in a file, for others")
    _endpoint_options(r, optional=True)
    source = r.add_mutually_exclusive_group(required=True)
    source.add_argument("--base-url", metavar="URL", help="an endpoint that you trust")
    source.add_argument(
        "--local", metavar="WEIGHTS", help="or the weights themselves (needs nanoserve)"
    )
    r.add_argument("--model", metavar="NAME", help="its name there")
    r.add_argument("--out", type=Path, required=True, metavar="FILE", help="where to keep them")
    _language_option(r)
    _question_options(r, RECORDED, f"times that every question is asked (default: {RECORDED})")
    _request_options(r)

    d = command("demo", demo_command, "an audit of a made-up relay, without a key or an endpoint")
    _output_options(d)

    k = command("known", known_command, "list the public models that an audit can recognise")
    k.add_argument("filter", nargs="?", default="", help="only names that contain this")

    command("tokenizers", tokenizers_command, "list the built-in tokenizers")
    return ap


def _make_writable(text: str) -> None:
    """Let the output take ``text``, whatever the encoding of the system."""
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(errors="replace")  # a "?" beats losing the report
            try:
                text.encode(stream.encoding)
            except UnicodeEncodeError:
                stream.reconfigure(encoding="utf-8")  # and beats a report of nothing but "?"


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    language = getattr(args, "lang", "en")
    if language not in CATALOGUES:  # from the variable, which argparse does not check
        args.error(f"WHICHMODEL_LANG must be one of {', '.join(CATALOGUES)}, not {language!r}")
    with speaking(language):
        _make_writable(say("the endpoint"))
        return int(args.run(args, args.error))


if __name__ == "__main__":
    raise SystemExit(main())
