"""whichmodel: audit an OpenAI-compatible LLM endpoint.

    whichmodel audit   --base-url URL --model NAME [sections...]
    whichmodel tokenizers           # list known candidate tokenizers

API keys are read from environment variables named on the command line
(``--api-key-env``), never passed as arguments.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import sys
from pathlib import Path

from .client import APIError, Client
from .conformance import Context, run_checks
from .equality import PROMPTS, Sample, chat_messages, collect, generated, mmd_test
from .fingerprint import KNOWN_TOKENIZERS, load_candidates, load_counter, measure, score
from .perf import profile
from .report import Report

SECTIONS = ("tokenizer", "equality", "conformance", "perf")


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


def load_prompts(path: Path) -> list[str]:
    """A JSON list of strings (``.json``), or one prompt per non-empty line."""
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".json":
        prompts = json.loads(text)
        if not isinstance(prompts, list) or not all(isinstance(p, str) for p in prompts):
            raise SystemExit(f"{path}: expected a JSON list of strings")
    else:
        prompts = [line for line in text.splitlines() if line.strip()]
    if not prompts:
        raise SystemExit(f"{path}: no prompts")
    return prompts


def local_reference(
    path: str,
    prompts: list[str],
    per_prompt: int,
    max_tokens: int,
    temperature: float,
    seed: int,
) -> list[Sample]:
    """Sample the reference distribution from local weights with nanoserve."""
    try:
        from nanoserve import LLM, SamplingParams
    except ImportError:
        raise SystemExit(
            "--reference-local needs nanoserve: "
            "pip install git+https://github.com/lu666by/nanoserve"
        ) from None
    llm = LLM(path)
    conversations = [chat_messages(p) for p in prompts for _ in range(per_prompt)]
    params = [
        SamplingParams(max_tokens=max_tokens, temperature=temperature, seed=seed + i)
        for i in range(len(conversations))
    ]
    outs = llm.chat(conversations, params)
    return [Sample(i // per_prompt, generated(o.text)) for i, o in enumerate(outs)]


async def require_temperature(
    client: Client, temperature: float, messages: list[dict[str, str]]
) -> None:
    """Refuse to compare samples drawn at a temperature the endpoint ignores."""
    if "temperature" not in client.dropped:
        with contextlib.suppress(APIError):  # collecting samples will report it
            await client.chat(messages, max_tokens=1, temperature=temperature)
    if "temperature" in client.dropped and temperature != 1.0:
        raise SystemExit(
            f"the endpoint refuses --temperature {temperature} and samples at its default, "
            "so its samples would not be comparable with the reference: "
            "rerun with --temperature 1"
        )


async def run(args: argparse.Namespace) -> Report:
    sections = set(args.only or SECTIONS) - set(args.skip or ())
    key = os.environ.get(args.api_key_env) if args.api_key_env else None
    client = Client(
        args.base_url, args.model, key, max_concurrency=args.concurrency, timeout=args.timeout
    )
    report = Report(args.base_url, args.model)
    claimed_name, claimed_spec = (
        resolve_tokenizer(args.claimed_tokenizer) if args.claimed_tokenizer else (None, None)
    )
    report.claimed_tokenizer = claimed_name
    async with client:
        if "tokenizer" in sections:
            specs = dict(KNOWN_TOKENIZERS)
            for item in args.candidate or ():
                name, _, spec = item.partition("=")
                specs[name] = spec
            if claimed_name and claimed_spec:
                specs.setdefault(claimed_name, claimed_spec)
            counters, errors = load_candidates(specs)
            report.fingerprint = await measure(client)
            report.matches = score(report.fingerprint, counters)
            report.tokenizer_errors = errors
            print("tokenizer fingerprint: done", file=sys.stderr)
        if "conformance" in sections:
            counter = load_counter(claimed_spec) if claimed_spec else None
            report.checks = await run_checks(client, Context(counter=counter))
            print("conformance checks: done", file=sys.stderr)
        if "equality" in sections and (args.reference_url or args.reference_local):
            prompts = load_prompts(args.prompts) if args.prompts else PROMPTS
            await require_temperature(client, args.temperature, chat_messages(prompts[0]))
            audit = await collect(
                client,
                prompts=prompts,
                per_prompt=args.samples_per_prompt,
                max_tokens=args.max_tokens,
                temperature=args.temperature,
            )
            if args.reference_local:
                reference = local_reference(
                    args.reference_local,
                    prompts,
                    args.samples_per_prompt,
                    args.max_tokens,
                    args.temperature,
                    args.seed,
                )
                report.reference = f"local weights {args.reference_local}"
            else:
                ref_key = (
                    os.environ.get(args.reference_api_key_env)
                    if args.reference_api_key_env
                    else None
                )
                async with Client(
                    args.reference_url,
                    args.reference_model or args.model,
                    ref_key,
                    max_concurrency=args.concurrency,
                ) as ref:
                    await require_temperature(ref, args.temperature, chat_messages(prompts[0]))
                    reference = await collect(
                        ref,
                        prompts=prompts,
                        per_prompt=args.samples_per_prompt,
                        max_tokens=args.max_tokens,
                        temperature=args.temperature,
                        order_seed=1,
                    )
                report.reference = f"{args.reference_url} ({args.reference_model or args.model})"
            report.equality = mmd_test(
                audit, reference, length=args.length, seed=args.seed, alpha=args.alpha
            )
            print("equality test: done", file=sys.stderr)
        elif "equality" in sections and args.only:
            raise SystemExit("the equality test needs --reference-url or --reference-local")
        if "perf" in sections:
            report.perf = await profile(client, args.levels, max_tokens=args.perf_max_tokens)
            print("latency profile: done", file=sys.stderr)
        report.requests_sent = client.requests_sent
        report.tokens_used = dict(client.tokens_used)
        report.adaptations = dict(client.adaptations)
    return report


def problems(report: Report) -> list[str]:
    found = []
    if report.checks:
        found += [f"check failed: {c.name}" for c in report.checks if c.status == "fail"]
    if report.equality is not None and report.equality.reject:
        found.append("the equality test rejected the reference model")
    if report.claimed_tokenizer and report.matches:
        claimed = next((m for m in report.matches if m.name == report.claimed_tokenizer), None)
        if claimed is not None and not claimed.consistent:
            found.append("billing is inconsistent with the claimed tokenizer")
    return found


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="whichmodel", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="command", required=True)
    sub.add_parser("tokenizers", help="list the built-in candidate tokenizers")

    a = sub.add_parser("audit", help="audit an endpoint")
    a.add_argument("--base-url", required=True, help="e.g. https://api.example.com/v1")
    a.add_argument("--model", required=True, help="the model name the endpoint claims to serve")
    a.add_argument(
        "--api-key-env",
        default="OPENAI_API_KEY",
        help="environment variable holding the API key (default: OPENAI_API_KEY)",
    )
    a.add_argument("--only", nargs="+", choices=SECTIONS, help="run only these sections")
    a.add_argument("--skip", nargs="+", choices=SECTIONS, help="skip these sections")
    a.add_argument(
        "--claimed-tokenizer",
        help="name from `whichmodel tokenizers`, or a spec "
        "(hf:org/repo, tiktoken:o200k_base, file:path)",
    )
    a.add_argument(
        "--candidate",
        action="append",
        metavar="NAME=SPEC",
        help="an extra candidate tokenizer (repeatable)",
    )
    a.add_argument("--reference-url", help="a trusted endpoint serving the claimed model")
    a.add_argument("--reference-model", help="model name at the reference endpoint")
    a.add_argument("--reference-api-key-env", help="environment variable with the reference key")
    a.add_argument(
        "--reference-local",
        help="sample the reference from local weights: a directory or a Hugging Face repo id "
        "(needs nanoserve)",
    )
    a.add_argument(
        "--prompts",
        type=Path,
        help="prompts for the equality test: a JSON list of strings or one per line "
        "(default: 25 built-in prompts; use your own so the endpoint cannot recognise them)",
    )
    a.add_argument("--samples-per-prompt", type=int, default=10)
    a.add_argument("--max-tokens", type=int, default=48)
    a.add_argument("--temperature", type=float, default=1.0)
    a.add_argument("--length", type=int, default=50, help="characters compared by the kernel")
    a.add_argument("--alpha", type=float, default=0.05)
    a.add_argument("--seed", type=int, default=0)
    a.add_argument(
        "--levels",
        type=int,
        nargs="+",
        default=[1, 4, 16],
        help="concurrency levels for the latency profile",
    )
    a.add_argument("--perf-max-tokens", type=int, default=128)
    a.add_argument("--concurrency", type=int, default=16, help="max requests in flight")
    a.add_argument("--timeout", type=float, default=120.0)
    a.add_argument("--out", type=Path, help="write the Markdown report here")
    a.add_argument("--json", type=Path, help="write the JSON report here")
    a.add_argument(
        "--strict", action="store_true", help="exit with status 2 if the audit finds a problem"
    )
    args = ap.parse_args(argv)

    if args.command == "tokenizers":
        width = max(map(len, KNOWN_TOKENIZERS))
        for name, spec in KNOWN_TOKENIZERS.items():
            print(f"{name:<{width}}  {spec}")
        return 0

    report = asyncio.run(run(args))
    markdown = report.to_markdown()
    if args.out:
        args.out.write_text(markdown, encoding="utf-8")
    if args.json:
        args.json.write_text(report.to_json(), encoding="utf-8")
    if not args.out:
        print(markdown)
    found = problems(report)
    for p in found:
        print(f"[whichmodel] {p}", file=sys.stderr)
    return 2 if (args.strict and found) else 0


if __name__ == "__main__":
    raise SystemExit(main())
