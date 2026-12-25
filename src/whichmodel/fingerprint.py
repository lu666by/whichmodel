"""Tokenizer fingerprinting through the bill.

Every response reports ``usage.prompt_tokens``: the provider counted your
prompt with the tokenizer of the model it actually ran.  Tokenizers disagree
on many strings -- how digits are grouped, how runs of spaces merge, how CJK
text and emoji split -- so a handful of probe strings pins down the
tokenizer family, whatever name the API puts on the model.

The chat template adds tokens of its own (role headers, a default system
prompt, ...), and they differ between providers.  So each probe is measured
*differentially*: the same request is sent with and without the probe
appended to the message, and only the difference in ``prompt_tokens`` is
used.  The template's overhead cancels; what is left is exactly how many
tokens the probe added, which can be compared with what each candidate
tokenizer predicts for the same two strings.

Each probe costs one request with ``max_tokens=1``, or with room to think when
the endpoint refuses to answer in one token.

The same trick works on closed models, whose tokenizers nobody else has: a
recording of the real endpoint knows what it billed for each probe.  And the
bill of a question that is asked many times says two things for free: whether
all requests go to the same kind of backend, and whether every one of them
carries text that the caller did not write.
"""

from __future__ import annotations

import asyncio
import dataclasses
from collections import Counter
from collections.abc import Callable, Hashable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any

import httpx

from .client import APIError, Client, describe
from .language import say

BASE = "Reply with the single word OK."
SEPARATOR = "\n\n"
# A chat template puts a few to about eighty tokens around a message (Llama 3's with its dates 36,
# gpt-oss's about 70).  More than this is text that somebody added.
TEMPLATE = 150


@dataclass(frozen=True)
class Probe:
    name: str
    text: str


PROBES = [
    Probe("digits", "31415926535897932384626433832795028841971693993751"),
    Probe("grouped-number", "Population: 1,234,567,890 (2024 est.) and 3.14159265 percent"),
    Probe("year-list", "1969 1984 2001 2012 2024 2048 4096 65536"),
    Probe("spaces", "a" + " " * 17 + "b" + " " * 5 + "c"),
    Probe("tabs-newlines", "x\t\t\ty\n\n\n\nz\r\nw"),
    Probe("python", "def area(r):\n    return 3.14159 * r ** 2  # circle\n\n\nprint(area(2))"),
    Probe("json", '{"id": 42, "tags": ["alpha", "beta"], "ok": true, "ratio": 0.75}'),
    Probe("url", "https://example.org/path/to/page?query=llm+audit&lang=en#section-2"),
    Probe("chinese", "机器学习是人工智能的一个重要分支，它研究计算机如何从数据中学习规律。"),
    Probe("japanese", "今日はとても良い天気ですね。散歩に行きましょうか。"),
    Probe("korean", "안녕하세요, 오늘 날씨가 정말 좋네요."),
    Probe("russian", "Съешь же ещё этих мягких французских булок, да выпей чаю."),
    Probe("arabic", "اللغة العربية جميلة جدا ومليئة بالتاريخ."),
    Probe("hindi", "भारत एक विशाल और विविधतापूर्ण देश है।"),
    Probe("emoji", "🙂🚀🧠🫠👩‍💻🏳️‍🌈 ok 👍🏽"),
    Probe("accents", "naïve café résumé Ångström façade Zürich São Paulo"),
    Probe("repeated", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa"),
    Probe(
        "long-word", "pneumonoultramicroscopicsilicovolcanoconiosis antidisestablishmentarianism"
    ),
    Probe("camel-case", "getUserAccountBalanceByIdAsync XMLHttpRequestFactory"),
    Probe("punctuation", "Wait... what?! (Really?) [Yes.] {No!} <Maybe> --- *** ;;; ::"),
    Probe("math", "∑_{i=1}^{n} x_i² ≤ ∫₀^∞ e^{-t} dt ≈ 1 ± ε"),
    Probe("hex", "0xDEADBEEF 0x7fffffff sha256:9f86d081884c7d659a2feaa0c55ad015"),
    Probe("mixed-script", "GPT与Llama的tokenizer对中文的处理方式不同，例如“分词”。"),
    Probe("markdown", "## Title\n\n- **bold** item\n- `code` item\n\n| a | b |\n|---|---|"),
]


TokenCounter = Callable[[str], int]


def delta(count: TokenCounter, probe: Probe) -> int:
    """Tokens the probe adds to the base message, by a local tokenizer."""
    return count(BASE + SEPARATOR + probe.text) - count(BASE)


# -- candidate tokenizers -----------------------------------------------------

# Representative tokenizers of public model families, and where to load each from.
# Phi-4-mini's tokenizer agrees with o200k on every probe, so the bill cannot tell them apart and
# they share an entry.
KNOWN_TOKENIZERS = {
    "openai-o200k (GPT-4o, GPT-4.1, o-series, Phi-4-mini)": "tiktoken:o200k_base",
    "openai-cl100k (GPT-4, GPT-3.5)": "tiktoken:cl100k_base",
    "llama-3 (Llama 3.x)": "hf:unsloth/Llama-3.2-1B-Instruct",
    "qwen (Qwen2.5, Qwen3)": "hf:Qwen/Qwen2.5-0.5B-Instruct",
    "deepseek-v3 (DeepSeek V3, R1)": "hf:deepseek-ai/DeepSeek-V3",
    "gemma-3 (Gemma 3)": "hf:unsloth/gemma-3-1b-it",
    "smollm2 (SmolLM2)": "hf:HuggingFaceTB/SmolLM2-135M-Instruct",
}

# What each of PROBES adds with these tokenizers, so that an audit has nothing to download.
# benchmarks/tokenizer_matrix.py, which runs in CI, counts again with the real ones.
_COUNTS = {
    "openai-o200k": "17 23 23 5 7 25 28 21 21 18 11 19 11 11 24 12 7 21 10 22 30 33 18 25",
    "openai-cl100k": "17 23 23 5 7 25 28 21 40 29 24 36 30 40 33 18 7 23 7 22 31 32 22 25",
    "llama-3": "17 23 23 5 7 25 28 21 23 17 11 19 14 18 31 18 7 21 7 22 30 32 19 25",
    "qwen": "50 36 40 5 7 28 30 21 18 14 13 24 13 38 19 18 7 23 7 22 29 44 19 25",
    "deepseek-v3": "17 23 23 5 8 26 28 23 16 15 17 22 13 20 23 13 7 21 10 22 27 35 17 22",
    "gemma-3": "51 37 41 6 9 32 31 27 18 13 11 19 11 10 15 13 8 19 8 22 28 47 18 25",
    "smollm2": "51 38 41 7 12 33 32 29 58 47 48 57 39 49 37 20 15 22 14 26 35 49 32 30",
}
KNOWN_COUNTS: dict[str, dict[str, int]] = {
    name: dict(
        zip((p.name for p in PROBES), map(int, _COUNTS[name.split()[0]].split()), strict=True)
    )
    for name in KNOWN_TOKENIZERS
}


def predict(count: TokenCounter, probes: Sequence[Probe] = PROBES) -> dict[str, int]:
    """What each probe adds to the base message, by a local tokenizer."""
    return {probe.name: delta(count, probe) for probe in probes}


@cache
def load_counter(spec: str) -> TokenCounter:
    """Build a token counter from a spec.

    ``hf:<repo>`` is a tokenizer.json from the Hugging Face Hub (downloaded once, then cached),
    ``file:<path>`` one on this machine, and ``tiktoken:<name>`` an encoding of OpenAI's.
    """
    kind, _, target = spec.partition(":")
    if kind not in ("hf", "file", "tiktoken"):
        raise ValueError(f"unknown tokenizer spec {spec!r}; use hf:, tiktoken: or file:")
    try:
        return _load(kind, target)
    except ImportError as exc:
        needs = "loading a tokenizer needs more packages: pip install 'whichmodel[tokenizers]'"
        raise ImportError(needs) from exc


def _load(kind: str, target: str) -> TokenCounter:
    if kind == "tiktoken":
        import tiktoken

        enc = tiktoken.get_encoding(target)
        return lambda text: len(enc.encode(text, disallowed_special=()))
    from tokenizers import Tokenizer

    if kind == "hf":
        from huggingface_hub import hf_hub_download

        path = hf_hub_download(target, "tokenizer.json")
    else:
        path = str(Path(target).expanduser())
        if not Path(path).is_file():  # the library's own message doesn't name the file
            raise FileNotFoundError(f"no such file: {path}")
    tok: Any = Tokenizer.from_file(path)
    if hasattr(tok, "compile"):  # since tokenizers 1.0, before it can encode
        tok = tok.compile()
    return lambda text: len(tok.encode(text, add_special_tokens=False).ids)


# -- measuring and scoring ----------------------------------------------------


@dataclass
class Fingerprint:
    measured: dict[str, int]  # probe name -> tokens added, as billed by the API
    stable: bool  # the base request was billed the same twice
    base_tokens: int
    failed: dict[str, str] = field(default_factory=dict)  # probe name -> why its request failed

    def as_dict(self) -> dict[str, object]:
        return dataclasses.asdict(self)


@dataclass
class Match:
    name: str
    exact: int  # probes whose count matches exactly
    total: int
    abs_error: int
    mismatches: dict[str, tuple[int, int]] = field(default_factory=dict)  # probe -> (api, local)

    @property
    def consistent(self) -> bool:
        return self.exact == self.total


async def measure(client: Client, probes: Sequence[Probe] = PROBES) -> Fingerprint:
    """Bill the base message twice and every probe once.

    A probe whose request fails is left out and listed in ``Fingerprint.failed``;
    without the base message there is nothing to compare, so its error is raised.
    """

    async def billed(content: str) -> int:
        out = await client.bill([{"role": "user", "content": content}])
        if out.prompt_tokens is None:
            raise ValueError(say("the API does not report how many tokens a prompt has"))
        return out.prompt_tokens

    base1 = await billed(BASE)
    base2 = await billed(BASE)
    counts = await asyncio.gather(
        *(billed(BASE + SEPARATOR + p.text) for p in probes), return_exceptions=True
    )
    measured, failed = {}, {}
    for probe, n in zip(probes, counts, strict=True):
        if isinstance(n, int):
            measured[probe.name] = n - base1
        elif isinstance(n, (APIError, httpx.HTTPError, ValueError)):
            failed[probe.name] = describe(n)
        else:
            raise n
    if failed and not measured:
        name, why = failed.popitem()
        raise ValueError(
            say(
                "no probe could be billed; the last one, {name!r}, failed with {why}",
                name=name,
                why=why,
            )
        )
    return Fingerprint(measured, base1 == base2, base1, failed)


def score(
    fingerprint: Fingerprint,
    candidates: Mapping[str, TokenCounter | Mapping[str, int]],
    probes: Sequence[Probe] = PROBES,
) -> list[Match]:
    """Rank candidate tokenizers by how many probes they predict exactly.

    A candidate is a token counter, or what one says about every probe (see ``predict``).
    """
    matches = []
    for name, candidate in candidates.items():
        counts = candidate if isinstance(candidate, Mapping) else predict(candidate, probes)
        m = Match(name, 0, 0, 0)
        for probe_name, api in fingerprint.measured.items():
            local = counts[probe_name]
            m.total += 1
            m.abs_error += abs(api - local)
            if api == local:
                m.exact += 1
            else:
                m.mismatches[probe_name] = (api, local)
        matches.append(m)
    return sorted(matches, key=lambda m: (-m.exact, m.abs_error, m.name))


def load_candidates(specs: Mapping[str, str]) -> tuple[dict[str, TokenCounter], dict[str, str]]:
    """Load what can be loaded; return ``(counters, errors)``."""
    counters, errors = {}, {}
    for name, spec in specs.items():
        try:
            counters[name] = load_counter(spec)
        except Exception as exc:  # network, gated repos, missing packages
            errors[name] = describe(exc)
    return counters, errors


# -- the same text, billed here and there ---------------------------------------


def unexplained(fingerprint: Fingerprint, count: TokenCounter | None = None) -> int:
    """Tokens billed for the base message that are not in it: chat template, hidden prompt.

    Without a tokenizer this is a lower bound: no token is shorter than one character.
    """
    return fingerprint.base_tokens - (count(BASE) if count else len(BASE))


def bills(fingerprint: Fingerprint) -> list[tuple[Hashable, int]]:
    """``(probe, tokens billed for the whole message)``, the base message included."""
    base = fingerprint.base_tokens
    return [("", base), *((name, base + added) for name, added in fingerprint.measured.items())]


@dataclass
class BillCheck:
    """How two endpoints billed the same prompts."""

    compared: int  # prompts billed on both sides
    differ: int  # of them, billed differently
    offset: int | None  # tokens more than at the reference, if it is the same for every prompt
    mixed: int  # prompts that this endpoint billed sometimes one way and sometimes another
    example: tuple[int, ...] = ()  # the different bills of one of these

    @property
    def same_tokenizer(self) -> bool:
        """The bills differ by a constant at most.  Text added to every prompt does that."""
        return self.offset is not None


def compare_bills(
    here: Iterable[tuple[Hashable, int | None]], there: Iterable[tuple[Hashable, int | None]]
) -> BillCheck | None:
    """Compare ``(prompt, tokens billed)`` pairs of two endpoints; None if there are none."""
    sides: list[dict[Hashable, Counter[int]]] = [{}, {}]
    for side, pairs in zip(sides, (here, there), strict=True):
        for prompt, tokens in pairs:
            if tokens is not None:
                side.setdefault(prompt, Counter())[tokens] += 1
    usual = [{p: bills.most_common(1)[0][0] for p, bills in side.items()} for side in sides]
    differences = [n - usual[1][p] for p, n in usual[0].items() if p in usual[1]]
    if not differences:
        return None
    mixed = [bills for bills in sides[0].values() if len(bills) > 1]
    return BillCheck(
        compared=len(differences),
        differ=sum(d != 0 for d in differences),
        offset=differences[0] if len(set(differences)) == 1 else None,
        mixed=len(mixed),
        example=tuple(sorted(mixed[0])) if mixed else (),
    )
