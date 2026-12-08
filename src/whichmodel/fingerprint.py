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

Each probe costs one request with ``max_tokens=1``.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path

from .client import Client

BASE = "Reply with the single word OK."
SEPARATOR = "\n\n"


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

# Representative tokenizers of public model families, as loader specs:
#   hf:<repo>        tokenizer.json from the Hugging Face Hub (downloaded once, cached)
#   tiktoken:<name>  an OpenAI tiktoken encoding
#   file:<path>      a local tokenizer.json
# Phi-4-mini's tokenizer agrees with o200k on every probe (benchmarks/tokenizer_matrix.py),
# so the bill cannot tell them apart and they share an entry.
KNOWN_TOKENIZERS = {
    "openai-o200k (GPT-4o, GPT-4.1, o-series, Phi-4-mini)": "tiktoken:o200k_base",
    "openai-cl100k (GPT-4, GPT-3.5)": "tiktoken:cl100k_base",
    "llama-3 (Llama 3.x)": "hf:unsloth/Llama-3.2-1B-Instruct",
    "qwen (Qwen2.5, Qwen3)": "hf:Qwen/Qwen2.5-0.5B-Instruct",
    "deepseek-v3 (DeepSeek V3, R1)": "hf:deepseek-ai/DeepSeek-V3",
    "gemma-3 (Gemma 3)": "hf:unsloth/gemma-3-1b-it",
    "smollm2 (SmolLM2)": "hf:HuggingFaceTB/SmolLM2-135M-Instruct",
}


@cache
def load_counter(spec: str) -> TokenCounter:
    """Build a token counter from a loader spec (see ``KNOWN_TOKENIZERS``)."""
    kind, _, target = spec.partition(":")
    if kind == "tiktoken":
        import tiktoken

        enc = tiktoken.get_encoding(target)
        return lambda text: len(enc.encode(text, disallowed_special=()))
    if kind in ("hf", "file"):
        from tokenizers import Tokenizer

        if kind == "hf":
            from huggingface_hub import hf_hub_download

            path = hf_hub_download(target, "tokenizer.json")
        else:
            path = str(Path(target).expanduser())
        tok = Tokenizer.from_file(path)
        return lambda text: len(tok.encode(text, add_special_tokens=False).ids)
    raise ValueError(f"unknown tokenizer spec {spec!r}; use hf:, tiktoken: or file:")


# -- measuring and scoring ----------------------------------------------------


@dataclass
class Fingerprint:
    measured: dict[str, int]  # probe name -> tokens added, as billed by the API
    stable: bool  # the base request was billed the same twice
    base_tokens: int

    def as_dict(self) -> dict[str, object]:
        return {"measured": self.measured, "stable": self.stable, "base_tokens": self.base_tokens}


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
    """Bill the base message twice and every probe once."""

    async def billed(content: str) -> int:
        out = await client.chat([{"role": "user", "content": content}], max_tokens=1, temperature=0)
        if out.prompt_tokens is None:
            raise RuntimeError("the API does not report usage.prompt_tokens")
        return out.prompt_tokens

    base1, base2, *rest = await asyncio.gather(
        billed(BASE), billed(BASE), *(billed(BASE + SEPARATOR + p.text) for p in probes)
    )
    return Fingerprint(
        measured={p.name: n - base1 for p, n in zip(probes, rest, strict=True)},
        stable=base1 == base2,
        base_tokens=base1,
    )


def score(
    fingerprint: Fingerprint,
    candidates: Mapping[str, TokenCounter],
    probes: Sequence[Probe] = PROBES,
) -> list[Match]:
    """Rank candidate tokenizers by how many probes they predict exactly."""
    by_name = {p.name: p for p in probes}
    matches = []
    for name, count in candidates.items():
        m = Match(name, 0, 0, 0)
        for probe_name, api in fingerprint.measured.items():
            local = delta(count, by_name[probe_name])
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
            errors[name] = f"{type(exc).__name__}: {exc}"
    return counters, errors
