"""Markdown and JSON reports."""

from __future__ import annotations

import dataclasses
import json
from typing import Any

from .conformance import CheckResult
from .equality import EqualityResult
from .fingerprint import Fingerprint, Match
from .perf import LevelResult

ICONS = {"pass": "✅", "warn": "⚠️", "fail": "❌", "info": "ℹ️", "error": "💥"}


@dataclasses.dataclass
class Report:
    base_url: str
    model: str
    claimed_tokenizer: str | None = None
    fingerprint: Fingerprint | None = None
    matches: list[Match] | None = None
    tokenizer_errors: dict[str, str] | None = None
    equality: EqualityResult | None = None
    reference: str | None = None
    checks: list[CheckResult] | None = None
    perf: list[LevelResult] | None = None
    requests_sent: int = 0
    tokens_used: dict[str, int] | None = None
    # parameter -> what the client changed because the endpoint refused it
    adaptations: dict[str, str] | None = None

    def to_json(self) -> str:
        def default(obj: Any) -> Any:
            if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
                data = dataclasses.asdict(obj)
                if isinstance(obj, Match):
                    data["consistent"] = obj.consistent
                if isinstance(obj, EqualityResult):
                    data["reject"] = obj.reject
                return data
            raise TypeError(type(obj).__name__)

        return json.dumps(
            dataclasses.asdict(self)
            | {
                "matches": [default(m) for m in self.matches or []],
                "equality": default(self.equality) if self.equality else None,
            },
            indent=2,
            ensure_ascii=False,
            default=default,
        )

    def to_markdown(self) -> str:
        lines = [
            f"# whichmodel audit: `{self.model}`",
            "",
            f"Endpoint: `{self.base_url}`  ",
            f"Requests sent: {self.requests_sent}{self._tokens_note()}",
            "",
        ]
        if self.adaptations:
            lines += self._adaptations_section()
        if self.fingerprint is not None:
            lines += self._tokenizer_section()
        if self.equality is not None:
            lines += self._equality_section()
        if self.checks is not None:
            lines += self._checks_section()
        if self.perf is not None:
            lines += self._perf_section()
        return "\n".join(lines).rstrip() + "\n"

    def _tokens_note(self) -> str:
        used = self.tokens_used
        if not used or not used.get("responses"):
            return ""
        note = f" ({used['prompt']:,} prompt and {used['completion']:,} completion tokens"
        if used.get("reasoning"):
            note += f", {used['reasoning']:,} of them reasoning"
        return note + ")"

    def _adaptations_section(self) -> list[str]:
        lines = [
            "## Endpoint quirks",
            "",
            "The endpoint refused some standard parameters. whichmodel changed its requests "
            "and carried on; checks that depend on a changed parameter say so.",
            "",
        ]
        lines += [f"- `{param}`: {what}" for param, what in (self.adaptations or {}).items()]
        return [*lines, ""]

    def _tokenizer_section(self) -> list[str]:
        fp = self.fingerprint
        assert fp is not None
        stability = "stable" if fp.stable else "UNSTABLE: billing varies between identical requests"
        lines = [
            "## Tokenizer fingerprint",
            "",
            f"Base message billed as {fp.base_tokens} prompt tokens ({stability}).",
            "",
        ]
        if self.matches:
            best = self.matches[0]
            verdict = (
                f"The billing matches **{best.name}** on all {best.total} probes."
                if best.consistent
                else f"No candidate matches every probe; closest is **{best.name}** "
                f"({best.exact}/{best.total})."
            )
            lines += [verdict, ""]
            if self.claimed_tokenizer:
                claimed = next((m for m in self.matches if m.name == self.claimed_tokenizer), None)
                if claimed is not None and not claimed.consistent:
                    lines += [
                        f"**The claimed tokenizer `{claimed.name}` is inconsistent with the "
                        f"bill on {claimed.total - claimed.exact} of {claimed.total} "
                        "probes.**",
                        "",
                    ]
                elif claimed is not None:
                    lines += [f"The claimed tokenizer `{claimed.name}` is consistent.", ""]
            lines += ["| candidate | exact | total abs. error |", "|---|---:|---:|"]
            lines += [f"| {m.name} | {m.exact}/{m.total} | {m.abs_error} |" for m in self.matches]
            lines.append("")
        if self.tokenizer_errors:
            lines += [
                "Candidates that could not be loaded: "
                + ", ".join(f"{k} ({v})" for k, v in self.tokenizer_errors.items()),
                "",
            ]
        lines += [
            "<details><summary>Tokens added by each probe, as billed</summary>",
            "",
            "| probe | tokens |",
            "|---|---:|",
        ]
        lines += [f"| {k} | {v} |" for k, v in fp.measured.items()]
        lines += ["", "</details>", ""]
        return lines

    def _equality_section(self) -> list[str]:
        eq = self.equality
        assert eq is not None
        lines = [
            "## Model equality test",
            "",
            f"Reference: `{self.reference}`. {eq.n_audit} audit vs {eq.n_reference} reference "
            f"completions over {eq.num_prompts} prompts, first {eq.length} characters.",
            "",
            f"**{eq.summary()}**",
            "",
        ]
        if eq.per_prompt:
            worst = sorted(eq.per_prompt.items(), key=lambda kv: -kv[1])[:5]
            lines += [
                "Prompts that differ most (per-prompt MMD²): "
                + ", ".join(f"#{p} ({v:.4f})" for p, v in worst),
                "",
            ]
        dup = eq.duplicate_rate
        if dup.get("audit", 0) > dup.get("reference", 0) + 0.2:
            lines += [
                f"Note: {dup['audit']:.0%} of the audit completions repeat another "
                "completion of the same prompt (reference: "
                f"{dup['reference']:.0%}). Responses may be cached.",
                "",
            ]
        return lines

    def _checks_section(self) -> list[str]:
        lines = ["## API conformance", "", "| | check | result |", "|---|---|---|"]
        for c in self.checks or []:
            detail = c.detail.replace("|", "\\|")
            lines.append(f"| {ICONS.get(c.status, '?')} | {c.name} | {detail} |")
        return [*lines, ""]

    def _perf_section(self) -> list[str]:
        lines = [
            "## Latency and throughput",
            "",
            "| concurrency | TTFT p50 / p90 | inter-chunk p50 / p90 | tok/s per request "
            "(p50) | aggregate tok/s | chars/chunk | failures |",
            "|---:|---:|---:|---:|---:|---:|---:|",
        ]

        def ms(d: dict[str, float], key: str) -> str:
            return f"{1000 * d[key]:.0f} ms" if key in d else "–"

        for r in self.perf or []:
            speed = r.tokens_per_request_per_s.get("p50")
            cells = [
                str(r.concurrency),
                f"{ms(r.ttft, 'p50')} / {ms(r.ttft, 'p90')}",
                f"{ms(r.inter_chunk, 'p50')} / {ms(r.inter_chunk, 'p90')}",
                f"{speed:.1f}" if speed is not None else "–",
                f"{r.aggregate_tokens_per_s:.1f}",
                f"{r.chars_per_chunk:.1f}",
                str(r.failures),
            ]
            lines.append("| " + " | ".join(cells) + " |")
        return [*lines, ""]
