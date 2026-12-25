"""Latency and throughput under increasing concurrency.

Streams completions at several concurrency levels and reports time to first
token (TTFT), the gaps between streamed chunks (inter-chunk latency, ICL),
per-request and aggregate output speed, and how much text each chunk
carries.  Chunks that regularly carry several tokens point at server-side
buffering or speculative decoding; TTFT that grows with concurrency while
per-request speed stays flat points at queueing rather than batching.

For a reasoning model, TTFT includes the time spent thinking, and
per-request speed counts only the visible answer streamed after it.
"""

from __future__ import annotations

import asyncio
import statistics
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass, field

from .client import APIError, Client, Completion

PROMPT = [
    {
        "role": "user",
        "content": "Explain how a refrigerator works, step by step, in about 200 words.",
    }
]


def percentiles(values: Sequence[float]) -> dict[str, float]:
    if not values:
        return {}
    data = sorted(values)

    def at(q: float) -> float:
        i = min(len(data) - 1, max(0, round(q * (len(data) - 1))))
        return data[i]

    return {"p50": at(0.5), "p90": at(0.9), "p99": at(0.99), "mean": statistics.fmean(data)}


@dataclass
class LevelResult:
    concurrency: int
    requests: int
    wall: float
    ttft: dict[str, float]
    inter_chunk: dict[str, float]
    tokens_per_request_per_s: dict[str, float]
    aggregate_tokens_per_s: float
    chars_per_chunk: float
    failures: int
    retries: int = 0  # requests sent again after a rate limit, server error or lost connection
    errors: dict[str, int] = field(default_factory=dict)  # why requests failed -> how many


def summarize(
    concurrency: int, outs: Sequence[Completion], wall: float, failures: int
) -> LevelResult:
    ttfts = [o.ttft for o in outs if o.ttft is not None]
    gaps = [b - a for o in outs for a, b in zip(o.chunk_times, o.chunk_times[1:], strict=False)]
    speeds, tokens = [], 0
    for o in outs:
        n = o.completion_tokens if o.completion_tokens is not None else len(o.chunk_texts)
        tokens += n
        # Reasoning happens before the first visible token: per-request speed
        # counts only the answer, streamed after it.
        if o.reasoning_tokens:
            visible = n - o.reasoning_tokens
        elif o.reasoning:
            visible = len(o.chunk_texts)
        else:
            visible = n
        if o.ttft is not None and o.latency > o.ttft and visible > 1:
            speeds.append((visible - 1) / (o.latency - o.ttft))
    chunks = sum(len(o.chunk_texts) for o in outs)
    chars = sum(len(o.text) for o in outs)
    return LevelResult(
        concurrency=concurrency,
        requests=len(outs),
        wall=wall,
        ttft=percentiles(ttfts),
        inter_chunk=percentiles(gaps),
        tokens_per_request_per_s=percentiles(speeds),
        aggregate_tokens_per_s=tokens / wall if wall > 0 else 0.0,
        chars_per_chunk=chars / chunks if chunks else 0.0,
        failures=failures,
    )


async def profile(
    client: Client,
    levels: Sequence[int] = (1, 4, 16),
    *,
    requests_per_level: int | None = None,
    max_tokens: int = 128,
) -> list[LevelResult]:
    async def one() -> Completion:
        return await client.chat(
            PROMPT,
            stream=True,
            max_tokens=max_tokens,
            temperature=0.7,
            stream_options={"include_usage": True},
        )

    results = []
    for level in levels:
        n = requests_per_level or max(level * 2, 4)
        retried = client.retried
        with client.concurrency(level):  # the level is the limit, not max_concurrency
            start = time.perf_counter()
            outcomes = await asyncio.gather(*(one() for _ in range(n)), return_exceptions=True)
            wall = time.perf_counter() - start
        outs = [o for o in outcomes if isinstance(o, Completion)]
        errors = [o for o in outcomes if isinstance(o, BaseException)]
        summary = summarize(level, outs, wall, len(errors))
        summary.retries = client.retried - retried
        summary.errors = dict(
            Counter(
                f"HTTP {e.status}" if isinstance(e, APIError) else type(e).__name__ for e in errors
            )
        )
        results.append(summary)
    return results
