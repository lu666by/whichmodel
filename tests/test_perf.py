from __future__ import annotations

import asyncio

from whichmodel.client import Client
from whichmodel.perf import percentiles, profile


def run_profile(server, levels=(1, 2)):
    async def run():
        async with Client(server.url, "fake-model", max_concurrency=8) as client:
            return await profile(client, levels, requests_per_level=4, max_tokens=12)

    return asyncio.run(run())


def test_ttft_and_chunk_gaps_are_measured(serve):
    # Delays above Windows' 15.6 ms timer granularity, which asyncio rounds away.
    results = run_profile(serve(ttft=0.15, chunk_delay=0.04))
    for level in results:
        assert level.failures == 0 and level.requests == 4
        assert 0.15 <= level.ttft["p50"] < 0.6
        assert 0.02 <= level.inter_chunk["p50"] < 0.2
        assert level.aggregate_tokens_per_s > 0


def test_multi_token_chunks_show_up(serve):
    one = run_profile(serve(tokens_per_chunk=1), levels=(1,))[0]
    three = run_profile(serve(tokens_per_chunk=3), levels=(1,))[0]
    assert three.chars_per_chunk > 2 * one.chars_per_chunk


def test_percentiles():
    p = percentiles([float(i) for i in range(101)])
    assert (p["p50"], p["p90"], p["p99"], p["mean"]) == (50.0, 90.0, 99.0, 50.0)
    assert percentiles([]) == {}
