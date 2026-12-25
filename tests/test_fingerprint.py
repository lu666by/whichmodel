from __future__ import annotations

import asyncio
import json

import pytest

from whichmodel.client import APIError, Client
from whichmodel.fingerprint import (
    BASE,
    PROBES,
    delta,
    load_candidates,
    load_counter,
    measure,
    score,
)


def other_tokenizer_file(tmp_path):
    """A different family: whole words, most of them unknown, and single digits."""
    split = [{"type": "Whitespace"}, {"type": "Digits", "individual_digits": True}]
    words = ["[UNK]", "hello", "world", *"0123456789"]
    vocab = {word: i for i, word in enumerate(words)}
    tokenizer = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [],
        "normalizer": None,
        "pre_tokenizer": {"type": "Sequence", "pretokenizers": split},
        "post_processor": None,
        "decoder": None,
        "model": {"type": "WordLevel", "vocab": vocab, "unk_token": "[UNK]"},
    }
    path = tmp_path / "other.json"
    path.write_text(json.dumps(tokenizer), encoding="utf-8")
    return path


def test_probe_deltas_match_the_servers_tokenizer(serve, tokenizer_file, tmp_path):
    fp = fingerprint(serve())
    assert fp.stable
    count = load_counter(f"file:{tokenizer_file}")
    # The template adds tokens, but they cancel in the differences.
    assert fp.base_tokens > count(BASE)
    assert fp.measured == {p.name: delta(count, p) for p in PROBES}

    counters, errors = load_candidates(
        {
            "right": f"file:{tokenizer_file}",
            "wrong": f"file:{other_tokenizer_file(tmp_path)}",
            "broken": "file:/does/not/exist.json",
        }
    )
    assert set(errors) == {"broken"}
    ranking = score(fp, counters)
    assert ranking[0].name == "right" and ranking[0].consistent
    assert not ranking[1].consistent and ranking[1].mismatches


def fingerprint(server):
    async def run():
        async with Client(server.url, "fake-model") as client:
            return await measure(client)

    return asyncio.run(run())


def test_refused_probes_are_left_out(serve, tokenizer_file):
    fp = fingerprint(serve(filter_every=5))  # of 26 requests
    assert len(fp.failed) == 5 and len(fp.measured) == len(PROBES) - 5
    assert all(why.startswith("HTTP 400: The response was filtered") for why in fp.failed.values())
    count = load_counter(f"file:{tokenizer_file}")
    assert fp.measured == {p.name: delta(count, p) for p in PROBES if p.name not in fp.failed}
    with pytest.raises(APIError, match="Incorrect API key"):
        fingerprint(serve(unauthorized=True))


def test_models_that_must_think_first_are_fingerprinted(serve, tokenizer_file):
    """GPT-5 refuses a limit of one token: it can't finish thinking within it."""
    server = serve(reasoning_tokens=30, reasoning_params=True, budget_error=True)
    fp = fingerprint(server)
    count = load_counter(f"file:{tokenizer_file}")
    assert fp.measured == {p.name: delta(count, p) for p in PROBES}
    # one request each to learn about max_tokens, temperature and the limit
    assert server.server.requests == 3 + 2 + len(PROBES)


def test_unknown_spec():
    with pytest.raises(ValueError, match="unknown tokenizer spec"):
        load_counter("magic:thing")
