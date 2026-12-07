from __future__ import annotations

import asyncio

import pytest

from whichmodel.client import Client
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
    """A different family: a WordPiece-like whitespace tokenizer with digits split."""
    from tokenizers import Tokenizer, models, pre_tokenizers, trainers

    tok = Tokenizer(models.WordLevel(unk_token="[UNK]"))
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.Whitespace(), pre_tokenizers.Digits(individual_digits=True)]
    )
    tok.train_from_iterator(
        ["hello world 0 1 2 3 4 5 6 7 8 9"], trainers.WordLevelTrainer(special_tokens=["[UNK]"])
    )
    path = tmp_path / "other.json"
    tok.save(str(path))
    return path


def test_probe_deltas_match_the_servers_tokenizer(serve, tokenizer_file, tmp_path):
    server = serve()

    async def run():
        async with Client(server.url, "fake-model") as client:
            return await measure(client)

    fp = asyncio.run(run())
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


def test_unknown_spec():
    with pytest.raises(ValueError, match="unknown tokenizer spec"):
        load_counter("magic:thing")
