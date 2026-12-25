from __future__ import annotations

import pytest

from .fake_api import TOKENIZER, Behaviour, FakeModel, FakeServer, Running, load_tokenizer


@pytest.fixture(scope="session")
def tokenizer():
    return load_tokenizer()


@pytest.fixture(scope="session")
def tokenizer_file():
    return TOKENIZER


@pytest.fixture
def serve(tokenizer):
    """``serve(seed=0, perturb=0.0, **behaviour) -> Running``; stopped after the test."""
    running: list[Running] = []

    def start(
        seed: int = 0, perturb: float = 0.0, stop_probability: float = 0.0, **behaviour
    ) -> Running:
        model = FakeModel(
            seed=seed,
            perturb=perturb,
            stop_probability=stop_probability,
            behaviour=Behaviour(**behaviour),
        )
        r = Running(FakeServer(model, tokenizer, sampling_seed=len(running)))
        running.append(r)
        return r

    yield start
    for r in running:
        r.close()
