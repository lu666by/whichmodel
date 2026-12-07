from __future__ import annotations

import asyncio

import numpy as np
import pytest

from whichmodel.client import Client
from whichmodel.equality import PROMPTS, Sample, collect, encode, hamming_gram, mmd_test

from .fake_api import FakeModel, draw


def test_hamming_kernel():
    samples = [Sample(0, "abcd"), Sample(0, "abXd"), Sample(1, "abcd"), Sample(0, "ab")]
    prompts, chars = encode(samples, 4)
    gram = hamming_gram(prompts, chars)
    assert gram[0, 1] == 0.75  # three of four positions agree
    assert gram[0, 2] == 0.0  # different prompts never compare
    assert gram[0, 3] == 0.5  # padding never matches a character
    assert np.allclose(np.diag(gram), 1.0)


def test_mmd_is_zero_in_expectation_and_large_for_disjoint_samples():
    same = [Sample(0, "aaaa")] * 10
    other = [Sample(0, "bbbb")] * 10  # 1 of C(20, 10) labelings is this extreme
    assert mmd_test(same, same, length=4, num_permutations=50).statistic == pytest.approx(0.0)
    result = mmd_test(same, other, length=4, num_permutations=200)
    assert result.statistic == pytest.approx(2.0)
    assert result.p_value < 0.01


def test_statistic_is_centred_under_the_null():
    """Same model, unbalanced sides: the statistic averages to zero.

    Pooling all within-prompt pairs into one "unbiased" MMD^2, as if the
    (prompt, completion) pairs were i.i.d., would come out clearly negative here.
    """
    model = FakeModel(seed=0)
    stats = np.array(
        [
            mmd_test(
                draw(model, 3, seed=2 * t), draw(model, 8, seed=2 * t + 1), num_permutations=1
            ).statistic
            for t in range(60)
        ]
    )
    assert abs(stats.mean()) < 3 * stats.std() / np.sqrt(len(stats))


def test_prompts_without_two_samples_per_side_are_left_out():
    audit = [Sample(0, "aaaa"), Sample(0, "aaab"), Sample(1, "zzzz")]
    reference = [Sample(0, "aaaa"), Sample(0, "aaba"), Sample(1, "zzzz"), Sample(1, "zzzy")]
    result = mmd_test(audit, reference, length=4, num_permutations=10)
    assert result.num_prompts == 1 and set(result.per_prompt) == {0}
    with pytest.raises(ValueError, match="at least two"):
        mmd_test(audit[2:], reference[2:], length=4)


def test_false_positive_rate_is_controlled():
    """Same model on both sides: rejections happen at about the nominal rate."""
    model = FakeModel(seed=0)
    rejections = 0
    trials = 40
    for t in range(trials):
        a = draw(model, 6, seed=2 * t)
        b = draw(model, 6, seed=2 * t + 1)
        rejections += mmd_test(a, b, num_permutations=200, seed=t).reject
    assert rejections <= 6  # alpha = 0.05: 2 expected; P(X >= 7) < 1%


@pytest.mark.parametrize(
    ("other", "temperature"),
    [
        (FakeModel(seed=1), 1.0),  # a different model
        # The same model with noisy ("quantized") logits.  Smaller perturbations need
        # more samples: see benchmarks/power.py for detection rate against sample size.
        (FakeModel(seed=0, perturb=1.0), 1.0),
        (FakeModel(seed=0), 0.7),  # the same model, a different temperature
    ],
    ids=["substituted", "quantized", "temperature"],
)
def test_differences_are_detected(other, temperature):
    audit = draw(other, 20, temperature=temperature, seed=1)
    reference = draw(FakeModel(seed=0), 20, seed=2)
    result = mmd_test(audit, reference, num_permutations=500)
    assert result.reject and result.p_value < 0.01
    assert "DIFFERENT" in result.summary()


def test_end_to_end_through_http(serve):
    honest, same, swapped = serve(seed=0), serve(seed=0), serve(seed=5)

    async def run():
        async with (
            Client(honest.url, "fake-model") as a,
            Client(same.url, "fake-model") as b,
            Client(swapped.url, "fake-model") as c,
        ):
            kw = dict(per_prompt=6, prompts=PROMPTS[:10], max_tokens=16)
            sa, sb, sc = await asyncio.gather(
                collect(a, **kw), collect(b, **kw, order_seed=1), collect(c, **kw, order_seed=2)
            )
        return mmd_test(sa, sb, num_permutations=500), mmd_test(sc, sb, num_permutations=500)

    null, alt = asyncio.run(run())
    assert not null.reject
    assert alt.reject
