from __future__ import annotations

import asyncio

import numpy as np
import pytest

from whichmodel.client import Client
from whichmodel.equality import (
    LOOKS,
    SHARES,
    Sample,
    collect,
    mmd_test,
    similarity,
    staged_test,
)
from whichmodel.questions import LANGUAGES, THINGS, Question, ask

from .fake_api import FakeModel, draw


def test_similarity_is_the_share_of_equal_positions():
    gram = similarity(["abcd", "abXd", "ab", "", ""], 50)
    assert gram[0, 1] == 0.75  # three of four positions agree
    assert gram[0, 2] == 0.5  # nothing is like the missing half of the shorter text
    assert gram[0, 3] == 0.0 and gram[3, 4] == 1.0  # nothing is only like nothing
    assert np.allclose(gram, gram.T) and np.allclose(np.diag(gram), 1.0)
    assert similarity(["abcd", "abXX"], 2)[0, 1] == 1.0  # only the start is compared
    # positive semi-definite, or the MMD would not be a distance
    texts = ["Hund", "Hase", "Katze", "Hundehütte", "7", "", "Kater", "Hut"]
    assert np.linalg.eigvalsh(similarity(texts)).min() > -1e-9


def test_mmd_is_zero_in_expectation_and_large_for_disjoint_samples():
    same = [Sample(0, "aaaa")] * 10
    other = [Sample(0, "bbbb")] * 10  # 1 of C(20, 10) labelings is this extreme
    assert mmd_test(same, same, length=4, num_permutations=50).statistic == pytest.approx(0.0)
    result = mmd_test(same, other, length=4, num_permutations=200)
    assert result.statistic == pytest.approx(2.0)
    assert result.p_value < 0.01
    boundary = mmd_test(same, other, length=4, num_permutations=19, alpha=0.05)
    assert boundary.p_value == pytest.approx(0.05)
    assert boundary.reject is True


def test_the_distance_is_centred_under_the_null():
    """Same model, unbalanced sides: the distance averages to zero.

    Pooling all pairs of answers to the same question into one "unbiased" MMD^2, as if the
    (question, answer) pairs were i.i.d., would come out clearly negative here.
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


def test_how_alike_the_answers_of_the_reference_are():
    def alike(*reference):
        ours = [Sample(0, "x"), Sample(0, "y")]
        theirs = [Sample(0, text) for text in reference]
        return mmd_test(ours, theirs, num_permutations=10).self_similarity

    assert alike("cat", "cat", "cat") == 1
    assert alike("cat", "dog", "owl") == 0
    assert alike("cat", "cat", "dog") == pytest.approx(1 / 3)


def test_questions_without_two_answers_per_side_are_left_out():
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


def test_the_evidence_shows_what_each_side_answers():
    questions = [Question("Name a colour.", "colour"), Question("Name an animal.", "animal")]
    reference = [Sample(q, t) for q, t in [(0, "red")] * 8 + [(1, "cat")] * 9 + [(1, "dog")] * 3]
    audit = [Sample(q, t) for q, t in [(0, "red")] * 4 + [(1, "Elefant")] * 6 + [(1, "cat")]]
    result = mmd_test(audit, reference, questions=questions, num_permutations=999, alpha=0.01)
    first, second = result.evidence
    assert (first.question, first.about) == ("Name an animal.", "animal")
    assert first.audit == [("Elefant", 6), ("cat", 1)] and first.reference[0] == ("cat", 9)
    assert second.distance == pytest.approx(0) and first.distance > 0.5
    assert result.reject
    assert result.null is not None and sum(result.null.counts) == 999
    assert result.null.low < result.null.high <= result.null.observed


# -- looking more than once ---------------------------------------------------------


def staged(ours: FakeModel, theirs: FakeModel, seed: int = 0, **options):
    """A staged test against a recording of 20 answers; also returns what was asked for."""
    asked = []
    audit, reference = draw(ours, LOOKS[-1], seed=2 * seed), draw(theirs, 20, seed=2 * seed + 1)

    async def fetch(n):
        asked.append(n)
        return [s for i, s in enumerate(audit) if i % LOOKS[-1] < n], reference

    return asyncio.run(staged_test(fetch, seed=seed, **options)), asked


def test_a_clear_difference_ends_the_test_early():
    result, asked = staged(FakeModel(seed=1), FakeModel(seed=0), num_permutations=999)
    assert result.reject and asked == [3] and len(result.looks) == 1
    assert result.looks[0].alpha == pytest.approx(0.01 * SHARES[0])
    assert result.p_value == pytest.approx(result.looks[0].p_value / SHARES[0])
    assert result.n_audit == 3 * 25 and result.n_reference == 20 * 25


def test_without_a_difference_all_looks_are_taken():
    result, asked = staged(FakeModel(seed=0), FakeModel(seed=0), num_permutations=999)
    assert not result.reject and asked == list(LOOKS)
    assert result.p_value == min(
        1.0, *(look.p_value / share for look, share in zip(result.looks, SHARES, strict=True))
    )
    assert result.p_value <= 1.0


def test_looking_three_times_keeps_the_false_alarm_rate():
    alarms = sum(
        staged(FakeModel(seed=t), FakeModel(seed=t), t, alpha=0.2, num_permutations=99)[0].reject
        for t in range(60)
    )
    assert alarms <= 20  # alpha = 0.2: at most 12 expected; P(X >= 21) < 1%


def test_a_chosen_number_of_answers_is_one_look_with_all_of_alpha():
    result, asked = staged(FakeModel(seed=0), FakeModel(seed=0), looks=[8], num_permutations=99)
    assert asked == [8] and result.looks[0].alpha == 0.01
    assert result.p_value == result.looks[0].p_value


# -- questions ----------------------------------------------------------------------


def test_questions_are_fresh_and_different():
    for seed in range(200):
        questions = ask(20, seed)
        assert len({q.text for q in questions}) == 20
        assert not any(c in q.text for q in questions for c in "{}|")
    assert ask(20, 7) == ask(20, 7) != ask(20, 8)
    assert ask(20) != ask(20)  # nobody can know them in advance
    assert len({q.text for q in ask(300, 0)}) == 300  # there is no shortage of them


def test_every_language_can_ask_for_everything():
    for language in LANGUAGES:
        assert len(language.things.split("|")) == len(THINGS), language.name
        for text in (*language.ask, language.same, language.different):
            assert "{x}" in text
        assert all("{a}" in text and "{b}" in text for text in language.number)


# -- through an API -----------------------------------------------------------------


def test_end_to_end_through_http(serve):
    honest, same, swapped = serve(seed=0), serve(seed=0), serve(seed=5)
    questions = ask(10, seed=0)

    async def run():
        async with (
            Client(honest.url, "fake-model") as a,
            Client(same.url, "fake-model") as b,
            Client(swapped.url, "fake-model") as c,
        ):
            kw = dict(per_prompt=6, max_tokens=16)
            sa, sb, sc = await asyncio.gather(
                collect(a, questions, **kw),
                collect(b, questions, **kw, order_seed=1),
                collect(c, questions, **kw, order_seed=2),
            )
        return (
            mmd_test(sa, sb, num_permutations=500),
            mmd_test(sc, sb, num_permutations=500),
            sa,
        )

    null, alt, samples = asyncio.run(run())
    assert not null.reject
    assert alt.reject
    # what each question was billed comes for free, and that the limit cut the answers off
    assert all(s.prompt_tokens for s in samples) and all(s.cut_off for s in samples)
    assert len({(s.prompt_id, s.prompt_tokens) for s in samples}) == len(questions)
