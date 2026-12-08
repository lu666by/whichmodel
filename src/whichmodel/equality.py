"""Model equality testing: do two endpoints sample from the same distribution?

The question "is this API serving model X?" becomes a two-sample test.
Draw completions for the same prompts from the endpoint under audit (P) and
from a trusted source of model X (Q): the official API, or the weights run
locally.  Under the null hypothesis P = Q, the two samples are exchangeable
within each prompt.

The statistic is the maximum mean discrepancy (MMD) with a Hamming kernel on
(prompt, completion) pairs, following Gao, Liang & Guestrin, *Model Equality
Testing: Which Model Is This API Serving?* (ICLR 2025)::

    k((i, x), (j, y)) = 1[i = j] * (1/L) * sum_l 1[x_l = y_l]

where ``x`` and ``y`` are the first ``L`` characters of each completion.  It
compares completions only within a prompt, position by position, needs no
tokenizer, and is cheap: the whole test is a few matrix products.  The
p-value comes from a permutation test that shuffles the P/Q labels within
each prompt, which is exact under the null whatever the kernel.

A substituted model, a quantized one, a different system prompt or sampling
temperature all shift the completion distribution, and with a few hundred
samples per side the test notices.
"""

from __future__ import annotations

import asyncio
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from .client import Client

PAD = -1


@dataclass(frozen=True)
class Sample:
    prompt_id: int
    text: str


@dataclass
class EqualityResult:
    statistic: float  # mean over prompts of the unbiased MMD^2 between the two sides
    p_value: float
    alpha: float
    n_audit: int
    n_reference: int
    num_prompts: int
    length: int
    num_permutations: int
    per_prompt: dict[int, float] = field(default_factory=dict)  # MMD^2 restricted to each prompt
    duplicate_rate: dict[str, float] = field(default_factory=dict)

    @property
    def reject(self) -> bool:
        """True when the samples are unlikely to come from the same model."""
        return self.p_value < self.alpha

    def summary(self) -> str:
        verdict = (
            "DIFFERENT: the endpoint does not behave like the reference"
            if self.reject
            else "no evidence of a difference"
        )
        return (
            f"MMD^2 = {self.statistic:.5f}, p = {self.p_value:.4f} "
            f"({self.num_permutations} permutations, alpha = {self.alpha}): {verdict}"
        )


def encode(samples: Sequence[Sample], length: int) -> tuple[np.ndarray, np.ndarray]:
    """``(prompt ids [N], code points [N, length])``; short completions are padded."""
    prompts = np.array([s.prompt_id for s in samples], dtype=np.int64)
    chars = np.full((len(samples), length), PAD, dtype=np.int32)
    for row, s in enumerate(samples):
        cps = [ord(c) for c in s.text[:length]]
        chars[row, : len(cps)] = cps
    return prompts, chars


def hamming_gram(prompts: np.ndarray, chars: np.ndarray) -> np.ndarray:
    """Kernel matrix: fraction of matching positions, zero across different prompts."""
    n, length = chars.shape
    gram = np.zeros((n, n), dtype=np.float64)
    for l in range(length):  # noqa: E741 -- L positions, N x N each: cheap and memory-flat
        column = chars[:, l]
        gram += column[:, None] == column[None, :]
    gram /= length
    gram *= prompts[:, None] == prompts[None, :]
    return gram


def _mmd2_batch(gram: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Unbiased MMD^2 for each row of ``labels`` ([B, N], 1 = audit sample)."""
    x = labels.astype(np.float64)
    n = x.sum(axis=1)
    m = labels.shape[1] - n
    k1 = gram.sum(axis=1)  # K @ 1
    total = k1.sum()
    diag = np.diag(gram)
    xk = x @ gram
    xkx = (xk * x).sum(axis=1)
    xk1 = x @ k1
    xky = xk1 - xkx
    yky = total - 2 * xk1 + xkx
    xx = (xkx - x @ diag) / (n * (n - 1))
    yy = (yky - (1 - x) @ diag) / (m * (m - 1))
    return np.asarray(xx + yy - 2 * xky / (n * m))


def mmd_test(
    audit: Sequence[Sample],
    reference: Sequence[Sample],
    *,
    length: int = 50,
    num_permutations: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> EqualityResult:
    """Two-sample MMD test with within-prompt permutations.

    Completions are compared only within a prompt, so the statistic is the
    average over prompts of the unbiased MMD^2 between the two sides'
    completions of that prompt.  Each term has mean zero when both sides
    sample the same model, whatever the number of completions per prompt.
    (Pooling all pairs into one unbiased estimate, as if (prompt, completion)
    pairs were i.i.d., is biased downwards when prompts are fixed in advance.)

    The null distribution comes from shuffling the audit/reference labels
    within each prompt, which is exact under the null for any kernel.
    Prompts with fewer than two completions on either side are left out.
    """
    sides: dict[int, tuple[list[str], list[str]]] = {}
    for s in audit:
        sides.setdefault(s.prompt_id, ([], []))[0].append(s.text)
    for s in reference:
        sides.setdefault(s.prompt_id, ([], []))[1].append(s.text)
    usable = {p: v for p, v in sorted(sides.items()) if len(v[0]) >= 2 and len(v[1]) >= 2}
    if not usable:
        raise ValueError("need at least two completions on each side for at least one prompt")

    rng = np.random.default_rng(seed)
    per_prompt: dict[int, float] = {}
    null = np.zeros(num_permutations)
    for p, (a, r) in usable.items():
        texts = [Sample(p, t) for t in (*a, *r)]
        prompts, chars = encode(texts, length)
        gram = hamming_gram(prompts, chars)
        observed = np.zeros(len(texts), dtype=np.int8)
        observed[: len(a)] = 1
        per_prompt[p] = float(_mmd2_batch(gram, observed[None, :])[0])
        shuffled = rng.permuted(np.tile(observed, (num_permutations, 1)), axis=1)
        null += _mmd2_batch(gram, shuffled)
    null /= len(usable)
    statistic = float(np.mean(list(per_prompt.values())))
    p_value = float((1 + np.sum(null >= statistic - 1e-12)) / (1 + num_permutations))

    def dup_rate(side: Sequence[Sample]) -> float:
        by_prompt: dict[int, list[str]] = {}
        for s in side:
            by_prompt.setdefault(s.prompt_id, []).append(s.text)
        dups = sum(len(v) - len(set(v)) for v in by_prompt.values())
        return dups / max(1, len(side))

    return EqualityResult(
        statistic=statistic,
        p_value=p_value,
        alpha=alpha,
        n_audit=len(audit),
        n_reference=len(reference),
        num_prompts=len(usable),
        length=length,
        num_permutations=num_permutations,
        per_prompt=per_prompt,
        duplicate_rate={"audit": dup_rate(audit), "reference": dup_rate(reference)},
    )


# -- collecting samples -------------------------------------------------------

# Short, original openings in several languages and registers.  Asking the
# model to continue them yields varied text whose distribution is a
# fingerprint of the model, its weights and its sampling setup.
PROMPTS = [
    "The lighthouse keeper had not seen a ship in eleven days when",
    "To make a good sourdough starter, the first thing you need is",
    "In 1923, a small bakery on the corner of Rue Lepic",
    "The function returns None when the input list is empty, because",
    "Dear hiring manager, I am writing to apply for",
    "The three most common mistakes beginners make in chess are",
    "Photosynthesis converts light energy into chemical energy by",
    "Il était une fois, dans un village au bord de la mer,",
    "Es war einmal ein alter Uhrmacher, der",
    "La receta tradicional de la paella valenciana lleva",
    "从前有一座山，山里有一座庙，",
    "人工智能的发展给教育带来的最大变化是",
    "東京の朝はいつも",
    "The stock market fell sharply on Monday after",
    "A haiku about autumn rain:",
    "Step 1: Preheat the oven to 180°C. Step 2:",
    "The main difference between TCP and UDP is",
    "Once upon a time, a robot who loved gardening",
    "My favourite way to spend a rainy Sunday is",
    "The museum's newest exhibit features",
    'def parse_config(path):\n    """',
    "SELECT name, COUNT(*) FROM orders",
    "The recipe calls for two eggs, but I only had one, so",
    "When the train stopped in the middle of the desert,",
    "Мой дедушка всегда говорил, что",
]


def chat_messages(prompt: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": f"Continue this text:\n\n{prompt}"}]


def generated(text: str, reasoning: str = "") -> str:
    """What the model sampled, in order: its reasoning first, then the answer.

    A reasoning model's first tokens are its reasoning, so that is where two
    samples are compared.  Endpoints disagree on where to put it -- in a
    separate ``reasoning_content`` field, or inline in the answer after a
    ``<think>`` tag -- so both forms are reduced to the same string.
    """
    if text.startswith("<think>"):
        thought, tag, answer = text[len("<think>") :].partition("</think>")
        if not tag:
            return thought.strip()
        text, reasoning = answer, thought
    if reasoning.strip():
        return reasoning.strip() + "\n\n" + text.lstrip()
    return text


async def collect(
    client: Client,
    *,
    per_prompt: int,
    prompts: Sequence[str] = PROMPTS,
    max_tokens: int = 48,
    temperature: float = 1.0,
    extra: dict[str, Any] | None = None,
    order_seed: int = 0,
) -> list[Sample]:
    """Sample ``per_prompt`` completions for every prompt, in a shuffled order."""
    jobs = [(i, p) for i, p in enumerate(prompts) for _ in range(per_prompt)]
    random.Random(order_seed).shuffle(jobs)  # spread prompts over time and batches

    async def one(i: int, prompt: str) -> Sample:
        out = await client.chat(
            chat_messages(prompt), max_tokens=max_tokens, temperature=temperature, **(extra or {})
        )
        return Sample(i, generated(out.text, out.reasoning))

    return list(await asyncio.gather(*(one(i, p) for i, p in jobs)))
