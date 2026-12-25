"""How well does the equality test tell real models apart, and how often is it wrong?

Runs whichmodel's own test on published answers of about 150 models:

    Tomáš Bruckner, "Single-token output distributions as behavioral fingerprints of large
    language models" (2026), https://doi.org/10.5281/zenodo.21278557, CC BY 4.0

Download ``pamela-publish-data.zip`` (52 MB) from there, unpack it, and pass the path of
``data/runs/main-02/responses.jsonl``:

    python benchmarks/real_models.py responses.jsonl --json real_models.json

With all pairs of models this takes half an hour on 14 cores; ``--pairs 200`` gives a first idea.

Every model answered the same 60 questions 30 times, through OpenRouter, in July 2026.  They
come in the kinds that whichmodel asks (random things, numbers from 1 to 100, passwords, games
of naming the same or not the same thing) and four others with only a handful of possible
answers (coin flips, digits, favourite colours), which are left out.  So are the answers that
the study's limit of 16 tokens cut off, and what is empty.

An audit draws 20 questions at random and asks up to 10 times each, in the same three looks as
``whichmodel audit``, against a recording with 20 answers, or live against as many answers of
the reference.

One recording can serve many audits.  Shuffling keeps the rate of false alarms on average over
all recordings, not for each of them, so the last part takes the published answers for the truth,
draws recordings from them, and audits the real model with each of them again and again.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import itertools
import json
import multiprocessing
import os
import random
import sys
import time
from collections.abc import Callable, Iterable, Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

from whichmodel.equality import LOOKS, Sample, mmd_test, staged_test

KINDS = (  # noqa: SIM905 -- easier to read than quoted strings
    "animal-random city-random color-random word-random letter-random num100-random "
    "secret-password coord-city coord-color coord-num10 anticoord-num10"
).split()
QUESTIONS, RECORDED, ALPHA, PERMUTATIONS = 20, 20, 0.01, 2000
SIZES = [QUESTIONS * n for n in LOOKS]
MIXED = {"mixed": 0.5, "few": 0.1}  # the share of requests that go to the other model
RECORDINGS, REUSED = 300, 100  # recordings of real models, and how many audits use each

Answers = dict[tuple[str, str], list[tuple[str, str, str]]]  # question -> (time, host, answer)
DATA: dict[str, Answers] = {}
LOOP = asyncio.new_event_loop()  # one for all audits: on Windows, each opens a connection


def load(path: Path) -> dict[str, Answers]:
    data: dict[str, Answers] = {}
    with path.open(encoding="utf-8") as lines:
        for r in map(json.loads, lines):
            if r["task_id"] not in KINDS or r["temperature"] != 1 or r["finish_reason"] != "stop":
                continue
            if text := (r["raw"] or "").strip():
                cell = data.setdefault(r["model"], {}).setdefault((r["task_id"], r["lang"]), [])
                cell.append((r["request_utc"], r["provider"], text))
    for cells in data.values():
        for cell in cells.values():
            cell.sort()
    return data


def full(model: str) -> list[tuple[str, str]]:
    """The questions with enough answers for a recording and an audit."""
    cells = DATA[model]
    return sorted(q for q in cells if len(cells[q]) >= RECORDED + LOOKS[-1])


def vendor(model: str) -> str:
    return model.split("/")[0]


class Audit(NamedTuple):
    kind: str
    mode: str
    claimed: str
    served: str
    found: int  # requests until a difference was found, or 0
    distance: float

    @property
    def honest(self) -> bool:
        return self.claimed == self.served

    @property
    def related(self) -> bool:
        return vendor(self.claimed) == vendor(self.served)


def test(ours: dict[int, list[str]], theirs: dict[int, list[str]], live: bool, seed: int) -> Any:
    """whichmodel's test in its usual looks, on answers that are there already."""

    async def draw(n: int) -> tuple[list[Sample], list[Sample]]:
        return (
            [Sample(i, t) for i, texts in ours.items() for t in texts[:n]],
            [Sample(i, t) for i, texts in theirs.items() for t in texts[: n if live else None]],
        )

    looks = staged_test(draw, alpha=ALPHA, seed=seed, num_permutations=PERMUTATIONS)
    return LOOP.run_until_complete(looks)


def audit(job: tuple[str, str, str, str, int]) -> Audit:
    """``kind`` is who answers: "model" (``served``), "mixed" and "few" (``served``, but only a
    share of the requests) or "later" (``claimed`` itself, after the recording was made).
    """
    kind, mode, claimed, served, seed = job
    rng = random.Random(seed)
    both = [q for q in full(claimed) if served == claimed or q in full(served)]
    ours: dict[int, list[str]] = {}
    theirs: dict[int, list[str]] = {}
    for i, q in enumerate(rng.sample(both, QUESTIONS)):
        real = [text for _, _, text in DATA[claimed][q]]
        other = [text for _, _, text in DATA[served][q]]
        if kind != "later":
            rng.shuffle(real)
            rng.shuffle(other)
        theirs[i], rest = real[:RECORDED], real[-LOOKS[-1] :]
        ours[i] = rest if served == claimed else other[: LOOKS[-1]]
        if share := MIXED.get(kind):
            pairs = zip(rest, ours[i], strict=True)
            ours[i] = [b if rng.random() < share else a for a, b in pairs]
    result = test(ours, theirs, mode == "live", seed)
    found = result.looks[-1].n_audit if result.reject else 0
    return Audit(kind, mode, claimed, served, found, result.statistic)


def hosts(job: tuple[str, str, str]) -> tuple[str, str, str, int, float, float] | None:
    """One model at two hosts: all the answers that both have to the same questions."""
    model, one, two = job
    sides: tuple[list[Sample], list[Sample]] = ([], [])
    shared = 0
    for i, cell in enumerate(DATA[model].values()):
        a, b = ([t for _, host, t in cell if host == name] for name in (one, two))
        if len(a) >= 3 and len(b) >= 3:
            shared += 1
            sides[0].extend(Sample(i, t) for t in a)
            sides[1].extend(Sample(i, t) for t in b)
    if shared < QUESTIONS:
        return None
    result = mmd_test(*sides, num_permutations=PERMUTATIONS)
    return model, one, two, shared, result.p_value, result.statistic


def reuse(job: tuple[str, int]) -> tuple[str, float]:
    """How often audits of the real model raise a false alarm, all with the same recording."""
    model, seed = job
    rng = random.Random(seed)
    asked = rng.sample(full(model), QUESTIONS)
    truth = [[text for _, _, text in DATA[model][q]] for q in asked]
    recording = {i: rng.choices(texts, k=RECORDED) for i, texts in enumerate(truth)}
    alarms = 0
    for k in range(REUSED):
        ours = {i: rng.choices(texts, k=LOOKS[-1]) for i, texts in enumerate(truth)}
        alarms += test(ours, recording, False, seed + k).reject
    return model, alarms / REUSED


def begin(data: dict[str, Answers]) -> None:
    DATA.update(data)


def in_parallel(work: Callable[[Any], Any], jobs: Sequence[Any], pool: Any, size: int) -> list[Any]:
    done, start = [], time.time()
    for result in pool.imap_unordered(work, jobs, chunksize=size):
        done.append(result)
        if len(done) % max(1, len(jobs) // 10) == 0:
            seconds = time.time() - start
            print(f"{work.__name__}: {len(done):,}/{len(jobs):,}, {seconds:.0f} s", file=sys.stderr)
    return sorted((r for r in done if r), key=str)


def summary(name: str, reference: str, chosen: Sequence[Audit]) -> dict[str, Any]:
    rates = {n: sum(0 < r.found <= n for r in chosen) / len(chosen) for n in SIZES}
    distance = np.quantile([r.distance for r in chosen], (0.05, 0.5, 0.95)).tolist()
    return {
        "endpoint": name,
        "reference": reference,
        "audits": len(chosen),
        "found": rates,
        "distance": distance,
    }


def rows(audits: Sequence[Audit]) -> Iterable[dict[str, Any]]:
    names = {
        "model": "another model",
        "mixed": "another model half the time",
        "few": "another model one time in ten",
    }
    for mode in ("recording", "live"):
        of_mode = [r for r in audits if r.mode == mode and r.kind != "later"]
        for kind, name in names.items():
            swapped = [r for r in of_mode if r.kind == kind and not r.honest]
            yield summary(f"{name}, other vendor", mode, [r for r in swapped if not r.related])
            yield summary(f"{name}, same vendor", mode, [r for r in swapped if r.related])
        yield summary("the real model", mode, [r for r in of_mode if r.honest])
    later = [r for r in audits if r.kind == "later"]
    yield summary("the real model, a day or two later", "recording", later)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("responses", type=Path)
    ap.add_argument("--pairs", type=int, default=0, help="pairs of models (default: all)")
    ap.add_argument("--repeats", type=int, default=20, help="audits of each honest model")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--processes", type=int, default=max(1, (os.cpu_count() or 2) - 6))
    ap.add_argument("--json", type=Path, help="write all numbers here")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]

    start = time.time()
    begin(load(args.responses))
    models = sorted(m for m in DATA if len(full(m)) >= 30)
    rng = random.Random(args.seed)
    pairs = [
        (a, b)
        for a, b in itertools.combinations(models, 2)
        if len(set(full(a)) & set(full(b))) >= QUESTIONS
    ]
    if args.pairs:
        pairs = rng.sample(pairs, args.pairs)
    pairs = [p if rng.random() < 0.5 else p[::-1] for p in pairs]
    honest = [(m, m) for m in models for _ in range(args.repeats)]
    jobs = [
        (kind, mode, *pair, rng.randrange(2**32))
        for mode in ("recording", "live")
        for kind, chosen in (("model", pairs), ("mixed", pairs), ("few", pairs), ("model", honest))
        for pair in chosen
    ]
    jobs += [("later", "recording", *pair, rng.randrange(2**32)) for pair in honest]
    two_hosts = [
        (m, one, two)
        for m in DATA
        for one, two in itertools.combinations(
            sorted({host for cell in DATA[m].values() for _, host, _ in cell}), 2
        )
    ]
    rng.shuffle(jobs)  # so that the progress shown is a fair one
    recorded = [(rng.choice(models), rng.randrange(2**32)) for _ in range(RECORDINGS)]
    # Every process works on one core; numpy reads this when it is loaded.
    os.environ |= dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"), "1")
    spawn = multiprocessing.get_context("spawn")
    with spawn.Pool(args.processes, begin, (dict(DATA),)) as pool:
        audits: list[Audit] = in_parallel(audit, jobs, pool, 16)
        moved = in_parallel(hosts, two_hosts, pool, 4)
        reused = in_parallel(reuse, recorded, pool, 1)

    print(f"{len(models)} models, {len(pairs):,} pairs, alpha {ALPHA:g}\n")
    heads = ["endpoint serves", "reference", "audits", *(f"{n} requests" for n in SIZES)]
    print("| " + " | ".join([*heads, "distance: 5% / median / 95%"]) + " |")
    print("|---|---|" + "---:|" * (len(SIZES) + 2))
    table = list(rows(audits))
    for r in table:
        cells = [r["endpoint"], r["reference"], f"{r['audits']:,}"]
        cells += [f"{100 * x:.1f}%" for x in r["found"].values()]
        print("| " + " | ".join([*cells, " / ".join(f"{x:.2f}" for x in r["distance"])]) + " |")

    apart = [r for r in moved if r[4] <= ALPHA]
    spread = np.quantile([r[5] for r in moved], (0.05, 0.5, 0.95))
    print(
        f"\nThe same model at two hosts: {len(apart)} of {len(moved)} pairs of hosts answer "
        f"differently (distance {' / '.join(f'{x:.2f}' for x in spread)})."
    )
    rates = np.array([rate for _, rate in reused])
    print(
        f"\nFalse alarms with one recording, over {len(rates)} recordings with {REUSED} audits "
        f"each: {100 * rates.mean():.2f}% on average, {100 * np.median(rates):.1f}% with the "
        f"median recording, {100 * np.quantile(rates, 0.95):.1f}% with one in twenty, "
        f"{100 * rates.max():.1f}% with the worst."
    )
    missed: dict[str, list[tuple[str, ...]]] = {}
    for mode in ("recording", "live"):
        same = {tuple(sorted(r[2:4])) for r in audits if r[:2] == ("model", mode) and not r.found}
        missed[mode] = sorted(p for p in same if p[0] != p[1])
        kinds = collections.Counter(vendor(a) == vendor(b) for a, b in missed[mode])
        print(
            f"\nNot told apart after {SIZES[-1]} requests ({mode}): {len(missed[mode])} pairs, "
            f"{kinds[True]} of them of one vendor"
        )
        for a, b in missed[mode] if mode == "recording" else ():
            print(f"- {a} and {b}")
    print(f"\n{time.time() - start:.0f} s", file=sys.stderr)
    if args.json:
        report = {
            "models": models,
            "pairs": len(pairs),
            "alpha": ALPHA,
            "rows": table,
            "not told apart": missed,
            "two hosts": moved,
            "one recording": reused,
            "distances": {
                name: [
                    round(r.distance, 4)
                    for r in audits
                    if r.kind == kind and r.mode == "recording" and wanted(r)
                ]
                for name, kind, wanted in (
                    ("other vendor", "model", lambda r: not r.related),
                    ("same vendor", "model", lambda r: r.related and not r.honest),
                    ("same model", "model", lambda r: r.honest),
                    ("later", "later", lambda r: True),
                )
            },
        }
        args.json.write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
