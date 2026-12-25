"""Does an open model answer the same, whoever hosts it?

Runs whichmodel's test on the published answers that ``real_models.py`` uses; the download is
described there.  They went through OpenRouter, which passes every request to one of the model's
hosts and says to which:

    python benchmarks/hosts.py responses.jsonl deepseek/deepseek-v3.2 deepseek/deepseek-v4-flash

Every host is compared with all the other hosts of the model together.  Two hosts of a model that
has many share too few questions.

The more hosts a model has, the fewer answers there are from each, and the easier a difference is
missed.  ``--swap`` measures that: it puts the answers of another model in the place of a host's,
as many to the same questions, and counts how often that is found:

    python benchmarks/hosts.py responses.jsonl deepseek/deepseek-v4-flash \\
        --swap deepseek/deepseek-v3.2 deepseek/deepseek-v4-pro
"""

from __future__ import annotations

import argparse
import json
import multiprocessing
import os
import random
import sys
from pathlib import Path
from typing import Any

import numpy as np
from real_models import ALPHA, DATA, PERMUTATIONS, begin, in_parallel, load

from whichmodel.equality import Sample, mmd_test

FEWEST = 12, 40  # questions and answers of a host that is compared

Cells = list[tuple[list[str], list[str]]]  # question: the answers of one host and of all others


def cells(model: str, host: str, instead: str = "", seed: int = 0) -> Cells:
    """The questions that the host has answered at least twice, and others five times."""
    rng = random.Random(seed)
    split = []
    for question, cell in DATA[model].items():
        ours = [text for _, name, text in cell if name == host]
        theirs = [text for _, name, text in cell if name != host]
        if instead:
            swapped = [text for _, _, text in DATA[instead].get(question, [])]
            ours = rng.sample(swapped, len(ours)) if len(swapped) >= len(ours) else []
        if len(ours) >= 2 and len(theirs) >= 5:
            split.append((ours, theirs))
    return split


def test(split: Cells, permutations: int = PERMUTATIONS) -> Any:
    ours = [Sample(i, text) for i, (texts, _) in enumerate(split) for text in texts]
    theirs = [Sample(i, text) for i, (_, texts) in enumerate(split) for text in texts]
    return mmd_test(ours, theirs, num_permutations=permutations)


def compare(job: tuple[str, str]) -> tuple[str, str, int, int, float, float] | None:
    split = cells(*job)
    answers = sum(len(ours) for ours, _ in split)
    if len(split) < FEWEST[0] or answers < FEWEST[1]:
        return None
    result = test(split)
    return *job, len(split), answers, result.p_value, result.statistic


def swap(job: tuple[str, str, str, int]) -> tuple[str, str, str, bool]:
    return *job[:3], test(cells(*job), 500).p_value <= ALPHA


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("responses", type=Path)
    ap.add_argument("models", nargs="+", help="as OpenRouter names them")
    ap.add_argument("--swap", nargs="+", default=[], metavar="MODEL")
    ap.add_argument("--repeats", type=int, default=20, help="swaps of each host")
    ap.add_argument("--processes", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--json", type=Path, help="write all numbers here")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]

    data = load(args.responses)
    if missing := [m for m in (*args.models, *args.swap) if m not in data]:
        ap.error(f"not in the data: {', '.join(missing)}")
    begin({m: data[m] for m in (*args.models, *args.swap)})
    jobs = [
        (m, host)
        for m in args.models
        for host in sorted({name for cell in DATA[m].values() for _, name, _ in cell})
    ]
    os.environ |= dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"), "1")
    spawn = multiprocessing.get_context("spawn")
    with spawn.Pool(args.processes, begin, (dict(DATA),)) as pool:
        compared = in_parallel(compare, jobs, pool, 1)
        rng = random.Random(0)
        swaps = [
            (model, host, other, rng.randrange(2**32))
            for model, host, *_ in compared
            for other in args.swap
            if other != model
            for _ in range(args.repeats)
        ]
        found = in_parallel(swap, swaps, pool, 4) if swaps else []

    print("| model | hosts | unlike the others | distance: smallest / median / largest |")
    print("|---|---:|---:|---:|")
    for m in args.models:
        hosts = [r for r in compared if r[0] == m]
        if hosts:
            spread = np.quantile([r[5] for r in hosts], (0, 0.5, 1))
            apart = sum(r[4] <= ALPHA for r in hosts)
            print(f"| {m} | {len(hosts)} | {apart} | {' / '.join(f'{x:.2f}' for x in spread)} |")
    rates = {}
    if found:
        print("\n| if a host of | ran this instead | it would be found |")
        print("|---|---|---:|")
    for m, other in sorted({(r[0], r[2]) for r in found}):
        hits = [r[3] for r in found if (r[0], r[2]) == (m, other)]
        rates[f"{m} -> {other}"] = sum(hits) / len(hits)
        print(f"| {m} | {other} | {100 * sum(hits) / len(hits):.0f}% |")
    if args.json:
        names = ("model", "host", "questions", "answers", "p", "distance")
        report = {
            "alpha": ALPHA,
            "hosts": [dict(zip(names, r, strict=True)) for r in compared],
            "swapped": rates,
        }
        args.json.write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
