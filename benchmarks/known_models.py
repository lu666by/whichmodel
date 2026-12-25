"""How often does the library of public models recognise one, and how often is it wrong?

Audits every model of ``src/whichmodel/known.json.gz`` with whichmodel's own code, on the data
that the library was made of.  ``build_known.py`` says whose they are and where to get them:

    python benchmarks/known_models.py data/runs/main-01 data/runs/main-02 --json known.json

An audit asks 30 of the 60 questions twice.  Its answers are drawn from the published ones, and
those that were drawn are taken out of the library first.  The endpoint is

* the claimed model, at the hosts that the library knows;
* the claimed model at a host that is taken out of the library with all its answers: open models
  are run by many, not all of them in the same way;
* a model that is taken out of the library, as if it had come out later;
* another model than the claimed one: every pair within a vendor, and random pairs across them.

What counts is what the report says in the end.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import multiprocessing
import os
import random
import sys
import time
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
from build_known import ABOUT, LANGUAGES

from whichmodel import known
from whichmodel.equality import Sample
from whichmodel.known import ASKED, TIMES, Identity, Library, Model, identify, library
from whichmodel.report import Report

PERMUTATIONS = 2000
HOSTS = 40  # questions that a host must have answered twice to be audited


class Answer(NamedTuple):
    text: str
    billed: int | None
    cut_off: bool
    host: str


DATA: dict[str, dict[int, list[Answer]]] = {}  # model -> question -> answers


def load(runs: Sequence[Path]) -> dict[str, dict[int, list[Answer]]]:
    names = {q.about: i for i, q in enumerate(library().questions)}
    data: dict[str, dict[int, list[Answer]]] = {}
    for run in runs:
        with (run / "responses.jsonl").open(encoding="utf-8") as lines:
            for r in map(json.loads, lines):
                if r["temperature"] != 1 or r["model"] not in library().models:
                    continue
                q = names[f"{ABOUT[r['task_id']]} ({LANGUAGES[r['lang']]})"]
                billed = (r["usage"] or {}).get("prompt_tokens")
                answer = Answer(
                    (r["raw"] or "").strip(), billed, r["finish_reason"] != "stop", r["provider"]
                )
                data.setdefault(r["model"], {}).setdefault(q, []).append(answer)
    return data


def begin(data: dict[str, dict[int, list[Answer]]]) -> None:
    DATA.update(data)


def without(name: str, taken: dict[int, list[str]]) -> Library:
    """The library without these answers of a model."""
    model = library().models[name]
    left = tuple(Counter(a) - Counter(taken.get(q, ())) for q, a in enumerate(model.answers))
    models = {**library().models, name: Model(name, left, model.bills)}
    return dataclasses.replace(library(), models=models)


def told(identity: Identity, claimed: str) -> dict[str, Any]:
    """What the report makes of it."""
    report = Report("http://x/v1", claimed, identity=identity)
    worst = {f.topic: f.status for f in reversed(report.findings())}
    claim = identity.candidate(identity.claimed)
    return {
        "verdict": report.verdict()[0],
        "answers": worst["Known models"],
        "bill": worst.get("Prompt bill", "none"),
        "hidden prompt": "Hidden prompt" in worst,
        "ranking": [c.name for c in identity.ranking],
        "fits": [c.name for c in identity.fitting()],
        "distance": claim.distance if claim else None,
        "rejected": claim.p_value <= identity.alpha if claim else None,
    }


def audit(job: tuple[str, str, str, str | None, int]) -> dict[str, Any] | None:
    """One audit of an endpoint that claims to be ``claimed`` and is ``served``, at ``host``."""
    kind, claimed, served, host, seed = job
    rng = random.Random(seed)
    cells = {
        q: [a for a in answers if host is None or a.host == host]
        for q, answers in DATA[served].items()
    }
    cells = {q: answers for q, answers in cells.items() if len(answers) >= TIMES}
    if len(cells) < ASKED:
        return None
    samples, taken = [], defaultdict(list)
    for q in rng.sample(sorted(cells), ASKED):
        for a in rng.sample(cells[q], TIMES):
            samples.append(Sample(q, a.text, a.billed, a.cut_off))
            taken[q].append(a.text)
    if host is not None:
        taken = {q: [a.text for a in answers if not a.cut_off] for q, answers in cells.items()}
    lib = without(served, taken)
    if host is not None:
        left = lib.models[served].answers
        if sum(left[s.prompt_id].total() >= 5 for s in samples) < len(samples) * 2 / 3:
            return None  # hardly anybody else serves this model
    if kind == "missing":
        models = {name: m for name, m in lib.models.items() if name != served}
        lib = dataclasses.replace(lib, models=models)
    # The report looks things up in the library too; here it must be the same one.
    known.library = lambda: lib  # type: ignore[assignment]
    sys.modules["whichmodel.report"].library = lambda: lib  # type: ignore[attr-defined]
    try:
        found = identify(samples, claimed, known=lib, num_permutations=PERMUTATIONS, seed=seed)
        result = told(found, claimed)
    finally:
        known.library = library
        sys.modules["whichmodel.report"].library = library  # type: ignore[attr-defined]
    return {"kind": kind, "claimed": claimed, "served": served, "host": host} | result


def vendor(name: str) -> str:
    return name.partition("/")[0]


def share(chosen: Sequence[Any]) -> str:
    return f"{100 * sum(map(bool, chosen)) / max(1, len(chosen)):.1f}%"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("runs", type=Path, nargs="+")
    ap.add_argument("--rounds", type=int, default=4, help="audits of each model")
    ap.add_argument("--pairs", type=int, default=3000, help="random pairs across vendors")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--processes", type=int, default=max(1, (os.cpu_count() or 2) - 6))
    ap.add_argument("--json", type=Path, help="write every audit here")
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]

    start, rng, names = time.time(), random.Random(args.seed), list(library().models)
    begin(load(args.runs))
    pairs = [(a, b) for a in names for b in names if a != b]
    related = [p for p in pairs if vendor(p[0]) == vendor(p[1])]
    strangers = rng.sample([p for p in pairs if vendor(p[0]) != vendor(p[1])], args.pairs)
    asked = {
        m: Counter(
            host
            for answers in cells.values()
            for host, n in Counter(a.host for a in answers).items()
            if n >= TIMES
        )
        for m, cells in DATA.items()
    }
    jobs = [(kind, m, m, None) for kind in ("known", "missing") for m in names * args.rounds]
    jobs += [
        ("host", m, m, host)
        for m, hosts in asked.items()
        for host, questions in sorted(hosts.items())
        if questions >= HOSTS and len(hosts) > 1
    ]
    jobs += [("same vendor", *pair, None) for pair in related]
    jobs += [("other vendor", *pair, None) for pair in strangers]
    rng.shuffle(jobs)
    work = [(*job, rng.randrange(2**32)) for job in jobs]
    # Every process works on one core; numpy reads this when it is loaded.
    os.environ |= dict.fromkeys(("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"), "1")
    audits: list[dict[str, Any]] = []
    with multiprocessing.get_context("spawn").Pool(args.processes, begin, (dict(DATA),)) as pool:
        for i, result in enumerate(pool.imap_unordered(audit, work, chunksize=4), 1):
            if result:
                audits.append(result)
            if i % (len(work) // 10) == 0:
                print(f"{i:,}/{len(work):,}, {time.time() - start:.0f} s", file=sys.stderr)

    def of(kind: str) -> list[dict[str, Any]]:
        return [a for a in audits if a["kind"] == kind]

    print(f"{len(names)} models; every audit has {ASKED * TIMES} answers\n")
    print("| the endpoint is | audits | DIFFERENT | a warning | no difference | distance |")
    print("|---|---:|---:|---:|---:|---:|")
    for kind, title in (
        ("known", "the claimed model"),
        ("host", "the claimed model at another host"),
        ("missing", "a model that is not in the library"),
        ("same vendor", "another model of the same vendor"),
        ("other vendor", "another vendor's model"),
    ):
        chosen = of(kind)
        rates = [share([a["verdict"] == "DIFFERENT" for a in chosen])]
        rates += [share([a["answers"] == s for a in chosen]) for s in ("warn", "pass")]
        far = [a["distance"] for a in chosen if a["distance"] is not None]
        spread = " / ".join(f"{x:.2f}" for x in np.quantile(far, (0.05, 0.5, 0.95))) if far else ""
        print(f"| {title} | {len(chosen):,} | {' | '.join(rates)} | {spread} |")
    print("\n| the endpoint is | first guess right | among the first three | right vendor |")
    print("|---|---:|---:|---:|")
    for kind in ("known", "host", "same vendor", "other vendor"):
        chosen = [a for a in of(kind) if a["ranking"]]
        rates = [
            share([a["ranking"][0] == a["served"] for a in chosen]),
            share([a["served"] in a["ranking"][:3] for a in chosen]),
            share([vendor(a["ranking"][0]) == vendor(a["served"]) for a in chosen]),
        ]
        print(f"| {kind} | {' | '.join(rates)} |")
    chosen = of("missing")
    print(
        f"\nModels that are not in the library: another one fits in "
        f"{share([a['fits'] for a in chosen])} of the audits, and the best of them is another "
        f"vendor's in "
        f"{share([a['fits'] and vendor(a['fits'][0]) != vendor(a['served']) for a in chosen])}."
    )
    print("\n| the endpoint is | bill: failure | bill: warning | hidden prompt |")
    print("|---|---:|---:|---:|")
    for kind in ("known", "host", "missing", "same vendor", "other vendor"):
        chosen = of(kind)
        rates = [share([a["bill"] == s for a in chosen]) for s in ("fail", "warn")]
        print(f"| {kind} | {' | '.join([*rates, share([a['hidden prompt'] for a in chosen])])} |")
    print(f"\n{time.time() - start:.0f} s", file=sys.stderr)
    if args.json:
        args.json.write_text(json.dumps(audits, indent=0), encoding="utf-8")


if __name__ == "__main__":
    main()
