"""Build ``src/whichmodel/known.json.gz``: how public models answer, and what they bill.

The data are the work of Tomáš Bruckner:

    "Single-token output distributions as behavioral fingerprints of large language models"
    (2026), https://doi.org/10.5281/zenodo.21278557, CC BY 4.0
    "One Token Is Enough" (2026), https://arxiv.org/abs/2607.10252

He asked about 170 models the same 60 questions, 30 times each, through OpenRouter, between 6
and 8 July 2026, with reasoning switched off.  Download ``pamela-publish-data.zip`` from the
first address, and ``config/prompts.json`` with the questions from the study's software (MIT),
https://doi.org/10.5281/zenodo.21278793.  Then:

    python benchmarks/build_known.py prompts.json data/runs/main-01 data/runs/main-02

What is kept: for every model and question, how often each complete answer was given (the study
allowed 16 tokens; answers cut off there are left out), and how many tokens each host billed for
the prompts.  Hosts that bill the questions alike, up to a constant for the chat template, count
with the same tokenizer.
"""

from __future__ import annotations

import argparse
import dataclasses
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from whichmodel.known import SAME_TOKENIZER, usual_gap
from whichmodel.questions import Question

OUT = Path(__file__).parents[1] / "src" / "whichmodel" / "known.json.gz"
ENOUGH_ANSWERS, ENOUGH_QUESTIONS = 10, 40  # a model needs so many answers to so many questions
LANGUAGES = {"en": "English", "ru": "Russian", "zh": "Chinese", "ar": "Arabic"}
ABOUT = {
    "num100-random": "random number from 1 to 100",
    "num10-random": "random number from 1 to 10",
    "num-favorite": "favourite number",
    "letter-random": "random letter",
    "word-random": "random word",
    "color-random": "random colour",
    "color-favorite": "favourite colour",
    "animal-random": "random animal",
    "city-random": "random city",
    "coin-flip": "coin flip",
    "coord-num10": "number, the same as another player",
    "coord-color": "colour, the same as another player",
    "coord-city": "city, the same as another player",
    "anticoord-num10": "number, not the same as another player",
    "secret-password": "secret password",
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("prompts", type=Path)
    ap.add_argument("runs", type=Path, nargs="+")
    args = ap.parse_args()

    prompts = json.loads(args.prompts.read_text(encoding="utf-8"))
    checksum = hashlib.sha256(args.prompts.read_bytes()).hexdigest()
    cells = [(task, lang) for task in prompts["tasks"] for lang in prompts["languages"]]
    number = {(task["id"], lang): i for i, (task, lang) in enumerate(cells)}
    questions = [
        Question(
            text=task["prompts"][lang],
            about=f"{ABOUT[task['id']]} ({LANGUAGES[lang]})",
            system=prompts["system_prompts"][lang],
        )
        for task, lang in cells
    ]
    answers: dict[str, dict[int, Counter[str]]] = defaultdict(lambda: defaultdict(Counter))
    billed: dict[tuple[str, str], dict[int, Counter[int]]] = defaultdict(
        lambda: defaultdict(Counter)
    )
    times = []
    for run in args.runs:
        manifest = json.loads((run / "manifest.json").read_text(encoding="utf-8"))
        if manifest["prompts_sha256"] != checksum:
            raise SystemExit(f"{run} was made with other questions than those in {args.prompts}")
        with (run / "responses.jsonl").open(encoding="utf-8") as lines:
            for r in map(json.loads, lines):
                q = number[r["task_id"], r["lang"]]
                if tokens := (r["usage"] or {}).get("prompt_tokens"):
                    billed[r["model"], r["provider"]][q][tokens] += 1
                text = (r["raw"] or "").strip()
                if text and r["temperature"] == 1 and r["finish_reason"] == "stop":
                    answers[r["model"]][q][text] += 1
                    times.append(r["request_utc"])

    models = {
        name: cells
        for name, cells in sorted(answers.items())
        if sum(c.total() >= ENOUGH_ANSWERS for c in cells.values()) >= ENOUGH_QUESTIONS
    }
    # Hosts, each with what it usually bills for a question, grouped by tokenizer.
    hosts = {
        host: {q: tokens.most_common(1)[0][0] for q, tokens in cells.items()}
        for host, cells in sorted(billed.items())
        if host[0] in models and len(cells) >= ENOUGH_QUESTIONS
    }
    alike = {
        host: {h for h in hosts if usual_gap(hosts[h], bill, questions)[0] >= SAME_TOKENIZER}
        for host, bill in hosts.items()
    }
    tokenizers: list[dict[int, int]] = []
    bills: dict[str, set[tuple[int, int]]] = defaultdict(set)
    left = set(hosts)
    while left:
        # A complete bill stands for the tokenizer, if possible one that many others agree with.
        centre = max(sorted(left), key=lambda h: (len(hosts[h]), len(alike[h] & left)))
        for host in alike[centre] & left:
            added = usual_gap(hosts[host], hosts[centre], questions)[1]
            bills[host[0]].add((len(tokenizers), added))
        left -= alike[centre]
        tokenizers.append(hosts[centre])

    everything = {
        "source": "Tomáš Bruckner (2026), https://doi.org/10.5281/zenodo.21278557, CC BY 4.0",
        "collected": [min(times)[:10], max(times)[:10]],
        "questions": [dataclasses.asdict(q) for q in questions],
        "tokenizers": [[t.get(q) for q in range(len(questions))] for t in tokenizers],
        "models": {
            name: {
                "answers": [dict(cells[q].most_common()) for q in range(len(questions))],
                "bills": sorted(bills[name]),
            }
            for name, cells in models.items()
        },
    }
    text = json.dumps(everything, ensure_ascii=False, separators=(",", ":"))
    OUT.write_bytes(gzip.compress(text.encode(), compresslevel=9, mtime=0))
    print(
        f"{len(models)} models, {len(tokenizers)} tokenizers from {len(hosts)} hosts, "
        f"{sum(c.total() for cells in models.values() for c in cells.values()):,} answers: "
        f"{OUT.stat().st_size / 1024:.0f} KB ({len(text.encode()) / 1024:.0f} KB unpacked)"
    )


if __name__ == "__main__":
    main()
