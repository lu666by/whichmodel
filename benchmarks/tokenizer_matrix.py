"""How well do the probes tell the built-in tokenizers apart, and are their counts right?

Loads every tokenizer in ``KNOWN_TOKENIZERS`` (downloading them) and prints two Markdown tables:
the tokens that each probe adds under each tokenizer, and for every pair of tokenizers the number
of probes on which they disagree.  A pair that agreed on every probe could not be told apart from
the bill.

The package carries these counts, so that an audit needs no tokenizer.  Exits with status 1 if one
of them is wrong, a tokenizer fails to load, or a pair is indistinguishable.

    pip install "whichmodel[tokenizers]"
    python benchmarks/tokenizer_matrix.py
"""

from __future__ import annotations

import sys
from itertools import combinations

from whichmodel.fingerprint import KNOWN_COUNTS, KNOWN_TOKENIZERS, PROBES, load_candidates, predict


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    counters, errors = load_candidates(KNOWN_TOKENIZERS)
    for name, error in errors.items():
        print(f"could not load {name}: {error}", file=sys.stderr)
    names = list(counters)
    short = {n: n.split(" ")[0] for n in names}
    counts = {n: predict(counters[n]) for n in names}

    wrong = [n for n in names if counts[n] != KNOWN_COUNTS[n]]
    for name in wrong:
        row = " ".join(str(counts[name][p.name]) for p in PROBES)
        print(f"the built-in counts of {name} are wrong; they should be: {row}", file=sys.stderr)

    def differ(a: str, b: str) -> int:
        return sum(counts[a][p.name] != counts[b][p.name] for p in PROBES)

    print("Tokens each probe adds to the base message:\n")
    print("| probe | " + " | ".join(short[n] for n in names) + " |")
    print("|---|" + "---:|" * len(names))
    for probe in PROBES:
        cells = [str(counts[n][probe.name]) for n in names]
        print(f"| {probe.name} | " + " | ".join(cells) + " |")

    print(f"\nProbes (of {len(PROBES)}) on which two tokenizers disagree:\n")
    print("| | " + " | ".join(short[n] for n in names) + " |")
    print("|---|" + "---:|" * len(names))
    for a in names:
        cells = [str(differ(a, b)) if a != b else "–" for b in names]
        print(f"| {short[a]} | " + " | ".join(cells) + " |")

    if len(names) < 2:
        return 1
    k, a, b = min((differ(a, b), a, b) for a, b in combinations(names, 2))
    print(f"\nClosest pair: {a} and {b}, told apart by {k} of {len(PROBES)} probes.")
    return 1 if errors or wrong or k == 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
