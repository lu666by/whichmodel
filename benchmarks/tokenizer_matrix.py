"""How well the probes tell the built-in candidate tokenizers apart.

Loads every tokenizer in ``KNOWN_TOKENIZERS`` (downloading them) and prints
two Markdown tables: the tokens each probe adds under each tokenizer, and
for every pair of tokenizers, the number of probes on which they disagree.
A pair that agreed on every probe could not be told apart from the bill.
Exits with status 1 if a tokenizer fails to load or a pair is indistinguishable.

    python benchmarks/tokenizer_matrix.py
"""

from __future__ import annotations

import sys
from itertools import combinations

from whichmodel.fingerprint import KNOWN_TOKENIZERS, PROBES, delta, load_candidates


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    counters, errors = load_candidates(KNOWN_TOKENIZERS)
    for name, error in errors.items():
        print(f"could not load {name}: {error}", file=sys.stderr)
    names = list(counters)
    short = {n: n.split(" ")[0] for n in names}
    deltas = {n: [delta(counters[n], p) for p in PROBES] for n in names}

    def differ(a: str, b: str) -> int:
        return sum(x != y for x, y in zip(deltas[a], deltas[b], strict=True))

    print("Tokens each probe adds to the base message:\n")
    print("| probe | " + " | ".join(short[n] for n in names) + " |")
    print("|---|" + "---:|" * len(names))
    for i, probe in enumerate(PROBES):
        print(f"| {probe.name} | " + " | ".join(str(deltas[n][i]) for n in names) + " |")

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
    return 1 if errors or k == 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
