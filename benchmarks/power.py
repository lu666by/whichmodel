"""How often the model-equality test rejects, against sample size.

Runs the MMD test many times on synthetic models (``tests/fake_api.py``)
where the truth is known, and prints the fraction of runs that reject at
``alpha``:

* the same model on both sides: the false-positive rate, which must stay
  near ``alpha``;
* a substituted model, a different sampling temperature, and Gaussian noise
  of decreasing size added to the logits, a stand-in for quantization (the
  fake model's logits have a standard deviation of 2).

    python benchmarks/power.py [--trials 100] [--sizes 5 10 20 40]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tests.fake_api import FakeModel, draw
from whichmodel.equality import PROMPTS, mmd_test

SCENARIOS = {
    "same model (false positives)": (FakeModel(seed=0), 1.0),
    "substituted model": (FakeModel(seed=1), 1.0),
    "temperature 0.7": (FakeModel(seed=0), 0.7),
    "temperature 0.9": (FakeModel(seed=0), 0.9),
    "logit noise σ=1.0": (FakeModel(seed=0, perturb=1.0), 1.0),
    "logit noise σ=0.6": (FakeModel(seed=0, perturb=0.6), 1.0),
    "logit noise σ=0.3": (FakeModel(seed=0, perturb=0.3), 1.0),
}


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--trials", type=int, default=100)
    ap.add_argument("--sizes", type=int, nargs="+", default=[5, 10, 20, 40])
    ap.add_argument("--permutations", type=int, default=200)
    ap.add_argument("--alpha", type=float, default=0.05)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]

    reference = FakeModel(seed=0)
    header = ["per prompt (per side)", *SCENARIOS]
    print("| " + " | ".join(header) + " |")
    print("|" + "---:|" * len(header))
    start = time.perf_counter()
    for n in args.sizes:
        cells = [f"{n} ({n * len(PROMPTS)})"]
        for model, temperature in SCENARIOS.values():
            rejected = 0
            for t in range(args.trials):
                audit = draw(model, n, temperature, seed=2 * t + 1)
                ref = draw(reference, n, 1.0, seed=2 * t + 2)
                result = mmd_test(
                    audit, ref, num_permutations=args.permutations, alpha=args.alpha, seed=t
                )
                rejected += result.reject
            cells.append(f"{rejected / args.trials:.2f}")
        print("| " + " | ".join(cells) + " |", flush=True)
    elapsed = time.perf_counter() - start
    print(
        f"\n{args.trials} trials per cell, {args.permutations} permutations, "
        f"alpha = {args.alpha}, {len(PROMPTS)} prompts; {elapsed:.0f} s",
        file=sys.stderr,
    )


if __name__ == "__main__":
    main()
