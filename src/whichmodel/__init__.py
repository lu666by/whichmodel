"""whichmodel: audit an OpenAI-compatible LLM endpoint.

* tokenizer fingerprinting from billed token counts,
* a model-equality test (MMD with a Hamming kernel, permutation p-values),
* API conformance and honest-billing checks,
* latency and throughput under concurrency.
"""

from .client import Client, Completion
from .conformance import CheckResult, run_checks
from .equality import EqualityResult, Sample, collect, mmd_test
from .fingerprint import PROBES, Fingerprint, Match, measure, score
from .perf import profile
from .report import Report

__version__ = "0.1.0"

__all__ = [
    "PROBES",
    "CheckResult",
    "Client",
    "Completion",
    "EqualityResult",
    "Fingerprint",
    "Match",
    "Report",
    "Sample",
    "__version__",
    "collect",
    "measure",
    "mmd_test",
    "profile",
    "run_checks",
    "score",
]
