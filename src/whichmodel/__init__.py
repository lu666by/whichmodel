"""whichmodel: is an LLM API serving the model you pay for?

* an exact test whether two endpoints answer alike, live or against a recording,
* a ranking among public models, by the answers and by the bill,
* the tokenizer and hidden prompts, from billed token counts,
* checks of the API format, the bill, prompt caching and long prompts, and a latency profile.

The API formats are OpenAI's Chat Completions and Responses and Anthropic's Messages.
"""

__version__ = "0.3.1"  # first, because the report prints it

from .caching import Caching, try_cache
from .client import APIError, Client, Completion
from .conformance import CheckResult, run_checks
from .context import Context, try_context
from .equality import EqualityResult, Sample, collect, mmd_test, staged_test
from .fingerprint import PROBES, Fingerprint, Match, measure, score
from .known import Identity, identify, library
from .perf import profile
from .questions import Question, ask
from .recording import Recording
from .report import Report

__all__ = [
    "PROBES",
    "APIError",
    "Caching",
    "CheckResult",
    "Client",
    "Completion",
    "Context",
    "EqualityResult",
    "Fingerprint",
    "Identity",
    "Match",
    "Question",
    "Recording",
    "Report",
    "Sample",
    "__version__",
    "ask",
    "collect",
    "identify",
    "library",
    "measure",
    "mmd_test",
    "profile",
    "run_checks",
    "score",
    "staged_test",
    "try_cache",
    "try_context",
]
