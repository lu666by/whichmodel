# whichmodel

[![CI](https://github.com/lu666by/whichmodel/actions/workflows/ci.yml/badge.svg)](https://github.com/lu666by/whichmodel/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/whichmodel)](https://pypi.org/project/whichmodel/)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**English** | [简体中文](README.zh-CN.md)

**Is that API serving the model it claims, and billing you for the tokens it
actually generated?** whichmodel audits any OpenAI-compatible endpoint (a
reseller, a gateway, a self-hosted server) and answers with evidence: a
tokenizer fingerprint read off the bill, a statistical test of whether the
endpoint samples like the real model, protocol and billing checks, and a
latency profile.

```bash
pip install whichmodel

export OPENAI_API_KEY=sk-...   # key for the endpoint under audit
export REFERENCE_KEY=sk-...    # key for a source you trust
whichmodel audit --base-url https://api.example.com/v1 --model gpt-4o-mini \
    --claimed-tokenizer o200k \
    --reference-url https://api.openai.com/v1 --reference-api-key-env REFERENCE_KEY \
    --out report.md --strict
```

## What it checks

| question | how | requests |
|---|---|---:|
| Which tokenizer is really behind the endpoint? | Bill 24 probe strings and compare the billed `prompt_tokens` with what each candidate tokenizer predicts. | 26 |
| Does it sample like the claimed model? | A kernel two-sample test (MMD) against completions from a trusted reference, with an exact permutation p-value. | 2 × 250 |
| Does it follow the API contract? | 10 targeted checks: `max_tokens`, usage arithmetic, SSE framing, `stream_options`, `stop`, `n`, `seed`, determinism, error format. | 18 |
| Does it bill honestly? | Re-count the completion text with the claimed model's tokenizer, plus the reasoning the endpoint reports or returns. | 4 |
| How does it hold up under load? | Time to first token, gaps between streamed chunks and throughput at increasing concurrency. | 44 |

Run any subset with `--only` / `--skip`. With `--strict` the exit status is 2
when a check fails, the equality test rejects, or the bill contradicts the
claimed tokenizer, so an audit can gate a CI job or a purchasing decision.

## Why

Many applications reach their models through relays, aggregators and
"OpenAI-compatible" resellers, and a self-hosted endpoint serves whatever
checkpoint and quantization someone picked. A cheaper model behind an
expensive name, a quantized checkpoint, an injected system prompt or an
inflated bill are invisible in any single response, but they leave
statistical traces across many. When Gao, Liang and Guestrin audited 31
commercial endpoints serving Llama models in 2024, 11 of them sampled from a
different distribution than Meta's reference weights. whichmodel turns that
kind of audit into one command.

## How it works

The [method notes](docs/method.md) have the details and the derivations.

### 1. A tokenizer fingerprint, read off the bill

Every response reports `usage.prompt_tokens`: the provider counted your prompt
with the tokenizer of the model it actually ran. Tokenizers disagree on many
strings (how digits are grouped, how runs of spaces merge, how CJK text and
emoji split), so a few probe strings pin the tokenizer family down.

The chat template adds tokens of its own, which differ between providers. So
each probe is measured **differentially**:

```
added(probe) = billed(base + "\n\n" + probe) − billed(base)
```

The template's overhead is the same in both requests and cancels; what is left
is exactly the number of tokens the probe added, which every candidate
tokenizer predicts for the same two strings. One request per probe, with
`max_tokens=1`. Seven families are built in (OpenAI o200k and cl100k, Llama 3,
Qwen, DeepSeek-V3, Gemma 3, SmolLM2), and `--candidate NAME=hf:org/repo` adds
any tokenizer on the Hugging Face Hub. Every pair of built-in tokenizers
disagrees on at least 9 of the 24 probes; the one pair that agreed on all of
them, o200k and Phi-4-mini's tokenizer, is one tokenizer under two names.

### 2. A model-equality test

"Is this endpoint serving model X?" becomes a two-sample test. whichmodel
samples completions of the same prompts from the endpoint and from a trusted
source of X (the official API, or the weights run locally with
[nanoserve](https://github.com/lu666by/nanoserve) via `--reference-local`,
a directory or a Hugging Face repo id), and compares them with the maximum mean discrepancy (MMD) under the Hamming
kernel of Gao et al. (ICLR 2025):

```
k((i, x), (j, y)) = 1[i = j] · (1/L) · Σ_l 1[x_l = y_l]     (first L = 50 characters)
```

Completions are compared only within a prompt, character by character; no
tokenizer is needed. The statistic is the average over prompts of the
unbiased MMD² between the two sides, and its p-value comes from shuffling the
endpoint/reference labels within each prompt, which is exact under the null
hypothesis.

Reasoning models are compared where they start sampling: their reasoning
comes first, whether the endpoint returns it in a separate field or inline
after `<think>`. That is what lets you check a reseller's "full DeepSeek-R1"
against the real weights. If the endpoint refuses the requested
`--temperature`, the test stops instead of comparing samples drawn at
different temperatures.

How many samples are enough? [`benchmarks/power.py`](benchmarks/power.py)
answers on synthetic models where the truth is known: the fraction of 100
audits that reject at α = 0.05, with 25 prompts.

| completions per prompt (per side) | same model | substituted model | temperature 0.7 vs 1.0 | temperature 0.9 vs 1.0 | logit noise σ = 1.0 | σ = 0.6 | σ = 0.3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5 (125) | 0.06 | 1.00 | 0.78 | 0.10 | 0.66 | 0.22 | 0.07 |
| **10 (250), the default** | 0.05 | 1.00 | 0.99 | 0.12 | 0.98 | 0.57 | 0.13 |
| 20 (500) | 0.09 | 1.00 | 1.00 | 0.25 | 1.00 | 0.89 | 0.33 |
| 40 (1000) | 0.01 | 1.00 | 1.00 | 0.52 | 1.00 | 1.00 | 0.59 |

The first column is the false-positive rate, which stays at α. A different
model is caught with the fewest samples; subtle distortions (Gaussian noise on
logits of standard deviation 2, a stand-in for quantization) need more.

### 3. Conformance and billing checks

Each check sends a few small requests and returns PASS, WARN, FAIL or INFO
with the evidence it saw: `max_tokens` exceeded, `prompt + completion ≠ total`,
a stream without `[DONE]` or without a first `role` delta, `stop` sequences
leaking into the output, `n` ignored, errors that are not `4xx {"error": …}`,
non-deterministic greedy decoding, an ignored `seed`, and completion tokens
billed beyond what the claimed tokenizer counts in the text (more than 10%
plus two tokens per response).

### 4. Latency under concurrency

Streams completions at several concurrency levels and reports TTFT, the gaps
between streamed chunks, per-request and aggregate throughput, and characters
per chunk. Chunks that regularly carry several tokens point at server-side
buffering or speculative decoding; TTFT that grows with concurrency while
per-request speed stays flat points at queueing rather than batching.

## Real endpoints, reasoning models included

Endpoints differ from the OpenAI reference in ways that are not fraud, and an
audit that calls them fraud is useless. whichmodel copes with the
differences and says so in the report:

* **Refused parameters are adapted once, in the open.** OpenAI's reasoning
  models (o-series, GPT-5) answer `max_tokens` and any temperature but 1 with
  HTTP 400, Mistral answers unknown fields with a pydantic 422, and Azure and
  Gemini word it differently again. whichmodel reads the error, sends
  `max_completion_tokens` instead or stops sending the parameter, and lists
  each change under *Endpoint quirks*. A check that depends on a dropped
  parameter says it was skipped ("the endpoint accepts only its default
  temperature") instead of failing. Parameters that are themselves under
  test, such as `stop` and `n`, are never dropped: their rejection is the
  finding.
* **Reasoning is accounted for, not mistaken for overbilling.** Reasoning
  tokens are billed as completion tokens but rarely shown. The billing check
  adds `completion_tokens_details.reasoning_tokens` when the endpoint reports
  them, or counts the reasoning text when it returns it (`reasoning_content`,
  `reasoning`), and checks that need visible text give reasoning models 1,024
  more tokens to think in. A bill that nothing in the response explains
  still fails.
* **Rate limits and flaky networks don't end the audit.** 429 and 5xx
  responses wait as long as `Retry-After` or `retry-after-ms` asks (at most
  60 s), dropped connections are retried, and an error that a gateway sends
  inside a 200 response or in the middle of a stream is treated as one.
* **You see what the audit cost.** The report's header totals the prompt,
  completion and reasoning tokens of every response.

The test server reproduces each of these behaviours with the provider's own
error text, so all of them are tested; CI has no keys for paid APIs, so none
has been exercised against them from there. [Method notes, section
5](docs/method.md#5-endpoint-quirks) has the rules.

## A real audit

Every [CI run](https://github.com/lu666by/whichmodel/actions/workflows/ci.yml)
starts two [nanoserve](https://github.com/lu666by/nanoserve) servers on a CPU
runner that both answer to `SmolLM2-135M-Instruct`: one really serves it, the
other serves SmolLM2-360M-Instruct under that name. whichmodel audits both
against the honest one. From one run (full reports in each run's summary):

| | honest endpoint | 360M behind the 135M name |
|---|---|---|
| tokenizer fingerprint | SmolLM2, 24/24 probes | SmolLM2, 24/24 probes |
| equality test, 250 vs 250 completions | MMD² = 0.018, p = 0.027: not rejected at α = 0.01 | MMD² = 0.037, p = 0.001: **DIFFERENT** |
| conformance and billing | 11/11 pass | not run |
| `--strict` exit status | 0 | 2 |

The two models share a tokenizer, so the bill cannot tell them apart; their
completions can. p = 0.001 is the smallest p-value 1,000 permutations can
give. The job tests the honest endpoint at α = 0.01 so that chance alone fails
CI at most 1% of the time.

The honest endpoint's latency profile shows continuous batching from the
outside: from 1 to 16 concurrent requests, each request slows down while the
aggregate throughput grows sixfold.

| concurrency | TTFT p50 | inter-chunk p50 | tok/s per request | aggregate tok/s |
|---:|---:|---:|---:|---:|
| 1 | 79 ms | 43 ms | 23.3 | 23.0 |
| 4 | 217 ms | 74 ms | 13.5 | 52.0 |
| 16 | 535 ms | 104 ms | 9.5 | 143.3 |

## Limitations

* **The fingerprint names a tokenizer family, not a model.** Qwen2.5-7B and
  Qwen2.5-72B share a tokenizer, as do all SmolLM2 sizes. The equality test is
  what separates models of one family.
* **"Different" says that, not why.** Another model, a quantized one, an
  injected system prompt and other default sampling settings all change the
  distribution. The per-prompt breakdown, the repeated-completion note and
  the other sections help narrow it down.
* **"No evidence of a difference" is not proof of equality.** Small
  distortions need more samples (see the table); raise `--samples-per-prompt`
  for a stricter audit.
* **A provider that recognises an audit can route it to the real model.** The
  built-in prompts are public: pass your own with `--prompts`, and spread
  audits over time. Cai et al. (2025) discuss such attacks and argue that only
  hardware attestation closes them fully.
* **Hidden reasoning is taken on trust.** Reasoning tokens that an endpoint
  reports are counted as reported; only the visible text and returned
  reasoning are re-counted.

## Development

```bash
pip install -e ".[dev]"
pytest
```

The tests run against a fake OpenAI server ([`tests/fake_api.py`](tests/fake_api.py))
whose flags switch on specific faults (a substituted model, noisy logits,
ignored `max_tokens`, a stream without `[DONE]`, overbilling, ...) and
specific providers (a reasoning model with OpenAI's parameter errors,
Mistral's 422s, rate limits), so every check is tested both ways. CI runs them on Linux, Windows and macOS, loads
every built-in tokenizer, and audits nanoserve as above.

## References

* I. Gao, P. Liang, C. Guestrin. [Model Equality Testing: Which Model Is This
  API Serving?](https://arxiv.org/abs/2410.20247) ICLR 2025.
* W. Cai, T. Shi, X. Zhao, D. Song. [Are You Getting What You Pay For?
  Auditing Model Substitution in LLM APIs](https://arxiv.org/abs/2504.04715).
  2025.
* A. Gretton, K. Borgwardt, M. Rasch, B. Schölkopf, A. Smola. A Kernel
  Two-Sample Test. JMLR 13, 2012.

## License

MIT
