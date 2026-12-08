# Method notes

How each part of an audit works, what it assumes, and where it can mislead.
The code is short; each section names the file to read alongside.

## 1. Tokenizer fingerprinting from the bill

[`fingerprint.py`](../src/whichmodel/fingerprint.py)

An OpenAI-compatible endpoint renders the chat messages with a template and
reports how many tokens the result has: `usage.prompt_tokens`. For a user
message `c` the rendered prompt is usually `prefix + c + suffix`, where the
prefix holds role headers and perhaps a default system prompt, and the suffix
closes the turn. Neither depends on `c`, and both differ between providers, so
whichmodel never tries to model them. It sends two requests,

```
A = base                     billed: |prefix + base + suffix|
B = base + "\n\n" + probe    billed: |prefix + base + "\n\n" + probe + suffix|
```

and uses only the difference `B − A`. If the tokenizer splits at the
boundaries between the template and the content (the template's tokens are
special tokens, or the pre-tokenizer splits there, which holds for the
templates of all the built-in families), the prefix and suffix contribute the
same tokens to both counts and cancel:

```
B − A = |base + "\n\n" + probe| − |base|
```

which every candidate tokenizer can compute locally. The base message is
billed twice to check that billing is deterministic at all.

**Probes** target strings on which tokenizer families disagree: long digit
runs (split one digit at a time, or in groups of up to three), numbers with
separators, runs of spaces, tabs and newlines, code, JSON, URLs, text in
Chinese, Japanese, Korean, Russian, Arabic and Hindi, emoji with modifiers and
ZWJ sequences, accented Latin, a long repeated character, camelCase
identifiers, math symbols, hex strings and Markdown. A candidate matches when
it predicts every probe exactly; candidates are ranked by exact matches, then
by total absolute error.

The CI job `real tokenizers` ([`benchmarks/tokenizer_matrix.py`](../benchmarks/tokenizer_matrix.py))
loads every built-in candidate and counts the tokens each probe adds:

| probe | o200k | cl100k | Llama 3 | Qwen | DeepSeek-V3 | Gemma 3 | SmolLM2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 50 digits | 17 | 17 | 17 | 50 | 17 | 51 | 51 |
| runs of spaces | 5 | 5 | 5 | 5 | 5 | 6 | 7 |
| Python snippet | 25 | 25 | 25 | 28 | 26 | 32 | 33 |
| URL | 21 | 21 | 21 | 21 | 23 | 27 | 29 |
| Chinese sentence | 21 | 40 | 23 | 18 | 16 | 18 | 58 |
| Korean sentence | 11 | 24 | 11 | 13 | 17 | 11 | 48 |
| Hindi sentence | 11 | 40 | 18 | 38 | 20 | 10 | 49 |
| emoji | 24 | 33 | 31 | 19 | 23 | 15 | 37 |
| camelCase identifiers | 10 | 7 | 7 | 7 | 10 | 8 | 14 |
| hex strings | 33 | 32 | 32 | 44 | 35 | 47 | 49 |

(10 of the 24 probes.) Digits alone split the families in two: Qwen, Gemma
and SmolLM2 tokenize digit by digit, the others in groups of up to three.
Every pair of built-in tokenizers disagrees on at least 9 probes; the closest
pairs are o200k against Llama 3 (9) and Llama 3 against cl100k (10). The first
run of this job also found a pair that agreed on all 24: Phi-4-mini's
tokenizer and o200k, which are the same tokenizer, now listed as one entry.

**What can go wrong.** A provider that trims whitespace from messages, adds
content-dependent text, or bills in rounded units breaks the cancellation;
the report then shows no consistent candidate rather than a wrong one. Two
models that share a tokenizer (sizes of one family, fine-tunes) have the same
fingerprint by construction.

## 2. The model-equality test

[`equality.py`](../src/whichmodel/equality.py)

**Hypotheses.** For prompts `1..K`, let `P_i` be the distribution of the
endpoint's completions of prompt `i` and `Q_i` that of the reference. The null
hypothesis is `P_i = Q_i` for every `i`. Each side contributes `n_i` and `m_i`
completions of prompt `i`, decided in advance (10 each by default).

**Kernel.** Following Gao, Liang and Guestrin (ICLR 2025), completions are
compared within a prompt, position by position, over their first `L`
characters (padding never matches a character):

```
h(x, y) = (1/L) · Σ_{l<L} 1[x_l = y_l]
k((i, x), (j, y)) = 1[i = j] · h(x, y)
```

`h` is an average of indicator kernels, each an inner product of one-hot
vectors, so MMD under it has a plain reading:

```
MMD²_h(P_i, Q_i) = (1/L) · Σ_l ‖p_l − q_l‖²
```

where `p_l` and `q_l` are the distributions of the character at position `l`.
It is zero exactly when the two sides agree on every per-position marginal of
the first `L` characters; differences that live only in the joint structure,
or after character `L`, are invisible to it. In practice a different model
changes the opening of most completions, and the opening shifts every later
position, so the marginals move.

**Statistic.** For each prompt, the unbiased estimate of `MMD²(P_i, Q_i)`:

```
U_i = 1/(n_i(n_i−1)) Σ_{a≠a'} h(x_a, x_a') + 1/(m_i(m_i−1)) Σ_{b≠b'} h(y_b, y_b')
      − 2/(n_i m_i) Σ_{a,b} h(x_a, y_b)
```

and the reported statistic is their mean, `T = (1/K) Σ_i U_i`. Each `U_i` has
expectation exactly `MMD²(P_i, Q_i)`, which is zero under the null.

*Why not one pooled estimate?* Treating all `(prompt, completion)` pairs as
one i.i.d. sample and plugging them into the usual unbiased MMD² is a common
shortcut, but the pairs are not i.i.d. when the number of completions per
prompt is fixed. With `c` completions per prompt on each side, the pooled
estimate's mean under the null is

```
−2(K−1) / (K²(Kc−1)) · Σ_i μ_i,   μ_i = E h(x, x') for two completions of prompt i
```

which is negative: identical models would look "more similar than
identical". The test `test_statistic_is_centred_under_the_null` checks that
`T` averages to zero in an unbalanced design where the pooled estimate does
not. In a balanced design the two statistics happen to give the same
permutation p-value (both are increasing functions of the total within-side
kernel sum, which is all that within-prompt shuffles change), but only `T`
reads as an effect size, and only `T` stays centred when some requests fail
and the design becomes unbalanced.

**p-value.** Under the null, the `n_i + m_i` completions of prompt `i` are
exchangeable, so shuffling the endpoint/reference labels within each prompt
leaves the joint distribution unchanged. With `B` shuffles (1000 by default),

```
p = (1 + #{b : T_b ≥ T}) / (1 + B)
```

is a valid p-value: `P(p ≤ α) ≤ α` for any kernel, any sample size and any
completion distribution. Each prompt's Gram matrix is computed once; the
statistic for a batch of labelings is a few matrix products.

**Power.** [`benchmarks/power.py`](../benchmarks/power.py) estimates how often
the test rejects, on synthetic models where the truth is known. Each prompt
of the fake model ([`tests/fake_api.py`](../tests/fake_api.py)) has its own
distribution over 75 words, with logits drawn from N(0, 2²); a completion is
12 words drawn from it at the given temperature. A substituted model draws
different logits; "logit noise σ" adds N(0, σ²) to each prompt's logits, a
stand-in for the small, systematic distortions of quantization. Results for
25 prompts, α = 0.05, 100 audits per cell:

| completions per prompt (per side) | same model | substituted | T 0.7 vs 1.0 | T 0.9 vs 1.0 | σ = 1.0 | σ = 0.6 | σ = 0.3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5 (125) | 0.06 | 1.00 | 0.78 | 0.10 | 0.66 | 0.22 | 0.07 |
| 10 (250) | 0.05 | 1.00 | 0.99 | 0.12 | 0.98 | 0.57 | 0.13 |
| 20 (500) | 0.09 | 1.00 | 1.00 | 0.25 | 1.00 | 0.89 | 0.33 |
| 40 (1000) | 0.01 | 1.00 | 1.00 | 0.52 | 1.00 | 1.00 | 0.59 |

The same-model column is the false-positive rate; with 100 audits its
standard error is about 0.02, so the values are consistent with α. Real
models differ in richer ways than this toy (and completions are longer), so
treat the table as a guide to how power scales, not as a promise for a given
pair of models.

**Reading a rejection.** The test says the endpoint does not sample like the
reference *under these prompts and sampling settings*. A substituted model,
quantization, an injected system prompt and different defaults (temperature,
`top_p`, a hidden `max_tokens`) are all rejections; the report lists the
prompts that differ most, and flags an endpoint that repeats completions far
more often than the reference (response caching).

## 3. Conformance checks

[`conformance.py`](../src/whichmodel/conformance.py)

| check | requests | FAIL when | WARN or INFO when |
|---|---|---|---|
| `max_tokens` is honoured | 1 | more than 8 completion tokens billed for `max_tokens=8` | `finish_reason` is not `length` |
| usage is reported and adds up | 1 | no usage, non-integers, `prompt + completion ≠ total`, zero tokens for non-empty text, more reasoning tokens than completion tokens, more cached tokens than prompt tokens | `total` counts reasoning tokens that `completion_tokens` leaves out |
| streaming follows the SSE protocol | 1 | no `[DONE]`, invalid JSON, other object types, ids that change, no `role` in the first delta, no `finish_reason`, no content (unless a reasoning model spent the budget thinking) | |
| `stream_options.include_usage` | 1 | | rejected, or no usage chunk |
| streamed and non-streamed outputs agree | 2 | | different text at temperature 0; skipped (INFO) when the endpoint accepts only its default temperature |
| temperature 0 is deterministic | 3 | | different completions (batch-dependent numerics are common); skipped (INFO) as above |
| `seed` makes sampling reproducible | 2 | | `seed` refused or not honoured (INFO) |
| `stop` sequences are honoured | 2 | the output contains the stop sequence | `finish_reason` is not `stop`; `stop` refused (INFO) |
| `n` returns `n` choices | 1 | indices are not `[0, 1]` | `n > 1` unsupported (INFO) |
| errors use the OpenAI format | 3 | | an invalid request does not get `4xx {"error": {...}}` |
| completion tokens are billed honestly | 4 | billed > 1.1 × accounted + 2 per response (see below) | no tokenizer given, or no visible text (INFO) |

Before the checks run, one small request learns which parameters the
endpoint refuses and whether the model reasons (section 5), so the checks
start out informed instead of thirty requests failing at once.  Checks that
need visible text give a reasoning model 1,024 more tokens to think in.

When the endpoint accepts only its default temperature, the stop sequence
can't be taken from a greedy completion, so the check asks to stop at `e`:
an English story without one is very unlikely.

**Billing tolerance.** Re-tokenizing sampled text does not always give back
the tokens the model generated: a model can spell a word with two tokens
where the tokenizer would use one, and an end-of-sequence token is billed but
never shown. So a few tokens per response are expected; a markup applied to
every response is not, and it is what the 10% margin is there to catch.

**Reasoning.** A reasoning model's thinking is billed as completion tokens,
and it is usually not shown. The check accounts for it the way the endpoint
allows:

```
accounted = count(visible text)
          + reasoning_tokens                       if usage.completion_tokens_details reports them
          + count(reasoning text) + 8              else, if the response returns the reasoning
```

(the 8 tokens cover `<think>` tags and the like). A bill that exceeds the
account fails, including when the excess is hidden reasoning that the
endpoint neither reports nor returns: from the outside it can't be told
apart from a markup, and the customer can't check it either. Reported
reasoning tokens are taken on trust.

## 4. Latency

[`perf.py`](../src/whichmodel/perf.py)

At each concurrency level, `max(2 × level, 4)` streamed requests run with at
most `level` in flight.

* **TTFT**: time from sending the request to the first chunk with content.
* **Inter-chunk latency**: the gaps between consecutive content chunks.
* **Per-request speed**: `(tokens − 1) / (latency − TTFT)`, the decoding rate
  after the first token. Reasoning happens before the first visible token,
  so for a reasoning model only the answer's tokens count here; TTFT includes
  the thinking.
* **Aggregate throughput**: completion tokens of the level divided by its
  wall time.
* **Characters per chunk**: one token is three to four characters of English;
  chunks that carry far more come from buffering or speculative decoding.

All times are measured on the client and include the network.

## 5. Endpoint quirks

[`client.py`](../src/whichmodel/client.py)

Real endpoints refuse some standard parameters. When a request comes back
400 or 422, the client looks for the parameter the error names:

| shape | example |
|---|---|
| OpenAI's `param` field, and "Unsupported parameter: 'x'" / "Unsupported value: 'x'" | `max_tokens` and `temperature ≠ 1` on o-series and GPT-5 models |
| pydantic `extra_forbidden` details with `loc: ["body", "x"]` | Mistral and other FastAPI servers, HTTP 422 |
| a parameter quoted next to "not allowed", "unknown", "not supported", ... | Azure AI model inference ("Extra parameters ['seed'] are not allowed"), Gemini (`Unknown name "seed"`, with the error object wrapped in a list) |

Then it changes only what is safe to change:

* `max_tokens` is sent as `max_completion_tokens`, but only when the error
  says so: an error about the *value* of `max_tokens` must not lift the limit.
* `temperature`, `top_p`, `seed`, `stream_options`, the penalties, `logprobs`
  and `user` are no longer sent.
* Anything else (`stop`, `n`, `stream`, tools, ...) is what the checks test,
  so the error stands and the check reports it.

Each change is learned once, applied to every later request, and listed in
the report. A request is retried after an error only when what was learned
changes it, so the loop ends after at most one retry per parameter. The
equality test refuses to run when the endpoint ignores `--temperature`
(other than 1): samples drawn at different temperatures differ for reasons
that have nothing to do with the model.

429 and 5xx responses are retried after the `retry-after-ms` or `Retry-After`
header (seconds or an HTTP date, capped at 60 s), or an exponential backoff;
connection errors are retried the same way. Some gateways report a failure
as `{"error": {...}}` inside a 200 response or as an event in the middle of a
stream; both are raised as errors, with the error's `code` as the status
when it is one, so a mid-stream 502 is retried too.

Reasoning text is read from `reasoning_content` (DeepSeek, vLLM, SGLang),
`reasoning` (OpenRouter, Groq, Ollama) or `thinking`, in messages and in
stream deltas; reasoning tokens from
`usage.completion_tokens_details.reasoning_tokens`.
