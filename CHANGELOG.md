# Changelog

## 0.2.0

Real endpoints, reasoning models included.

### Added

* The client adapts to parameters an endpoint refuses, once and in the open:
  `max_tokens` is sent as `max_completion_tokens` when the error asks for it
  (OpenAI o-series and GPT-5), and `temperature`, `top_p`, `seed`,
  `stream_options`, the penalties, `logprobs` and `user` stop being sent
  when refused. It reads OpenAI's `param` field and messages, pydantic
  `extra_forbidden` 422s (Mistral), Azure's "Extra parameters" and Gemini's
  list-wrapped errors. Every change is listed under "Endpoint quirks" in the
  report and as `adaptations` in the JSON.
* Reasoning: `Completion.reasoning_tokens` (from
  `usage.completion_tokens_details`) and `Completion.reasoning` (from
  `reasoning_content`, `reasoning` or `thinking`, streamed or not).
* The report's header totals the prompt, completion and reasoning tokens
  the audit used (`tokens_used` in the JSON).
* `--reference-local` takes a Hugging Face repo id as well as a directory.

### Changed

* The billing check accounts for reported reasoning tokens, or counts the
  returned reasoning text, and still fails on billed tokens that nothing in
  the response explains.
* Checks that need visible text give a reasoning model 1,024 more tokens.
  Checks that need greedy decoding are skipped (INFO) when the endpoint
  accepts only its default temperature; the stop-sequence check then stops
  at `e`. A refused `seed` or `stop` is INFO, not ERROR.
* The usage check also fails on more reasoning tokens than completion tokens
  or more cached tokens than prompt tokens, and warns when `total_tokens`
  counts reasoning that `completion_tokens` leaves out.
* One request before the conformance checks learns the endpoint's quirks, so
  the checks don't all fail at once first.
* The equality test compares reasoning models from the start of their
  reasoning, and refuses to run when the endpoint ignores `--temperature`.
* Per-request speed in the latency profile counts only the visible answer.

### Fixed

* 429 and 5xx retries wait for `retry-after-ms` / `Retry-After` (at most
  60 s) instead of a fixed backoff; connection errors are retried too.
* An error object inside a 200 response or in the middle of a stream is
  raised as an error instead of being read as an empty completion.

## 0.1.0

First release.

* `whichmodel audit`: tokenizer fingerprint, model-equality test, API
  conformance and billing checks, latency profile; Markdown and JSON reports;
  `--strict` exit status for CI.
* Tokenizer fingerprinting by differential `prompt_tokens`, 24 probes, seven
  built-in tokenizer families and any `hf:`, `tiktoken:` or `file:` candidate.
* Model equality: MMD with a Hamming kernel, the mean of per-prompt unbiased
  estimates, exact within-prompt permutation p-values; reference from another
  endpoint or from local weights through nanoserve; custom prompts.
* Eleven conformance checks, each tested against a fake server with that fault.
* Benchmarks: detection rate against sample size on synthetic models, and how
  the probes separate the built-in tokenizers.
