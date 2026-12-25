# Changelog

## 0.3.1

### Fixed: wrong conclusions from the long prompt

The check hides ten codes in a long text and asks for all of them. Three things misled it:

* **A model that overlooks the same codes twice** was reported as a prompt that is cut on the way. A
  third text now asks by name for one of these codes, and for the nearest one that was never missing.
  If the model knows the missing one, the report says that the prompt arrives and that the model
  overlooks this part of it.
* **Two lists that each miss what the other has**, one half of the codes and then the other half,
  passed as a prompt that arrives whole. That is a warning now.
* **An answer that ends at the token limit**, as a reasoning model's can, was read as if the codes
  after that point were missing. The question is now repeated with room for 4,096 tokens, unless the
  answer is already longer than a list of all codes and would only go on. If the answers to two long
  texts don't end, the report says just that.

If the model doesn't know the missing code when asked by name, that is a problem as before, but the
report names both possible causes, that the prompt is cut on the way or that it is more than the model
can take in, and says how to find out which it is. Only a bill that lacks the missing part counts as a
proof.

### Changed

* `--dry-run` says how often the long prompt can be sent.
* With `--json`, `context` has a new field, `unclear`: the endpoint can be the reason, and so can the
  model. In `found`, a code that the third text did not ask for is `null`.
* The README says what the limit of 1% false alarms applies to, the same model served in the same way,
  and how often other hosts of the same model were called different. It lists the price of each
  command.

## 0.3.0

An audit no longer needs a key for the real model, speaks the formats that Claude Code and Codex
use, and begins with a verdict.

### Added

* **Public models.** Without a reference, an endpoint is compared with 167 public models, Claude, GPT,
  Gemini, Grok, Qwen, DeepSeek and others: which one answers like this, and whose tokenizer counts
  the prompts. The package carries what they answered in July 2026 (data by Tomáš Bruckner, CC BY
  4.0). `whichmodel known` lists them.
* **Recordings.** `whichmodel record` keeps the real model's answers in a small file without keys, and
  `audit --reference FILE` compares with it. One person with an official key is enough for
  everybody else.
* **`whichmodel compare`**: are the names that an endpoint sells really different models? It needs
  neither a reference nor the library.
* **Claude and Codex formats.** `--api anthropic` (Messages) and `--api responses`, for endpoint and
  reference, each with its own checks: events of a stream, `count_tokens` against the bill, signatures
  of thinking blocks.
* **Hidden prompts.** Tokens that every request is billed on top of the usual count, compared with the
  reference or with the model's own hosts; this works for closed tokenizers too.
* **Prompt caching.** Are repeated prompts read from the cache, written again and again, or billed in
  full?
* **Long prompts.** Does a prompt of 32,000 words (`--context`) reach the model as a whole, or is it
  cut on the way?
* **Tools.** Does a tool call arrive, whole and in a stream, and does the model get the tool's result?
* **Reports for people.** The verdict in one sentence, then the findings, then the evidence: the
  questions on which the two sides differ most and what each side said, and what chance would do.
  `--html FILE` writes it as a web page that loads nothing, a terminal gets a summary, and the JSON
  has the verdict and the findings too.
* **Reports in Chinese**: `--lang zh`, or `WHICHMODEL_LANG=zh` in the environment.
* **`whichmodel demo`**: an audit of a made-up relay without a key, an endpoint or the network.
* `--dry-run` shows how many requests and tokens an audit would need, `--param` adds a field to every
  request (`--param reasoning_effort=low`), `--seed` asks the same questions again.
* Completion tokens are checked with the endpoint's own counting, so no tokenizer is needed for it.
* `--retries`, `--num-permutations` and `--version`; type information for users of the package.

### Changed

* **The equality test needs a quarter of the requests.** It asks 20 short questions with no right
  answer, drawn anew for every audit, instead of 25 fixed prompts, and stops after 60, 120 or 200
  answers as soon as the difference is clear. The similarity of two answers is the share of equal
  characters out of the longer one's, up to 200 of them instead of 50, the default `--alpha` is 0.01,
  and only the visible answer counts, not the reasoning. `benchmarks/real_models.py` measures it on
  published answers of real models.
* `--prompts` sends your texts as they are. 0.2.0 wrote "Continue this text:" in front of them.
* The tokenizer section needs no download: the counts of the built-in tokenizers are part of the
  package, and CI checks them against the real ones. Other tokenizers need
  `pip install "whichmodel[tokenizers]"`.
* Exit status 1 means that a part of the audit could not be completed, and 2, with `--strict`, that
  it found a problem. A check that ended in an error and a claimed tokenizer that can't be loaded
  count as problems; before, `--strict` passed them.
* A key of OpenAI's or Anthropic's own API is no longer sent to other endpoints unless
  `--api-key-env` names it. Endpoints get audited because they are not trusted.
* An audit does all sections by default, and `--skip` leaves some out.
* `--candidate` without `NAME=` is an error.

### Fixed: honest endpoints reported as dishonest

* `--temperature 0` against an endpoint that refuses 0: its answers came from the default temperature
  and were called DIFFERENT. The test now refuses to run, as it did for endpoints that accept no
  temperature.
* Hidden reasoning that uses up the token limit on one side only: empty answers against real ones are
  always different. The limit is now found out with a trial question and raised if it proves too small.
* Azure's first stream event, which has no choices and an empty id, failed the streaming check.

### Fixed: audits that ended in a traceback

* `tokenizers` 1.0 (December 2026) has a new interface. With a new installation of 0.2.0, every audit
  that includes the tokenizer section, as it does by default, ends in an `AttributeError`. Both
  versions work now.
* A section that cannot be completed is listed with the reason, and the others go on. One small
  request comes first, so a wrong key, address or model name costs one request and gets a message
  that says what to check.
* The test tolerates failed requests (a content filter, say) up to 20%, as the method notes always
  claimed, and a probe that fails is left out of the fingerprint.
* An audit that gave up because too many requests failed could hang for good: with anyio before 4.14, a
  cancelled request can wait for a lock that nobody holds.
* GPT-5 refuses token limits that its reasoning can't finish within, so it could not be fingerprinted
  at all and failed most checks. Probes and checks now leave room to think where it is needed.
* Mistral's reasoning models return `content` as a list of chunks.
* Read timeouts, 408 and 409 are retried like dropped connections, and `x-should-retry` is followed. A
  web page with status 200, an error given as a plain string, and a parameter's new name far into a
  long message are understood.
* A key with a space or a line break around it, as copying leaves it, ended in a traceback that quoted
  the whole key. It works now, and a key that an endpoint repeats in an error message is cut out of it.
* Token counts that are not numbers, in the usage of a response.
* Mistakes on the command line are found before the first request is paid for: an `--alpha` below the
  smallest possible p-value (it could never reject, so `--strict` always passed), zero concurrency (it
  hung), a missing prompts file, an unset key variable.
* On Windows, printing the report to a file or pipe failed at the first icon.
* An endpoint on this machine is reached directly even if `HTTP_PROXY` is set.

### Fixed: measurements

* A `--levels` above `--concurrency` was measured at `--concurrency`, and above 20 requests in flight
  most connections were opened anew each time.
* The latency table says why requests failed and how many were sent twice.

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
