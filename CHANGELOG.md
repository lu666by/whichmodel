# Changelog

## 0.1.0

First release.

* `whichmodel audit`: tokenizer fingerprint, model-equality test, API
  conformance and billing checks, latency profile; Markdown and JSON reports;
  `--strict` exit status for CI.
* Tokenizer fingerprinting by differential `prompt_tokens`, 24 probes, eight
  built-in tokenizer families and any `hf:`, `tiktoken:` or `file:` candidate.
* Model equality: MMD with a Hamming kernel, the mean of per-prompt unbiased
  estimates, exact within-prompt permutation p-values; reference from another
  endpoint or from local weights through nanoserve; custom prompts.
* Eleven conformance checks, each tested against a fake server with that fault.
* Benchmarks: detection rate against sample size on synthetic models, and how
  the probes separate the built-in tokenizers.
