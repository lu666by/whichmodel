<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/lu666by/whichmodel/main/docs/assets/banner-dark.png">
    <img src="https://raw.githubusercontent.com/lu666by/whichmodel/main/docs/assets/banner-light.png" width="846" alt="whichmodel: is that API really serving the model you pay for?">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/lu666by/whichmodel/actions/workflows/ci.yml"><img src="https://github.com/lu666by/whichmodel/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://pypi.org/project/whichmodel/"><img src="https://img.shields.io/pypi/v/whichmodel" alt="PyPI"></a>
  <a href="https://pypi.org/project/whichmodel/"><img src="https://img.shields.io/badge/python-3.10%E2%80%933.13-blue" alt="Python 3.10 to 3.13"></a>
  <a href="https://github.com/lu666by/whichmodel/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="License: MIT"></a>
</p>

<p align="center"><b>English</b> · <a href="https://github.com/lu666by/whichmodel/blob/main/README.zh-CN.md">简体中文</a></p>

A reseller offers the model you want at a fraction of the price. No single answer tells you whether it
is that model. A few hundred short ones do.

**whichmodel asks for them, gives you the verdict in one sentence, and shows the evidence.** It finds a
cheaper model behind an expensive name, hidden prompts on your bill, a cache that never works and long
prompts that are cut on the way. It runs on your own computer: your key goes to the endpoint you are
testing, and nowhere else.

```bash
# see it work without a key or an endpoint
uvx whichmodel demo
```

You can also [**read a sample report in your browser**](https://lu666by.github.io/whichmodel/), with nothing to install.

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/lu666by/whichmodel/main/docs/assets/report-dark.png">
    <img src="https://raw.githubusercontent.com/lu666by/whichmodel/main/docs/assets/report-light.png" width="846" alt="The report of an audit. Verdict: DIFFERENT, it answers like claude-haiku-4.5, not like claude-opus-4.8. Below it, one line each: the prompts are counted with another model's tokenizer, every request is billed 412 hidden tokens, the model does not see the first 70% of a long prompt, repeated prompts cost the full price, 13 of 13 API checks passed.">
  </picture>
  <br>
  <sub>The demo. The relay is made up: it sells Claude Opus 4.8 and answers with what Claude Haiku 4.5 answered in public data.<br>
  <code>whichmodel demo --html report.html</code> makes this page on your computer.</sub>
</p>

## Test an endpoint

```bash
export RELAY_KEY=sk-...
uvx whichmodel audit --base-url https://relay.example/v1 --model claude-opus-4-8 \
    --api-key-env RELAY_KEY --html report.html
```

`uvx` comes with [uv](https://docs.astral.sh/uv/); `pip install whichmodel` works as well. In PowerShell,
write the first line as `$env:RELAY_KEY = "sk-..."`, and every command on one line, without the `\`.
Reports are in English, or in Chinese with `--lang zh`.

You need no key for the real model if it is one of the 167 public models that whichmodel knows by their
answers of July 2026: Claude, GPT, Gemini, Grok, Qwen, DeepSeek and others (`whichmodel known` lists
them). For a newer model, and for a firmer verdict on any, compare with the real one:

| if you have | add |
|---|---|
| a key for the official API | `--reference-url https://api.anthropic.com/v1 --reference-api anthropic` |
| a file from someone who has one | `--reference opus.json` |
| the weights of an open model | `--reference-local Qwen/Qwen2.5-0.5B-Instruct` |

Someone with an official key makes such a file once, and everybody else can use it. It holds answers, no
keys:

```bash
whichmodel record --base-url https://api.anthropic.com/v1 --api anthropic \
    --model claude-opus-5-6 --out opus.json
```

And if one endpoint sells several names, ask whether they are different models at all. This needs no
reference of any kind:

```bash
whichmodel compare --base-url https://relay.example/v1 --api-key-env RELAY_KEY \
    --models gpt-5.5 gpt-5.4 gpt-5.4-mini
```

`--api anthropic` and `--api responses` speak the formats of Claude Code and Codex. `--dry-run` shows
what an audit would send. With `--strict`, the exit status is 2 if there is a problem, so an audit can
watch the relay that your team depends on.

## What it finds out

| question | how |
|---|---|
| **Is it that model?** | Questions without a right answer, like "name a random animal", have favourite answers that differ from model to model. An exact statistical test compares the endpoint's answers with the real model's. |
| **Who counts the tokens?** | Every family of models cuts text into tokens in its own way. 24 odd pieces of text and the bill for each of them show whose tokenizer is at work, that of closed models included. |
| **Is there a hidden prompt?** | Tokens that every request is billed on top of what the real model's hosts bill. |
| **Does a long prompt arrive whole?** | Ten codes hidden in 32,000 words. If the same part is missing twice, the model is asked for a code from there by name. If it doesn't know that one either, the prompt is cut on the way, or is more than the model can take in. |
| **Does the cache save you money?** | A long prompt four times over: is it read from the cache, written again each time, or billed in full? |
| **Do tools work?** | A tool call, whole and in a stream, and an answer to the tool's result. |
| **Is the bill for the answers right?** | The endpoint counts its own answers again when they are sent back as a prompt. |
| **Does it keep to the API?** | Up to 13 checks: token limits, usage, streams, stop sequences, errors, `count_tokens`, signatures of Claude's thinking. |
| **How fast is it?** | First token and tokens per second with 1, 4 and 16 requests at a time. |

## How sure can you be?

If both sides are the same model, served in the same way, whichmodel calls them different in at most 1% of
audits (`--alpha`). That is not an estimate: the p-value comes from shuffling the answers between the two
sides, which is exact whatever the model. Another host can serve the same model differently, quantised for
example, and then its answers may really differ: compared with the public models, 8.5% of audits called
the claimed model different at one of its other hosts.

How often it catches another model was measured on
[published answers](https://doi.org/10.5281/zenodo.21278557) of 136 real ones, every pair of them:

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/lu666by/whichmodel/main/docs/assets/distance-dark.png">
    <img src="https://raw.githubusercontent.com/lu666by/whichmodel/main/docs/assets/distance-light.png" width="846" alt="Two histograms of the distance between the answers and the real model's. For the real model, 99.6% of audits are below 0.06. For another model, 92% are 0.2 or more.">
  </picture>
</p>

| the endpoint serves | found after 60 requests | 120 | 200 |
|---|---:|---:|---:|
| another vendor's model | 98.0% | 99.9% | 99.99% |
| another model of the same vendor | 92.9% | 97.2% | 97.5% |
| another model for half of the requests | 60.7% | 84.2% | 93.8% |
| **the real model: a false alarm** | 0.1% | 0.5% | 0.8% |

These are audits against a recording of the real model. What they miss is mostly two versions or two
names of one model, such as `gpt-4o` and `gpt-4o-2024-08-06`. Without any reference, against the 167 public
models, 60 requests find 97.0% of the swaps for another vendor's model and 91.7% of those for
another model of the same vendor. The [method notes](https://github.com/lu666by/whichmodel/blob/main/docs/method.md)
have all numbers, and [`benchmarks/`](https://github.com/lu666by/whichmodel/tree/main/benchmarks) the
scripts that made them.

## A real audit

The relay of the demo is made up. This one was real: SmolLM2-135M and SmolLM2-360M, two small open models
on a laptop, both served by [nanoserve](https://github.com/lu666by/nanoserve) under the name of the smaller
one. They share a tokenizer, so their bills are the same, and only the answers can tell them apart.

| behind the name | tokenizer | asked side by side with the real one | against a recording of it |
|---|---|---|---|
| the real model | 24 of 24 | NO DIFFERENCE FOUND, p = 0.47 | NO DIFFERENCE FOUND, p = 1 |
| the larger one | 24 of 24 | **DIFFERENT**, p = 0.0001 | **DIFFERENT**, p = 0.0007 |

It is a hard case: models of this size hardly ever give the same answer twice. 200 answers reveal the
swap in 65 or in 99 of 100 audits, depending on the questions, and 400 in 99. The report says when that is
so, and what to do about it (`--samples-per-prompt 20`). CI repeats the two live audits with every change.

## How it compares

There are other good tools for this. What each of them says about itself, in December 2026:

| | decides by | requests for that | models that come with it |
|---|---|---:|---|
| **whichmodel** | an exact test against the claimed model: at most 1% false alarms | 60 to 200 | 167, of July 2026 |
| [relaycheck](https://github.com/YanYunCY/relaycheck) | a permutation test against a recording: 0.05% false alarms measured | about 590 | 5 recent GPT models |
| [dubias](https://github.com/Ikaleio/dubias) | a ranking within its library, with a confidence | 3 long ones | 89, Claude Opus 5.6 and GPT-6.3 Astra among them |
| [ModelTrace](https://github.com/xqy2006/ModelTrace) | a ranking within its library, or no answer | 3 long ones | 23 recent Claude and GPT models |
| [AI-Infra-Guard](https://github.com/Tencent/AI-Infra-Guard)'s API checker | a ranking within its library, and a risk score | 50 to 500 | 29, and the same 167 |

For a quick guess which recent model answers, dubias and ModelTrace need no more than three requests.
relaycheck is the closest relative: it also looks for hidden prompts, cut contexts, a missing cache and
broken tools. AI-Infra-Guard is a security platform and looks for rewritten answers too.

whichmodel is for when you have to rely on the answer, or show it to somebody: a stated and tested rate of
false alarms, questions that are new for every comparison, the bills of closed models told apart without a
key, a test of the names that one endpoint sells against each other, and one page with all the evidence.

## What it costs

| `whichmodel audit` | requests | prompt tokens | answer tokens | Claude Opus 5.6 |
|---|---:|---:|---:|---:|
| `--only known` | 61 | 4,600 | 240 | $0.02 |
| `--only equality --reference FILE` | 60 to 200 | up to 6,300 | up to 1,000 | up to $0.05 |
| everything, without a reference | 165 | 58,000 | 6,900 | $0.37 |
| everything, with `--reference-url` | 365 | 71,000 | 8,900 | $0.46 |

That is at $4 and $20 per million tokens, without the 200 requests that go to the live reference. About half
of the prompt tokens are the one long text, and up to two more like it follow if the model leaves out parts
of the first. A model that reasons before it answers needs more tokens for its answers. `--dry-run` tells you
before anything is sent.

## Limits

* **"Different" does not mean fraud.** A quantised model, another chat template and other settings change
  the answers too. In the public data, 82 of 238 pairs of hosts of the same open model answered
  differently. The report shows which questions differ, and how.
* **"No difference found" is not a proof.** A relay that sends one request in ten to another model passes
  nine audits out of ten.
* **An endpoint could recognise an audit and send it to the real model.** The questions of a comparison
  with a live reference are drawn anew every time, in eight languages, to make that hard. It stays
  possible: test again on other days, and with your own questions (`--prompts`).
* **The library is from July 2026.** It does not have newer models, and vendors change what is behind a
  name. A recording has neither problem.
* **Reasoning is taken on trust.** Nobody outside can count tokens that are not shown.

## Documentation

* [Method notes](https://github.com/lu666by/whichmodel/blob/main/docs/method.md): how each part works,
  what it assumes, what it was measured to do, and how an endpoint could cheat it
* [Changelog](https://github.com/lu666by/whichmodel/blob/main/CHANGELOG.md)
* As a library: `from whichmodel import Client, run_checks, staged_test`

To work on it:

```bash
git clone https://github.com/lu666by/whichmodel && cd whichmodel
pip install -e ".[dev]"
pytest
```

The tests run against a [server](https://github.com/lu666by/whichmodel/blob/main/tests/fake_api.py) that
can be told to cheat in every way that whichmodel looks for, and to be as odd as real providers are. CI
runs them on Linux, Windows and macOS, and audits two real small models served by
[nanoserve](https://github.com/lu666by/nanoserve).

## Thanks

* The equality test follows I. Gao, P. Liang and C. Guestrin,
  [Model Equality Testing: Which Model Is This API Serving?](https://arxiv.org/abs/2410.20247) (ICLR 2025).
* The questions and the answers of the public models come from Tomáš Bruckner,
  [One Token Is Enough](https://arxiv.org/abs/2607.10252) (2026).

## License

[MIT](https://github.com/lu666by/whichmodel/blob/main/LICENSE). The answers of the public models that come
with the package are [CC BY 4.0](https://github.com/lu666by/whichmodel/blob/main/THIRD_PARTY_NOTICES.md),
by Tomáš Bruckner.
