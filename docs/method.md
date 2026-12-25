# Method notes

How each part of an audit works, what it assumes, what it was measured to do, and where it can
mislead. The code is short; each section names the file to read alongside.

1. [Comparing answers](#1-comparing-answers): is it the same model as the reference?
2. [References](#2-references): a second endpoint, weights, or a recording
3. [Public models](#3-public-models): an audit without a reference
4. [The bill for the prompt](#4-the-bill-for-the-prompt): tokenizer and hidden prompts
5. [API checks](#5-api-checks)
6. [Prompt caching](#6-prompt-caching)
7. [Long prompts](#7-long-prompts)
8. [Latency](#8-latency)
9. [Endpoint quirks](#9-endpoint-quirks)
10. [Verdict, exit status, and when something fails](#10-verdict-exit-status-and-when-something-fails)
11. [How an endpoint could cheat](#11-how-an-endpoint-could-cheat)

## 1. Comparing answers

[`equality.py`](../src/whichmodel/equality.py), [`questions.py`](../src/whichmodel/questions.py)

One answer says little about who gave it. The distribution of many answers says a lot. The question
"is this API serving model X?" becomes a two-sample test, as in Gao, Liang and Guestrin,
[*Model Equality Testing: Which Model Is This API Serving?*](https://arxiv.org/abs/2410.20247)
(ICLR 2025): ask the endpoint and a trusted source of X the same questions, several times each, and
test whether both sets of answers can come from one distribution.

**Questions.** "Name a random animal" has no right answer, and models are anything but random: each
has its own favourites. Tomáš Bruckner measured this on 165 models in
[*One Token Is Enough*](https://arxiv.org/abs/2607.10252) (2026). Such questions are cheap, too: the
answer is a word or two. An audit asks 20 of them: things to name in 17 categories, numbers from a
range, passwords, and games in which two players win by naming the same thing, or different things.
Category, language (one of eight), wording and range are drawn anew for every audit, so there is no
fixed list that an endpoint could look out for. `--prompts` asks your own questions instead.

**Similarity.** Two answers are as alike as the share of positions that hold the same character, out
of the longer one's length, over the first 200 characters (`--length`). Two empty answers are alike.
Only the visible answer counts: reasoning is left out, wherever the endpoint puts it, because how it
is returned is a matter of how a model is served.

**Statistic.** For each question, the maximum mean discrepancy (MMD²) between the two sides under
this similarity `k`, and then the mean over all questions:

```
MMD² = mean k(x, x') + mean k(y, y') − 2 · mean k(x, y)      x, x' from the endpoint, y, y' from the reference
```

It is large when answers are more alike within a side than between the sides. The test uses the
biased form, which counts every answer as like itself, because it is steadier when a side has only
three answers. The report prints the unbiased form as the *distance*: chance adds nothing to it on
average, so it is about 0 for two samples of the same model.

**p-value.** If both sides are the same model, it does not matter which side an answer came from. So
the answers to each question are shuffled between the sides, 10,000 times (`--num-permutations`):

```
p = (1 + number of shuffles that differ as much as the real sides) / (1 + number of shuffles)
```

This is exact: whatever the model, the questions and the similarity, a genuine model gets `p ≤ α` with
a probability of at most `α`. The default for `α` is 0.01 (`--alpha`).

**Three looks.** The test runs after 3, 6 and 10 answers to each question (60, 120 and 200 requests)
and stops as soon as it finds a difference. Each look may use up its own share of `α` (20%, 30%, 50%),
so that all three together keep to it. The p-value in the report counts all looks: it is the smallest
p-value divided by its share. `--samples-per-prompt N` makes one test with all of `α` instead.

**How well it works.** [`benchmarks/real_models.py`](../benchmarks/real_models.py) runs this code on
Bruckner's [published answers](https://doi.org/10.5281/zenodo.21278557) of 136 models (July 2026, via
OpenRouter), for all 9,180 pairs. The columns say how many of the audits called the endpoint
different, after so many requests:

| the endpoint serves | reference | audits | 60 requests | 120 | 200 | distance at 5%, 50%, 95% |
|---|---|---:|---:|---:|---:|---:|
| another model, other vendor | recording | 8,330 | 98.0% | 99.9% | 99.99% | 0.18, 0.48, 0.98 |
| another model, same vendor | recording | 850 | 92.9% | 97.2% | 97.5% | 0.11, 0.42, 0.94 |
| another model half the time, other vendor | recording | 8,330 | 61.5% | 85.0% | 94.4% | 0.04, 0.12, 0.30 |
| another model half the time, same vendor | recording | 850 | 52.0% | 76.2% | 88.0% | 0.02, 0.11, 0.29 |
| another model one time in ten, other vendor | recording | 8,330 | 4.1% | 6.4% | 8.5% | −0.02, 0.00, 0.03 |
| another model one time in ten, same vendor | recording | 850 | 5.4% | 7.3% | 10.0% | −0.02, 0.00, 0.04 |
| **the real model** | recording | 2,720 | 0.1% | 0.5% | 0.8% | −0.02, 0.00, 0.02 |
| the real model, a day or two later | recording | 2,720 | 0.0% | 0.7% | 2.0% | −0.02, 0.00, 0.03 |
| another model, other vendor | live | 8,330 | 88.7% | 99.3% | 99.9% | 0.19, 0.48, 1.00 |
| another model, same vendor | live | 850 | 79.4% | 94.7% | 97.1% | 0.12, 0.41, 0.96 |
| another model half the time, other vendor | live | 8,330 | 16.5% | 57.9% | 86.3% | 0.04, 0.13, 0.32 |
| another model half the time, same vendor | live | 850 | 15.5% | 48.5% | 78.0% | 0.02, 0.11, 0.30 |
| another model one time in ten, other vendor | live | 8,330 | 0.3% | 0.9% | 2.6% | −0.02, 0.00, 0.04 |
| another model one time in ten, same vendor | live | 850 | 0.2% | 0.8% | 2.5% | −0.02, 0.00, 0.04 |
| **the real model** | live | 2,720 | 0.2% | 0.5% | 1.0% | −0.03, 0.00, 0.03 |

The rows in bold are the false alarms, which must not exceed 1%. "A day or two later" is above that:
the audit's answers are younger than the recording there, and even in that time some models, or the
hosts that OpenRouter picks for them, changed a little. With a recording, 22 pairs were not told
apart by 200 requests. 21 of them are of one vendor, most of these two versions or two names of one
model, such as `gpt-4o` and `gpt-4o-2024-08-06`; the last one is Cogito v2.1, which was trained from
DeepSeek V3, and DeepSeek V3.1. The questions of that study are of the same kinds as whichmodel's,
but fixed; the numbers for freshly drawn questions may differ a little.

**What a distance means.** The same data gives the scale, which the report uses if the built-in
questions were asked at temperature 1:

| distance | how to read it |
|---|---|
| below 0.06 | the size of difference between two ways to run one model |
| 0.06 to 0.2 | the same model run differently (quantised, another chat template, other settings), or another one behind a part of the requests |
| 0.2 and more | as far apart as different models usually are |

**A difference is not a proof of fraud.** Honest hosts of one open model differ too: of 244 pairs of
hosts of the same model in this data, 85 answered differently (distance −0.03, 0.04 and 0.41 at 5%,
50% and 95%). They quantise, set other defaults or use another chat template. How often depends on
the model: of the hosts of DeepSeek V3 and V3.1, 12 of 18 answer differently from the other hosts of
the same version (three of them only because one host of V3.1 Terminus is far from all the others),
of V3.2 and V4 none of 31 ([`benchmarks/hosts.py`](../benchmarks/hosts.py)). A host of V4 Flash that
ran another version of DeepSeek instead would have been found in 75% to 100% of the cases, depending
on the version. The report shows the questions that differ most, so that you can judge for yourself.

**No difference is not a proof either.** It means that none was found with this many answers. A
relay that sends only a part of the requests elsewhere is harder to catch (see the table), and one
that sends a tenth of them elsewhere passes nine audits out of ten.

**Models that ramble.** Most models answer with the word that was asked for, and often with the same
one: two answers of the median public model to one question are 59% alike, those of the least
predictable one 17%. A very small model may tell a new story each time (3% for SmolLM2-135M). Then
differences show less clearly, and their size says little, so the report leaves out the reading of the
distance and recommends more answers. In audits put together from recorded answers of SmolLM2-135M and
SmolLM2-360M, the larger one in the place of the smaller was found by 99% of them with one set of 20
questions and by 65% with another after 200 requests, and by 99% or more with both after 400
(`--samples-per-prompt 20`).

**Synthetic models.** [`benchmarks/power.py`](../benchmarks/power.py) runs in CI on made-up models
where the truth is known, to notice when a change to the code breaks the test. Its numbers say nothing
about real models.

## 2. References

[`audit.py`](../src/whichmodel/audit.py), [`recording.py`](../src/whichmodel/recording.py)

The test needs to know how the real model answers. There are three sources:

* `--reference-url`: a second endpoint that you trust, asked at the same time;
* `--reference-local`: the weights of an open model, run on your machine with
  [nanoserve](https://github.com/lu666by/nanoserve);
* `--reference FILE`: a recording that `whichmodel record` made of either.

**A recording** holds 20 answers to each of 20 questions, the settings they were asked with, and
what the prompts were billed. It is a small JSON file without keys or addresses (only the host name),
made to be passed on: one person with an official key records the real model, and everybody else can
check their endpoint against it.

* An audit asks the recording's questions with its settings. Contradicting options are errors.
* More answers on the reference's side make the test more sensitive, which is why an audit against a
  recording finds more than a live one with as many requests to the endpoint.
* Whoever has the file knows its questions, the endpoint included. Record a new one from time to time.
* A recording decides what is asked, and you pay for the answers. One that asks more than 1,000
  questions, or wants answers of more than 32,000 tokens, is refused. If you don't know who made it,
  read its questions first, and see with `--dry-run` how many requests it takes.
* Models change behind their names. The report says how old the recording is.

**One recording, many audits.** Shuffling promises at most 1% false alarms on average over all
recordings, not for each of them. A recording that happens to be unusual raises false alarms again
and again. With 300 recordings of real models and 100 audits of the real model by each, 0.8% of the
audits raised a false alarm: none of the 100 with 169 of the recordings, three or more with 23 of
them, and nine with the worst. So confirm a difference that matters with a second recording, and do
not count ten audits against one recording as ten independent results.

**What must be equal.** Different sampling settings give different answers, so an endpoint that
refuses `--temperature` is not tested. Hidden reasoning can use up the token limit of one side, and
an empty answer is unlike any other: the limit is 64 tokens for models that answer at once and 4,096
for the others, found out with a trial question, and raised once for both sides if more than 5% of
the answers were cut off before any text. `--param` sets the reasoning effort or any other field on
both sides, and the report points it out if one side reasoned much more often than the other.

## 3. Public models

[`known.py`](../src/whichmodel/known.py), [`known.json.gz`](../src/whichmodel/known.json.gz)

Without any reference, an endpoint is compared with 167 public models. The package carries what they
answered to 60 questions, about 30 times each, and what 434 hosts billed for these questions. The
data are Tomáš Bruckner's ([doi:10.5281/zenodo.21278557](https://doi.org/10.5281/zenodo.21278557),
CC BY 4.0), collected through OpenRouter from 6 to 8 July 2026 with reasoning switched off;
[`benchmarks/build_known.py`](../benchmarks/build_known.py) packs them.

An audit asks 30 of these questions, drawn at random, twice each, as the study did: with its system
prompts, at temperature 1, with 16 tokens and without reasoning. whichmodel tries the usual ways to
switch reasoning off; if none works, it allows 4,096 tokens and gives a warning at most.

**Ranking.** The models are ordered by how likely the answers are for each of them. A model's shares
are smoothed with those of all models together, so that an answer that others give too counts
against it less than one that nobody ever gave.

**Test.** The first five, and the model that the endpoint claims to be, are put to the test of
section 1. The claimed model is found by its name (`claude-opus-4-8`, `anthropic/claude-opus-4.8` and
`claude-opus-4-8-20260520` are one); `--known` names it if the endpoint uses a name of its own.

| | the report says |
|---|---|
| no difference to the claimed model | it answers like that model |
| different, and either the distance is 0.2 or more, or the best-ranked model fits | DIFFERENT |
| different, but by less than that, or it reasoned before answering | a warning |
| the claimed model is not in the library | which models fit; DIFFERENT only if the best one is another vendor's and the prompts are counted with that vendor's tokenizer |

**How well it works.** [`benchmarks/known_models.py`](../benchmarks/known_models.py) audits every
model with its own published answers, 60 to an audit, which are taken out of the library first:

| the endpoint serves | audits | DIFFERENT | a warning | no difference | distance at 5%, 50%, 95% |
|---|---:|---:|---:|---:|---:|
| the claimed model | 668 | 0.1% | 0.9% | 99.0% | −0.08, 0.00, 0.10 |
| the claimed model, at one of its other hosts | 224 | 8.5% | 8.0% | 83.5% | −0.07, 0.02, 0.23 |
| another model of the same vendor | 2,136 | 91.7% | 0.0% | 8.3% | 0.08, 0.35, 0.78 |
| another vendor's model | 3,000 | 97.0% | 0.1% | 2.8% | 0.15, 0.41, 0.78 |

The first guess is the right model in 85% to 89% of the audits, and it is among the first three in
99%; at another host these are 71% and 92%. A model that is not in the library was called an
impostor in 0.3% of 668 audits; another model fits its answers in 55%, which is why the names of
those that fit are only a hint there. Together with the bill (section 4), 95% of the swaps within a
vendor and 99.9% of those between vendors show in the report, at least as a warning. A quarter of
the genuine models got such a warning too, that some prompts were billed in several ways: the data
mixes the answers of several hosts, which is just what the warning says. For a single host it is 7%.

**Limits.**

* The questions are public. An endpoint could recognise them and send just these to the real model.
* Models that came after July 2026 are not in the library, and vendors change models behind a name.
  A recording has neither problem.
* A model whose relatives answer alike can be taken for one of them: the report names all that fit.

**`whichmodel compare`** needs neither a reference nor the library. It asks every name that you give
the same new questions and tests every pair, with `α` divided by the number of pairs. Two names that
answer alike are most likely one model: in the measurement of section 1, 200 live requests to each
side tell 99.7% of all pairs of models apart.

## 4. The bill for the prompt

[`fingerprint.py`](../src/whichmodel/fingerprint.py)

Every response says how many tokens the prompt had. The provider counted them with the tokenizer of
the model it ran, and tokenizers disagree: how digits are grouped, how spaces merge, how Chinese text
and emoji split.

**Probes.** The chat template adds tokens of its own, and they differ between providers. So each of 24
probe texts is measured by difference:

```
A = base                     billed: |template + base|
B = base + "\n\n" + probe    billed: |template + base + "\n\n" + probe|
```

The template cancels in `B − A`, because its tokens are special tokens or split off by the
pre-tokenizer. What is left can be compared with any tokenizer. The base message is billed twice, to
check that billing is deterministic at all. The probes are long digit runs, numbers with separators,
runs of spaces, tabs and newlines, code, JSON, URLs, text in Chinese, Japanese, Korean, Russian,
Arabic and Hindi, emoji with modifiers, accented Latin, camelCase identifiers, math symbols, hex
strings and Markdown.

The package carries the counts of seven public tokenizers, so that nothing has to be downloaded. The
CI job `real tokenizers` ([`benchmarks/tokenizer_matrix.py`](../benchmarks/tokenizer_matrix.py))
counts again with the real ones. Ten of the 24 probes:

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

Every pair disagrees on at least 9 of the 24 probes. `--claimed-tokenizer` and `--candidate` compare
with others.

**Closed models.** Nobody outside has the tokenizers of Claude, Gemini or Grok, but their bills are
known. A reference is billed for the same prompts, probe by probe and question by question, and so was
the library: a tokenizer fits if the endpoint's bill for at least 90% of the questions differs from
the known one by the same number of tokens (two hosts with the same tokenizer agree on nearly all
questions, two different tokenizers on 70 to 75% at most). In this data, 434 hosts use 46 tokenizers.

**Hidden prompts.** Once the tokenizer is known, the constant that is left is text that you did not
write. Up to 150 tokens can be a chat template, so they are a note; more is a problem: a hidden system
prompt that you pay for with every request. Without anything to compare with, only a bare message of
six words that is billed for more than 150 tokens above its length counts.

**What can go wrong.** A provider that trims whitespace, adds text that depends on the content, or
bills in rounded units breaks the cancellation; the report then shows no tokenizer that fits, rather
than a wrong one. A relay that counts tokens by itself, with a tokenizer of its own, looks like
another model: that is why the verdict rests on the answers, not on the bill. Models of one family
share a tokenizer, so the bill cannot tell the large one from the small one.

## 5. API checks

[`conformance.py`](../src/whichmodel/conformance.py)

"FAIL" marks a broken promise, "WARN" what is allowed but worth knowing, "INFO" what could not be
tested. C, M and R are OpenAI's Chat Completions, Anthropic's Messages and OpenAI's Responses.

| check | formats | FAIL when | WARN or INFO when |
|---|---|---|---|
| the token limit is honoured | C M R | more than 16 completion tokens are billed for a limit of 16 | the reason for stopping is not the documented one |
| usage is reported and adds up | C M R | no usage, `prompt + completion ≠ total`, zero tokens for an answer with text, more reasoning than completion tokens, more cached than prompt tokens | `total` counts reasoning that `completion_tokens` leaves out |
| responses name the requested model | C M R | | another name (`gpt-4o-mini` for `gpt-4o`; a date more or less is fine), or none |
| streaming follows the protocol | C M R | a missing or malformed first or last event, invalid JSON, changing ids, deltas outside of their content block, events out of order, no reason for stopping | |
| `stream_options.include_usage` | C | | rejected, or no usage chunk |
| streaming changes neither the answer nor the bill | C M R | the same prompt is billed differently | other text at temperature 0 |
| temperature 0 is deterministic | C M R | | different answers (batch-dependent numerics are common) |
| `seed` makes sampling reproducible | C | | `seed` is refused or not honoured |
| stop sequences are honoured | C M | the answer contains the stop sequence | the reason for stopping is not the documented one |
| `n` returns `n` choices | C | the indices are not 0 and 1 | `n > 1` is not supported |
| tools can be used | C M R | | the model does not call the tool it needs; the arguments are not valid JSON; the call is lost in a stream; the reason for stopping is not the documented one; the tool's result is refused or not used. INFO: the endpoint refuses tools |
| errors use the documented format | C M R | | an invalid request does not get a 4xx status with an error object |
| completion tokens are billed honestly | C M R | billed more than 1.1 × what is accounted for, plus 2 per response | nothing to check |
| `count_tokens` agrees with the bill | M | billed more than 1.1 × what `count_tokens` says, plus 10 | `count_tokens` does not work |
| thinking signatures are verified | M | | a changed signature is accepted, or the endpoint refuses its own thinking |

**Completion tokens.** The text of four answers is sent back as part of a prompt, and the endpoint's
own bill for that prompt says how many tokens it has. No tokenizer is needed, whatever the model.
Sampled text does not always give back the tokens that the model generated, and an end-of-sequence
token is billed but never shown, so a few tokens per response are normal; a markup on every response
is not. A reasoning model's thinking is billed as completion tokens too:

```
accounted for = visible text  +  reasoning_tokens, if the usage reports them,
                                 or else the reasoning text that is returned, plus 8 for its tags
```

Reported reasoning tokens are taken on trust: nobody outside can recount text that is not shown.

**Tools.** The model is offered one tool that reads a temperature at a weather station, and asked
how warm it is at station K7. It should call the tool, whole and in a stream, and give the
temperature that it gets back. This is what every agent does all day, and what a relay made for
chats loses first. It is never more than a warning, because the model itself may be too weak for it.
The model is told to use the tool, but not forced to (`tool_choice`), which the newest Claude models
refuse.

**Thinking signatures.** Claude signs its thinking, and the Claude API refuses a conversation in
which a signature was changed. An endpoint that accepts it probably does not pass the request on to
the Claude API. This is a hint and says nothing about which Claude model answered; an endpoint can
imitate it. The other way round, a relay that uses several accounts honestly can fail, because the
newest models tie a signature to the account
([documentation](https://platform.claude.com/docs/en/build-with-claude/thinking-troubleshooting)).

## 6. Prompt caching

[`caching.py`](../src/whichmodel/caching.py)

Providers charge a fraction of the price for the part of a prompt that they have in a cache, which is
most of the bill of an agent or a long chat. A text of 4,500 random words, which nobody can have sent
before, is sent once and then three times more, a second apart. In the Messages format it carries a
`cache_control` breakpoint; elsewhere caching needs no request. 4,500 tokens are above the largest
documented minimum (4,096 for some
[Claude models](https://platform.claude.com/docs/en/build-with-claude/prompt-caching)).

| the usage says | verdict |
|---|---|
| all repeats read the text from the cache | fine |
| only some do | a warning: requests go to several accounts or machines that do not share a cache |
| every request writes it, and none reads it | a failure: writing costs extra and brings nothing |
| nothing is read or written | a warning: the full price for every repeat |
| nothing about caching | no verdict: nobody can see a discount |

OpenAI's documentation promises no hit for every repeat, so one miss is no proof of anything. If
even the very first request reads more than 150 tokens from the cache, they belong to a text that
the endpoint puts in front of every prompt; fewer can be the beginning of the model's chat template.

## 7. Long prompts

[`context.py`](../src/whichmodel/context.py)

Most of a long prompt's cost can be saved by cutting it on the way, and nothing in the answer says
so: the model only seems to forget what it was told. So the model gets a text of 32,000 random words
(`--context N`), about one token each, with ten codes in it, one in the middle of every tenth:

```
… river candle orbit … The code of box 3 is 48213. … velvet harbour …
```

It is asked, before the text and after it, to list the codes. It has to find eight of ten in a text
of 400 words first, because a model that can't do that says nothing about the endpoint. If any code
is missing from the long text, a second text follows: models overlook things here and there, but a
cut is in the same place again.

Some models overlook the same place again, too. So if a code was missing both times, a third text
asks for two of its codes by name: one from the missing part, and the nearest that was never missing.
A model that has the text in front of it finds that much easier than a complete list.

The first line that applies is the verdict:

| the codes | verdict |
|---|---|
| all are in the first list | fine |
| some are missing twice, and the bill shows less than 80% of the text | a failure: what was never counted never arrived |
| three or more are missing from one list and not from the other | a warning: some requests lose a part, or the model overlooks a lot |
| none is missing twice | fine |
| asked by name, the model knows a code that it left out twice | a warning: the prompt arrives, and the model overlooks this part of it when it lists |
| both lists miss the same part, and asked by name, the model knows only the code next to it | a failure: the model does not see this part |
| others are missing twice | a warning: parts are lost, or the model can't read that much |
| the answer to the short text ends, and those to two long ones go on and on | a warning: the end is lost, with the question in it, or the model can't read that much |
| the prompt is refused, the short text fails, or the model reasons for more than 4,096 tokens | no verdict, with the reason |

An answer has room for 512 tokens, more than a list of all codes takes. If reasoning has used them up,
the question is repeated with room for 4,096. An answer that is longer by then than such a list would
only go on, and keep a slow endpoint busy for minutes, so that one is given up.

**Only the bill is a proof.** In the other failure, the prompt was cut on the way, or it is more than
this model can take in: a server can cut it to the size of the context by itself, and the answers look
the same. The report names both. The same check on the model's own API tells which it is:

```
whichmodel audit --base-url https://api.openai.com/v1 --model NAME --api-key-env KEY --only context
```

If that finds all codes, it is the endpoint's doing. Two or three texts can also miss what happens
only now and then, and an endpoint that sums up long prompts instead of cutting them loses the codes
as well. One that keeps to a smaller context and says so, with an error, is honest.

**How well it works.** [`benchmarks/long_prompts.py`](../benchmarks/long_prompts.py) repeats the check
with a real model, first with prompts that arrive whole and then without a part of every long one,
which is billed all the same. 25 audits of each kind, with SmolLM2-360M-Instruct and texts of 1,000
words:

| what reaches the model | failure | warning | fine | no verdict |
|---|---:|---:|---:|---:|
| everything | 0 | 8 | 14 | 3 |
| all but the first 50% | 17 | 6 | 0 | 2 |
| all but the part between 30% and 70% | 3 | 20 | 0 | 2 |
| all but the last 50% | 0 | 23 | 0 | 2 |

So nothing that was whole is called a failure, and nothing that was cut is called fine. It is a hard
case: a model this small overlooks a lot even in 1,000 words, and some of its answers never end. Large
models with 32,000 words have not been measured.

## 8. Latency

[`perf.py`](../src/whichmodel/perf.py)

At each level, `max(2 × level, 4)` streamed requests run with at most `level` in flight, whatever
`--concurrency` says. A request that has to be sent again after a 429 or a lost connection is timed
from its last attempt, but the wait counts in the level's wall time; the report says how often it
happened and why requests failed for good.

* **First token**: from sending the request to the first piece of visible text, thinking included.
* **Between pieces**: the gaps between consecutive pieces of text.
* **Tokens per second and request**: `(tokens − 1) / (latency − first token)`; for a reasoning model only
  the answer's tokens count.
* **Tokens per second in all**: completion tokens of the level divided by its wall time.
* **Characters per piece**: a token is three to four characters of English; far more come from
  buffering or speculative decoding.

All times are measured on your machine and include the network.

## 9. Endpoint quirks

[`client.py`](../src/whichmodel/client.py), [`wire.py`](../src/whichmodel/wire.py)

Real endpoints refuse some standard parameters. When a request comes back 400 or 422, the client looks
for the parameter that the error names:

| shape | example |
|---|---|
| OpenAI's `param` field, and "Unsupported parameter: 'x'" | `max_tokens` and `temperature ≠ 1` on GPT-5 models |
| pydantic's `extra_forbidden` details | Mistral and other FastAPI servers, HTTP 422 |
| a parameter quoted next to "not allowed", "unknown", "not supported" ... | Azure ("Extra parameters ['seed'] are not allowed"), Gemini (`Unknown name "seed"`) |
| any refusal that mentions `temperature`, in the Messages format | Claude Opus 4.7 and later |

Then it changes only what is safe to change:

* `max_tokens` is sent as `max_completion_tokens`, but only when the error says so: an error about the
  *value* of `max_tokens` must not lift the limit.
* `temperature`, `top_p`, `seed`, `stream_options`, the penalties, `logprobs`, `user` and `store` are no
  longer sent. When the endpoint wants a temperature above 0, only `temperature=0` is left out.
* Anything else (`stop`, `n`, tools ...) is what the checks test, so the error stands.

Each change is learned once, applied to every later request, and listed in the report. A request is
repeated only when what was learned changes it, so this ends after at most one repeat per parameter.

An Anthropic key goes into the `x-api-key` header; if that is refused with a 401 or 403, it is sent
as `Authorization: Bearer` once, which relays for Claude Code often want. A key is never part of a
report: spaces and line breaks around it are cut off instead of ending in an error that quotes it,
and where an endpoint repeats it in an error message, `***` takes its place. 408, 409, 429 and 5xx
responses, timeouts and lost connections are repeated up to `--retries` times, after the server's
`Retry-After` (at most 60 s) or an exponential backoff, unless `x-should-retry: false` says that it
is no use. Errors inside a 200 response or in the middle of a stream are errors too.

## 10. Verdict, exit status, and when something fails

[`report.py`](../src/whichmodel/report.py), [`__main__.py`](../src/whichmodel/__main__.py)

The verdict is about the model only: DIFFERENT, NO DIFFERENCE FOUND, or NO VERDICT if there was
nothing to compare with. It rests on the answers. If there is a reference, it alone decides; otherwise
the public models do. Everything else is a finding below it.

With `--lang zh` or `WHICHMODEL_LANG=zh`, all of it is in Chinese. For programs, `verdict` in the JSON
and the `status` of every finding and check are the same English words in both languages.

An audit sends some hundred paid requests, so what it has found must survive what goes wrong later:

* Mistakes that can be seen on the command line are errors before the first request, and `--dry-run`
  shows what would be sent.
* One small request goes first. If the key, the name or the address is wrong, the audit ends there and
  says what to check.
* Up to 20% of the requests may fail while sampling (a content filter, say); the report counts them.
* A section that can't be completed is listed with the reason, and the next one starts.

| exit status | meaning |
|---:|---|
| 0 | completed; without `--strict`, whatever it found |
| 1 | a part of the audit could not be completed |
| 2 | with `--strict`: a problem was found. Also a mistake on the command line |
| 130 | interrupted |

## 11. How an endpoint could cheat

An audit is a series of requests, and an endpoint that recognises them can send them to the real
model. whichmodel makes that hard, not impossible:

* The questions of a live comparison are drawn anew each time, in eight languages, without a system
  prompt or any other mark. Other people's requests look like that too, but not many do.
* The questions of a recording are known to whoever has the file, those of the library to everybody.
* The probes, the caching text and the API checks can be recognised by anyone who reads this code.

So test again on other days, with your own questions (`--prompts`), and from the account that you
really use. An endpoint can also change after the audit. What an audit does show is that the answers
it got are, or are not, those of the model you pay for.
