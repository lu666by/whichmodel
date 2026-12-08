"""A configurable fake OpenAI-compatible server for tests.

The "model" is a seeded random process over words: each prompt has its own
word distribution, derived from ``seed`` and the prompt text, and
``temperature`` reshapes it.  Two servers with the same seed are the same
model; a different seed is a substituted model; ``perturb`` adds a small
amount of noise to the logits, which is what quantizing a model looks like
from the outside.

Billing uses a real ``tokenizers`` tokenizer over a ChatML-style rendering of
the messages, so fingerprinting sees template overhead just like it would on
a real provider.  Flags in ``Behaviour`` switch on specific protocol
violations.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np
from aiohttp import web

from whichmodel.equality import PROMPTS, Sample

WORDS = (  # noqa: SIM905 -- easier to read than 75 quoted strings
    "the a of and to in is was for on with as by at from that this it not are be or an his "
    "her their light sea ship keeper night storm bread oven flour water salt yeast river "
    "stone garden robot code data model token cache block server queue train desert sand "
    "sun rain cloud wind tree leaf bird song quiet slowly very old new small large blue "
    "red green bright dark warm cold"
).split()


@dataclass
class Behaviour:
    ignore_max_tokens: bool = False
    bad_total: bool = False
    no_usage: bool = False
    no_done: bool = False
    no_role: bool = False
    overbill: float = 1.0
    ignore_stop: bool = False
    ignore_n: bool = False
    plain_errors: bool = False
    nondeterministic: bool = False
    ttft: float = 0.0  # seconds before the first chunk
    chunk_delay: float = 0.0  # seconds between chunks
    tokens_per_chunk: int = 1
    # A reasoning model: it thinks this many tokens before answering, billed as
    # completion tokens and counted against the token budget.
    reasoning_tokens: int = 0
    report_reasoning: bool = True  # in usage.completion_tokens_details.reasoning_tokens
    return_reasoning: bool = False  # the reasoning text, as reasoning_content
    # Real APIs' parameter errors, word for word.
    reasoning_params: bool = False  # OpenAI o-series: no max_tokens, temperature 1 only
    no_stop: bool = False  # o3 / o4-mini: no stop sequences
    extra_forbidden: tuple[str, ...] = ()  # Mistral: unknown fields are a 422
    rate_limited: int = 0  # answer the first N chat requests with 429
    retry_after_ms: int = 150


@dataclass
class FakeModel:
    seed: int = 0
    perturb: float = 0.0
    stop_probability: float = 0.0  # chance per word of ending early
    behaviour: Behaviour = field(default_factory=Behaviour)

    def logits(self, prompt: str) -> np.ndarray:
        digest = hashlib.blake2b(f"{self.seed}|{prompt}".encode(), digest_size=8).digest()
        base = np.random.default_rng(int.from_bytes(digest, "little")).normal(0, 2, len(WORDS))
        if self.perturb:
            noise_key = hashlib.blake2b(f"noise|{prompt}".encode(), digest_size=8).digest()
            noise = np.random.default_rng(int.from_bytes(noise_key, "little"))
            base = base + noise.normal(0, self.perturb, len(WORDS))
        return base

    def generate(
        self, prompt: str, temperature: float, max_words: int, rng: random.Random
    ) -> tuple[list[str], bool]:
        logits = self.logits(prompt)
        if temperature <= 0 and not self.behaviour.nondeterministic:
            return [WORDS[int(np.argmax(logits))]] * max_words, False
        t = temperature if temperature > 0 else 1.0  # "nondeterministic": greedy isn't
        p = np.exp((logits - logits.max()) / t)
        p /= p.sum()
        cdf = np.cumsum(p)
        words: list[str] = []
        for _ in range(max_words):
            if self.stop_probability and rng.random() < self.stop_probability:
                return words, True
            words.append(WORDS[min(int(np.searchsorted(cdf, rng.random())), len(WORDS) - 1)])
        return words, False


def draw(
    model: FakeModel,
    per_prompt: int,
    temperature: float = 1.0,
    seed: int = 0,
    prompts: Sequence[str] | None = None,
    words: int = 12,
) -> list[Sample]:
    """Sample completions straight from a fake model, without HTTP."""
    rng = random.Random(seed)
    out = []
    for i, prompt in enumerate(PROMPTS if prompts is None else prompts):
        for _ in range(per_prompt):
            text, _ = model.generate(prompt, temperature, words, rng)
            out.append(Sample(i, " ".join(text)))
    return out


def build_tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=600,
        special_tokens=["<|im_start|>", "<|im_end|>", "<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(
        [" ".join(WORDS)] * 50 + ["Reply with the single word OK."] * 5, trainer
    )
    return tok


class FakeServer:
    def __init__(
        self, model: FakeModel, tokenizer: Any, name: str = "fake-model", sampling_seed: int = 0
    ) -> None:
        self.model = model
        self.tok = tokenizer
        self.name = name
        self.sampling_seed = sampling_seed
        self.requests = 0
        self._counter = 0
        self._seen: dict[str, int] = {}
        self.app = web.Application()
        self.app.add_routes(
            [
                web.get("/v1/models", self.models),
                web.post("/v1/chat/completions", self.chat),
            ]
        )

    def count(self, text: str) -> int:
        return len(self.tok.encode(text, add_special_tokens=False).ids)

    def render(self, messages: list[dict[str, Any]]) -> str:
        out = "".join(f"<|im_start|>{m['role']}\n{m['content']}<|im_end|>\n" for m in messages)
        return out + "<|im_start|>assistant\n"

    async def models(self, request: web.Request) -> web.Response:
        return web.json_response({"object": "list", "data": [{"id": self.name, "object": "model"}]})

    def error(self, status: int, message: str) -> web.Response:
        if self.model.behaviour.plain_errors:
            return web.Response(status=500, text="internal error")
        return web.json_response(
            {"error": {"message": message, "type": "invalid_request_error"}}, status=status
        )

    def refuse(self, body: dict[str, Any]) -> web.Response | None:
        """The parameter errors of real APIs, word for word."""
        b = self.model.behaviour

        def openai(message: str, param: str, code: str) -> web.Response:
            error = {"message": message, "type": "invalid_request_error", "param": param}
            return web.json_response({"error": error | {"code": code}}, status=400)

        extra = [key for key in body if key in b.extra_forbidden]
        if extra:
            detail = [
                {
                    "type": "extra_forbidden",
                    "loc": ["body", key],
                    "msg": "Extra inputs are not permitted",
                    "input": body[key],
                }
                for key in extra
            ]
            return web.json_response(
                {
                    "object": "error",
                    "message": {"detail": detail},
                    "type": "invalid_request_error",
                    "param": None,
                    "code": None,
                },
                status=422,
            )
        if b.reasoning_params and "max_tokens" in body:
            return openai(
                "Unsupported parameter: 'max_tokens' is not supported with this model. "
                "Use 'max_completion_tokens' instead.",
                "max_tokens",
                "unsupported_parameter",
            )
        if b.reasoning_params and body.get("temperature", 1) != 1:
            return openai(
                f"Unsupported value: 'temperature' does not support {body['temperature']} "
                "with this model. Only the default (1) value is supported.",
                "temperature",
                "unsupported_value",
            )
        if b.no_stop and "stop" in body:
            return openai(
                "Unsupported parameter: 'stop' is not supported with this model.",
                "stop",
                "unsupported_parameter",
            )
        return None

    async def chat(self, request: web.Request) -> web.StreamResponse:
        self.requests += 1
        b = self.model.behaviour
        if self.requests <= b.rate_limited:
            return web.json_response(
                {"error": {"message": "Rate limit reached", "type": "requests"}},
                status=429,
                headers={"retry-after-ms": str(b.retry_after_ms), "retry-after": "5"},
            )
        try:
            body = await request.json()
        except json.JSONDecodeError:
            return self.error(400, "invalid JSON")
        refusal = self.refuse(body)
        if refusal is not None:
            return refusal
        messages = body.get("messages")
        max_tokens = body.get("max_completion_tokens", body.get("max_tokens", 64))
        if not isinstance(messages, list) or not isinstance(max_tokens, int) or max_tokens < 1:
            return self.error(400, "bad request")
        temperature = float(body.get("temperature", 1.0))
        seed = body.get("seed")
        prompt = messages[-1]["content"]
        if seed is None:
            # Unseeded requests still sample reproducibly: the k-th request for a
            # prompt gets the same stream whatever order concurrent requests arrive in.
            k = self._seen[prompt] = self._seen.get(prompt, -1) + 1
            seed = f"{self.sampling_seed}|{prompt}|{k}"
        rng = random.Random(seed)
        n = 1 if b.ignore_n else int(body.get("n", 1))
        limit = max_tokens * 3 if b.ignore_max_tokens else max_tokens
        choices = []
        for i in range(n):
            thought: list[int] = []
            if b.reasoning_tokens:
                words, _ = self.model.generate(f"think|{prompt}", 1.0, b.reasoning_tokens, rng)
                thought = self.tok.encode(" ".join(words), add_special_tokens=False).ids
                thought = thought[: min(b.reasoning_tokens, limit)]
            room = limit - len(thought)
            words, stopped = self.model.generate(prompt, temperature, room, rng)
            ids = self.tok.encode(" ".join(words), add_special_tokens=False).ids
            reason = "stop" if stopped else "length"
            if len(ids) > room:
                ids, reason = ids[:room], "length"
            text = self.tok.decode(ids)
            for s in [] if b.ignore_stop else (body.get("stop") or []):
                if s in text:
                    text, reason = text[: text.index(s)], "stop"
                    ids = self.tok.encode(text, add_special_tokens=False).ids
            choices.append((i, ids, text, reason, thought))
        prompt_tokens = len(self.tok.encode(self.render(messages), add_special_tokens=False).ids)
        completion = sum(len(c[1]) for c in choices)
        reasoning = sum(len(c[4]) for c in choices)
        billed = round(completion * b.overbill) + reasoning
        usage: dict[str, Any] = {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": billed,
            "total_tokens": prompt_tokens + billed + (1 if b.bad_total else 0),
        }
        if b.reasoning_tokens and b.report_reasoning:
            usage["completion_tokens_details"] = {"reasoning_tokens": reasoning}

        def message(text: str, thought: list[int]) -> dict[str, Any]:
            out = {"role": "assistant", "content": text}
            if b.return_reasoning and thought:
                out["reasoning_content"] = self.tok.decode(thought)
            return out

        self._counter += 1
        cid = f"chatcmpl-{self._counter}"
        if not body.get("stream"):
            payload: dict[str, Any] = {
                "id": cid,
                "object": "chat.completion",
                "created": int(time.time()),
                "model": self.name,
                "choices": [
                    {"index": i, "message": message(text, thought), "finish_reason": reason}
                    for i, _, text, reason, thought in choices
                ],
            }
            if not b.no_usage:
                payload["usage"] = usage
            return web.json_response(payload)

        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)

        async def send(obj: Any) -> None:
            data = obj if isinstance(obj, str) else json.dumps(obj)
            await response.write(f"data: {data}\n\n".encode())

        def chunk(i: int, delta: dict[str, Any], finish: str | None) -> dict[str, Any]:
            return {
                "id": cid,
                "object": "chat.completion.chunk",
                "model": self.name,
                "choices": [{"index": i, "delta": delta, "finish_reason": finish}],
            }

        await asyncio.sleep(b.ttft)
        for i, ids, _, reason, thought in choices:
            if not b.no_role:
                await send(chunk(i, {"role": "assistant", "content": ""}, None))
            streams = [("content", ids)]
            if b.return_reasoning:
                streams.insert(0, ("reasoning_content", thought))
            for key, tokens in streams:
                prev = ""
                for k in range(0, len(tokens), b.tokens_per_chunk):
                    text = self.tok.decode(tokens[: k + b.tokens_per_chunk])
                    await send(chunk(i, {key: text[len(prev) :]}, None))
                    prev = text
                    await asyncio.sleep(b.chunk_delay)
            await send(chunk(i, {}, reason))
        if (body.get("stream_options") or {}).get("include_usage") and not b.no_usage:
            await send(
                {"id": cid, "object": "chat.completion.chunk", "choices": [], "usage": usage}
            )
        if not b.no_done:
            await send("[DONE]")
        return response


class Running:
    """Run a FakeServer on a random port in a background thread."""

    def __init__(self, server: FakeServer) -> None:
        self.server = server
        self.loop = asyncio.new_event_loop()
        self.runner = web.AppRunner(server.app)
        ready = threading.Event()
        self.port = 0

        def run() -> None:
            asyncio.set_event_loop(self.loop)
            self.loop.run_until_complete(self.runner.setup())
            site = web.TCPSite(self.runner, "127.0.0.1", 0)
            self.loop.run_until_complete(site.start())
            self.port = site._server.sockets[0].getsockname()[1]  # type: ignore[union-attr,unused-ignore]
            ready.set()
            self.loop.run_forever()

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()
        if not ready.wait(10):
            raise RuntimeError("fake server did not start")

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def close(self) -> None:
        asyncio.run_coroutine_threadsafe(self.runner.cleanup(), self.loop).result(10)
        self.loop.call_soon_threadsafe(self.loop.stop)
        self.thread.join(10)
