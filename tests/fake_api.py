"""A configurable fake LLM endpoint for tests: Chat Completions, Messages and Responses.

The "model" is a seeded random process over words: each prompt has its own
word distribution, derived from ``seed`` and the prompt text, and
``temperature`` reshapes it.  Two servers with the same seed are the same
model; a different seed is a substituted model; ``perturb`` adds a small
amount of noise to the logits, which is what quantizing a model looks like
from the outside.

Billing uses a real ``tokenizers`` tokenizer over a ChatML-style rendering of
the messages, so fingerprinting sees template overhead just like it would on
a real provider.  Flags in ``Behaviour`` switch on specific protocol
violations.  The three formats follow the providers' documentation, error
messages included; where it gives no wording, the comment says so.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import random
import re
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from aiohttp import web

from whichmodel.equality import Sample
from whichmodel.questions import ask

WORDS = (  # noqa: SIM905 -- easier to read than 75 quoted strings
    "the a of and to in is was for on with as by at from that this it not are be or an his "
    "her their light sea ship keeper night storm bread oven flour water salt yeast river "
    "stone garden robot code data model token cache block server queue train desert sand "
    "sun rain cloud wind tree leaf bird song quiet slowly very old new small large blue "
    "red green bright dark warm cold"
).split()

PROMPTS = [q.text for q in ask(25, seed=1)]
TOKENIZER = Path(__file__).parent / "data" / "tokenizer.json"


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
    budget_error: bool = False  # GPT-5: a 400 when reasoning uses up the token limit
    positive_temperature: bool = False  # temperature 0 is a 400, everything above is fine
    azure: bool = False  # streams start with an event about the prompt's content filter
    content_parts: bool = False  # Mistral: content is a list of thinking and text chunks
    filter_every: int = 0  # every N-th chat request is refused by a content filter
    unauthorized: bool = False  # every request is a 401
    web_page: bool = False  # not an API at all: every request gets a page and status 200
    hidden_prompt: str = ""  # a system prompt that the caller never sees, and pays for
    # Prompt caching: off, on, or a relay that bills writes without ever reading them back.
    cache: str = ""  # "", "on" or "write-only"
    accounts: int = 1  # requests take turns between accounts that share nothing
    cache_minimum: int = 1024  # tokens
    context: int = 10**9  # a prompt of more tokens is a 400
    # Of a long prompt, only so many words at its beginning and at its end reach the model.
    keeps: tuple[int, int] | None = None
    bills_what_it_keeps: bool = False
    overlooks: float = 0.0  # chance that the model overlooks something in its prompt
    thinks_about_length: float = 0.0  # tokens of reasoning for each word of the prompt
    # What becomes of tools: "ignored", "refused" (a 400), "broken stream" (arguments that end
    # too early), "no reason" (the call is there, but nothing says so) or "no way back" (the
    # endpoint refuses its own calls when they are sent back).
    tools: str = ""
    # Anthropic's Messages API
    bearer_only: bool = False  # the key is read from Authorization, not from x-api-key
    fixed_temperature: bool = False  # Claude 4.7 and later: temperature 1 or nothing
    unsigned: bool = False  # thinking blocks sent back are never verified
    no_count_tokens: bool = False
    count_tokens_off_by: int = 0
    wrong_events: bool = False  # the stream leaves out content_block_stop


@dataclass
class FakeModel:
    seed: int = 0
    perturb: float = 0.0
    stop_probability: float = 0.0  # chance per word of ending early
    behaviour: Behaviour = field(default_factory=Behaviour)
    known: dict[str, np.ndarray] = field(default_factory=dict, repr=False)  # prompt -> logits

    def logits(self, prompt: str) -> np.ndarray:
        if prompt not in self.known:
            self.known[prompt] = self._logits(prompt)
        return self.known[prompt]

    def _logits(self, prompt: str) -> np.ndarray:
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


def load_tokenizer():
    """Byte-level BPE, trained on ``WORDS`` with ``tokenizers`` 0.22 (1.0 no longer trains)."""
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(TOKENIZER))
    return tok.compile() if hasattr(tok, "compile") else tok


@dataclass
class Answer:
    ids: list[int]
    text: str
    reason: str  # "stop", "length", "tool" or the stop sequence that ended it
    thought: list[int]
    call: tuple[str, str] | None = None  # the tool it wants to use, and the arguments


@dataclass
class Bill:
    prompt: int
    completion: int
    reasoning: int
    cached: int = 0
    written: int = 0


class FakeServer:
    def __init__(
        self, model: FakeModel, tokenizer: Any, name: str = "fake-model", sampling_seed: int = 0
    ) -> None:
        self.model = model
        self.tok = tokenizer
        self.name = name
        self.sampling_seed = sampling_seed
        self.requests = 0
        self.in_flight = 0
        self.peak = 0  # most chat requests in flight at once
        self.bodies: list[Any] = []  # of every request that was valid JSON
        self.models: dict[str, FakeModel] = {}  # other names served, and what is behind them
        self._counter = 0
        self._seen: dict[str, int] = {}
        self._cached: list[set[str]] = [set() for _ in range(max(1, model.behaviour.accounts))]
        self.app = web.Application()
        self.app.add_routes(
            [
                web.get("/v1/models", self.list_models),
                web.post("/v1/chat/completions", self.post),
                web.post("/v1/messages", self.post),
                web.post("/v1/messages/count_tokens", self.count_tokens),
                web.post("/v1/responses", self.post),
            ]
        )

    # -- the model and its bill -----------------------------------------------------

    def count(self, text: str) -> int:
        return len(self.tok.encode(text, add_special_tokens=False).ids)

    def render(self, messages: list[dict[str, Any]]) -> str:
        hidden = self.model.behaviour.hidden_prompt
        if hidden:
            messages = [{"role": "system", "content": hidden}, *messages]
        out = "".join(
            f"<|im_start|>{m.get('role', 'tool')}\n{plain(m)}<|im_end|>\n" for m in messages
        )
        return out + "<|im_start|>assistant\n"

    def generate(
        self,
        name: str,
        prompt: str,
        max_tokens: int,
        temperature: float = 1.0,
        stop: Sequence[str] = (),
        seed: Any = None,
        n: int = 1,
        tool: str = "",  # the name of the one that is offered
        returned: str | None = None,  # what it gave back
    ) -> list[Answer]:
        b = self.model.behaviour
        if returned is not None:
            return [self.say(f"It is {returned}.")]
        if tool and b.tools != "ignored":
            station = re.search(r"station (\w+)", prompt)
            arguments = json.dumps({"station": station[1] if station else ""})
            return [replace(self.say(arguments), text="", reason="tool", call=(tool, arguments))]
        model = self.models.get(name, self.model)
        if seed is None:
            # Unseeded requests still sample reproducibly: the k-th request for a
            # prompt gets the same stream whatever order concurrent requests arrive in.
            k = self._seen[prompt] = self._seen.get(prompt, -1) + 1
            seed = f"{self.sampling_seed}|{name}|{prompt}|{k}"
        rng = random.Random(seed)
        limit = max_tokens * 3 if b.ignore_max_tokens else max_tokens
        if boxes := re.findall(r"The code of box (\d+) is (\d+)\.\s", self.kept(prompt)):
            asked = re.findall(r"of box (\d+)", prompt.partition("Give the code ")[2])
            read = [f"{box}: {code}" for box, code in boxes if rng.random() >= b.overlooks]
            if asked:  # by name, which no model finds hard
                read = [f"{box}: {code}" for box, code in boxes if box in asked]
            answer = self.say("\n".join(read) or "There are none.")
            thought = [0] * int(b.thinks_about_length * len(prompt.split()))
            if len(thought) + len(answer.ids) <= limit:
                return [replace(answer, thought=thought)]
            ids = answer.ids[: max(0, limit - len(thought))]
            return [Answer(ids, self.tok.decode(ids), "length", thought[:limit])]
        out = []
        for _ in range(n):
            thought: list[int] = []
            if b.reasoning_tokens:
                thinker = replace(model, stop_probability=0.0)
                words, _ = thinker.generate(f"think|{prompt}", 1.0, b.reasoning_tokens, rng)
                thought = self.tok.encode(" ".join(words), add_special_tokens=False).ids
                thought = thought[: min(b.reasoning_tokens, limit)]
            room = limit - len(thought)
            words, stopped = model.generate(prompt, temperature, min(room, 400), rng)
            ids = self.tok.encode(" ".join(words), add_special_tokens=False).ids
            reason = "stop" if stopped else "length"
            if len(ids) > room:
                ids, reason = ids[:room], "length"
            text = self.tok.decode(ids)
            for s in () if b.ignore_stop else stop:
                if s in text:
                    text, reason = text[: text.index(s)], s
                    ids = self.tok.encode(text, add_special_tokens=False).ids
            out.append(Answer(ids, text, reason, thought))
        return out

    def kept(self, prompt: str) -> str:
        """The part of a prompt that reaches the model."""
        words = prompt.split(" ")
        head, tail = self.model.behaviour.keeps or (len(words), 0)
        if head + tail >= len(words):
            return prompt
        return " ".join([*words[:head], *words[len(words) - tail :]])

    def say(self, text: str) -> Answer:
        return Answer(self.tok.encode(text, add_special_tokens=False).ids, text, "stop", [])

    def refuses(self, body: dict[str, Any], prompt: str, returned: str | None) -> str:
        """Why the request can't be answered, or ""."""
        b = self.model.behaviour
        if body.get("tools") and b.tools == "refused":
            return "this model does not support tools"
        if returned is not None and b.tools == "no way back":
            return "unexpected result of a tool"
        size = self.count(prompt)
        if size > b.context:
            return f"the maximum context length is {b.context} tokens, but the prompt has {size}"
        return ""

    def in_pieces(self, arguments: str) -> list[str]:
        """The arguments of a call, as they are streamed."""
        pieces = [arguments[i : i + 5] for i in range(0, len(arguments), 5)]
        return pieces[:-1] if self.model.behaviour.tools == "broken stream" else pieces

    def bill(self, prompt: str, answers: Sequence[Answer], prefix: str | None) -> Bill:
        """``prefix`` is the part of the rendered prompt that may be cached."""
        b = self.model.behaviour
        if b.bills_what_it_keeps:
            prompt = self.kept(prompt)
        reasoning = sum(len(a.thought) for a in answers)
        visible = sum(len(a.ids) for a in answers)
        bill = Bill(self.count(prompt), round(visible * b.overbill) + reasoning, reasoning)
        size = self.count(prefix) if prefix and b.cache else 0
        if size >= b.cache_minimum:
            memory = self._cached[self.requests % len(self._cached)]
            if prefix in memory and b.cache != "write-only":
                bill.cached = size
            else:
                bill.written = size
                memory.add(str(prefix))
        return bill

    # -- requests -------------------------------------------------------------------

    async def list_models(self, request: web.Request) -> web.Response:
        names = [self.name, *self.models]
        return web.json_response(
            {"object": "list", "data": [{"id": name, "object": "model"} for name in names]}
        )

    async def post(self, request: web.Request) -> web.StreamResponse:
        self.in_flight += 1
        self.peak = max(self.peak, self.in_flight)
        try:
            return await self.answer(request)
        finally:
            self.in_flight -= 1

    async def answer(self, request: web.Request) -> web.StreamResponse:
        self.requests += 1
        number = self.requests  # others arrive while this one is being answered
        b = self.model.behaviour
        respond, error = {
            "/v1/chat/completions": (self.chat, self.error),
            "/v1/messages": (self.messages, claude_error),
            "/v1/responses": (self.responses, self.error),
        }[request.path]
        if b.unauthorized:
            return web.json_response(
                {"error": {"message": "Incorrect API key provided", "code": "invalid_api_key"}},
                status=401,
            )
        if request.path == "/v1/messages" and (refusal := self.header_error(request)):
            return refusal
        if b.web_page:
            page = "<!doctype html>\n<html><head><title>Example AI | Home</title></head></html>"
            return web.Response(text=page, content_type="text/html")
        if self.requests <= b.rate_limited:
            return web.json_response(
                {"error": {"message": "Rate limit reached", "type": "requests"}},
                status=429,
                headers={"retry-after-ms": str(b.retry_after_ms), "retry-after": "5"},
            )
        try:
            body = await request.json()
        except json.JSONDecodeError:
            return error(400, "invalid JSON")
        self.bodies.append(body)
        return await respond(request, body, number)

    async def stream(
        self, request: web.Request, events: Any, names: bool = False
    ) -> web.StreamResponse:
        """Send ``(payload, pause after it)`` pairs as server-sent events."""
        response = web.StreamResponse(headers={"Content-Type": "text/event-stream"})
        await response.prepare(request)
        for payload, pause in events:
            data = payload if isinstance(payload, str) else json.dumps(payload)
            name = f"event: {payload['type']}\n" if names else ""
            await response.write(f"{name}data: {data}\n\n".encode())
            if pause:
                await asyncio.sleep(pause)
        return response

    def pieces(self, ids: list[int]) -> list[str]:
        """The text of ``ids``, cut the way it is streamed."""
        out, prev = [], ""
        step = self.model.behaviour.tokens_per_chunk
        for k in range(0, len(ids), step):
            text = self.tok.decode(ids[: k + step])
            out.append(text[len(prev) :])
            prev = text
        return out

    # -- Chat Completions -----------------------------------------------------------

    def error(self, status: int, message: str) -> web.Response:
        if self.model.behaviour.plain_errors:
            return web.Response(status=500, text="internal error")
        return web.json_response(
            {"error": {"message": message, "type": "invalid_request_error"}}, status=status
        )

    def refuse(self, body: dict[str, Any], number: int) -> web.Response | None:
        """The parameter errors of real APIs, word for word, for the ``number``-th request."""
        b = self.model.behaviour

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
            return openai_error(
                "Unsupported parameter: 'max_tokens' is not supported with this model. "
                "Use 'max_completion_tokens' instead.",
                "max_tokens",
                "unsupported_parameter",
            )
        if b.reasoning_params and body.get("temperature", 1) != 1:
            return openai_error(
                f"Unsupported value: 'temperature' does not support {body['temperature']} "
                "with this model. Only the default (1) value is supported.",
                "temperature",
                "unsupported_value",
            )
        if b.positive_temperature and body.get("temperature") == 0:
            return openai_error("temperature must be > 0", "temperature", None)
        limit = body.get("max_completion_tokens", body.get("max_tokens", 10**9))
        if b.budget_error and 0 < limit <= b.reasoning_tokens:
            return openai_error(
                "Could not finish the message because max_tokens or model output limit was "
                "reached. Please try again with higher max_tokens.",
                None,
                None,
            )
        if b.filter_every and number % b.filter_every == 0:
            return openai_error(
                "The response was filtered due to the prompt triggering our content management "
                "policy.",
                "prompt",
                "content_filter",
            )
        if b.no_stop and "stop" in body:
            return openai_error(
                "Unsupported parameter: 'stop' is not supported with this model.",
                "stop",
                "unsupported_parameter",
            )
        return None

    async def chat(
        self, request: web.Request, body: dict[str, Any], number: int
    ) -> web.StreamResponse:
        b = self.model.behaviour
        refusal = self.refuse(body, number)
        if refusal is not None:
            return refusal
        messages = body.get("messages")
        max_tokens = body.get("max_completion_tokens", body.get("max_tokens", 64))
        if not isinstance(messages, list) or not isinstance(max_tokens, int) or max_tokens < 1:
            return self.error(400, "bad request")
        rendered = self.render(messages)
        returned = plain(messages[-1]) if messages[-1]["role"] == "tool" else None
        if why := self.refuses(body, rendered, returned):
            return self.error(400, why)
        if returned is not None:
            [call] = messages[-2]["tool_calls"]
            assert call["id"] == messages[-1]["tool_call_id"]
        answers = self.generate(
            body["model"],
            plain(messages[-1]),
            max_tokens,
            float(body.get("temperature", 1.0)),
            body.get("stop") or (),
            body.get("seed"),
            1 if b.ignore_n else int(body.get("n", 1)),
            body["tools"][0]["function"]["name"] if body.get("tools") else "",
            returned,
        )
        bill = self.bill(rendered, answers, rendered)
        usage: dict[str, Any] = {
            "prompt_tokens": bill.prompt,
            "completion_tokens": bill.completion,
            "total_tokens": bill.prompt + bill.completion + (1 if b.bad_total else 0),
        }
        if b.cache:
            usage["prompt_tokens_details"] = {
                "cached_tokens": bill.cached // 128 * 128,
                "cache_write_tokens": bill.written,
            }
        if b.reasoning_tokens and b.report_reasoning:
            usage["completion_tokens_details"] = {"reasoning_tokens": bill.reasoning}

        def message(answer: Answer) -> dict[str, Any]:
            out: dict[str, Any] = {"role": "assistant", "content": answer.text}
            if b.content_parts:
                parts = [{"type": "text", "text": self.tok.decode(answer.thought)}]
                out["content"] = [
                    {"type": "thinking", "thinking": parts},
                    {"type": "text", "text": answer.text},
                ]
            elif b.return_reasoning and answer.thought:
                out["reasoning_content"] = self.tok.decode(answer.thought)
            if answer.call:
                name, arguments = answer.call
                function = {"name": name, "arguments": arguments}
                call = {"id": f"call_{number}", "type": "function", "function": function}
                out |= {"content": None, "tool_calls": [call]}
            return out

        def reason(answer: Answer) -> str:
            if answer.call and b.tools != "no reason":
                return "tool_calls"
            return "length" if answer.reason == "length" else "stop"

        self._counter += 1
        cid = f"chatcmpl-{self._counter}"
        if not body.get("stream"):
            payload: dict[str, Any] = {
                "id": cid,
                "object": "chat.completion",
                "created": int(time.time()),
                "model": self.name,
                "choices": [
                    {"index": i, "message": message(a), "finish_reason": reason(a)}
                    for i, a in enumerate(answers)
                ],
            }
            if not b.no_usage:
                payload["usage"] = usage
            return web.json_response(payload)

        def chunk(i: int, delta: dict[str, Any], finish: str | None) -> dict[str, Any]:
            return {
                "id": cid,
                "object": "chat.completion.chunk",
                "model": self.name,
                "choices": [{"index": i, "delta": delta, "finish_reason": finish}],
            }

        def events() -> Any:
            if b.azure:
                about_the_prompt = [{"prompt_index": 0, "content_filter_results": {}}]
                yield (
                    {"choices": [], "created": 0, "id": "", "model": "", "object": ""}
                    | {"prompt_filter_results": about_the_prompt},
                    b.ttft,
                )
            for i, answer in enumerate(answers):
                first = {"content": ""} if b.no_role else {"role": "assistant", "content": ""}
                yield chunk(i, first, None), b.ttft
                if answer.call:
                    head = message(answer)["tool_calls"][0]
                    head["function"] = head["function"] | {"arguments": ""}
                    pieces = [{"arguments": piece} for piece in self.in_pieces(answer.call[1])]
                    for piece in [head, *({"function": f} for f in pieces)]:
                        yield chunk(i, {"tool_calls": [{"index": 0} | piece]}, None), 0
                streams = [("content", [] if answer.call else answer.ids)]
                if b.return_reasoning:
                    streams.insert(0, ("reasoning_content", answer.thought))
                for key, ids in streams:
                    for text in self.pieces(ids):
                        yield chunk(i, {key: text}, None), b.chunk_delay
                yield chunk(i, {}, reason(answer)), 0
            if (body.get("stream_options") or {}).get("include_usage") and not b.no_usage:
                last = {"id": cid, "object": "chat.completion.chunk", "choices": []}
                yield last | {"usage": usage}, 0
            if not b.no_done:
                yield "[DONE]", 0

        return await self.stream(request, events())

    # -- Anthropic Messages ---------------------------------------------------------

    def header_error(self, request: web.Request) -> web.Response | None:
        if "anthropic-version" not in request.headers:
            return claude_error(400, "anthropic-version: header is required")
        if self.model.behaviour.bearer_only and "Authorization" not in request.headers:
            return claude_error(401, "invalid x-api-key", "authentication_error")
        return None

    def signature(self, account: int, block: str = "") -> str:
        """A new block's signature, or what the one that starts with ``block`` must be."""
        block = block or f"{self._counter:08d}"
        secret = f"{self.model.seed}|{account}|{block}"
        return block + hashlib.blake2b(secret.encode(), digest_size=24).hexdigest()

    async def count_tokens(self, request: web.Request) -> web.Response:
        if self.model.behaviour.no_count_tokens:
            return claude_error(404, "Not found", "not_found_error")
        if refusal := self.header_error(request):
            return refusal
        body = await request.json()
        if "max_tokens" in body:
            return claude_error(400, "max_tokens: Extra inputs are not permitted")
        off = self.model.behaviour.count_tokens_off_by
        return web.json_response({"input_tokens": self.count(self.render(body["messages"])) + off})

    async def messages(
        self, request: web.Request, body: dict[str, Any], number: int
    ) -> web.StreamResponse:
        b = self.model.behaviour
        account = number % max(1, b.accounts)
        for required in ("max_tokens", "messages"):
            if required not in body:
                return claude_error(400, f"{required}: Field required")
        if not isinstance(body["max_tokens"], int) or body["max_tokens"] < 1:
            # The documentation asks for at least 1 (0 only warms the cache); it gives no wording.
            return claude_error(400, "max_tokens: Input should be greater than or equal to 1")
        known = "model max_tokens messages system stop_sequences stream temperature thinking"
        for key in body:
            if key not in f"{known} output_config metadata tools".split():
                return claude_error(400, f"{key}: Extra inputs are not permitted")
        if b.fixed_temperature and body.get("temperature", 1) != 1:
            # Documented as a 400 without its wording.
            return claude_error(400, "`temperature` is deprecated for this model.")
        for i, m in enumerate(body["messages"]):
            for j, block in enumerate(m["content"] if isinstance(m["content"], list) else ()):
                if block["type"] != "thinking" or b.unsigned:
                    continue
                if block["signature"] != self.signature(account, block["signature"][:8]):
                    return claude_error(
                        400, f"messages.{i}.content.{j}: Invalid `signature` in `thinking` block"
                    )
        system = [{"role": "system", "content": body["system"]}] if body.get("system") else []
        messages = [*system, *body["messages"]]
        rendered = self.render(messages)
        last = messages[-1]["content"]
        returned = None
        if isinstance(last, list) and last[0]["type"] == "tool_result":
            returned = plain(messages[-1])
            made = [block for block in messages[-2]["content"] if block["type"] == "tool_use"]
            assert [block["id"] for block in made] == [last[0]["tool_use_id"]]
        if why := self.refuses(body, rendered, returned):
            return claude_error(400, why)
        prefix = None
        for m in messages:
            for k, block in enumerate(m["content"] if isinstance(m["content"], list) else ()):
                if "cache_control" in block:
                    prefix = self.render([{**m, "content": m["content"][: k + 1]}])
        answer = self.generate(
            body["model"],
            plain(messages[-1]),
            body["max_tokens"],
            float(body.get("temperature", 1.0)),
            body.get("stop_sequences") or (),
            tool=body["tools"][0]["name"] if body.get("tools") else "",
            returned=returned,
        )[0]
        bill = self.bill(rendered, [answer], prefix)
        usage: dict[str, Any] = {
            "input_tokens": bill.prompt - bill.cached - bill.written,
            "cache_creation_input_tokens": bill.written,
            "cache_read_input_tokens": bill.cached,
            "output_tokens": bill.completion,
        }
        if b.reasoning_tokens and b.report_reasoning:
            usage["output_tokens_details"] = {"thinking_tokens": bill.reasoning}
        thinking = self.tok.decode(answer.thought) if b.return_reasoning else ""
        stop = {"stop_reason": "stop_sequence", "stop_sequence": answer.reason}
        if answer.reason in ("stop", "length", "tool"):
            reason = {"length": "max_tokens", "tool": "tool_use"}.get(answer.reason, "end_turn")
            if b.tools == "no reason":
                reason = "end_turn"
            stop = {"stop_reason": reason, "stop_sequence": None}
        content: list[dict[str, Any]] = []
        if answer.thought:
            signature = self.signature(account)
            content.append({"type": "thinking", "thinking": thinking, "signature": signature})
        if answer.call:
            name, arguments = answer.call
            block = {"type": "tool_use", "id": f"toolu_{number}", "name": name}
            content.append(block | {"input": json.loads(arguments)})
        elif answer.text or not answer.thought:
            content.append({"type": "text", "text": answer.text})
        self._counter += 1
        message = {
            "id": f"msg_{self._counter}",
            "type": "message",
            "role": "assistant",
            "model": self.name,
        }
        if not body.get("stream"):
            return web.json_response(message | {"content": content, **stop, "usage": usage})

        def events() -> Any:
            early = {"content": [], "stop_reason": None, "stop_sequence": None}
            begun = message | early | {"usage": usage | {"output_tokens": 1}}
            yield {"type": "message_start", "message": begun}, b.ttft
            for i, block in enumerate(content):
                empty = {k: "" for k in block if k != "type"} | {"type": block["type"]}
                if answer.call and block["type"] == "tool_use":
                    empty = block | {"input": {}}
                yield {"type": "content_block_start", "index": i, "content_block": empty}, 0
                if i == 0:
                    yield {"type": "ping"}, 0
                if block["type"] == "thinking":
                    deltas = [{"type": "thinking_delta", "thinking": thinking}]
                    deltas.append({"type": "signature_delta", "signature": block["signature"]})
                elif answer.call:
                    pieces = self.in_pieces(answer.call[1])
                    deltas = [{"type": "input_json_delta", "partial_json": p} for p in pieces]
                else:
                    texts = self.pieces(answer.ids)
                    deltas = [{"type": "text_delta", "text": text} for text in texts]
                for delta in deltas:
                    yield (
                        {"type": "content_block_delta", "index": i, "delta": delta},
                        b.chunk_delay,
                    )
                if not b.wrong_events:
                    yield {"type": "content_block_stop", "index": i}, 0
            final = {k: v for k, v in usage.items() if k.startswith("output")}
            yield {"type": "message_delta", "delta": stop, "usage": final}, 0
            yield {"type": "message_stop"}, 0

        return await self.stream(request, events(), names=True)

    # -- OpenAI Responses -----------------------------------------------------------

    async def responses(
        self, request: web.Request, body: dict[str, Any], number: int
    ) -> web.StreamResponse:
        b = self.model.behaviour
        if "input" not in body:
            return openai_error(
                "Missing required parameter: 'input'.", "input", "missing_required_parameter"
            )
        limit = body.get("max_output_tokens", 10**6)
        if not isinstance(limit, int) or limit < 16:
            return openai_error(
                "Invalid 'max_output_tokens': integer below minimum value. Expected a value >= "
                f"16, but got {limit} instead.",
                "max_output_tokens",
                "integer_below_min_value",
            )
        for key in body:
            if key in ("max_tokens", "messages", "stop", "seed", "n", "stream_options"):
                return openai_error(f"Unknown parameter: '{key}'.", key, "unknown_parameter")
        if b.reasoning_params and "temperature" in body:
            return openai_error(
                "Unsupported parameter: 'temperature' is not supported with this model.",
                "temperature",
                None,
            )
        messages = body["input"]
        if isinstance(messages, str):
            messages = [{"role": "user", "content": messages}]
        rendered = self.render(messages)
        returned = None
        if messages[-1].get("type") == "function_call_output":
            returned = plain(messages[-1])
            assert messages[-2]["call_id"] == messages[-1]["call_id"]
        if why := self.refuses(body, rendered, returned):
            return openai_error(why, None, None)
        answer = self.generate(
            body["model"],
            plain(messages[-1]),
            limit,
            float(body.get("temperature", 1.0)),
            tool=body["tools"][0]["name"] if body.get("tools") else "",
            returned=returned,
        )[0]
        bill = self.bill(rendered, [answer], rendered)
        usage = {
            "input_tokens": bill.prompt,
            "input_tokens_details": {
                "cached_tokens": bill.cached // 128 * 128,
                "cache_write_tokens": bill.written,
            },
            "output_tokens": bill.completion,
            "output_tokens_details": {"reasoning_tokens": bill.reasoning},
            "total_tokens": bill.prompt + bill.completion + (1 if b.bad_total else 0),
        }
        cut = answer.reason == "length"
        self._counter += 1
        output: list[dict[str, Any]] = []
        if answer.thought:
            summary = [{"type": "summary_text", "text": self.tok.decode(answer.thought)}]
            summary = summary if b.return_reasoning else []
            output.append({"id": "rs_1", "type": "reasoning", "summary": summary})
        if answer.call:
            name, arguments = answer.call
            called = {"id": "fc_1", "type": "function_call", "call_id": f"call_{number}"}
            output.append(called | {"name": name, "arguments": arguments, "status": "completed"})
        part = {"type": "output_text", "text": answer.text, "annotations": [], "logprobs": []}
        if answer.text:
            status = "incomplete" if cut else "completed"
            output.append(
                {"id": "msg_1", "type": "message", "status": status, "role": "assistant"}
                | {"content": [part]}
            )
        response = {
            "id": f"resp_{self._counter}",
            "object": "response",
            "created_at": int(time.time()),
            "status": "incomplete" if cut else "completed",
            "error": None,
            "incomplete_details": {"reason": "max_output_tokens"} if cut else None,
            "model": self.name,
            "output": output,
            "store": body.get("store", True),
            "usage": usage,
        }
        if b.no_usage:
            response["usage"] = None
        if not body.get("stream"):
            return web.json_response(response)

        def events() -> Any:
            begun = response | {"status": "in_progress", "output": [], "usage": None}
            begun["incomplete_details"] = None
            yield {"type": "response.created", "response": begun}, 0
            yield {"type": "response.in_progress", "response": begun}, b.ttft
            for i, item in enumerate(output):
                where = {"item_id": item["id"], "output_index": i}
                added = {k: v for k, v in item.items() if k != "content"}
                if answer.call and item["type"] == "function_call":
                    added["arguments"] = ""
                yield {"type": "response.output_item.added", "output_index": i, "item": added}, 0
                if answer.call and item["type"] == "function_call":
                    kind = "response.function_call_arguments"
                    for piece in self.in_pieces(item["arguments"]):
                        yield {"type": f"{kind}.delta", "delta": piece} | where, 0
                    yield {"type": f"{kind}.done", "arguments": item["arguments"]} | where, 0
                if item["type"] == "message":
                    where["content_index"] = 0
                    empty = part | {"text": ""}
                    yield {"type": "response.content_part.added", "part": empty} | where, 0
                    for text in self.pieces(answer.ids):
                        yield (
                            {"type": "response.output_text.delta", "delta": text} | where,
                            b.chunk_delay,
                        )
                    done = {"type": "response.output_text.done", "text": answer.text}
                    yield done | where, 0
                    yield {"type": "response.content_part.done", "part": part} | where, 0
                yield {"type": "response.output_item.done", "output_index": i, "item": item}, 0
            if not b.no_done:
                yield {"type": f"response.{response['status']}", "response": response}, 0

        numbered = (
            (event | {"sequence_number": k}, pause) for k, (event, pause) in enumerate(events())
        )
        return await self.stream(request, numbered, names=True)


def plain(message: dict[str, Any]) -> str:
    """The text of a message, whose content may be a list of blocks, or of a tool's result."""
    content = message.get("content") or message.get("output") or message.get("text") or ""
    return content if isinstance(content, str) else "".join(map(plain, content))


def openai_error(message: str, param: str | None, code: str | None) -> web.Response:
    error = {"message": message, "type": "invalid_request_error", "param": param}
    return web.json_response({"error": error | {"code": code}}, status=400)


def claude_error(status: int, message: str, kind: str = "invalid_request_error") -> web.Response:
    error = {"type": kind, "message": message}
    return web.json_response(
        {"type": "error", "error": error, "request_id": "req_1"}, status=status
    )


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
