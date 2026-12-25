"""A made-up relay to audit, without a key and without a network.

It sells one model and serves another.  What it answers to the questions of the library is drawn
from what the other model really answered in the public data, and billed as that model's hosts
billed it, plus a prompt that the relay adds to every request.  It also cuts long prompts.  The
rest is a stand-in: enough of the Chat Completions API to be audited, with a fixed story for a
model.
"""

from __future__ import annotations

import json
import random
import re
from collections import Counter
from collections.abc import AsyncIterator, Iterator
from typing import Any

import httpx

from .known import Library, library
from .language import say

URL = "https://relay.example/v1"
SOLD = "claude-opus-4.8"
SERVED = "anthropic/claude-haiku-4.5"
HIDDEN = 412  # tokens of the prompt that it adds
KEPT = 9_000  # tokens at the end of a long prompt that it passes on

STORY = (
    "The keeper climbed the stairs of the lighthouse every evening and lit the lamp. Below him "
    "the sea threw itself against the rocks, and the wind carried the salt up to the gallery. "
    "He had counted the steps so often that his feet knew them by heart. One night a small boat "
    "came out of the fog without a light, and he rang the bell until his arms were tired. In the "
    "morning a woman stood at the door with a basket of bread and a map of an island that he had "
    "never seen. She said that the island was looking for its keeper. He laughed, but he kept the "
    "map, and when the winter storms were over he painted the boat blue and learned the names of "
    "the stars again. "
)


def note() -> str:
    """What has to stand above the report of such an audit."""
    return say(
        "A demonstration without a network: {host} is made up, and its answers are those of "
        "{model} in public data.",
        host=httpx.URL(URL).host,
        model=SERVED.partition("/")[2],
    )


CODE = r"The code of box (\d+) is (\d+)\.\s"  # as the check for long prompts writes them


def tokens(text: str) -> list[str]:
    """The stand-in's tokenizer: a word or a sign, and the space in front of it."""
    return re.findall(r"\s*\w+|\s*[^\w\s]|\s+$", text)


class StandIn:
    """Answers requests like an endpoint: ``httpx.MockTransport(StandIn(...))``."""

    def __init__(
        self,
        served: str = SERVED,
        *,
        hidden: int = 0,
        kept: int = 10**9,
        caches: bool = True,
        known: Library | None = None,
    ) -> None:
        self.known = known or library()
        self.model = self.known.models[served]
        self.hidden = hidden
        self.kept = kept
        self.caches = caches
        self.places = {(q.system, q.text): i for i, q in enumerate(self.known.questions)}
        self.asked: Counter[str] = Counter()
        self.seen: set[str] = set()
        self.requests: list[dict[str, Any]] = []

    async def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"object": "list", "data": [{"id": self.model.name}]})
        if not request.url.path.endswith("/chat/completions"):
            return _error(404, f"no such address: {request.url.path}")
        try:
            body = json.loads(request.content)
        except ValueError:
            return _error(400, "the body is not valid JSON")
        limit = body.get("max_tokens", 1024)
        if not isinstance(body.get("messages"), list) or not isinstance(limit, int) or limit < 1:
            return _error(400, "messages is missing, or max_tokens is not a positive number")
        self.requests.append(body)
        return self.respond(body, limit)

    # -- the model -------------------------------------------------------------------

    def answer(self, body: dict[str, Any], prompt: str, place: int | None) -> str:
        """What the model says, before anything cuts it short."""
        greedy = body.get("temperature") == 0
        self.asked[prompt] += 1  # the n-th time has its own answer, in whatever order they come
        seed = body.get("seed") or self.asked[prompt]
        rng = random.Random(f"{prompt}|{seed}|{greedy}")
        if place is not None and self.model.answers[place]:
            answers = self.model.answers[place]
            if greedy:
                return answers.most_common(1)[0][0]
            return rng.choices(list(answers), list(answers.values()))[0]
        if codes := re.findall(CODE, "".join(tokens(prompt)[-self.kept :])):
            return "\n".join(f"box {box}: {code}" for box, code in codes)
        if body["messages"][-1]["role"] == "tool":
            return f"The tool says {body['messages'][-1]['content']}."
        sentences = STORY.split(". ")[:-1]
        if not greedy:
            rng.shuffle(sentences)
        return ". ".join(sentences * 3) + "."

    def bill(self, prompt: str, place: int | None) -> int:
        """Tokens of the prompt: as the model's own hosts count, if they were asked the same."""
        for tokenizer, added in self.model.bills if place is not None else ():
            count = self.known.tokenizers[tokenizer].get(place or 0)
            if count is not None:
                return count + added + self.hidden
        return len(tokens(prompt)) + 7 + self.hidden

    # -- the API ---------------------------------------------------------------------

    def respond(self, body: dict[str, Any], limit: int) -> httpx.Response:
        texts = {m["role"]: str(m["content"]) for m in body["messages"]}
        place = self.places.get((texts.get("system", ""), texts.get("user", "")))
        prompt = "\n".join(str(m["content"]) for m in body["messages"])
        choices, used = [], 0
        if body.get("tools") and body["messages"][-1]["role"] == "user":
            station = re.search(r"station (\w+)", prompt)
            choices.append(_call(body["tools"][0], {"station": station[1] if station else ""}))
            used = 20
        for i in range(0 if choices else body.get("n", 1)):
            text, reason = self.answer(body, prompt, place), "stop"
            for stop in body.get("stop", ()):
                text = text.partition(stop)[0]
            if len(tokens(text)) > limit:
                text, reason = "".join(tokens(text)[:limit]), "length"
            used += len(tokens(text))
            message = {"role": "assistant", "content": text}
            choices.append({"index": i, "message": message, "finish_reason": reason})
        size = self.bill(prompt, place)
        cached = size if self.caches and prompt in self.seen and size >= 1024 else 0
        self.seen.add(prompt)
        usage = {
            "prompt_tokens": size,
            "completion_tokens": used,
            "total_tokens": size + used,
            "prompt_tokens_details": {"cached_tokens": cached // 128 * 128},
        }
        head = {"id": f"chatcmpl-{sum(self.asked.values())}", "model": body["model"]}
        if not body.get("stream"):
            payload = head | {"object": "chat.completion", "choices": choices, "usage": usage}
            return httpx.Response(200, json=payload)
        head["object"] = "chat.completion.chunk"
        events = [head | {"choices": [c]} for c in _chunks(choices[0])]
        if (body.get("stream_options") or {}).get("include_usage"):
            events.append(head | {"choices": [], "usage": usage})
        return httpx.Response(200, stream=_Events([*map(json.dumps, events), "[DONE]"]))


def _call(tool: dict[str, Any], arguments: dict[str, Any]) -> dict[str, Any]:
    """The answer of a model that wants to use ``tool``."""
    function = {"name": tool["function"]["name"], "arguments": json.dumps(arguments)}
    call = {"id": "call_1", "type": "function", "function": function}
    message = {"role": "assistant", "content": None, "tool_calls": [call]}
    return {"index": 0, "message": message, "finish_reason": "tool_calls"}


def _chunks(choice: dict[str, Any]) -> Iterator[dict[str, Any]]:
    yield {"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}
    for call in choice["message"].get("tool_calls", ()):
        name, arguments = call["function"]["name"], call["function"]["arguments"]
        pieces = [call | {"function": {"name": name, "arguments": ""}}]
        pieces += [{"function": {"arguments": piece}} for piece in tokens(arguments)]
        for piece in pieces:
            delta = {"tool_calls": [{"index": 0, **piece}]}
            yield {"index": 0, "delta": delta, "finish_reason": None}
    for token in tokens(choice["message"]["content"] or ""):
        yield {"index": 0, "delta": {"content": token}, "finish_reason": None}
    yield {"index": 0, "delta": {}, "finish_reason": choice["finish_reason"]}


def _error(status: int, message: str) -> httpx.Response:
    error = {"message": message, "type": "invalid_request_error"}
    return httpx.Response(status, json={"error": error})


class _Events(httpx.AsyncByteStream):
    def __init__(self, events: list[str]) -> None:
        self.events = events

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for event in self.events:
            yield f"data: {event}\n\n".encode()


def relay() -> httpx.MockTransport:
    """The relay that ``whichmodel demo`` audits."""
    return httpx.MockTransport(StandIn(hidden=HIDDEN, kept=KEPT, caches=False))
