"""The API formats that LLM endpoints speak, each reduced to one ``Completion``.

``openai``
    Chat Completions, which almost every provider offers.
``anthropic``
    Anthropic's Messages API: Claude, and the relays Claude Code is pointed at.
``responses``
    OpenAI's Responses API: its newer models, and the relays Codex is pointed at.

The rest of whichmodel describes a request once, in the words of Chat
Completions (``max_tokens``, ``temperature``, ``stop``), and a ``Wire`` turns
it into the body its format wants.  What a format has no words for (``seed``
in the Messages API) is left out rather than sent to be refused.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

REASONING_FIELDS = ("reasoning_content", "reasoning", "thinking")  # DeepSeek/vLLM, OpenRouter, ...


@dataclass
class Completion:
    """One completion, streamed or not, whatever format it came in."""

    text: str
    finish_reason: str | None  # as the endpoint calls it: "stop", "end_turn", "completed", ...
    prompt_tokens: int | None  # the whole prompt, also what came from a cache
    completion_tokens: int | None  # reasoning tokens included, as billed
    cached_tokens: int | None = None  # prompt tokens read from a cache
    reasoning_tokens: int | None = None  # as reported by the endpoint
    reasoning: str = ""  # reasoning text, when the endpoint returns it
    latency: float = 0.0  # seconds until the response was complete
    ttft: float | None = None  # seconds until the first content arrived (streaming)
    chunk_times: list[float] = field(default_factory=list)  # arrival time of each content chunk
    chunk_texts: list[str] = field(default_factory=list)
    events: list[Any] = field(default_factory=list)  # parsed SSE payloads, "[DONE]" included
    choices: list[dict[str, Any]] = field(default_factory=list)
    raw: dict[str, Any] | None = None
    written_tokens: int | None = None  # prompt tokens written to a cache
    reasoned: bool = False  # it shows that the model reasoned, even without the text of it
    cut_off: bool = False  # it ended at the token limit


@dataclass
class Call:
    """A tool that the model wants to use."""

    name: str
    arguments: str  # JSON, as the model wrote it
    id: str


@dataclass
class Stream:
    """What the events of a stream have said so far."""

    texts: list[str] = field(default_factory=list)
    thoughts: list[str] = field(default_factory=list)
    finish: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)
    reasoned: bool = False


def _content(value: Any) -> tuple[str, str]:
    """``(visible text, reasoning)`` in the ``content`` of a message or delta.

    It is a string, except from Mistral's reasoning models, which send a list of
    ``{"type": "text", "text": ...}`` and ``{"type": "thinking", "thinking": [...]}`` chunks.
    """
    if isinstance(value, str):
        return value, ""
    text = thought = ""
    for part in value if isinstance(value, list) else ():
        if not isinstance(part, dict):
            continue
        if part.get("type") == "thinking":
            thought += _content(part.get("thinking"))[0]
        elif isinstance(part.get("text"), str):
            text += part["text"]
    return text, thought


def _reasoning(part: Mapping[str, Any]) -> str:
    for key in REASONING_FIELDS:
        value = part.get(key)
        if isinstance(value, str) and value:
            return value
    return ""


def _dict(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else {}


def _dicts(value: Any) -> list[dict[str, Any]]:
    return [v for v in value if isinstance(v, dict)] if isinstance(value, list) else []


def _count(value: Any) -> int | None:
    """A number of tokens, if it is one."""
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def _system(messages: Sequence[Mapping[str, Any]]) -> str:
    return "\n\n".join(str(m["content"]) for m in messages if m["role"] == "system")


class Wire:
    """OpenAI's Chat Completions, and what the other formats have in common with it."""

    name = "openai"
    title = "OpenAI Chat Completions"
    path = "chat/completions"
    cut_offs: tuple[str, ...] = ("length",)  # how the format says that the token limit was reached
    calls_tool = "tool_calls"  # and that the model waits for a tool

    def root(self, base_url: str) -> str:
        """Where ``path`` hangs off.  A pasted address may already end in the path itself."""
        root = base_url.rstrip("/")
        return root.removesuffix(f"/{self.path}")

    def headers(self, key: str | None) -> dict[str, str]:
        return {"Authorization": f"Bearer {key}"} if key else {}

    def body(
        self, model: str, messages: Sequence[Mapping[str, Any]], params: Mapping[str, Any]
    ) -> dict[str, Any]:
        return {"model": model, "messages": list(messages), **params}

    def usage(self, usage: Mapping[str, Any]) -> dict[str, Any]:
        """The token counts of a ``Completion``."""
        prompt, completion = (
            _dict(usage.get(f"{side}_tokens_details")) for side in ("prompt", "completion")
        )
        return {
            "prompt_tokens": usage.get("prompt_tokens"),
            "completion_tokens": usage.get("completion_tokens"),
            # DeepSeek has a name of its own for it.
            "cached_tokens": prompt.get("cached_tokens", usage.get("prompt_cache_hit_tokens")),
            "written_tokens": prompt.get("cache_write_tokens"),
            "reasoning_tokens": completion.get("reasoning_tokens"),
        }

    def read(self, payload: dict[str, Any]) -> Completion:
        """A response that was not streamed."""
        choices = _dicts(payload.get("choices"))
        first = choices[0] if choices else {}
        message = _dict(first.get("message"))
        text, thought = _content(message.get("content"))
        return self.completion(
            text, first.get("finish_reason"), payload, _reasoning(message) or thought, choices
        )

    def completion(
        self,
        text: str,
        finish: str | None,
        payload: dict[str, Any],
        reasoning: str = "",
        choices: list[dict[str, Any]] | None = None,
        reasoned: bool = False,
    ) -> Completion:
        billed = self.usage(_dict(payload.get("usage")))
        usage: dict[str, Any] = {name: _count(value) for name, value in billed.items()}
        out = Completion(
            text=text,
            finish_reason=finish,
            reasoning=reasoning,
            choices=choices or [],
            raw=payload,
            cut_off=finish in self.cut_offs,
            **usage,
        )
        out.reasoned = reasoned or bool(out.reasoning or out.reasoning_tokens)
        return out

    def feed(self, stream: Stream, event: dict[str, Any]) -> str:
        """Take in one event of a stream; returns the visible text it adds."""
        if event.get("usage"):
            stream.usage = _dict(event["usage"])
        added = ""
        for choice in _dicts(event.get("choices")):
            if choice.get("index", 0) != 0:
                continue
            piece, thought = self.delta(choice)
            added += piece
            if thought:
                stream.thoughts.append(thought)
            stream.finish = choice.get("finish_reason") or stream.finish
        return added

    def delta(self, choice: dict[str, Any]) -> tuple[str, str]:
        delta = _dict(choice.get("delta"))
        piece, thought = _content(delta.get("content"))
        return piece, _reasoning(delta) or thought

    def finish(self, stream: Stream) -> Completion:
        """The completion that the events added up to."""
        payload = {"usage": stream.usage}
        thoughts = "".join(stream.thoughts)
        out = self.completion(
            "".join(stream.texts), stream.finish, payload, thoughts, reasoned=stream.reasoned
        )
        out.raw = None
        return out

    # -- tools --

    def tool(self, name: str, about: str, parameters: Mapping[str, Any]) -> dict[str, Any]:
        """A tool that the model may use; ``parameters`` is a JSON schema."""
        function = {"name": name, "description": about, "parameters": parameters}
        return {"type": "function", "function": function}

    def calls(self, payload: Mapping[str, Any]) -> list[Call]:
        """The tools that a response wants to use."""
        choices = _dicts(payload.get("choices"))
        message = _dict(choices[0].get("message")) if choices else {}
        return [_function_call(call) for call in _dicts(message.get("tool_calls"))]

    def streamed_calls(self, events: Sequence[Any]) -> list[Call]:
        """The same from the events of a stream, which carry the arguments in pieces."""
        found: dict[Any, Call] = {}
        for event in _dicts(list(events)):
            for choice in _dicts(event.get("choices")):
                for piece in _dicts(_dict(choice.get("delta")).get("tool_calls")):
                    new = _function_call(piece)
                    call = found.setdefault(piece.get("index"), Call("", "", ""))
                    call.name += new.name
                    call.arguments += new.arguments
                    call.id = call.id or new.id
        return list(found.values())

    def answer_call(
        self, payload: Mapping[str, Any], call: Call, text: str
    ) -> list[dict[str, Any]]:
        """What a conversation goes on with: the model's message, unchanged, and the result."""
        result = {"role": "tool", "tool_call_id": call.id, "content": text}
        return [payload["choices"][0]["message"], result]


def _function_call(call: Mapping[str, Any]) -> Call:
    function = _dict(call.get("function"))
    name, arguments = function.get("name"), function.get("arguments")
    return Call(str(name or ""), str(arguments or ""), str(call.get("id") or ""))


class Text(Wire):
    """OpenAI's old text completions, ``/v1/completions``."""

    path = "completions"

    def read(self, payload: dict[str, Any]) -> Completion:
        choices = _dicts(payload.get("choices"))
        first = choices[0] if choices else {}
        return self.completion(
            _content(first.get("text"))[0], first.get("finish_reason"), payload, choices=choices
        )

    def delta(self, choice: dict[str, Any]) -> tuple[str, str]:
        return _content(choice.get("text"))


class Messages(Wire):
    """Anthropic's Messages API."""

    name = "anthropic"
    title = "Anthropic Messages"
    path = "messages"
    cut_offs = ("max_tokens", "model_context_window_exceeded")
    calls_tool = "tool_use"
    # Version 2026-10-21 refuses temperature on every model; this one still takes it on some.
    version = "2023-06-01"

    def root(self, base_url: str) -> str:
        """Claude Code's ``ANTHROPIC_BASE_URL`` has no ``/v1``; people paste it either way."""
        root = super().root(base_url)
        return root if root.endswith("/v1") else f"{root}/v1"

    def headers(self, key: str | None) -> dict[str, str]:
        return {"anthropic-version": self.version} | ({"x-api-key": key} if key else {})

    def body(
        self, model: str, messages: Sequence[Mapping[str, Any]], params: Mapping[str, Any]
    ) -> dict[str, Any]:
        rest = {k: v for k, v in params.items() if k not in ("seed", "n", "stream_options")}
        body = {
            "model": model,
            "max_tokens": rest.pop("max_tokens", 1024),  # required
            "messages": [m for m in messages if m["role"] != "system"],
        }
        if system := _system(messages):
            body["system"] = system
        if "stop" in rest:
            body["stop_sequences"] = rest.pop("stop")
        if rest.get("temperature") == 1:  # the default, and newer models refuse any other
            del rest["temperature"]
        return body | rest

    def usage(self, usage: Mapping[str, Any]) -> dict[str, Any]:
        """``input_tokens`` leaves out what was written to the cache or read from it."""
        fresh = _count(usage.get("input_tokens"))
        written = _count(usage.get("cache_creation_input_tokens"))
        cached = _count(usage.get("cache_read_input_tokens"))
        details = _dict(usage.get("output_tokens_details"))
        return {
            "prompt_tokens": None if fresh is None else fresh + (written or 0) + (cached or 0),
            "completion_tokens": usage.get("output_tokens"),
            "cached_tokens": cached,
            "written_tokens": written,
            "reasoning_tokens": details.get("thinking_tokens"),
        }

    def read(self, payload: dict[str, Any]) -> Completion:
        blocks = _dicts(payload.get("content"))
        return self.completion(
            "".join(str(b.get("text", "")) for b in blocks if b.get("type") == "text"),
            payload.get("stop_reason"),
            payload,
            "".join(str(b.get("thinking", "")) for b in blocks if b.get("type") == "thinking"),
            # The newest models return their thinking as a block with a signature and no text.
            reasoned=any(b.get("type") in ("thinking", "redacted_thinking") for b in blocks),
        )

    def feed(self, stream: Stream, event: dict[str, Any]) -> str:
        kind = event.get("type")
        usage = _dict(event.get("usage"))
        if kind == "message_start":
            usage = _dict(_dict(event.get("message")).get("usage"))
        # The counts are cumulative: a later event's replace the earlier ones.
        stream.usage |= {k: v for k, v in usage.items() if v is not None}
        if kind == "message_delta":
            stream.finish = _dict(event.get("delta")).get("stop_reason") or stream.finish
        elif kind == "content_block_start":
            block = _dict(event.get("content_block"))
            stream.reasoned |= block.get("type") in ("thinking", "redacted_thinking")
            return str(block.get("text") or "")
        elif kind == "content_block_delta":
            delta = _dict(event.get("delta"))
            if delta.get("type") == "thinking_delta" and delta.get("thinking"):
                stream.thoughts.append(str(delta["thinking"]))
            elif delta.get("type") == "text_delta":
                return str(delta.get("text") or "")
        return ""

    def tool(self, name: str, about: str, parameters: Mapping[str, Any]) -> dict[str, Any]:
        return {"name": name, "description": about, "input_schema": parameters}

    def calls(self, payload: Mapping[str, Any]) -> list[Call]:
        return [
            Call(str(b.get("name")), json.dumps(b.get("input")), str(b.get("id")))
            for b in _dicts(payload.get("content"))
            if b.get("type") == "tool_use"
        ]

    def streamed_calls(self, events: Sequence[Any]) -> list[Call]:
        found: dict[Any, Call] = {}
        for event in _dicts(list(events)):
            block, delta = _dict(event.get("content_block")), _dict(event.get("delta"))
            if block.get("type") == "tool_use":
                found[event.get("index")] = Call(str(block.get("name")), "", str(block.get("id")))
            elif delta.get("type") == "input_json_delta" and event.get("index") in found:
                found[event["index"]].arguments += str(delta.get("partial_json") or "")
        return list(found.values())

    def answer_call(
        self, payload: Mapping[str, Any], call: Call, text: str
    ) -> list[dict[str, Any]]:
        result = {"type": "tool_result", "tool_use_id": call.id, "content": text}
        return [
            {"role": "assistant", "content": payload["content"]},
            {"role": "user", "content": [result]},
        ]


class Responses(Wire):
    """OpenAI's Responses API."""

    name = "responses"
    title = "OpenAI Responses"
    path = "responses"
    cut_offs = ("max_output_tokens",)
    calls_tool = "completed"  # the call itself is the only sign of it

    def body(
        self, model: str, messages: Sequence[Mapping[str, Any]], params: Mapping[str, Any]
    ) -> dict[str, Any]:
        unknown = ("seed", "n", "stop", "stream_options")
        rest = {k: v for k, v in params.items() if k not in unknown}
        body: dict[str, Any] = {"model": model, "input": list(messages), "store": False}
        if "max_tokens" in rest:
            body["max_output_tokens"] = max(16, rest.pop("max_tokens"))  # the smallest it takes
        if rest.get("temperature") == 1:  # the default, and reasoning models refuse any other
            del rest["temperature"]
        return body | rest

    def usage(self, usage: Mapping[str, Any]) -> dict[str, Any]:
        prompt = _dict(usage.get("input_tokens_details"))
        output = _dict(usage.get("output_tokens_details"))
        return {
            "prompt_tokens": usage.get("input_tokens"),
            "completion_tokens": usage.get("output_tokens"),
            "cached_tokens": prompt.get("cached_tokens"),
            "written_tokens": prompt.get("cache_write_tokens"),
            "reasoning_tokens": output.get("reasoning_tokens"),
        }

    def read(self, payload: dict[str, Any]) -> Completion:
        text, thoughts, reasoned = "", "", False
        for item in _dicts(payload.get("output")):
            parts = _dicts(item.get("content"))
            if item.get("type") == "reasoning":
                reasoned = True
                parts = parts or _dicts(item.get("summary"))
                thoughts += "".join(str(p.get("text", "")) for p in parts)
            elif item.get("type") == "message":
                text += "".join(str(p.get("text", p.get("refusal", ""))) for p in parts)
        reason = _dict(payload.get("incomplete_details")).get("reason")
        return self.completion(
            text, reason or payload.get("status"), payload, thoughts, reasoned=reasoned
        )

    def feed(self, stream: Stream, event: dict[str, Any]) -> str:
        kind = str(event.get("type"))
        if kind in ("response.output_text.delta", "response.refusal.delta"):
            return str(event.get("delta") or "")
        if kind in ("response.reasoning_text.delta", "response.reasoning_summary_text.delta"):
            stream.thoughts.append(str(event.get("delta") or ""))
        elif kind == "response.output_item.added":
            stream.reasoned |= _dict(event.get("item")).get("type") == "reasoning"
        elif kind in ("response.completed", "response.incomplete"):
            whole = _dict(event.get("response"))
            stream.usage = _dict(whole.get("usage"))
            stream.finish = self.read(whole).finish_reason
        return ""

    def tool(self, name: str, about: str, parameters: Mapping[str, Any]) -> dict[str, Any]:
        head = {"type": "function", "name": name, "description": about}
        return head | {"parameters": parameters, "strict": True}

    def calls(self, payload: Mapping[str, Any]) -> list[Call]:
        return [
            Call(str(i.get("name")), str(i.get("arguments") or ""), str(i.get("call_id")))
            for i in _dicts(payload.get("output"))
            if i.get("type") == "function_call"
        ]

    def streamed_calls(self, events: Sequence[Any]) -> list[Call]:
        found: dict[Any, Call] = {}
        for event in _dicts(list(events)):
            item, place = _dict(event.get("item")), event.get("output_index")
            if item.get("type") == "function_call" and place not in found:
                found[place] = Call(str(item.get("name")), "", str(item.get("call_id")))
            elif event.get("type") == "response.function_call_arguments.delta" and place in found:
                found[place].arguments += str(event.get("delta") or "")
        return list(found.values())

    def answer_call(
        self, payload: Mapping[str, Any], call: Call, text: str
    ) -> list[dict[str, Any]]:
        result = {"type": "function_call_output", "call_id": call.id, "output": text}
        return [*payload["output"], result]


WIRES: dict[str, Wire] = {w.name: w for w in (Wire(), Messages(), Responses())}


# -- errors inside a response that claims success -----------------------------

# The Claude API names the kind of an error where OpenAI's gives a status.
_STATUS_OF = {
    "invalid_request_error": 400,
    "authentication_error": 401,
    "billing_error": 402,
    "permission_error": 403,
    "not_found_error": 404,
    "request_too_large": 413,
    "rate_limit_error": 429,
    "rate_limit_exceeded": 429,
    "api_error": 500,
    "server_error": 500,
    "timeout_error": 504,
    "overloaded_error": 529,
}


def embedded_error(payload: Any) -> tuple[int, str] | None:
    """``(status, body)`` of a failure reported inside a 200 response or in mid-stream."""
    if not isinstance(payload, dict):
        return None
    if payload.get("type") == "response.failed":
        payload = _dict(payload.get("response"))
    error = payload.get("error")
    if payload.get("type") == "error" and not error:  # the Responses API's own error event
        error = {k: payload.get(k) for k in ("message", "code", "param")}
    if not error or not isinstance(error, (dict, str)):
        return None
    if any(payload.get(key) for key in ("choices", "content", "output")):
        return None
    status = 502
    for value in (error.get("code"), error.get("type")) if isinstance(error, dict) else ():
        if isinstance(value, int) and 400 <= value < 600:
            status = value
            break
        if isinstance(value, str) and value in _STATUS_OF:
            status = _STATUS_OF[value]
            break
    return status, json.dumps({"error": error}, ensure_ascii=False)
