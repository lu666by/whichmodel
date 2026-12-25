r"""How often does the check for long prompts find a cut, and see one where there is none?

Repeats the check at one endpoint, first with prompts that arrive whole, and then without a part of
every long one, as if a relay had cut it out and billed it all the same.  For a model on this
computer:

    nanoserve serve HuggingFaceTB/SmolLM2-360M-Instruct --device cuda
    python benchmarks/long_prompts.py http://127.0.0.1:8000/v1 HuggingFaceTB/SmolLM2-360M-Instruct \
        --room 1024

Small models are the hard case: they overlook things, and some of their answers never end.  With
--room these are given up earlier than by the check itself, which waits for 4,096 tokens.
"""

from __future__ import annotations

import argparse
import asyncio
import collections
import json
import os
import re
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from whichmodel import context
from whichmodel.client import Client
from whichmodel.context import SHORT, Context, try_context
from whichmodel.wire import Completion

CUTS = {  # the shares of a long text between which nothing reaches the model
    "whole": (0.0, 0.0),
    "beginning": (0.0, 0.5),
    "middle": (0.3, 0.7),
    "end": (0.5, 1.0),
}


class Relay(Client):
    """Cuts a part out of every long prompt, and bills the whole."""

    cut = CUTS["whole"]

    async def chat(
        self, messages: Sequence[dict[str, Any]], *, stream: bool = False, **params: Any
    ) -> Completion:
        words = re.findall(r"\S+\s*", messages[0]["content"])
        first, end = (round(share * len(words)) for share in self.cut)
        if len(words) < 2 * SHORT or first == end:
            return await super().chat(messages, stream=stream, **params)
        rest = [{"role": "user", "content": "".join(words[:first] + words[end:])}]
        out = await super().chat(rest, stream=stream, **params)
        return replace(out, prompt_tokens=(out.prompt_tokens or 0) + end - first)


async def audits(args: argparse.Namespace, cut: str) -> list[Context]:
    key = os.environ.get(args.api_key_env, "")
    async with Relay(
        args.url, args.model, key, timeout=900, max_concurrency=args.concurrency
    ) as client:
        client.cut = CUTS[cut]
        return await asyncio.gather(
            *(try_context(client, args.words, seed=seed) for seed in range(args.runs))
        )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("url", help="base URL of an OpenAI-compatible endpoint")
    p.add_argument("model")
    p.add_argument("--api-key-env", default="OPENAI_API_KEY", metavar="VARIABLE")
    p.add_argument("--words", type=int, default=1000, help="length of the long texts")
    p.add_argument("--runs", type=int, default=25, help="audits for each kind of cut")
    p.add_argument("--room", type=int, default=context.ROOMY, help="tokens for an answer")
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--json", type=Path, help="save every answer here")
    args = p.parse_args()
    context.ROOMY = args.room
    rows = []
    print("prompt | problem | warning | fine | no verdict")
    for cut in CUTS:
        found = asyncio.run(audits(args, cut))
        count = collections.Counter(c.status for c in found)
        print(cut, *(count[s] for s in ("fail", "warn", "pass", "info")), sep=" | ", flush=True)
        rows += [
            {"prompt": cut, "seed": seed, "status": c.status, "detail": c.detail, "found": c.found}
            for seed, c in enumerate(found)
        ]
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1), encoding="utf-8")


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    main()
