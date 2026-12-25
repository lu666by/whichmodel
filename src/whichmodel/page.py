"""The report as one web page, to look at, keep and pass on.

It needs no network, follows the reader's light or dark theme, and fits a phone.  Everything that
came from the endpoint is escaped.
"""

from __future__ import annotations

import html
import re
from collections.abc import Iterable, Sequence

from .caching import WORDS as WORDS_SENT
from .caching import Caching
from .client import one_line
from .context import Context
from .equality import EqualityResult, Evidence, Null
from .fingerprint import Match
from .known import Identity, library
from .language import say, spoken
from .perf import LevelResult
from .questions import label
from .report import DIFFERENT, NOTHING, Report, billed, hundredths, shares, shorten
from .wire import WIRES

WORDS = {"fail": "Problem", "error": "Broken", "warn": "Note", "pass": "Fine", "info": "Info"}
SHAPES = {
    "fail": '<circle cx="8" cy="8" r="8"/><path d="m5 5 6 6m0-6-6 6"/>',
    "error": '<circle cx="8" cy="8" r="8"/><path d="M8 4v5m0 2.6v.1"/>',
    "warn": '<path class="s" d="M8 .8 15.6 15H.4z"/><path d="M8 5.6v4.2m0 2.2v.1"/>',
    "pass": '<circle cx="8" cy="8" r="8"/><path d="m4.6 8.3 2.3 2.3 4.5-4.9"/>',
    "info": '<circle cx="8" cy="8" r="8"/><path d="M8 7.3v4.4M8 4.4v.1"/>',
}
SITE = "https://github.com/lu666by/whichmodel"
DATA = "https://doi.org/10.5281/zenodo.21278557"


def esc(text: object) -> str:
    return html.escape(one_line(str(text)))


def _prose(text: str) -> str:
    """Text in which a name like ``claude-haiku-4.5`` stays on one line."""

    def whole(name: re.Match[str]) -> str:
        return f'<span class="name">{name[0]}</span>' if len(name[0]) <= 28 else name[0]

    return re.sub(r"[\w./:]+(?:-[\w./:]+)+", whole, esc(text), flags=re.ASCII)


def _icon(status: str) -> str:
    word = say(WORDS[status])
    return f'<svg class="i {status}" viewBox="0 0 16 16" aria-label="{word}">{SHAPES[status]}</svg>'


def _section(title: str, about: str, *body: str) -> str:
    """``about`` is markup of our own; ``title`` too."""
    head = f"<header><h2>{title}</h2><p>{about}</p></header>"
    return f"<section>{head}<div>{''.join(body)}</div></section>"


def _bar(share: float, kind: str, tip: str = "", value: str = "") -> str:
    """A bar whose length is ``share`` of the longest one's, with its value at the end."""
    told = f'<span class="v">{esc(value)}</span>' if value else ""
    about = f' data-tip="{esc(tip)}"' if tip else ""
    return f'<div class="bar"{about}><i class="{kind}" style="--n:{share:.3f}"></i>{told}</div>'


def _legend(*entries: tuple[str, str]) -> str:
    keys = "".join(f'<li><i class="{kind}"></i>{esc(name)}</li>' for kind, name in entries)
    return f'<ul class="legend">{keys}</ul>'


def _empty() -> str:
    return f"<em>{say('empty')}</em>"


def _table(head: Sequence[str], rows: Iterable[Sequence[str]], numbers: Iterable[int] = ()) -> str:
    """Cells are markup; the columns in ``numbers`` are aligned to the right."""
    right = set(numbers)

    def cells(tag: str, row: Sequence[str]) -> str:
        return "".join(
            f"<{tag}{' class=n' if i in right else ''}>{cell}</{tag}>" for i, cell in enumerate(row)
        )

    body = "".join(f"<tr>{cells('td', row)}</tr>" for row in rows)
    top = f"<thead><tr>{cells('th', head)}</tr></thead>"
    return f'<div class="wide"><table>{top}<tbody>{body}</tbody></table></div>'


# -- the sections --------------------------------------------------------------------


def _tiles(report: Report) -> str:
    tiles = []
    test = report.equality or (report.identity.test if report.identity else None)
    if test:
        tiles.append((hundredths(test.statistic), say("distance between the answers")))
        tiles.append((f"{test.p_value:.2g}", say("chance of that if both were the same")))
    checks = report.checks or []
    if checks:
        passed = sum(c.status == "pass" for c in checks)
        share = say("{n} of {total}", n=passed, total=len(checks))
        tiles.append((share, say("API checks passed")))
    tiles.append((f"{report.requests_sent:,}", say("requests sent")))
    made = "".join(f"<div><dt>{name}</dt><dd>{value}</dd></div>" for value, name in tiles)
    return f'<dl class="tiles">{made}</dl>'


def _answers(evidence: Sequence[Evidence], other: str, differ: bool) -> str:
    def card(e: Evidence) -> str:
        sides = [dict(e.audit), dict(e.reference)]
        totals = [sum(side.values()) or 1 for side in sides]
        parts = [
            {text: n / total for text, n in side.items()}
            for side, total in zip(sides, totals, strict=True)
        ]
        texts = [*parts[0], *(text for text in parts[1] if text not in parts[0])]
        texts.sort(key=lambda t: -max(p.get(t, 0) for p in parts))
        rows = []
        for text in texts[:4]:
            bars = []
            for part, side, told, kind, who in zip(
                parts,
                sides,
                (e.audit, e.reference),
                ("here", "there"),
                (say("the endpoint"), other),
                strict=True,
            ):
                if text not in side:
                    continue
                value = dict(shares(told)).get(text, "") if told[0][0] == text else ""
                count = sum(side.values())
                tip = say("{who}: {n} of {total} answers", who=who, n=side[text], total=count)
                bars.append(_bar(part[text], kind, tip, value))
            said = f"<code>{esc(shorten(text, 26))}</code>" if text else _empty()
            rows.append(
                f'<div class="row"><span dir="auto">{said}</span><div>{"".join(bars)}</div></div>'
            )
        title = esc(shorten(label(e.about) or e.question, 70))
        return f'<article title="{esc(e.question)}"><h3>{title}</h3>{"".join(rows)}</article>'

    about = say(
        "Questions without a right answer, like “name a random animal”, have favourite answers "
        "that change from model to model. "
    ) + (
        say("These are the ones on which the two differ most.")
        if differ
        else say(
            "These are the ones with the largest differences, which is how far apart a model can "
            "be from itself."
        )
    )
    rows = (
        [esc(label(e.about) or e.question), *(_told(side) for side in (e.audit, e.reference))]
        for e in evidence
    )
    said = (say("{who} said", who=esc(who)) for who in (say("the endpoint"), other))
    table = _table([say("asked for"), *said], rows)
    summary = say("All {n} questions as a table", n=len(evidence))
    return _section(
        say("What it answers"),
        about,
        _legend(("here", say("the endpoint")), ("there", other)),
        f'<div class="cards">{"".join(map(card, evidence[:6]))}</div>',
        f"<details><summary>{summary}</summary>{table}</details>",
    )


def _told(side: Sequence[tuple[str, int]]) -> str:
    return ", ".join(
        f"{f'<code>{esc(shorten(text))}</code>' if text else _empty()} {esc(n)}"
        for text, n in shares(side)[:3]
    )


def _chance(test: EqualityResult, null: Null) -> str:
    low, high = null.low, max(null.high, null.observed)
    span = (high - low) or 1.0
    tallest = max(null.counts) or 1
    step = (null.high - null.low) / len(null.counts)

    def tip(i: int, count: int) -> str:
        return say(
            "{n:,} of {total:,} shuffles between {low:.3f} and {high:.3f}",
            n=count,
            total=test.num_permutations,
            low=low + i * step,
            high=low + (i + 1) * step,
        )

    columns = "".join(
        f'<i style="left:{100 * i * step / span:.2f}%;width:{100 * step / span:.2f}%;'
        f'height:{100 * count / tallest:.1f}%" data-tip="{tip(i, count)}"></i>'
        for i, count in enumerate(null.counts)
        if count
    )
    place = 100 * (null.observed - low) / span
    side = "right" if place > 60 else "left"
    offset = 100 - place if side == "right" else place
    verdict = (
        say("far outside of what chance does")
        if test.reject
        else say("well inside of what chance does")
    )
    about = say(
        "If both sides were the same model, it would not matter which side an answer came from. "
        "So the answers were shuffled between the two {n:,} times. The bars show how different "
        "the sides look then, the line what was measured: {verdict} (p&nbsp;=&nbsp;{p:.2g}). "
        "Chance adds to every difference; the distance above is what is left without that.",
        n=test.num_permutations,
        verdict=verdict,
        p=test.p_value,
    )
    measured = say("measured {value:.3f}", value=null.observed)
    axis = say("difference between the sides")
    chart = (
        f'<div class="chance"><div class="plot">{columns}<b style="left:{place:.2f}%"></b>'
        f'<span style="{side}:{offset:.2f}%">{measured}</span></div>'
        f'<div class="axis"><span>{low:.3f}</span><span>{axis}</span>'
        f"<span>{high:.3f}</span></div></div>"
    )
    return _section(say("Could it be chance?"), about, chart)


def _models(found: Identity, when: str) -> str:
    farthest = max(0.05, *(c.distance for c in found.ranking))
    rows = []
    for c in found.ranking:
        tags = f'<span class="tag">{say("claimed")}</span>' if c.name == found.claimed else ""
        if c.p_value > found.alpha:
            tags += f'<span class="tag">{_icon("pass")}{say("fits")}</span>'
        bill = ""
        if found.bill is not None:
            how = billed(c.added)
            bill = f"<small>{say('its prompts are billed {how}', how=how)}</small>"
        distance = _bar(max(0.0, c.distance) / farthest, "one", value=hundredths(c.distance))
        rows.append([f"<code>{esc(c.name)}</code> {tags}{bill}", distance, f"{c.p_value:.2g}"])
    about = say(
        "{n} public models were asked the same questions in {when} ({source}). The most likely one "
        "comes first. A model fits if the test finds no difference to it.",
        n=len(library().models),
        when=when,
        source=say('<a href="{url}">data</a> by Tomáš Bruckner, CC&nbsp;BY&nbsp;4.0', url=DATA),
    )
    head = [say("model"), say("distance"), "p"]
    return _section(say("Which model answers like this?"), about, _table(head, rows, [2]))


def _fingerprint(report: Report) -> str:
    fp, matches = report.fingerprint, report.matches or []
    if fp is None or not matches:
        return ""
    rows = []

    def cell(m: Match, probe: str, tokens: int) -> str:
        kind = "no" if probe in m.mismatches else "yes"
        counted = m.mismatches.get(probe, (tokens, tokens))[1]
        tip = say(
            "{probe}: billed {tokens}, this one counts {counted}",
            probe=probe,
            tokens=tokens,
            counted=counted,
        )
        return f'<i class="{kind}" data-tip="{esc(tip)}"></i>'

    for m in matches:
        cells = "".join(cell(m, probe, tokens) for probe, tokens in fp.measured.items())
        name = esc(m.name)
        rows.append(
            f'<div class="row"><span title="{name}">{name}</span><div class="cells">{cells}</div>'
            f"<b>{m.exact}/{m.total}</b></div>"
        )
    about = say(
        "The bill says how many tokens a prompt has, and every tokenizer cuts text in its own "
        "way. A square is one of {n} probes, filled if the tokenizer counts what was billed. The "
        "model's own fills a whole row, unless it is not public, like those of Claude and Gemini.",
        n=len(fp.measured),
    )
    return _section(say("Whose tokenizer?"), about, f'<div class="matrix">{"".join(rows)}</div>')


def _caching(caching: Caching) -> str:
    rows = []
    longest = max((n or 0 for n in caching.prompt), default=0) or 1
    for i, (prompt, read, written) in enumerate(
        zip(caching.prompt, caching.read, caching.written, strict=True), 1
    ):
        parts = {"read": read or 0, "written": written or 0}
        parts["full"] = max(0, (prompt or 0) - sum(parts.values()))
        blocks = "".join(
            f'<i class="{kind}" style="flex:{n / longest:.4f}"></i>'
            for kind, n in parts.items()
            if n
        )
        tip = say("{read:,} read, {written:,} written, {full:,} at full price", **parts)
        name = say("first") if i == 1 else say("repeat {n}", n=i - 1)
        share = "–" if read is None or not prompt else f"{read / prompt:.0%}"
        rows.append(
            f'<div class="row"><span>{name}</span><div class="stack" data-tip="{tip}">{blocks}'
            f"</div><b>{share}</b></div>"
        )
    keys = [
        ("read", say("read from the cache (its share on the right)")),
        ("written", say("written to it")),
        ("full", say("full price")),
    ]
    return _section(
        say("Is the cache passed on?"),
        say(
            "The same new text of about {words:,} tokens, sent four times in a row. A provider "
            "charges a fraction of the price for what it reads from its cache. Here, {detail}.",
            words=WORDS_SENT,
            detail=esc(caching.detail),
        ),
        _legend(*keys),
        f'<div class="requests">{"".join(rows)}</div>',
    )


def _context(context: Context) -> str:
    rows = []

    def cell(place: float, seen: bool | None) -> str:
        if seen is None:
            tip = say("the code after {place:.0%} of the text: not asked for", place=place)
            return f'<i class="off" data-tip="{tip}"></i>'
        tip = (
            say("the code after {place:.0%} of the text: found", place=place)
            if seen
            else say("the code after {place:.0%} of the text: not found", place=place)
        )
        return f'<i class="{"yes" if seen else "no"}" data-tip="{tip}"></i>'

    for i, (tokens, codes) in enumerate(zip(context.billed, context.found, strict=True), 1):
        cells = "".join(cell((k + 0.5) / len(codes), seen) for k, seen in enumerate(codes))
        paid = "" if tokens is None else say("{n:,} tokens", n=tokens)
        rows.append(
            f'<div class="row"><span>{say("text {n}", n=i)}</span>'
            f'<div class="cells">{cells}</div><b>{paid}</b></div>'
        )
    about = say(
        "{codes} codes stood at even distances in a text of {words:,} random words, and the model "
        "was asked to list them. Here, {detail}.",
        codes=len(context.found[0]),
        words=context.length,
        detail=esc(context.detail),
    )
    keys = [
        ("there", say("a code that the model found")),
        ("no", say("one that it did not find")),
    ]
    for note in context.notes():
        about += note if spoken() == "zh" else f" {note}"
    if context.third():
        keys.append(("off", say("one that it was not asked for")))
    ends = f"<span>{say('beginning of the text')}</span><span>{say('end')}</span>"
    return _section(
        say("Does a long prompt arrive whole?"),
        about,
        _legend(*keys),
        f'<div class="requests long">{"".join(rows)}<div class="axis">{ends}</div></div>',
    )


def _checks(report: Report) -> str:
    rows = "".join(
        f"<li>{_icon(c.status)}<div><b>{esc(say(c.name))}</b><p>{esc(c.detail)}</p></div></li>"
        for c in report.checks or []
    )
    about = say(
        "The {format} format: is it kept, and is the bill honest?", format=WIRES[report.api].title
    )
    return _section(say("Does it keep to the API?"), about, f'<ul class="checks">{rows}</ul>')


def _speed(levels: Sequence[LevelResult]) -> str:
    slowest = max((r.ttft.get("p50", 0) for r in levels), default=0) or 1
    fastest = max((r.aggregate_tokens_per_s for r in levels), default=0) or 1
    rows = []
    for r in levels:
        first = r.ttft.get("p50")
        wait = _bar(first / slowest, "one", value=f"{1000 * first:,.0f} ms") if first else "–"
        speed = r.tokens_per_request_per_s.get("p50")
        total = r.aggregate_tokens_per_s
        rows.append(
            [
                str(r.concurrency),
                wait,
                _bar(total / fastest, "one", value=f"{total:,.0f}"),
                f"{speed:,.1f}" if speed else "–",
                str(r.failures),
            ]
        )
    head = [
        say("at a time"),
        say("first token after"),
        say("tokens/s in all"),
        say("per request"),
        say("failed"),
    ]
    return _section(
        say("How fast is it?"),
        say("Streamed answers, with more and more requests at a time. Medians."),
        _table(head, rows, [3, 4]),
    )


def render(report: Report) -> str:
    verdict, why = report.verdict()
    status = "fail" if verdict == DIFFERENT else "info" if verdict == NOTHING else "pass"
    findings = "".join(
        f"<li>{_icon(f.status)}<b>{esc(f.topic)}</b><p>{_prose(f.text)}</p></li>"
        for f in report.findings()
    )
    parts = []
    test = report.equality or (report.identity.test if report.identity else None)
    if evidence := report.evidence():
        parts.append(_answers(evidence[1], evidence[0], test is not None and test.reject))
    if test and test.null:
        parts.append(_chance(test, test.null))
    if report.identity and report.identity.ranking:
        parts.append(_models(report.identity, report.when()))
    if report.caching and report.caching.prompt:
        parts.append(_caching(report.caching))
    if report.context and report.context.found:
        parts.append(_context(report.context))
    if report.checks:
        parts.append(_checks(report))
    parts.append(_fingerprint(report))
    if report.perf:
        parts.append(_speed(report.perf))
    if report.adaptations:
        quirks = "".join(
            f"<li><div><b><code>{esc(name)}</code></b><p>{esc(what)}</p></div></li>"
            for name, what in report.adaptations.items()
        )
        about = say("Parameters that the endpoint refused, and what whichmodel did about it.")
        parts.append(_section(say("Its quirks"), about, f'<ul class="checks">{quirks}</ul>'))
    used = report.tokens_used or {}
    audited = say(
        "Audited {created} with {program} {version}: {requests:,} requests, {prompt:,} prompt and "
        "{completion:,} completion tokens, to {url}.",
        created=esc(report.created),
        program=f'<a href="{SITE}">whichmodel</a>',
        version=esc(report.version),
        requests=report.requests_sent,
        prompt=used.get("prompt", 0),
        completion=used.get("completion", 0),
        url=f"<code>{esc(report.base_url)}</code>",
    )
    title = say(
        "{model} at {host}: {verdict}",
        model=report.model,
        host=report.host,
        verdict=say(verdict).lower(),
    )
    return TEMPLATE.format(
        language={"en": "en", "zh": "zh-CN"}[spoken()],
        title=esc(title),
        style=STYLE,
        script=SCRIPT,
        kicker=say("whichmodel audit"),
        where=say("at {host}", host=f"<b>{esc(report.host)}</b>"),
        notes="".join(f'<p class="note">{esc(note)}</p>' for note in report.notes),
        model=esc(report.model),
        format=esc(WIRES[report.api].title),
        created=esc(report.created),
        status=status,
        verdict=esc(say(verdict)),
        why=say("{sentence}.", sentence=_prose(why[0].upper() + why[1:])),
        tiles=_tiles(report),
        findings=findings,
        sections="".join(parts),
        audited=audited + re.sub("`(.+?)`", r'<code class="name">\1</code>', report.asks_again()),
        meaning=say(
            "A difference is a fact about the answers, not about intentions: a quantised copy, "
            "another chat template or other settings differ too. No difference means that none was "
            "found with this many questions, not that there is none."
        ),
    )


TEMPLATE = """<!doctype html>
<html lang="{language}">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta name="color-scheme" content="light dark">
<title>{title}</title>
<style>{style}</style>
</head>
<body>
<main>
<div class="top">
<p class="kicker">{kicker}</p>
<h1>{model}</h1>
<p class="where">{where} · {format} · {created}</p>
{notes}
<div class="verdict {status}"><strong>{verdict}</strong><p>{why}</p></div>
{tiles}
<ul class="findings">{findings}</ul>
</div>
{sections}
<footer>
<p>{audited}</p>
<p>{meaning}</p>
</footer>
</main>
<div id="tip" role="status"></div>
<script>{script}</script>
</body>
</html>
"""

STYLE = """
:root{--bg:#fff;--ink:#191919;--soft:#666;--line:#e4e4e4;--wash:#f5f5f4;--here:#f47230;
--there:#257de0;--read:#00b894;--written:#6a4ce2;--full:#c9c9c7;--mute:#b9b9b7;--good:#0aac23;
--warning:#fbb315;--bad:#dc3c3d;--broken:#6a4ce2;--on-warning:#191919}
@media (prefers-color-scheme:dark){:root{--bg:#191919;--ink:#efefef;--soft:#9c9c9c;--line:#333;
--wash:#242424;--here:#e76624;--there:#338ced;--read:#00a888;--written:#9887ef;--full:#4d4d4b;
--mute:#5e5e5c}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.55 system-ui,-apple-system,
"Segoe UI",Roboto,"Helvetica Neue",Arial,"PingFang SC","Microsoft YaHei",sans-serif}
main{max-width:1120px;margin:0 auto;padding:44px 32px 56px}
h1,h2,h3,p,ul,dl,dd{margin:0;padding:0}
ul{list-style:none}
a{color:inherit}
code{font:.92em/1.4 ui-monospace,SFMono-Regular,Consolas,"Liberation Mono",Menlo,"PingFang SC",
"Microsoft YaHei",monospace}
.kicker{color:var(--soft);font-size:13px}
h1{font-size:36px;line-height:1.2;letter-spacing:-.02em;font-weight:650;overflow-wrap:anywhere}
.where{color:var(--soft);margin-top:4px}
.where b{color:var(--ink);font-weight:550}
.note{margin-top:14px;padding:10px 14px;background:var(--wash);border-radius:8px;font-size:14px}
.verdict{display:flex;align-items:center;gap:18px;margin:26px 0 0;font-size:20px;line-height:1.4}
.verdict strong{flex:none;padding:7px 14px;border-radius:8px;font-size:17px;letter-spacing:.02em;
color:#fff;background:var(--soft)}
.verdict.fail strong{background:var(--bad)}
.verdict.pass strong{background:#087f1b}
.tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:1px;margin:26px 0;
background:var(--line);border:1px solid var(--line);border-radius:10px;overflow:hidden}
.tiles div{display:flex;flex-direction:column-reverse;justify-content:flex-end;padding:14px 18px;
background:var(--bg)}
.tiles dt{color:var(--soft);font-size:13px}
.tiles dd{font-size:26px;font-weight:600;letter-spacing:-.01em;line-height:1.25}
.findings li{display:grid;grid-template-columns:16px 124px 1fr;gap:0 14px;padding:11px 0;
border-top:1px solid var(--line)}
.findings b{font-weight:600}
.name{white-space:nowrap}
.i{width:16px;height:16px;margin-top:4px;flex:none;stroke:#fff;stroke-width:1.8;fill:none;
stroke-linecap:round;stroke-linejoin:round}
.i circle,.i .s{stroke:none;fill:var(--soft)}
.fail.i circle{fill:var(--bad)}.pass.i circle{fill:var(--good)}.error.i circle{fill:var(--broken)}
.warn.i .s{fill:var(--warning)}.warn.i{stroke:var(--on-warning)}
section{display:grid;grid-template-columns:260px minmax(0,1fr);gap:0 44px;padding:34px 0;
border-top:1px solid var(--line)}
.top+section{margin-top:22px}
h2{font-size:19px;line-height:1.3;letter-spacing:-.01em;font-weight:620}
section header p{color:var(--soft);font-size:14px;margin-top:8px}
h3{font-size:14px;font-weight:600;margin-bottom:10px}
.legend{display:flex;flex-wrap:wrap;gap:4px 20px;margin-bottom:16px;font-size:13px;
color:var(--soft)}
.legend i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:7px}
.here{background:var(--here)}.there,.one{background:var(--there)}
.read{background:var(--read)}.written{background:var(--written)}.full{background:var(--full)}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(270px,1fr));gap:26px 36px}
.row{display:grid;align-items:center;gap:12px}
.cards .row{grid-template-columns:104px 1fr;margin-bottom:9px}
.cards .row>span{overflow:hidden;text-overflow:ellipsis;white-space:nowrap;text-align:right;
font-size:13px}
.bar{display:flex;align-items:center;gap:7px;height:10px;margin:2px 0}
.bar i{flex:none;height:8px;width:calc((100% - var(--label,44px))*var(--n));
border-radius:0 4px 4px 0}
.bar .v{color:var(--soft);font-size:12px;line-height:1;white-space:nowrap}
em{color:var(--soft)}
.chance{max-width:680px}
.plot{position:relative;height:150px;border-bottom:1px solid var(--mute);margin-top:22px}
.plot i{position:absolute;bottom:0;background:var(--mute);border-radius:3px 3px 0 0;
border-right:2px solid var(--bg)}
.plot b{position:absolute;top:-6px;bottom:0;width:3px;margin-left:-1.5px;background:var(--here);
border-radius:2px}
.plot span{position:absolute;top:-14px;padding:0 10px;font-size:13px;font-weight:600;
white-space:nowrap}
.axis{display:flex;justify-content:space-between;color:var(--soft);font-size:12px;margin-top:6px;
font-variant-numeric:tabular-nums}
.wide{overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:14px}
th{color:var(--soft);font-weight:500;font-size:13px;text-align:left}
th,td{padding:8px 18px 8px 0;border-bottom:1px solid var(--line);vertical-align:middle}
th:last-child,td:last-child{padding-right:0}
.n{text-align:right;font-variant-numeric:tabular-nums}
td .bar{--label:58px;min-width:130px;height:16px;margin:0}
td .bar .v{font-size:13px;color:var(--ink);font-variant-numeric:tabular-nums}
.tag{display:inline-flex;align-items:center;gap:5px;padding:0 8px;margin-left:6px;font-size:12px;
line-height:20px;border-radius:10px;background:var(--wash);color:var(--soft);white-space:nowrap}
.tag .i{width:12px;height:12px;margin:0}
td small{display:block;color:var(--soft);font-size:12px}
.requests .row{grid-template-columns:62px minmax(0,1fr) 40px;margin-bottom:8px;font-size:13px;
max-width:680px}
.requests b{font-weight:500;color:var(--soft);font-variant-numeric:tabular-nums}
.stack{display:flex;gap:2px;height:16px}
.stack i{border-radius:3px;min-width:3px}
.checks{display:grid;grid-template-columns:repeat(auto-fill,minmax(290px,1fr));gap:16px 32px}
.checks li{display:flex;gap:11px}
.checks b{font-weight:600;font-size:14px}
.checks p{color:var(--soft);font-size:13px;overflow-wrap:anywhere}
.matrix .row{grid-template-columns:minmax(90px,250px) auto 1fr;margin-bottom:3px;font-size:13px}
.matrix .row>span{overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.matrix b{font-weight:500;color:var(--soft);font-variant-numeric:tabular-nums}
.cells{display:flex;gap:2px}
.cells i{width:13px;height:13px;border-radius:3px;background:var(--wash)}
.cells .yes{background:var(--there)}
.no{background:var(--wash);box-shadow:inset 0 0 0 1px var(--mute)}
.off,.cells .off{background:none;box-shadow:inset 0 0 0 1px var(--line)}
.long .row{grid-template-columns:62px minmax(0,1fr) 104px}
.long b{white-space:nowrap}
.long .cells i{width:auto;max-width:none;flex:1;height:20px}
.long .axis{margin:2px 116px 0 74px}
details{margin-top:20px;font-size:14px}
summary{cursor:pointer;color:var(--soft)}
details .wide{margin-top:12px}
details table{min-width:560px}
footer{border-top:1px solid var(--line);padding-top:22px;color:var(--soft);font-size:13px}
footer p+p{margin-top:8px}
#tip{position:fixed;z-index:9;pointer-events:none;opacity:0;padding:5px 10px;border-radius:6px;
background:var(--ink);color:var(--bg);font-size:13px;max-width:300px}
@media (max-width:820px){main{padding:26px 18px 40px}h1{font-size:28px}
section{grid-template-columns:minmax(0,1fr);gap:18px;padding:26px 0}
.verdict{flex-direction:column;align-items:flex-start;gap:10px;font-size:18px}
.findings li{grid-template-columns:16px 1fr;padding:12px 0}.findings p{grid-column:2}
.matrix .row{grid-template-columns:1fr auto;gap:2px 10px;margin-bottom:9px}
.matrix .cells{grid-row:2;grid-column:1/3}.matrix b{text-align:right}
.cells i{width:auto;flex:1;max-width:13px}
td .bar{min-width:104px}th,td{padding-right:10px}}
@media print{#tip,summary{display:none}section{break-inside:avoid}}
"""

SCRIPT = """
const tip=document.getElementById("tip");
const show=e=>{const t=e.target.closest("[data-tip]");
if(!t){tip.style.opacity=0;return}
tip.textContent=t.dataset.tip;tip.style.opacity=1;
const b=t.getBoundingClientRect(),w=tip.offsetWidth,h=tip.offsetHeight;
tip.style.left=Math.max(8,Math.min(innerWidth-w-8,(e.clientX||b.left+b.width/2)-w/2))+"px";
tip.style.top=(b.top-h-8>0?b.top-h-8:b.bottom+8)+"px"};
addEventListener("pointermove",show);addEventListener("pointerdown",show);
addEventListener("scroll",()=>tip.style.opacity=0,true);
"""
