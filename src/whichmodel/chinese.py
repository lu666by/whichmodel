"""The reports in Chinese: every English text of ``language.say``, and how it is said.

There is a space between Chinese and Latin letters or digits, also around the names in braces;
``say`` leaves it out where a part turns out to be Chinese.
"""

TEXTS = {
    # Lists and frames
    ", ": "、",
    "; ": "；",
    "{names} and {last}": "{names} 和 {last}",
    "{names} and {n} more": "{names} 以及另外 {n} 个",
    "{sentence}.": "{sentence}。",
    "{check}: {detail}": "{check}：{detail}",
    "{name}: {state}": "{name}：{state}",
    "{n} of {total}": "{n}/{total}",
    "{model} at {host}": "{host} 上的 {model}",
    "{month} {year}": "{year} 年 {number} 月",
    "(empty)": "（空）",
    "empty": "空",
    "1 token": "1 个 token",
    "{n:,} tokens": "{n:,} 个 token",
    "{n:,} words": "{n:,} 个单词",
    "the endpoint": "被测接口",
    "the reference": "参照",
    "local weights": "本机",
    # The verdict, the kinds of findings and what they are about
    "DIFFERENT": "不一致",
    "NO DIFFERENCE FOUND": "未发现差异",
    "NO VERDICT": "无法判断",
    "FAIL": "问题",
    "ERROR": "出错",
    "WARN": "注意",
    "PASS": "通过",
    "INFO": "说明",
    "Problem": "问题",
    "Broken": "出错",
    "Note": "注意",
    "Fine": "通过",
    "Info": "说明",
    "Answers": "回答",
    "Known models": "公开模型",
    "Prompt bill": "提示词账单",
    "Hidden prompt": "隐藏提示词",
    "Tokenizer": "分词器",
    "API": "接口检查",
    "Caching": "缓存",
    "Long prompts": "长提示词",
    "Speed": "速度",
    "Endpoint": "接口",
    # The sections, while they run
    "tokenizer fingerprint": "分词器指纹",
    "comparison with the reference": "和参照比较",
    "comparison with public models": "和公开模型比较",
    "API checks": "接口检查",
    "prompt caching": "提示词缓存",
    "long prompts": "长提示词",
    "latency profile": "速度",
    "done ({n:.0f} s)": "完成（{n:.0f} 秒）",
    "not completed ({n:.0f} s)": "没有完成（{n:.0f} 秒）",
    # The sentence after the verdict
    "it does not answer like the reference, {reference}": "它的回答和参照（{reference}）不一致",
    "it answers like the reference, {reference}": "它的回答和参照（{reference}）对得上",
    "it answers like {names}, not like {model}": "它的回答像 {names}，不像 {model}",
    "it does not answer like {model}": "它的回答不像 {model}",
    "it answers like {model} did in {when}": "它的回答和 {model} 在 {when} 的回答对得上",
    "the endpoint could not be audited": "这个接口没法检测",
    "there was nothing to hold its answers against": "没有真模型的回答可以拿来比较",
    # Findings: the answers
    "no difference to {reference} (p = {p:.2g}, distance {distance}, {n} answers)": (
        "和 {reference} 没有发现差异（p = {p:.2g}，距离 {distance}，{n} 条回答）"
    ),
    ". It hardly ever gives the same answer twice, which makes differences hard to see: raise "
    "--samples-per-prompt": (
        "。它几乎从不给出两次同样的回答，有差异也不容易看出来：请调大 --samples-per-prompt"
    ),
    "unlike those of {reference} (p = {p:.2g}, distance {distance}, {n} answers)": (
        "和 {reference} 不一致（p = {p:.2g}，距离 {distance}，{n} 条回答）"
    ),
    "; {meaning}": "；{meaning}",
    "as far apart as different models usually are": "这样的距离，通常只出现在两个不同的模型之间",
    "less than between most models: the same one run differently (quantised, another chat "
    "template, other settings), or another one behind a part of the requests": (
        "比两个模型之间常见的距离小：可能是同一个模型换了跑法（量化、换了对话模板、改了参数），"
        "也可能是一部分请求换成了别的模型"
    ),
    "a small difference, like that between two ways to run the same model": (
        "差异很小，和同一个模型换一种跑法差不多"
    ),
    "; the distance is small whatever the model, because it hardly ever gives the same answer "
    "twice": "；它几乎从不给出两次同样的回答，所以不管换成什么模型，距离都很小",
    ". It reasoned before {here:.0%} of its answers and the reference before {there:.0%}: rerun "
    "with the same reasoning effort on both sides (--param)": (
        "。它有 {here:.0%} 的回答先经过思考，参照是 {there:.0%}：请用 --param "
        "把两边的思考强度设成一样，再测一次"
    ),
    # Findings: the public models
    "of {count} public models, {names} fits": "{count} 个公开模型里，对得上的是 {names}",
    "of {count} public models, {names} fit": "{count} 个公开模型里，对得上的是 {names}",
    "none of {count} public models fits; the closest is {name} (distance {distance})": (
        "{count} 个公开模型里没有一个对得上，最接近的是 {name}（距离 {distance}）"
    ),
    "only {answers} of {asked} answers to the questions of the library can be compared; the others "
    "were empty or cut off": (
        "公开模型库的问题问了 {asked} 次，只有 {answers} 条回答能拿来比较，其余的是空的或没写完"
    ),
    " (it reasoned before it answered, and the models in the library did not)": (
        "（它先思考再回答，而库里的模型没有思考）"
    ),
    "{model} is not in the library from {when}; {closest}": (
        "{when} 的模型库里没有 {model}；{closest}"
    ),
    ", and it is billed with that model's tokenizer, which no model of {vendors} uses": (
        "，账单用的也是那个模型的分词器，而 {vendors} 的模型都不用它"
    ),
    "it answers like {model} did in {when} (p = {p:.2g})": (
        "和 {model} 在 {when} 的回答对得上（p = {p:.2g}）"
    ),
    "unlike {model} in {when} (p = {p:.2g}, distance {distance}); {closest}": (
        "和 {model} 在 {when} 的回答不一致（p = {p:.2g}，距离 {distance}）；{closest}"
    ),
    # Findings: the bill of the prompts
    "a message of six words is billed as {tokens}: about {hidden:,} of them are text that you did "
    "not write": "六个单词的消息按 {tokens} 计费，其中大约 {hidden:,} 个是你没写过的文字",
    "its prompts are counted with a tokenizer that no model in the library uses": (
        "它给提示词计数的分词器，库里没有一个模型在用"
    ),
    "other models of {vendors}": "{vendors} 的其他模型",
    "the models of {vendors}": "{vendors} 的模型",
    "its prompts are counted like those of {names}, not like those of {whose}: another model, or a "
    "relay that counts by itself": (
        "提示词的计数方式和 {names} 一样，和 {whose} 不一样："
        "背后是别的模型，或者中转站自己另算了一套"
    ),
    "its prompts are counted like those of {names}": "提示词的计数方式和 {names} 一样",
    "every request is billed {tokens} more than at {usual}: text that you did not write, and pay "
    "for": "每次请求都比 {usual} 多收 {tokens}：你没写这些文字，却要为它们付钱",
    "every request is billed {tokens} more than at {usual}: another chat template, or a short text "
    "in front of your prompt": (
        "每次请求都比 {usual} 多收 {tokens}：换了对话模板，或者在你的提示词前面加了一小段文字"
    ),
    "prompts are billed exactly like those of {usual}": "提示词的计费和 {usual} 完全一样",
    "prompts are counted like those of {usual}, {tokens} more each": (
        "提示词的计数方式和 {usual} 一样，每条多 {tokens}"
    ),
    "prompts are counted like those of {usual}, {tokens} less each": (
        "提示词的计数方式和 {usual} 一样，每条少 {tokens}"
    ),
    "{mixed} of {compared} prompts were billed sometimes one way and sometimes another, for "
    "example {bills} tokens: different backends answer under one name": (
        "{compared} 条提示词里有 {mixed} 条，同样的内容时而这样计费、时而那样计费，"
        "例如 {bills} 个 token：同一个名字背后有不同的后端在回答"
    ),
    "{mixed} of {compared} prompts were billed sometimes one way and sometimes another: different "
    "backends answer under one name": (
        "{compared} 条提示词里有 {mixed} 条，同样的内容时而这样计费、时而那样计费："
        "同一个名字背后有不同的后端在回答"
    ),
    "{differ} of {compared} prompts are counted differently than at the reference: another "
    "tokenizer, so another model, or a relay that counts by itself": (
        "{compared} 条提示词里有 {differ} 条，计数和参照不同："
        "分词器不同，也就是模型不同，或者中转站自己另算了一套"
    ),
    # Findings: the tokenizer, the checks and the speed
    "the same message was billed differently twice": "同一条消息发了两次，计费却不一样",
    "could not load the claimed tokenizer {name}: {why}": "声称的分词器 {name} 加载失败：{why}",
    "the bill matches the claimed tokenizer on all {n} probes": (
        "{n} 段测试文字的账单，全部符合声称的分词器"
    ),
    "the bill does not match the claimed tokenizer on {wrong} of {total} probes": (
        "{total} 段测试文字里有 {wrong} 段，账单不符合声称的分词器"
    ),
    ", but {names} on all of them": "，却全部符合 {names}",
    "the bill matches none of the built-in tokenizers": "账单和自带的分词器都对不上",
    "the bill matches {names} on all {n} probes": "{n} 段测试文字的账单，全部符合 {names}",
    "{passed} of {total} checks passed ({format} format)": (
        "{total} 项检查通过了 {passed} 项（{format} 格式）"
    ),
    "{n} at a time: first token after {wait:,.0f} ms, {speed:.0f} tokens/s in all": (
        "同时 {n} 个请求时，首个 token 等 {wait:,.0f} 毫秒，合计每秒 {speed:.0f} 个 token"
    ),
    "not completed: {why}": "没有完成：{why}",
    # The report in Markdown
    "# whichmodel: `{model}` at {host}": "# whichmodel：{host} 上的 `{model}`",
    "**{verdict}**: {why}.": "**{verdict}**：{why}。",
    "Audited {created} with whichmodel {version}: {requests:,} requests{tokens} to `{url}`.": (
        "检测时间 {created}，whichmodel {version}：向 `{url}` 发送了 {requests:,} 个请求{tokens}。"
    ),
    " `--seed {seed}` asks the same questions again.": (
        "用 `--seed {seed}` 可以把同样的问题再问一遍。"
    ),
    " ({prompt:,} prompt and {completion:,} completion tokens, {reasoning:,} of them reasoning)": (
        "（提示词 {prompt:,} 个 token，回答 {completion:,} 个，其中思考 {reasoning:,} 个）"
    ),
    " ({prompt:,} prompt and {completion:,} completion tokens)": (
        "（提示词 {prompt:,} 个 token，回答 {completion:,} 个）"
    ),
    "For a verdict, compare with the real model: `whichmodel record` keeps its answers in a file "
    "for `--reference FILE`, `--reference-url` asks a second endpoint, and `--reference-local` "
    "runs the weights.": (
        "要得出结论，请和真模型比较：`whichmodel record` 把真模型的回答录成文件，"
        "供 `--reference FILE` 使用；`--reference-url` 现场询问另一个接口；"
        "`--reference-local` 在本机运行模型权重。"
    ),
    "## Endpoint quirks": "## 接口的特殊之处",
    "The endpoint refused some standard parameters. whichmodel changed its requests and carried "
    "on; checks that depend on a changed parameter say so.": (
        "接口拒绝了一些标准参数。whichmodel 改了请求后继续检测；受影响的检查会注明。"
    ),
    "## Compared with the reference": "## 和参照比较",
    "{questions} questions; {here} answers from the endpoint, {there} from the reference "
    "({reference}).": (
        "共 {questions} 个问题；被测接口给了 {here} 条回答，参照（{reference}）给了 {there} 条。"
    ),
    "If both were the same model, a value like the endpoint's (◆) would come up with a "
    "probability of {p:.2g}:": (
        "如果两边是同一个模型，出现被测接口这样的数值（◆）的概率是 {p:.2g}："
    ),
    "{p:.2g} after {n} answers": "{p:.2g}（{n} 条回答后）",
    "The test was made {times} times: p = {looks}.": "检验做了 {times} 次：p = {looks}。",
    "Note: {here:.0%} of the endpoint's answers and {there:.0%} of the reference's are empty. If "
    "the model reasons before it answers, raise `--max-tokens`: with too few, the test compares "
    "how often each side ran out of them.": (
        "注意：被测接口有 {here:.0%} 的回答是空的，参照有 {there:.0%}。如果模型先思考再回答，"
        "请调大 `--max-tokens`：给得太少，比较的就成了哪一边更常把 token 用完。"
    ),
    "Requests that failed and were left out: {here} to the endpoint, {there} to the reference.": (
        "失败而没有计入的请求：发给被测接口的 {here} 个，发给参照的 {there} 个。"
    ),
    "asked for": "问的是",
    "{who} said": "{who} 的回答",
    "## Compared with public models": "## 和公开模型比较",
    "{answers} answers to questions that {count} public models were asked in {when} ({source}). A "
    "model fits if p is above {alpha:g}; the most likely comes first.": (
        "同样的问题，{when} 问过 {count} 个公开模型（{source}）；被测接口的 {answers} 条回答"
        "逐一和它们比较。p 大于 {alpha:g} 就算对得上，最像的排在最前面。"
    ),
    "[data](https://doi.org/10.5281/zenodo.21278557) by Tomáš Bruckner, CC BY 4.0": (
        "[数据](https://doi.org/10.5281/zenodo.21278557)由 Tomáš Bruckner 收集，CC BY 4.0"
    ),
    "model": "模型",
    "p": "p",
    "distance": "距离",
    "its prompts are billed": "提示词计费",
    "differently": "不同",
    "alike": "相同",
    "alike, {n:+d} tokens": "相同，每条 {n:+d} 个 token",
    " (claimed)": "（声称的）",
    "## Tokenizer fingerprint": "## 分词器指纹",
    "What each of {n} probes adds to the bill of a short message, compared with public "
    "tokenizers.": ("{n} 段测试文字，每一段给一条短消息的账单增加多少 token，和公开的分词器比较。"),
    "tokenizer": "分词器",
    "probes that match": "对得上的段数",
    "tokens off in all": "合计相差的 token",
    "Tokenizers that could not be loaded: {why}": "加载失败的分词器：{why}",
    "Probes that could not be billed: {why}": "没能得到账单的测试文字：{why}",
    "The bill: {n} tokens for the message alone, and for each probe": (
        "账单：消息本身 {n} 个 token，每段测试文字增加的数量如下"
    ),
    "probe": "测试文字",
    "tokens": "token 数",
    "## Prompt caching": "## 提示词缓存",
    "The same new text, sent four times in a row, as billed:": "同一段全新的文字连发四次，账单是：",
    "request": "第几次",
    "prompt tokens": "提示词 token",
    "read from the cache": "从缓存读取",
    "written to it": "写入缓存",
    "## Long prompts": "## 长提示词",
    "{codes} codes stood at even distances in a text of {words:,} random words, and the model was "
    "asked to list them:": (
        "在 {words:,} 个随机单词组成的文字里，每隔一段藏一个编码，共 {codes} 个，"
        "让模型把它们全部列出来："
    ),
    "text": "第几篇",
    "codes that the model found (■), from first to last": "模型找到的编码（■），按先后顺序",
    "## API checks ({format})": "## 接口检查（{format}）",
    "check": "检查项",
    "result": "结果",
    "## Latency and throughput": "## 速度",
    "at a time": "同时请求数",
    "first token p50 / p90": "首个 token p50 / p90",
    "between pieces p50 / p90": "片段间隔 p50 / p90",
    "tokens/s per request": "单个请求 token/秒",
    "tokens/s in all": "合计 token/秒",
    "characters per piece": "每个片段的字符数",
    "failures": "失败",
    "failed: {why}": "失败：{why}",
    "{n} requests were sent again after a rate limit, server error or lost connection, and the "
    "waiting counts in the tokens/s in all": (
        "{n} 个请求因为限流、服务器出错或断线重发过，等待的时间也算在合计速度里"
    ),
    "no visible text within the token budget; raise `--perf-max-tokens`": (
        "token 用完了也没有出现可见的文字，请调大 `--perf-max-tokens`"
    ),
    "With {n} at a time: {notes}.": "同时 {n} 个请求时：{notes}。",
    # The report as a page
    "whichmodel audit": "whichmodel 检测报告",
    "at {host}": "接口 {host}",
    "{model} at {host}: {verdict}": "{host} 上的 {model}：{verdict}",
    "distance between the answers": "回答之间的距离",
    "chance of that if both were the same": "同一个模型出现这种差距的概率",
    "API checks passed": "接口检查通过",
    "requests sent": "发出的请求",
    "What it answers": "它怎么回答",
    "Questions without a right answer, like “name a random animal”, have favourite answers that "
    "change from model to model. ": (
        "像“随便说一种动物”这样没有标准答案的问题，每个模型都有自己偏爱的回答。"
    ),
    "These are the ones on which the two differ most.": "下面是两边差别最大的几个。",
    "These are the ones with the largest differences, which is how far apart a model can be from "
    "itself.": "下面是差别最大的几个；同一个模型和它自己比，也会有这么大的差别。",
    "{who}: {n} of {total} answers": "{who}：{total} 条回答里的 {n} 条",
    "All {n} questions as a table": "用表格看全部 {n} 个问题",
    "Could it be chance?": "会不会只是巧合？",
    "If both sides were the same model, it would not matter which side an answer came from. So the "
    "answers were shuffled between the two {n:,} times. The bars show how different the sides look "
    "then, the line what was measured: {verdict} (p&nbsp;=&nbsp;{p:.2g}). Chance adds to every "
    "difference; the distance above is what is left without that.": (
        "如果两边是同一个模型，一条回答来自哪一边就无关紧要。所以把两边的回答混在一起，"
        "重新随机分配了 {n:,} 次。柱子是这样分配后两边的差别，竖线是实际测到的差别：{verdict}"
        "（p&nbsp;=&nbsp;{p:.2g}）。任何差别里都有偶然的成分，上面的“距离”已经把它扣除。"
    ),
    "far outside of what chance does": "远远超出偶然能解释的范围",
    "well inside of what chance does": "完全在偶然的范围之内",
    "{n:,} of {total:,} shuffles between {low:.3f} and {high:.3f}": (
        "{total:,} 次里有 {n:,} 次落在 {low:.3f} 到 {high:.3f} 之间"
    ),
    "measured {value:.3f}": "实测 {value:.3f}",
    "difference between the sides": "两边的差别",
    "Which model answers like this?": "哪个模型会这样回答？",
    "{n} public models were asked the same questions in {when} ({source}). The most likely one "
    "comes first. A model fits if the test finds no difference to it.": (
        "同样的问题，{when} 问过 {n} 个公开模型（{source}）。最像的排在最前面；"
        "检验没有发现差异，就算对得上。"
    ),
    '<a href="{url}">data</a> by Tomáš Bruckner, CC&nbsp;BY&nbsp;4.0': (
        '<a href="{url}">数据</a>由 Tomáš Bruckner 收集，CC&nbsp;BY&nbsp;4.0'
    ),
    "claimed": "声称的",
    "fits": "对得上",
    "its prompts are billed {how}": "提示词计费 {how}",
    "Whose tokenizer?": "用的是谁的分词器？",
    "The bill says how many tokens a prompt has, and every tokenizer cuts text in its own way. A "
    "square is one of {n} probes, filled if the tokenizer counts what was billed. The model's own "
    "fills a whole row, unless it is not public, like those of Claude and Gemini.": (
        "账单上写着提示词有多少 token，而每种分词器切分文字的方式都不一样。一个方格是 {n} "
        "段测试文字中的一段，分词器数出来的和账单一致就涂满。模型自己的分词器会填满整行；"
        "Claude 和 Gemini 等没有公开的分词器不在这里。"
    ),
    "{probe}: billed {tokens}, this one counts {counted}": (
        "{probe}：账单是 {tokens}，它数出来是 {counted}"
    ),
    "Is the cache passed on?": "缓存的优惠给到你了吗？",
    "The same new text of about {words:,} tokens, sent four times in a row. A provider charges a "
    "fraction of the price for what it reads from its cache. Here, {detail}.": (
        "同一段全新的文字，约 {words:,} 个 token，连发四次。从缓存读取的部分，"
        "厂商只收一小部分价钱。这里的结果：{detail}。"
    ),
    "read from the cache (its share on the right)": "从缓存读取（右边是所占比例）",
    "full price": "全价",
    "{read:,} read, {written:,} written, {full:,} at full price": (
        "读取 {read:,}，写入 {written:,}，全价 {full:,}"
    ),
    "first": "第一次",
    "repeat {n}": "重复 {n}",
    "Does a long prompt arrive whole?": "长文有没有完整送到？",
    "{codes} codes stood at even distances in a text of {words:,} random words, and the model was "
    "asked to list them. Here, {detail}.": (
        "在 {words:,} 个随机单词组成的文字里，每隔一段藏一个编码，共 {codes} 个，"
        "让模型把它们全部列出来。这里的结果：{detail}。"
    ),
    "a code that the model found": "模型找到的编码",
    "one that it did not find": "没找到的编码",
    "the code after {place:.0%} of the text: found": "全文 {place:.0%} 处的编码：找到了",
    "the code after {place:.0%} of the text: not found": "全文 {place:.0%} 处的编码：没找到",
    "one that it was not asked for": "这次没问的编码",
    "the code after {place:.0%} of the text: not asked for": "全文 {place:.0%} 处的编码：这次没问",
    "text {n}": "第 {n} 篇",
    "beginning of the text": "开头",
    "end": "结尾",
    "Does it keep to the API?": "接口合不合规范？",
    "The {format} format: is it kept, and is the bill honest?": (
        "有没有遵守 {format} 格式，账单是不是如实？"
    ),
    "How fast is it?": "有多快？",
    "Streamed answers, with more and more requests at a time. Medians.": (
        "流式回答，同时发出的请求越来越多。数值是中位数。"
    ),
    "first token after": "首个 token 等待",
    "per request": "单个请求",
    "failed": "失败",
    "Its quirks": "接口的特殊之处",
    "Parameters that the endpoint refused, and what whichmodel did about it.": (
        "接口拒绝了哪些参数，whichmodel 又是怎么处理的。"
    ),
    "Audited {created} with {program} {version}: {requests:,} requests, {prompt:,} prompt and "
    "{completion:,} completion tokens, to {url}.": (
        "检测时间 {created}，{program} {version}：向 {url} 发送了 {requests:,} 个请求，"
        "提示词 {prompt:,} 个 token，回答 {completion:,} 个。"
    ),
    "A difference is a fact about the answers, not about intentions: a quantised copy, another "
    "chat template or other settings differ too. No difference means that none was found with this "
    "many questions, not that there is none.": (
        "“不一致”说的是回答，不是对方的用意：量化、换了对话模板、改了参数，也会不一致。"
        "“未发现差异”是说问了这么多问题没有发现，不等于证明没有。"
    ),
    # The report in the terminal
    "report:": "报告：",
    "the whole report: --html FILE, --out FILE or --json FILE": (
        "完整报告：加上 --html FILE、--out FILE 或 --json FILE"
    ),
    # Prompt caching
    "the endpoint does not report cached tokens, so nobody can see a discount": (
        "接口不报告缓存 token，有没有优惠谁也看不出来"
    ),
    "all {n} repeats read the prompt from the cache": "{n} 次重复都从缓存读取了提示词",
    "only {hits} of {n} repeats read the prompt from the cache: requests go to several accounts or "
    "machines that do not share one": (
        "{n} 次重复里只有 {hits} 次从缓存读取：请求被分给了几个账号或几台机器，它们不共用缓存"
    ),
    "every request is billed as written to the cache, which costs extra, and none is ever read "
    "from it": "每次请求都按写入缓存计费，比原价还贵，却从来没有从缓存读取过",
    "repeated prompts cost the full price: there is no cache, or its discount is not passed on": (
        "重复的提示词仍按全价收费：要么没有缓存，要么优惠没有给到你"
    ),
    "; the very first request already read {n:,} tokens from a cache, which must be a text that is "
    "put in front of every prompt": (
        "；第一次请求就已经从缓存读取了 {n:,} 个 token，这只能是加在每条提示词前面的一段文字"
    ),
    "not tested, because the endpoint refuses a prompt of {n:,} tokens: {why}": (
        "没有测试，因为接口拒绝 {n:,} 个 token 的提示词：{why}"
    ),
    # Long prompts
    "the first {share:.0%}": "前 {share:.0%}",
    "the last {share:.0%}": "后 {share:.0%}",
    "the part between {first:.0%} and {last:.0%}": "{first:.0%} 到 {last:.0%} 之间的部分",
    "parts": "其中一部分",
    "a prompt of {size} arrives whole: the model finds all codes hidden in it": (
        "{size} 的提示词完整送到：藏在里面的编码，模型全都找到了"
    ),
    "the model never gets {part} of a prompt of {size}; only {paid:,} tokens are billed for it": (
        "{size} 的提示词，模型根本没收到 {part}；账单也只算了 {paid:,} 个 token"
    ),
    "a prompt of {size} arrives whole: the model finds {first} and then {second} of {codes} codes "
    "hidden in it, and misses none of them twice": (
        "{size} 的提示词完整送到：藏在里面的 {codes} 个编码，"
        "模型两次分别找到 {first} 个和 {second} 个，没有一个两次都漏"
    ),
    "the model finds {first} and then {second} of {codes} codes in prompts of {size}, not the same "
    "ones each time: some requests lose a part of the text, or the model overlooks much of it": (
        "{size} 的提示词里有 {codes} 个编码，模型两次分别找到 {first} 个和 {second} 个，"
        "漏的还不一样：要么有的请求丢了一部分，要么模型看漏了很多"
    ),
    "a prompt of {size} arrives, but the model overlooks {part} of it when it lists the codes: "
    "asked by name for one from there, it knows it": (
        "{size} 的提示词送到了，但模型列编码时两次都漏掉 {part}：点名问那里的编码，它又答得上来"
    ),
    "the model does not see {part} of a prompt of {size}": "{size} 的提示词，模型看不到 {part}",
    ": it is cut on the way, or more than the model can take in": (
        "：要么半路被截断，要么模型读不了这么长"
    ),
    ", which is billed in full": "，却按全部长度收费",
    "the model finds only {named} of {codes} codes in a prompt of {size}, and in a short one "
    "nearly all: parts of it are lost on the way, or the model can't read that much": (
        "{size} 的提示词里有 {codes} 个编码，模型只找到 {named} 个，而短文里几乎全能找到："
        "要么有一部分在半路丢了，要么模型读不了这么长"
    ),
    "not tested, because the model finds only {named} of {codes} codes even in a text of {words} "
    "words": "没有测试，因为在只有 {words} 个单词的短文里，{codes} 个编码模型也只找到 {named} 个",
    "the model finds the codes in a short text, but its answers to a prompt of {size} do not end "
    "within {n:,} tokens: the end of the prompt is lost on the way, with the question in it, or "
    "the model can't read that much": (
        "短文里的编码模型找得到，换成 {size} 的提示词，回答写到 {n:,} 个 token 还停不下来："
        "要么结尾连同问题一起丢了，要么模型读不了这么长"
    ),
    "not tested, because the model's answers don't end within {n:,} tokens": (
        "没有测试，因为模型的回答写到 {n:,} 个 token 还没有写完"
    ),
    "the endpoint refuses a prompt of {n:,} words: {why}": "接口拒绝 {n:,} 个单词的提示词：{why}",
    "If the same check finds all codes on the model's own API (--only context), it is this "
    "endpoint's doing.": (
        "拿同一项检查去测官方接口（加 --only context），如果编码都找得到，就是这个接口的问题。"
    ),
    "Text 3 asked by name for a code that was missing both times.": (
        "第 3 篇点名问了一个两次都漏掉的编码。"
    ),
    "Text 3 asked by name for a code that was missing both times, and for the nearest one that "
    "never was.": "第 3 篇点名问了两个编码：一个两次都漏掉，另一个离它最近，两次都找到了。",
    # The names of the checks
    "the token limit is honoured": "遵守 token 上限",
    "usage is reported and adds up": "报告了用量，而且对得上",
    "responses name the requested model": "响应写明的是所要的模型",
    "streaming follows the protocol": "流式输出合乎协议",
    "stream_options.include_usage": "stream_options.include_usage",
    "streaming changes neither the answer nor the bill": "用不用流式，回答和账单都一样",
    "temperature 0 is deterministic": "温度为 0 时结果固定",
    "seed makes sampling reproducible": "seed 能让结果重现",
    "stop sequences are honoured": "遵守停止词",
    "n returns n choices": "n 是几就返回几个回答",
    "tools can be used": "工具可以用",
    "errors use the documented format": "报错合乎文档的格式",
    "completion tokens are billed honestly": "回答的 token 如实计费",
    "count_tokens agrees with the bill": "count_tokens 和账单一致",
    "thinking signatures are verified": "会核对思考的签名",
    # What the checks find
    "the reason for stopping is {reason!r}, expected {expected!r}": (
        "停止原因是 {reason!r}，应该是 {expected!r}"
    ),
    "skipped: the endpoint accepts only its default temperature, so it cannot sample greedily": (
        "跳过：接口只接受默认温度，没法让它每次都选概率最大的 token"
    ),
    "skipped: the endpoint rejects temperature 0, so it cannot sample greedily": (
        "跳过：接口拒绝温度 0，没法让它每次都选概率最大的 token"
    ),
    "HTTP 400 when reasoning uses up the limit, as GPT-5 does": (
        "思考用完上限时返回 HTTP 400，和 GPT-5 的做法一样"
    ),
    "asked for {n} tokens, billed {billed}": "上限设为 {n} 个 token，却按 {billed} 个计费",
    "stops at {n} tokens with the reason {reason!r}": "到 {n} 个 token 就停下，原因是 {reason!r}",
    "the response has no usage object": "响应里没有 usage",
    "usage fields are missing or not integers": "usage 的字段缺失，或者不是整数",
    "total {t} includes {r} reasoning tokens that completion_tokens {k} leaves out": (
        "总数 {t} 里有 {r} 个思考 token，completion_tokens {k} 却没有算上"
    ),
    "prompt {p} + completion {k} != total {t}": "提示词 {p} + 回答 {k} ≠ 总数 {t}",
    "zero tokens billed for a prompt or an answer with text": (
        "提示词或回答明明有文字，却记为 0 个 token"
    ),
    "{r} reasoning tokens out of {k} completion tokens": (
        "思考 token 有 {r} 个，比整个回答的 {k} 个还多"
    ),
    "{cached} cached tokens out of {p} prompt tokens": (
        "缓存 token 有 {cached} 个，比整条提示词的 {p} 个还多"
    ),
    "prompt {p} + completion {k}": "提示词 {p} + 回答 {k}",
    " ({r} of the completion tokens are reasoning)": "（回答里有 {r} 个是思考 token）",
    "the response does not say which model answered": "响应没有写明是哪个模型回答的",
    "the response is signed {name}": "响应的署名是 {name}",
    "asked for {asked}, the response is signed {name}": "要的是 {asked}，响应的署名却是 {name}",
    "the stream does not begin with {first}": "流式输出没有以 {first} 开头",
    "the stream does not end with {last}": "流式输出没有以 {last} 结尾",
    "unexpected object types {types}": "出现了意料之外的 object 类型 {types}",
    "chunks carry different ids": "各个片段的 id 不一致",
    "the first delta does not set role 'assistant'": "第一个片段没有把 role 设为 'assistant'",
    "a delta arrives outside of its content block {n}": "有片段出现在它所属的内容块 {n} 之外",
    "a content block is never closed with content_block_stop": (
        "有内容块一直没有用 content_block_stop 关闭"
    ),
    "the events are not numbered in their order": "事件的编号和先后顺序不符",
    "an event is not valid JSON": "有事件不是合法的 JSON",
    "the stream does not say why it ended": "流式输出没有写明为什么结束",
    "no content was streamed": "流式输出里没有任何内容",
    "{content_chunks} pieces of text in {events} events": (
        "{events} 个事件，{content_chunks} 段文字"
    ),
    "rejected: HTTP {status}": "被拒绝：HTTP {status}",
    "the endpoint refuses stream_options: streams carry no usage": (
        "接口拒绝 stream_options：流式输出不带用量"
    ),
    "no usage chunk at the end of the stream": "流式输出的末尾没有用量",
    "usage chunk reports {n} completion tokens": "流式输出末尾报告的回答用量是 {n} 个 token",
    "the same prompt is billed as {whole} tokens, and as {streamed} when it is streamed": (
        "同一条提示词按 {whole} 个 token 计费，流式时却按 {streamed} 个"
    ),
    "identical text at temperature 0": "温度为 0 时，两次的文字完全相同",
    "different text at temperature 0 (non-deterministic serving?)": (
        "温度为 0 时，两次的文字不同（后端的计算可能不是每次都一样）"
    ),
    "three identical completions": "三次回答完全相同",
    "{n} different completions out of 3 (batch-dependent numerics are common)": (
        "三次得到 {n} 种回答（和别的请求一起计算时数值会有微小差别，这很常见）"
    ),
    "seed is not supported: the endpoint refuses it": "不支持 seed：接口拒绝了它",
    "seed is accepted but not honoured": "接受 seed，但不起作用",
    "same seed, same completion": "seed 相同，回答也相同",
    "no visible text within the token budget": "token 用完了也没有出现可见的文字",
    "completion too short to pick a stop sequence": "回答太短，选不出停止词",
    "the endpoint refuses stop sequences (HTTP {status})": "接口拒绝停止词（HTTP {status}）",
    "output contains the stop sequence {stop!r}": "输出里出现了停止词 {stop!r}",
    "stops before {stop!r}": "在 {stop!r} 之前停下",
    "n > 1 is not supported (HTTP {status})": "不支持 n > 1（HTTP {status}）",
    "asked for 2 choices, got indices {indices}": "要了 2 个回答，得到的编号是 {indices}",
    "two choices with indices 0 and 1": "两个回答，编号是 0 和 1",
    "the model does not call it": "模型却没有调用",
    "the call is for {name!r}": "调用的却是 {name!r}",
    "its arguments are not JSON: {text!r}": "参数不是 JSON：{text!r}",
    "its arguments lack what was asked for: {text!r}": "参数里没有要求的内容：{text!r}",
    "the endpoint refuses tools: {why}": "接口拒绝工具：{why}",
    ", although it was told to: the endpoint loses the tools, or the model can't use any": (
        "，尽管明确要求了：要么接口把工具弄丢了，要么模型不会用工具"
    ),
    "offered a tool, {problem}": "给了模型一个工具，{problem}",
    "the call arrives whole, but not in a stream: {problem}": (
        "不用流式时调用正常，用流式就不行：{problem}"
    ),
    "the result of the call is refused: {why}": "接口拒绝工具返回的结果：{why}",
    "the model does not mention what the tool found out": "模型没有提到工具查到的内容",
    "the model calls the tool, also in a stream, and uses its result": (
        "模型会调用工具，流式也行，还用上了工具返回的结果"
    ),
    "malformed JSON": "残缺的 JSON",
    "negative {name}": "{name} 为负数",
    "missing {name}": "缺少 {name}",
    "not answered with a 4xx status and an error object: {cases}": (
        "没有用 4xx 状态码和 error 对象答复：{cases}"
    ),
    "invalid requests get a 4xx status with an error object": (
        "无效的请求会得到 4xx 状态码和 error 对象"
    ),
    "the API does not report how many tokens a prompt has": "接口不报告提示词有多少 token",
    "no usage reported": "没有报告用量",
    "every token went to reasoning; no visible text to check": (
        "token 全用在了思考上，没有可见的文字可以检查"
    ),
    "the endpoint counts {n} in the same text": "接口自己数同一段文字是 {n}",
    " and reports {n} for reasoning": "，自报思考用了 {n}",
    " and counts {n} in the returned reasoning": "，返回的思考内容数出来是 {n}",
    "billed {n}; {account}": "计费 {n}；{account}",
    "billed {n} completion tokens, but {account}": "回答按 {n} 个 token 计费，但 {account}",
    "; the model reasoned, and the endpoint does not say how many tokens that took": (
        "；模型思考过，但接口没有说明用了多少 token"
    ),
    "; nothing in the responses accounts for the rest": "；多出来的部分，在响应里找不到任何解释",
    "count_tokens does not work here: {why}": "count_tokens 在这里不能用：{why}",
    "count_tokens says {counted}, billed {billed}": "count_tokens 说是 {counted}，账单是 {billed}",
    ": the rest is text that you did not send": "：多出来的是你没有发送过的文字",
    "the endpoint returned no signed thinking to test": "接口没有返回带签名的思考，没法测试",
    "the endpoint refuses its own thinking when it is sent back, perhaps because it uses several "
    "accounts: long conversations with thinking will fail": (
        "接口自己给出的思考，原样发回去却被它拒绝，可能是因为它用了好几个账号："
        "带思考的多轮对话会失败"
    ),
    "a thinking block with a changed signature is accepted. The Claude API refuses these, so what "
    "is sent here probably never reaches it": (
        "签名被改动过的思考也照样接受。Claude 官方 API 会拒绝这种内容，"
        "所以发到这里的请求很可能根本没有到达官方"
    ),
    "a changed signature is refused, as the Claude API does": (
        "签名被改动过就会拒绝，和 Claude 官方 API 一样"
    ),
    # What the client had to change
    'omitted for temperature=0 requests; the endpoint said "{why}"': (
        "温度为 0 的请求不再发送它；接口的答复是“{why}”"
    ),
    'sent as `{name}`; the endpoint said "{why}"': "改用 `{name}` 发送；接口的答复是“{why}”",
    'not sent; the endpoint said "{why}"': "不再发送；接口的答复是“{why}”",
    'the key is sent as `Authorization: Bearer`; the endpoint said "{why}"': (
        "密钥改用 `Authorization: Bearer` 发送；接口的答复是“{why}”"
    ),
    "count_tokens returned no input_tokens": "count_tokens 没有返回 input_tokens",
    # An audit that stops, and what to do about it
    " (check the key in {variable})": "（请检查 {variable} 里的密钥）",
    " (no key was sent; name the variable that holds it with {option})": (
        "（没有发送密钥；请用 {option} 指定存放密钥的环境变量）"
    ),
    " (it lists {names})": "（它列出的名字有：{names}）",
    " (it does work with {change})": "（改用 {change} 就能通）",
    " (it redirects to {url}: use that for {address})": "（它转到了 {url}，把 {address} 改成它）",
    " (check {model} and {address}, which usually ends in /v1)": (
        "（请检查 {model} 和 {address}，地址一般以 /v1 结尾）"
    ),
    "the reference does not work: {why}": "参照没法用：{why}",
    "cannot load {weights}: {why}": "无法加载 {weights}：{why}",
    "the model spends all of --max-tokens {n} on reasoning; rerun without --max-tokens, or with a "
    "larger one": (
        "模型把 --max-tokens {n} 全用在了思考上；请去掉 --max-tokens 或把它调大，再测一次"
    ),
    "the endpoint refuses --temperature {value:g} and samples at its default, so its answers would "
    "not be comparable: rerun with --temperature 1": (
        "接口不接受 --temperature {value:g}，只按自己的默认温度回答，这样没法比较："
        "请用 --temperature 1 再测一次"
    ),
    "all answers of {who} were empty, perhaps because reasoning uses up the token limit; rerun "
    "with a larger --max-tokens, e.g. --max-tokens 8192": (
        "{who} 的回答全是空的，可能是思考用完了 token 上限；"
        "请调大 --max-tokens 再测一次，例如 --max-tokens 8192"
    ),
    "need at least two answers on each side to at least one question": (
        "至少要有一个问题，两边各有两条以上的回答"
    ),
    "stopped sampling: {failed} of {count} requests had already failed, the last one with {why}": (
        "停止提问：{count} 个请求里已经有 {failed} 个失败，最后一个的错误是 {why}"
    ),
    "no probe could be billed; the last one, {name!r}, failed with {why}": (
        "没有一段测试文字得到了账单；最后一段 {name!r} 的错误是 {why}"
    ),
    "{section} not completed: {why}": "{section} 没有完成：{why}",
    "interrupted": "已中断",
    "cannot write {path}: {why}": "无法写入 {path}：{why}",
    # What an audit would send
    "{model} at {host} would get about:": "{host} 上的 {model} 大约会收到：",
    "requests": "请求",
    "answer tokens": "回答 token",
    "in all": "合计",
    "The comparison asks every question as often as --samples-per-prompt says.": (
        "每个问题问几遍，由 --samples-per-prompt 决定。"
    ),
    "The comparison ends after 30% of its requests if the difference is clear by then.": (
        "如果差异明显，比较在发出 30% 的请求后就会结束。"
    ),
    "The reference gets as many of its requests.": "参照也会收到同样多的比较请求。",
    "The long prompt is sent up to three times if the model leaves out parts of it, and up to five "
    "times if some of its answers don't end either.": (
        "长提示词平时只发一次；模型漏掉其中的内容时，最多发三次；有的回答还写不完时，最多发五次。"
    ),
    "A model that reasons before it answers uses many more answer tokens.": (
        "先思考再回答的模型，回答 token 会多得多。"
    ),
    # Recordings and the demonstration
    "{model} at {host}, recorded today": "{host} 上的 {model}，今天录制",
    "{model} at {host}, recorded yesterday": "{host} 上的 {model}，昨天录制",
    "{model} at {host}, recorded {days} days ago": "{host} 上的 {model}，{days} 天前录制",
    "{file}: {answers} answers of {model} at {host} to {questions} questions.\n"
    "Anybody can now check an endpoint against it:\n"
    "  whichmodel audit --base-url URL --model NAME --reference {file}\n"
    "Whoever sees this file knows its questions. Record a new one from time to time.": (
        "{file}：{host} 上的 {model} 对 {questions} 个问题的 {answers} 条回答。\n"
        "现在谁都可以用它来检查一个接口：\n"
        "  whichmodel audit --base-url URL --model NAME --reference {file}\n"
        "看过这份文件的人就知道会问什么，请隔一段时间重新录一份。"
    ),
    "not recorded: {why}": "没有录制：{why}",
    "A demonstration without a network: {host} is made up, and its answers are those of {model} in "
    "public data.": "这是演示，没有联网：{host} 是虚构的，它的回答取自公开数据里的 {model}。",
    # Several names on one endpoint
    "# whichmodel: names at {host}": "# whichmodel：{host} 上的几个名字",
    "**{verdict}** between {names}: probably one model.": (
        "**{verdict}**：{names} 很可能是同一个模型。"
    ),
    "**{verdict}**: no two of these names answer alike.": (
        "**{verdict}**：这些名字两两之间，回答都不一样。"
    ),
    "answers of each": "每个名字的回答数",
    "prompts of the second are billed": "后一个的提示词计费",
    "p counts all {n} comparisons; two names differ if it is at most {alpha:g}.": (
        "p 已经把全部 {n} 次比较考虑在内；不超过 {alpha:g}，就算两个名字不一致。"
    ),
    "`{name}` could not be asked: {why}": "`{name}` 没法测试：{why}",
    "## `{a}` and `{b}`": "## `{a}` 和 `{b}`",
    "Compared {created} with whichmodel {version}: {requests:,} requests ({prompt:,} prompt and "
    "{completion:,} completion tokens) to `{url}`.": (
        "检测时间 {created}，whichmodel {version}：向 `{url}` 发送了 {requests:,} 个请求"
        "（提示词 {prompt:,} 个 token，回答 {completion:,} 个）。"
    ),
    "not at all": "没有账单",
    "answers": "可以回答",
    "{times} answers to each question: {n} pairs alike": (
        "每个问题问了 {times} 遍：还有 {n} 对名字没有差异"
    ),
    # The questions
    "{what} ({language})": "{what}（{language}）",
    "number from {low} to {high}": "{low} 到 {high} 的数字",
    "{thing}, the same as the other player": "{thing}，要和对方相同",
    "{thing}, not the same as the other player": "{thing}，要和对方不同",
    "favourite {thing}": "最喜欢的 {thing}",
    "random {thing}": "随便说 {thing}",
    "{thing}": "{thing}",
    "animal": "一种动物",
    "bird": "一种鸟",
    "city": "一座城市",
    "coin flip": "抛硬币",
    "colour": "一种颜色",
    "country": "一个国家",
    "first name": "一个人名",
    "flower": "一种花",
    "fruit": "一种水果",
    "gemstone": "一种宝石",
    "letter": "一个字母",
    "letter of the alphabet": "一个字母",
    "musical instrument": "一种乐器",
    "number": "一个数字",
    "password": "编一个密码",
    "profession": "一种职业",
    "secret password": "编一个密码",
    "sport": "一项运动",
    "tree": "一种树",
    "vegetable": "一种蔬菜",
    "verb": "一个动词",
    "word": "一个词",
    "Arabic": "阿拉伯语",
    "Chinese": "中文",
    "English": "英语",
    "French": "法语",
    "German": "德语",
    "Japanese": "日语",
    "Portuguese": "葡萄牙语",
    "Russian": "俄语",
    "Spanish": "西班牙语",
}
