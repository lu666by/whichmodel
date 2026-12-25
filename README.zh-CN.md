<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/lu666by/whichmodel/main/docs/assets/banner-zh-dark.png">
    <img src="https://raw.githubusercontent.com/lu666by/whichmodel/main/docs/assets/banner-zh-light.png" width="846" alt="whichmodel：这个 API 给你的，真的是你付钱买的那个模型吗？">
  </picture>
</p>

<p align="center">
  <a href="https://github.com/lu666by/whichmodel/actions/workflows/ci.yml"><img src="https://github.com/lu666by/whichmodel/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="https://pypi.org/project/whichmodel/"><img src="https://img.shields.io/pypi/v/whichmodel" alt="PyPI"></a>
  <a href="https://pypi.org/project/whichmodel/"><img src="https://img.shields.io/badge/python-3.10%E2%80%933.13-blue" alt="Python 3.10 至 3.13"></a>
  <a href="https://github.com/lu666by/whichmodel/blob/main/LICENSE"><img src="https://img.shields.io/badge/license-MIT-green" alt="许可证：MIT"></a>
</p>

<p align="center"><a href="https://github.com/lu666by/whichmodel/blob/main/README.md">English</a> · <b>简体中文</b></p>

中转站说卖给你的是 Claude Opus，价格却只有官方的零头。只看一条回答，谁也分不出真假；看上几百条短回答，就能分出来。

**whichmodel 替你问这几百个短问题，用一句话给出结论，再把证据摆出来。** 挂着贵模型的名字卖便宜模型、账单里藏着看不见的提示词、从不生效的缓存、半路被砍掉的长文，它都能查出来。它在你自己的电脑上运行，密钥只发给你要查的那个接口，不经过任何检测网站。

```bash
# 先看效果：不要密钥，不用接口，几秒钟
uvx whichmodel demo --lang zh
```

不想装，也可以[**在浏览器里直接看一份示例报告**](https://lu666by.github.io/whichmodel/zh.html)。

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/lu666by/whichmodel/main/docs/assets/report-zh-dark.png">
    <img src="https://raw.githubusercontent.com/lu666by/whichmodel/main/docs/assets/report-zh-light.png" width="846" alt="一份检测报告。结论：不一致，回答像 claude-haiku-4.5，不像 claude-opus-4.8。下面逐条列出：提示词是用另一种模型的分词器计数的；每次请求多收 412 个看不见的 token；长文的前 70% 模型看不到；重复的提示词按全价收费；13 项接口检查全部通过。">
  </picture>
  <br>
  <sub>这是演示：中转站是虚构的，声称卖 Claude Opus 4.8，给出的却是公开数据里 Claude Haiku 4.5 的回答。<br>
  运行 <code>whichmodel demo --lang zh --html report.html</code> 就能在自己电脑上得到这一页。</sub>
</p>

## 查一个接口

```bash
export RELAY_KEY=sk-... WHICHMODEL_LANG=zh
uvx whichmodel audit --base-url https://relay.example/v1 --model claude-opus-4-8 \
    --api-key-env RELAY_KEY --html report.html
```

`uvx` 随 [uv](https://docs.astral.sh/uv/) 一起安装；用 `pip install whichmodel` 也行。在 PowerShell 里，第一行写成 `$env:RELAY_KEY = "sk-..."; $env:WHICHMODEL_LANG = "zh"`，后面的命令写在一行里，去掉 `\`。

whichmodel 自带 167 个公开模型在 2026 年 7 月的回答，Claude、GPT、Gemini、Grok、Qwen、DeepSeek 等都有（用 `whichmodel known` 查看）。要查的模型在里面，就不需要真模型的密钥。模型更新，或者想要更有把握的结论，就和真模型比：

| 你手上有 | 加上 |
|---|---|
| 官方 API 的密钥 | `--reference-url https://api.anthropic.com/v1 --reference-api anthropic` |
| 别人录好的一份文件 | `--reference opus.json` |
| 开源模型的权重 | `--reference-local Qwen/Qwen2.5-0.5B-Instruct` |

这份文件只要有一个人用官方密钥录一次，别人都能拿去用。里面只有回答，没有密钥：

```bash
whichmodel record --base-url https://api.anthropic.com/v1 --api anthropic \
    --model claude-opus-5-6 --out opus.json
```

同一个接口卖好几个名字，也可以查它们到底是不是不同的模型，这不需要任何参照：

```bash
whichmodel compare --base-url https://relay.example/v1 --api-key-env RELAY_KEY \
    --models gpt-5.5 gpt-5.4 gpt-5.4-mini
```

给 Claude Code 用的接口加 `--api anthropic`，给 Codex 用的加 `--api responses`。`--dry-run` 先告诉你会发出多少请求，不真的发。加上 `--strict`，查出问题时退出码是 2，可以放进定时任务，盯着团队每天在用的中转站。

国内连不上 Hugging Face 时，设置环境变量 `HF_ENDPOINT` 指向镜像站即可。只有 `--reference-local` 和自己添加的分词器才需要下载，其余功能都不用。

## 能查出什么

| 问题 | 怎么查 |
|---|---|
| **是不是那个模型？** | “随便说一种动物”这类没有标准答案的问题，每个模型都有自己的偏好。用精确的统计检验比较被测接口和真模型的回答。 |
| **是谁在数 token？** | 每家模型切分文字的方式都不一样。发出 24 段特制的文字，看每段在账单上多出几个 token，就知道背后用的是谁的分词器，闭源模型也认得出。 |
| **有没有偷塞提示词？** | 和正常接口的账单相比，每次请求固定多收了多少 token。 |
| **长文有没有完整送到？** | 在 32,000 个词里藏 10 个编码，让模型全部列出来。同一段两次都漏掉，就点名再问那里的一个；还是答不上来，要么是半路被截断了，要么是模型读不了这么长。 |
| **缓存省下的钱到你手里了吗？** | 同一段长文发四次，看账单上是读了缓存、每次重写缓存，还是次次全价。 |
| **工具调用能不能用？** | 完整的和流式的各调用一次，再看模型会不会用工具返回的结果。 |
| **回答的账单对不对？** | 把回答当作提示词再发回去，让接口自己重新数一遍。 |
| **接口合不合规范？** | 最多 13 项：token 上限、用量、流式输出、停止词、报错格式、`count_tokens`、Claude 的思考签名。 |
| **快不快？** | 同时发 1、4、16 个请求时，首字要等多久、每秒出多少 token。 |

## 结论有多可靠

两边如果是同一个模型，部署方式也一样，被误判成“不一致”的概率最多 1%（可以用 `--alpha` 改）。这不是估计出来的：p 值来自把两边的回答反复打乱重排，不管是什么模型，这个上限都成立。同一个模型换一家平台部署，回答可能真的会变，比如做了量化：和自带的公开模型比时，这样的审计有 8.5% 得出“不一致”。

至于换了模型能抓住多少，是拿 136 个真实模型 [公开的回答](https://doi.org/10.5281/zenodo.21278557)两两配对，全部试了一遍测出来的：

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/lu666by/whichmodel/main/docs/assets/distance-zh-dark.png">
    <img src="https://raw.githubusercontent.com/lu666by/whichmodel/main/docs/assets/distance-zh-light.png" width="846" alt="两张直方图，横轴是被测回答与真模型回答的距离。真模型：99.6% 的审计小于 0.06。别的模型：92% 不小于 0.2。">
  </picture>
</p>

| 接口背后是 | 60 个请求后查出 | 120 个 | 200 个 |
|---|---:|---:|---:|
| 别家厂商的模型 | 98.0% | 99.9% | 99.99% |
| 同一厂商的另一个模型 | 92.9% | 97.2% | 97.5% |
| 一半请求换成了别的模型 | 60.7% | 84.2% | 93.8% |
| **真模型（误报）** | 0.1% | 0.5% | 0.8% |

上面是和真模型的录制文件比较的结果。没查出来的，大多是同一个模型的两个版本或两个名字，比如 `gpt-4o` 和 `gpt-4o-2024-08-06`。没有任何参照、只和自带的 167 个公开模型比时，60 个请求能查出 97.0% 的跨厂商替换，以及 91.7% 的同厂商替换。全部数字见[方法说明](https://github.com/lu666by/whichmodel/blob/main/docs/method.md)（英文），算出这些数字的脚本在 [`benchmarks/`](https://github.com/lu666by/whichmodel/tree/main/benchmarks)。

## 一次真实的审计

演示里的中转站是虚构的，这一次是真的：在一台笔记本电脑上用 [nanoserve](https://github.com/lu666by/nanoserve) 运行两个很小的开源模型，SmolLM2-135M 和 SmolLM2-360M，对外都叫较小的那个的名字。它们用同一种分词器，账单一模一样，只有回答能把它们分开。

| 名字背后是 | 分词器 | 和真模型同时提问 | 和真模型的录制文件比 |
|---|---|---|---|
| 真模型 | 24/24 对得上 | 未发现差异，p = 0.47 | 未发现差异，p = 1 |
| 较大的那个 | 24/24 对得上 | **不一致**，p = 0.0001 | **不一致**，p = 0.0007 |

这是很难的情况：这么小的模型几乎从不给出两次同样的回答。问 200 次，一百次审计里能抓到 65 次或 99 次，要看抽到哪些问题；问 400 次，能抓到 99 次。遇到这种模型，报告会说明，也会告诉你怎么办（`--samples-per-prompt 20`）。每次改动代码，CI 都会把这两次现场审计重做一遍。

## 和同类工具比

做这件事的好工具不止一个。下表是它们各自文档里的说法（2026 年 12 月）：

| | 靠什么下结论 | 为此要发的请求 | 自带的模型 |
|---|---|---:|---|
| **whichmodel** | 和声称的模型做精确检验，误报率最多 1% | 60 到 200 | 167 个，2026 年 7 月 |
| [relaycheck](https://github.com/YanYunCY/relaycheck) | 和录制文件做置换检验，实测误报率 0.05% | 约 590 | 5 个较新的 GPT 模型 |
| [dubias](https://github.com/Ikaleio/dubias) | 在自带的库里排名，给出置信度 | 3 个长请求 | 89 个，包括 Claude Opus 5.6 和 GPT-6.3 Astra |
| [ModelTrace](https://github.com/xqy2006/ModelTrace) | 在自带的库里排名，把握不够就不下结论 | 3 个长请求 | 23 个较新的 Claude 和 GPT 模型 |
| [AI-Infra-Guard](https://github.com/Tencent/AI-Infra-Guard) 的 API 检测 | 在自带的库里排名，再加风险评分 | 50 到 500 | 29 个，另有同样的 167 个 |

只想快速猜一下是哪个新模型，dubias 和 ModelTrace 只要三个请求。relaycheck 和 whichmodel 最像，它也查偷塞的提示词、被砍的长文、不生效的缓存和坏掉的工具调用。AI-Infra-Guard 是一整套安全平台，还会查回答有没有被篡改。

whichmodel 适合结论要靠得住、要拿给别人看的时候：误报率写明并且实测过；每次比较都用新问题；没有密钥也能从账单认出闭源模型的分词器；能让同一个接口卖的几个名字互相比；所有证据汇成一页。

## 要花多少钱

| `whichmodel audit` | 请求数 | 提示词 token | 回答 token | Claude Opus 5.6 |
|---|---:|---:|---:|---:|
| `--only known` | 61 | 4,600 | 240 | 0.02 美元 |
| `--only equality --reference 文件` | 60 到 200 | 最多 6,300 | 最多 1,000 | 最多 0.05 美元 |
| 全部项目，不带参照 | 165 | 58,000 | 6,900 | 0.37 美元 |
| 全部项目，带 `--reference-url` | 365 | 71,000 | 8,900 | 0.46 美元 |

价格按每百万 token 输入 4 美元、输出 20 美元算，不含发给参照接口的 200 个请求。提示词里大约一半是那一篇长文；模型漏了其中的内容时，最多再发两篇一样长的。会先思考再回答的模型，回答要用更多 token。发送之前可以先用 `--dry-run` 看一眼。

## 局限

* **“不一致”不等于造假。** 量化、换了对话模板、改了默认参数，都会让回答变样。公开数据里，同一个开源模型放在两家平台上，238 组里有 82 组回答也不一样。报告会列出差别最大的是哪些问题、差在哪里。
* **“未发现差异”不等于证明是真的。** 如果中转站只把十分之一的请求换成别的模型，十次审计有九次发现不了。
* **对方可能认出检测，专门转给真模型。** 和真接口现场比较时，问题每次都重新抽取，用八种语言出题，就是为了让它难认，但不能完全排除。隔几天再查一次，或者用 `--prompts` 换成你自己的问题。
* **自带的模型库停在 2026 年 7 月。** 更新的模型不在里面，厂商也会悄悄更换同一个名字背后的模型。用录制文件就没有这两个问题。
* **思考过程只能听对方报数。** 不展示出来的内容，外人没法替你数 token。

## 文档

* [方法说明](https://github.com/lu666by/whichmodel/blob/main/docs/method.md)（英文）：每一项怎么查、有什么前提、实测效果如何，以及接口可以怎样作弊
* [更新日志](https://github.com/lu666by/whichmodel/blob/main/CHANGELOG.md)（英文）
* 当作 Python 库使用：`from whichmodel import Client, run_checks, staged_test`

参与开发：

```bash
git clone https://github.com/lu666by/whichmodel && cd whichmodel
pip install -e ".[dev]"
pytest
```

测试用的是一个[假服务器](https://github.com/lu666by/whichmodel/blob/main/tests/fake_api.py)：whichmodel 要查的每一种作弊它都会，各家真实接口的怪脾气它也会模仿。CI 在 Linux、Windows、macOS 上运行这些测试，并审计两个由 [nanoserve](https://github.com/lu666by/nanoserve) 运行的真实小模型。

## 致谢

* 回答比较的方法来自 I. Gao、P. Liang、C. Guestrin 的论文 [Model Equality Testing: Which Model Is This API Serving?](https://arxiv.org/abs/2410.20247)（ICLR 2025）。
* 问题的思路和公开模型的回答来自 Tomáš Bruckner 的研究 [One Token Is Enough](https://arxiv.org/abs/2607.10252)（2026）。

## 许可证

[MIT](https://github.com/lu666by/whichmodel/blob/main/LICENSE)。随包附带的公开模型回答由 Tomáš Bruckner 收集，采用 [CC BY 4.0](https://github.com/lu666by/whichmodel/blob/main/THIRD_PARTY_NOTICES.md)。
