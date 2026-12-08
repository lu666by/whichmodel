# whichmodel

[![CI](https://github.com/lu666by/whichmodel/actions/workflows/ci.yml/badge.svg)](https://github.com/lu666by/whichmodel/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/whichmodel)](https://pypi.org/project/whichmodel/)
![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![License](https://img.shields.io/badge/license-MIT-green)

[English](README.md) | **简体中文**

**这个 API 背后跑的真是它声称的模型吗？按 token 计费的账单是实打实的吗？** whichmodel 可以审计任何 OpenAI 兼容的接口（中转站、网关、自建服务），给出的是证据而不是感觉：从账单里读出分词器指纹，用统计检验判断它的输出分布是否与真模型一致，检查协议实现和计费，再测一遍并发下的延迟。

```bash
pip install whichmodel

export OPENAI_API_KEY=sk-...   # 被审计接口的 key
export REFERENCE_KEY=sk-...    # 可信来源的 key
whichmodel audit --base-url https://api.example.com/v1 --model gpt-4o-mini \
    --claimed-tokenizer o200k \
    --reference-url https://api.openai.com/v1 --reference-api-key-env REFERENCE_KEY \
    --out report.md --strict
```

## 检查什么

| 问题 | 方法 | 请求数 |
|---|---|---:|
| 接口背后到底是哪个分词器？ | 对 24 条探针字符串计费，把账单上的 `prompt_tokens` 和每个候选分词器的预测对比。 | 26 |
| 它的采样和声称的模型一致吗？ | 与可信来源的补全做核双样本检验（MMD），用精确的置换检验算 p 值。 | 2 × 250 |
| 协议实现对不对？ | 10 项针对性检查：`max_tokens`、usage 加总、SSE 格式、`stream_options`、`stop`、`n`、`seed`、确定性、错误格式。 | 18 |
| 计费老实吗？ | 用声称模型的分词器重新数一遍补全文本的 token，再加上接口报告或返回的推理部分。 | 4 |
| 并发下表现如何？ | 不同并发度下的首 token 延迟、流式分块间隔和吞吐。 | 44 |

可以用 `--only` / `--skip` 只跑其中几项。加上 `--strict` 后，只要有检查失败、等价性检验拒绝或账单与声称的分词器矛盾，退出码就是 2，方便接进 CI 或作为采购前的验收。

## 为什么需要它

很多应用通过中转站、聚合平台和"OpenAI 兼容"的转售商调用模型，自建接口跑的权重和量化方式也由别人决定。用便宜模型冒充贵模型、换成量化版、偷偷注入系统提示词、多算 token——单看一次回复都看不出来，但在大量回复里会留下统计痕迹。Gao、Liang 和 Guestrin 在 2024 年审计了 31 个提供 Llama 模型的商业接口，其中 11 个的输出分布与 Meta 发布的参考权重不同。whichmodel 把这类审计变成一条命令。

## 工作原理

[方法说明](docs/method.md)里有细节和推导。

### 1. 从账单里读出分词器指纹

每个响应都会报告 `usage.prompt_tokens`，也就是服务商用*实际运行的模型*的分词器数出来的提示词长度。不同分词器在很多字符串上的切法不同（数字怎么分组、连续空格怎么合并、中日韩文字和 emoji 怎么切），所以几条探针字符串就能确定分词器属于哪个家族。

对话模板会额外加 token，而且各家不一样。所以每条探针都**差分**测量：

```
added(probe) = billed(base + "\n\n" + probe) − billed(base)
```

模板开销在两次请求里相同，互相抵消；剩下的正好是探针本身增加的 token 数，每个候选分词器都能对同样两个字符串给出精确预测。每条探针一次请求，`max_tokens=1`。内置 7 个家族（OpenAI o200k 和 cl100k、Llama 3、Qwen、DeepSeek-V3、Gemma 3、SmolLM2），也可以用 `--candidate NAME=hf:org/repo` 加入 Hugging Face Hub 上的任何分词器。任意两个内置分词器至少在 24 条探针中的 9 条上结果不同；唯一在全部探针上都一致的一对是 o200k 和 Phi-4-mini 的分词器，它们其实是同一个分词器。

### 2. 模型等价性检验

"这个接口跑的是不是模型 X"可以转化成双样本检验：用相同的提示词，分别从被审计接口和 X 的可信来源（官方 API，或者用 [nanoserve](https://github.com/lu666by/nanoserve) 在本地跑权重，即 `--reference-local`，可以是本地目录或 Hugging Face 仓库名）采样补全，再用 Gao 等人（ICLR 2025）提出的 Hamming 核计算最大均值差异（MMD）：

```
k((i, x), (j, y)) = 1[i = j] · (1/L) · Σ_l 1[x_l = y_l]     （取前 L = 50 个字符）
```

只在同一提示词内部逐字符比较补全，不需要分词器。统计量是各提示词上两侧无偏 MMD² 的平均值；p 值通过在每个提示词内部打乱"接口/参考"标签得到，在原假设下是精确的。

推理模型从它开始采样的地方比较：推理文本排在最前面，不管接口是放在单独字段里返回，还是以 `<think>` 开头写在回答里。中转站卖的"满血版 DeepSeek-R1"是不是真的，就可以这样拿真权重来对比。如果接口拒绝 `--temperature` 指定的温度，检验会直接停止，而不是拿不同温度下的样本做比较。

要多少样本才够？[`benchmarks/power.py`](benchmarks/power.py) 在已知真相的合成模型上做了回答：25 个提示词、α = 0.05 时，100 次审计中拒绝原假设的比例。

| 每个提示词的补全数（每侧） | 同一模型 | 换了模型 | 温度 0.7 vs 1.0 | 温度 0.9 vs 1.0 | logit 噪声 σ = 1.0 | σ = 0.6 | σ = 0.3 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5（125） | 0.06 | 1.00 | 0.78 | 0.10 | 0.66 | 0.22 | 0.07 |
| **10（250），默认值** | 0.05 | 1.00 | 0.99 | 0.12 | 0.98 | 0.57 | 0.13 |
| 20（500） | 0.09 | 1.00 | 1.00 | 0.25 | 1.00 | 0.89 | 0.33 |
| 40（1000） | 0.01 | 1.00 | 1.00 | 0.52 | 1.00 | 1.00 | 0.59 |

第一列是误报率，保持在 α 附近。换模型用最少的样本就能发现；细微的扰动（在标准差为 2 的 logits 上加高斯噪声，用来模拟量化）需要更多样本。

### 3. 协议与计费检查

每项检查只发几个小请求，返回 PASS、WARN、FAIL 或 INFO，并附上看到的证据：超出 `max_tokens`、`prompt + completion ≠ total`、流没有以 `[DONE]` 结尾或第一个 delta 没有 `role`、`stop` 串漏进输出、`n` 被忽略、错误不是 `4xx {"error": …}` 格式、贪心解码结果不确定、`seed` 不生效，以及补全 token 的计费超出声称分词器对文本的计数（超出 10% 加每个响应 2 个 token）。

### 4. 并发下的延迟

在几个并发度下流式请求，报告首 token 延迟、流式分块之间的间隔、单请求和总吞吐、每块的字符数。分块经常一次带好几个 token，说明服务端在缓冲或用了投机解码；首 token 延迟随并发上升而单请求速度不变，说明是在排队而不是在批处理。

## 真实接口，包括推理模型

各家接口和 OpenAI 参考实现之间有很多不算欺诈的差异，把这些差异判成欺诈的审计工具没有用。whichmodel 会处理这些差异，并在报告里写明：

* **被拒绝的参数公开地调整一次。** OpenAI 的推理模型（o 系列、GPT-5）收到 `max_tokens` 或不等于 1 的温度会返回 HTTP 400，Mistral 对未知字段返回 pydantic 风格的 422，Azure 和 Gemini 的报错措辞又各不相同。whichmodel 读懂报错后，改用 `max_completion_tokens` 或不再发送该参数，并把每处改动列在报告的 *Endpoint quirks* 一节。依赖被去掉参数的检查会注明已跳过（例如"接口只接受默认温度"），而不是判为失败。`stop`、`n` 这类本身就是被检查对象的参数永远不会被去掉：它们被拒绝本身就是检查结果。
* **推理 token 计入账目，不会被当成多算。** 推理 token 按补全 token 计费，但一般不显示。接口报告了 `completion_tokens_details.reasoning_tokens` 时，计费检查把它算进来；接口返回了推理文本（`reasoning_content`、`reasoning`）时，就数这段文本。需要可见文本的检查会给推理模型多留 1,024 个 token 用来思考。响应里没有任何东西能解释的账单，照样判为失败。
* **限流和网络抖动不会中断审计。** 429 和 5xx 响应按 `Retry-After` 或 `retry-after-ms` 要求的时间等待（最多 60 秒），断开的连接会重试，网关在 200 响应里或流中途发来的错误也按错误处理。
* **审计花了多少一目了然。** 报告开头汇总了所有响应的提示词、补全和推理 token 数。

测试服务用各家原样的报错文本复现了上面每一种行为，所以它们都有测试覆盖；但 CI 里没有付费 API 的 key，没有从 CI 对这些付费接口实际跑过。具体规则见[方法说明第 5 节](docs/method.md#5-endpoint-quirks)。

## 一次真实的审计

每次 [CI](https://github.com/lu666by/whichmodel/actions/workflows/ci.yml) 都会在 CPU 机器上启动两个 [nanoserve](https://github.com/lu666by/nanoserve) 服务，都自称 `SmolLM2-135M-Instruct`：一个真的在跑它，另一个用这个名字跑 SmolLM2-360M-Instruct。whichmodel 以诚实的那个为参考，审计两者。下面摘自其中一次运行（完整报告在每次运行的摘要里）：

| | 诚实接口 | 用 135M 的名字跑 360M |
|---|---|---|
| 分词器指纹 | SmolLM2，24/24 条探针吻合 | SmolLM2，24/24 条探针吻合 |
| 等价性检验，250 对 250 条补全 | MMD² = 0.018，p = 0.027：在 α = 0.01 下不拒绝 | MMD² = 0.037，p = 0.001：**判为不同** |
| 协议与计费检查 | 11/11 通过 | 未运行 |
| `--strict` 退出码 | 0 | 2 |

两个模型共用分词器，账单分不出来，补全分布可以。1,000 次置换能给出的最小 p 值就是 0.001。CI 对诚实接口用 α = 0.01，保证仅因偶然而失败的概率不超过 1%。

诚实接口的延迟数据从外部就能看出连续批处理：并发从 1 增加到 16 时，单个请求变慢，总吞吐却增长到 6 倍。

| 并发 | 首 token 延迟 p50 | 分块间隔 p50 | 单请求 tok/s | 总 tok/s |
|---:|---:|---:|---:|---:|
| 1 | 79 ms | 43 ms | 23.3 | 23.0 |
| 4 | 217 ms | 74 ms | 13.5 | 52.0 |
| 16 | 535 ms | 104 ms | 9.5 | 143.3 |

## 局限

* **指纹只能确定分词器家族，确定不了具体模型。** Qwen2.5-7B 和 Qwen2.5-72B 共用分词器，SmolLM2 各个尺寸也一样。区分同一家族的模型要靠等价性检验。
* **"不同"只说明不同，不说明为什么。** 换了模型、量化、注入系统提示词、默认采样参数不同，都会改变分布。报告里逐提示词的差异、重复补全的提示和其他几项检查可以帮助缩小范围。
* **"没有发现差异"不等于证明相同。** 细微的扰动需要更多样本（见上表）；要更严格就调大 `--samples-per-prompt`。
* **服务商如果能认出审计请求，可以把它们转给真模型。** 内置提示词是公开的：用 `--prompts` 换成自己的，并把审计分散到不同时间。Cai 等人（2025）讨论了这类攻击，认为只有硬件级的可信执行与证明才能彻底解决。
* **隐藏的推理 token 只能采信接口的说法。** 接口报告的推理 token 数按报告值计入；能重新数的只有可见文本和返回的推理文本。

## 开发

```bash
pip install -e ".[dev]"
pytest
```

测试跑在一个假的 OpenAI 服务（[`tests/fake_api.py`](tests/fake_api.py)）上，它可以通过开关制造特定的问题（换模型、logits 加噪声、忽略 `max_tokens`、流不以 `[DONE]` 结尾、多算 token……），也能模仿特定服务商（带 OpenAI 参数报错的推理模型、Mistral 的 422、限流），所以每项检查都正反两面测过。CI 在 Linux、Windows、macOS 上跑测试，加载每个内置分词器，并按上文审计 nanoserve。

## 参考文献

* I. Gao, P. Liang, C. Guestrin. [Model Equality Testing: Which Model Is This API Serving?](https://arxiv.org/abs/2410.20247) ICLR 2025.
* W. Cai, T. Shi, X. Zhao, D. Song. [Are You Getting What You Pay For? Auditing Model Substitution in LLM APIs](https://arxiv.org/abs/2504.04715). 2025.
* A. Gretton, K. Borgwardt, M. Rasch, B. Schölkopf, A. Smola. A Kernel Two-Sample Test. JMLR 13, 2012.

## 许可证

MIT
