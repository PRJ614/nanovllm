<p align="center">
<img width="300" src="assets/logo.png">
</p>

<p align="center">
<a href="https://trendshift.io/repositories/15323" target="_blank"><img src="https://trendshift.io/api/badge/repositories/15323" alt="GeeeekExplorer%2Fnano-vllm | Trendshift" style="width: 250px; height: 55px;" width="250" height="55"/></a>
</p>

# Nano-vLLM

A lightweight vLLM implementation built from scratch.

## Key Features

* 🚀 **Fast offline inference** - Comparable inference speeds to vLLM
* 📖 **Readable codebase** - Clean implementation in ~ 1,200 lines of Python code
* ⚡ **Optimization Suite** - Prefix caching, Tensor Parallelism, Torch compilation, CUDA graph, etc.

## Installation

```bash
pip install git+https://github.com/GeeeekExplorer/nano-vllm.git
```

## Model Download

To download the model weights manually, use the following command:
```bash
huggingface-cli download --resume-download Qwen/Qwen3-0.6B \
  --local-dir ~/huggingface/Qwen3-0.6B/ \
  --local-dir-use-symlinks False
```

## Quick Start

See `example.py` for usage. The API mirrors vLLM's interface with minor differences in the `LLM.generate` method:
```python
from nanovllm import LLM, SamplingParams
llm = LLM("/YOUR/MODEL/PATH", enforce_eager=True, tensor_parallel_size=1)
sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
prompts = ["Hello, Nano-vLLM."]
outputs = llm.generate(prompts, sampling_params)
outputs[0]["text"]
```

## Benchmark

See `bench.py` for benchmark.

**Test Configuration:**
- Hardware: RTX 4070 Laptop (8GB)
- Model: Qwen3-0.6B
- Total Requests: 256 sequences
- Input Length: Randomly sampled between 100–1024 tokens
- Output Length: Randomly sampled between 100–1024 tokens

**Performance Results:**
| Inference Engine | Output Tokens | Time (s) | Throughput (tokens/s) |
|----------------|-------------|----------|-----------------------|
| vLLM           | 133,966     | 98.37    | 1361.84               |
| Nano-vLLM      | 133,966     | 93.41    | 1434.13               |


## Star History

[![Star History Chart](https://api.star-history.com/svg?repos=GeeeekExplorer/nano-vllm&type=Date)](https://www.star-history.com/#GeeeekExplorer/nano-vllm&Date)

## 推理参数详解（Sampling Parameters）

下面补充一份面向实战的参数说明，先讲 **nano-vLLM 当前代码中已支持的参数**，再讲业界常见但当前版本未直接开放的参数，方便你后续扩展。

### 1) nano-vLLM 当前已支持参数

当前 `nanovllm/sampling_params.py` 中定义了 3 个核心参数：

- `temperature`（温度）
  - 作用：对 logits 做缩放，控制输出随机性。
  - 数学直觉：
    $$p_i = \mathrm{softmax}(z_i / T)$$
    其中 $T$ 为温度，$z_i$ 为第 $i$ 个 token 的 logit。
  - 取值影响：
    - $T < 1$：分布更尖锐，更保守、更稳定；
    - $T = 1$：原始分布；
    - $T > 1$：分布更平滑，随机性更强，发散风险更高。
  - 当前实现约束：`temperature > 1e-10`，即不允许严格 greedy（完全贪心）模式。

- `max_tokens`（最大生成长度）
  - 作用：限制 **新生成 token 数**（不含输入 prompt）。
  - 工程意义：
    - 防止回答过长导致时延和成本失控；
    - 是离线批推理里最常见的“硬上限保险丝”。

- `ignore_eos`（是否忽略结束符）
  - 作用：控制命中 EOS 后是否立即停止。
  - 行为：
    - `False`：遇到 EOS 就结束（更常见）；
    - `True`：忽略 EOS，继续生成直到 `max_tokens`。
  - 常见场景：压测吞吐时常设为 `True`，让每条请求尽量跑满，便于比较引擎性能。

---

### 2) 大模型推理中常见参数（通用知识）

> 下面这些参数是 LLM 推理里非常常见的控制项，很多框架（如 vLLM / Transformers / OpenAI 兼容接口）都会支持。nano-vLLM 当前版本未全部开放，但你后续很容易在采样器中扩展。

- `top_k`
  - 只在概率最高的前 $k$ 个 token 中采样。
  - 小 `top_k` 更稳、更确定；大 `top_k` 更开放。

- `top_p`（nucleus sampling）
  - 动态选取累计概率达到 $p$ 的最小候选集合，再在集合内采样。
  - 常见经验：`top_p` 在 0.8–0.95 常用于平衡质量与多样性。

- `repetition_penalty`
  - 对已出现 token 施加惩罚，缓解重复和“复读机”问题。
  - 惩罚过强会导致语言不自然或语义跳跃。

- `frequency_penalty` / `presence_penalty`
  - `frequency_penalty`：按出现次数惩罚；
  - `presence_penalty`：只要出现过就惩罚。
  - 常用于对话与创作场景，降低机械重复。

- `stop`（停止词/停止序列）
  - 一旦输出命中指定字符串或 token 序列即提前结束。
  - 对构建 API、结构化输出、Agent 工具调用非常关键。

- `min_tokens`
  - 限制最少生成长度，防止模型过早输出 EOS。

- `seed`
  - 固定随机种子可提高复现实验能力（同模型、同参数、同环境下结果更可重复）。

- `logprobs` / `top_logprobs`
  - 返回每步 token 概率信息，便于调试、重打分、置信度分析。

---

### 3) 参数联动建议（实战）

- 稳定问答（事实性任务）
  - 建议：较低 `temperature`（如 0.2–0.7）+ 适中 `max_tokens`。

- 创意生成（文案/故事）
  - 建议：较高 `temperature`（如 0.8–1.2）+ 可配合 `top_p`（若实现）。

- 压测吞吐
  - 建议：`ignore_eos=True` + 较大 `max_tokens`，减少样本间长度差异对统计的影响。

- 线上服务默认值
  - 可先从“稳妥默认”开始：`temperature=0.6~0.8`、合理 `max_tokens`、`ignore_eos=False`。

---

### 4) 与 nano-vLLM 当前实现的对应关系

- 在当前代码中：
  - `temperature` 会进入采样器，对 logits 做缩放；
  - `max_tokens` 和 `ignore_eos` 在调度后处理阶段决定序列何时结束。
- 如果你要继续扩展 `top_k/top_p/repetition_penalty`：
  - 入口建议放在 `SamplingParams`；
  - 逻辑建议放在 `layers/sampler.py`；
  - 结束条件/约束相关逻辑可在 `scheduler.py` 的后处理里补充。