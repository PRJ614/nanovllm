# 导入 os，用于检查模型目录是否存在。
import os
# 导入 dataclass，用于定义简洁的配置数据结构。
from dataclasses import dataclass
# 导入 AutoConfig，用于从 Hugging Face 模型目录加载配置。
from transformers import AutoConfig


# 使用数据类定义统一配置对象，供整个 nano-vllm 引擎共享。
@dataclass
class Config:
    """nano-vllm 运行时配置。

    这些字段会在引擎初始化、调度和执行阶段反复使用：
    - `model`：模型权重目录或模型标识，`AutoConfig` 和 tokenizer 都依赖它加载元数据。
    - `max_num_batched_tokens`：单轮调度最多处理多少个 token，主要限制 prefill 阶段的总工作量。
    - `max_num_seqs`：同一时刻允许并发保留多少条序列，用来限制请求并发度和调度压力。
    - `max_model_len`：单条序列允许的最大上下文长度，初始化后会再和模型真实上限取最小值。
    - `gpu_memory_utilization`：计划拿出多少比例的 GPU 显存给 KV Cache，值越大通常能容纳更多并发上下文。
    - `tensor_parallel_size`：张量并行分片数；大于 1 时会拉起多个 worker，共同完成一次前向计算。
    - `enforce_eager`：是否禁用 CUDA Graph 等静态执行优化，强制走 eager 路径，通常用于兼容性或调试。
    - `hf_config`：从 Hugging Face 读取到的模型配置对象，运行时自动填充，不需要用户手动传入。
    - `eos`：结束 token 的 id，通常由 tokenizer 初始化后写回，用来判断生成何时停止。
    - `kvcache_block_size`：KV Cache 按块分配时的块大小，越大管理开销越低，但粒度也更粗。
    - `num_kvcache_blocks`：当前显存预算下可分配的 KV Cache 块数量，通常在运行时推导或更新。
    """
    # 模型目录路径，通常指向本地 Hugging Face 权重目录。
    model: str
    # 一次调度允许处理的最大 token 数，用于限制 prefill 批大小。
    max_num_batched_tokens: int = 16384
    # 一次最多允许同时运行的序列数，用于限制并发请求数量。
    max_num_seqs: int = 512
    # 推理允许的最大上下文长度，会结合模型配置进一步裁剪。
    max_model_len: int = 4096
    # GPU 显存可用于 KV Cache 的占比，决定可容纳多少缓存块。
    gpu_memory_utilization: float = 0.9
    # Tensor Parallel 的并行卡数，决定是否启用多进程多卡执行。
    tensor_parallel_size: int = 1
    # 是否强制使用 eager 模式运行模型，而不是 CUDA Graph。
    enforce_eager: bool = False
    # Hugging Face 配置对象，初始化后会自动填充。
    hf_config: AutoConfig | None = None
    # 结束 token 的 id，通常会在 tokenizer 初始化后写入。
    eos: int = -1
    # KV Cache 的块大小，当前实现要求按 256 对齐。
    kvcache_block_size: int = 256
    # 可用 KV Cache 块数，运行时根据显存自动计算。
    num_kvcache_blocks: int = -1

    # 在数据类初始化完成后执行额外校验与配置补全。
    def __post_init__(self):
        # 确保模型路径是一个有效目录，避免后续加载权重时报错。
        assert os.path.isdir(self.model)
        # 确保 KV Cache 块大小满足当前实现的对齐要求。
        assert self.kvcache_block_size % 256 == 0
        # 限制 tensor parallel 大小在支持范围内。
        assert 1 <= self.tensor_parallel_size <= 8
        # 读取模型配置，供后续模型构建、显存估算和上下文长度校验使用。
        self.hf_config = AutoConfig.from_pretrained(self.model)
        # 用用户设定值与模型最大位置编码长度取较小值，防止越界。
        self.max_model_len = min(self.max_model_len, self.hf_config.max_position_embeddings)
        # 确保单批最大 token 数不少于单条序列最大长度，否则调度会无法容纳完整请求。
        assert self.max_num_batched_tokens >= self.max_model_len