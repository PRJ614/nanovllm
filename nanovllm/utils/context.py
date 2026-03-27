# 导入 dataclass，用于定义轻量级上下文数据结构。
from dataclasses import dataclass
# 导入 torch，用于为上下文字段提供张量类型标注。
import torch


# ──────────────────────────────────────────────────────────────────────────
# Context —— Attention 执行上下文
# ──────────────────────────────────────────────────────────────────────────
#
# ▸ 为什么需要它？
#
#   vLLM 中 Attention 的计算需要一组元数据（cu_seqlens、slot_mapping、
#   block_tables 等），但这些信息是在 ModelRunner 的 prepare 阶段准备的，
#   而实际使用的地方是模型内部的 Attention 层和 LM Head。
#
#   Context 就是连接两者的"信使"：
#     prepare_prefill / prepare_decode 写入 → set_context
#     Attention.forward / ParallelLMHead.forward 读取 → get_context
#     step 结束后清理 → reset_context
#
#   使用全局变量而非参数传递，可以避免在模型前向中透传大量元数据参数，
#   让模型代码更干净。
#
# ──────────────────────────────────────────────────────────────────────────


# 定义注意力执行上下文，存放 prefill/decode 两种路径所需的元数据。
@dataclass
class Context:
    # 标记当前轮是否为 prefill。
    is_prefill: bool = False
    # prefill 路径下 query 的累计长度数组。
    cu_seqlens_q: torch.Tensor | None = None
    # prefill 路径下 key/value 的累计长度数组。
    cu_seqlens_k: torch.Tensor | None = None
    # 当前批次最大的 query 长度。
    max_seqlen_q: int = 0
    # 当前批次最大的 key/value 长度。
    max_seqlen_k: int = 0
    # token 到 KV Cache 物理槽位的映射。
    slot_mapping: torch.Tensor | None = None
    # decode 路径下每条序列的上下文长度。
    context_lens: torch.Tensor | None = None
    # prefix cache 或 decode 路径使用的 block table。
    block_tables: torch.Tensor | None = None

# 创建一个全局上下文实例，作为当前线程/进程的 attention 元数据容器。
_CONTEXT = Context()

# 读取当前全局上下文。
def get_context():
    return _CONTEXT

# 设置全局上下文，供 attention 和 lm_head 在当前轮前向中读取。
def set_context(is_prefill, cu_seqlens_q=None, cu_seqlens_k=None, max_seqlen_q=0, max_seqlen_k=0, slot_mapping=None, context_lens=None, block_tables=None):
    global _CONTEXT
    _CONTEXT = Context(is_prefill, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, context_lens, block_tables)

# 将全局上下文重置为空白状态，避免影响下一轮调用。
def reset_context():
    global _CONTEXT
    _CONTEXT = Context()