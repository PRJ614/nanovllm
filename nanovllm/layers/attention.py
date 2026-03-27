# 导入 torch，用于张量与缓存操作。
import torch
# 导入 nn，用于定义注意力模块。
from torch import nn
# 导入 triton，用于编写自定义 GPU kernel。
import triton
# 导入 triton 语言接口，用于 kernel 内部张量索引与存取。
import triton.language as tl

# 导入 FlashAttention 的变长 prefill 与带 KV Cache 的 decode 接口。
from flash_attn import flash_attn_varlen_func, flash_attn_with_kvcache
# 导入上下文读取函数，用于获取当前轮 attention 所需元数据。
from nanovllm.utils.context import get_context


# ──────────────────────────────────────────────────────────────────────────
# store_kvcache_kernel —— Triton GPU kernel：把新的 K/V 写入 Paged KV Cache
# ──────────────────────────────────────────────────────────────────────────
#
# ▸ 为什么需要这个 kernel？
#
#   vLLM 使用 Paged Attention，KV Cache 被分成不连续的物理块。
#   模型前向产出的 K/V 是连续的 [N, num_heads, head_dim] 张量，
#   但对应的缓存位置（slot）可能散落在不同物理块中。
#   这个 kernel 的作用就是：按 slot_mapping 把每个 token 的 K/V
#   "搬运"到正确的物理块位置。每个 Triton 程序实例处理一个 token。
#
# ──────────────────────────────────────────────────────────────────────────
@triton.jit
# 定义底层 KV Cache 写入 kernel。
def store_kvcache_kernel(
    key_ptr,
    key_stride,
    value_ptr,
    value_stride,
    k_cache_ptr,
    v_cache_ptr,
    slot_mapping_ptr,
    D: tl.constexpr,
):
    # 当前程序实例处理第 idx 个 token。
    idx = tl.program_id(0)
    # 读取该 token 在缓存中的目标槽位。
    slot = tl.load(slot_mapping_ptr + idx)
    # 如果槽位为 -1，说明该位置无效，直接返回。
    if slot == -1:
        return
    # 计算当前 token 的 key 向量在输入张量中的偏移。
    key_offsets = idx * key_stride + tl.arange(0, D)
    # 计算当前 token 的 value 向量在输入张量中的偏移。
    value_offsets = idx * value_stride + tl.arange(0, D)
    # 从输入中加载 key 向量。
    key = tl.load(key_ptr + key_offsets)
    # 从输入中加载 value 向量。
    value = tl.load(value_ptr + value_offsets)
    # 计算该 token 在 KV Cache 中的写入偏移。
    cache_offsets = slot * D + tl.arange(0, D)
    # 把 key 写入缓存。
    tl.store(k_cache_ptr + cache_offsets, key)
    # 把 value 写入缓存。
    tl.store(v_cache_ptr + cache_offsets, value)


# 封装 Triton kernel 调用，负责做形状检查并发起缓存写入。
def store_kvcache(key: torch.Tensor, value: torch.Tensor, k_cache: torch.Tensor, v_cache: torch.Tensor, slot_mapping: torch.Tensor):
    # 读取输入 key 的基础形状。
    N, num_heads, head_dim = key.shape
    # 将多头维度展平后的总宽度记录下来。
    D = num_heads * head_dim
    # 确保 key/value 最后一维是连续的，方便 kernel 线性访问。
    assert key.stride(-1) == 1 and value.stride(-1) == 1
    # 确保头维排布符合 kernel 预期。
    assert key.stride(1) == head_dim and value.stride(1) == head_dim
    # 确保缓存张量的布局也符合扁平写入要求。
    assert k_cache.stride(1) == D and v_cache.stride(1) == D
    # 确保 slot_mapping 数量与 token 数匹配。
    assert slot_mapping.numel() == N
    # 为每个 token 启动一个 Triton 程序实例执行缓存写入。
    store_kvcache_kernel[(N,)](key, key.stride(0), value, value.stride(0), k_cache, v_cache, slot_mapping, D)


# ──────────────────────────────────────────────────────────────────────────
# Attention —— 统一处理 prefill 和 decode 两种路径的注意力模块
# ──────────────────────────────────────────────────────────────────────────
#
# ▸ vLLM 中 Attention 的两种执行路径
#
#   1. Prefill（变长 batch）
#      - 使用 flash_attn_varlen_func
#      - 输入是多条序列拼成的一维 token 流，用 cu_seqlens 标记边界
#      - 如果存在前缀缓存（block_tables != None），
#        会把已缓存的 K/V 从 Paged KV Cache 中读取，跳过重复计算
#
#   2. Decode（每条序列 1 个 token）
#      - 使用 flash_attn_with_kvcache
#      - query 只有 1 个 token，所有历史 K/V 从 Paged KV Cache 中读取
#      - block_tables 和 context_lens 告诉内核去哪些块、读多少 token
#
# ▸ store_kvcache 的调用时机
#
#   不管是 prefill 还是 decode，都需要先把本轮新产出的 K/V 写入缓存，
#   然后再执行 Attention 计算。Attention 内核会从缓存中读取完整上下文。
#
# ──────────────────────────────────────────────────────────────────────────
class Attention(nn.Module):

    # 初始化注意力模块的头数、缩放因子与缓存句柄。
    def __init__(
        self,
        num_heads,
        head_dim,
        scale,
        num_kv_heads,
    ):
        # 调用父类初始化。
        super().__init__()
        # 保存 query 头数。
        self.num_heads = num_heads
        # 保存每个头的维度。
        self.head_dim = head_dim
        # 保存 softmax 缩放系数。
        self.scale = scale
        # 保存 KV 头数。
        self.num_kv_heads = num_kv_heads
        # 预留 K/V Cache 句柄，稍后由 ModelRunner 注入。
        self.k_cache = self.v_cache = torch.tensor([])

    # 执行一次注意力计算，并根据上下文自动选择 prefill 或 decode 内核。
    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor):
        # 读取当前轮由 ModelRunner 写入的上下文信息。
        context = get_context()
        # 取出当前层绑定的缓存张量。
        k_cache, v_cache = self.k_cache, self.v_cache
        # 如果已经分配了缓存，则先把本轮新产生的 K/V 写入 KV Cache。
        if k_cache.numel() and v_cache.numel():
            store_kvcache(k, v, k_cache, v_cache, context.slot_mapping)
        # prefill 阶段使用变长 FlashAttention。
        if context.is_prefill:
            # 如果存在 prefix cache，则直接让 attention 从缓存中读取 K/V。
            if context.block_tables is not None:
                k, v = k_cache, v_cache
            # 调用变长 FlashAttention 处理 prefill。
            o = flash_attn_varlen_func(
                q,
                k,
                v,
                max_seqlen_q=context.max_seqlen_q,
                cu_seqlens_q=context.cu_seqlens_q,
                max_seqlen_k=context.max_seqlen_k,
                cu_seqlens_k=context.cu_seqlens_k,
                softmax_scale=self.scale,
                causal=True,
                block_table=context.block_tables,
            )
        # decode 阶段使用带 KV Cache 的专用内核。
        else:
            # 调用 decode 专用 FlashAttention，从 KV Cache 中读取历史上下文。
            o = flash_attn_with_kvcache(
                q.unsqueeze(1),
                k_cache,
                v_cache,
                cache_seqlens=context.context_lens,
                block_table=context.block_tables,
                softmax_scale=self.scale,
                causal=True,
            )
        # 返回注意力输出。
        return o
