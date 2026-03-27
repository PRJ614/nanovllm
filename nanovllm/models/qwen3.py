# 导入 torch，用于模型前向中的张量运算。
import torch
# 导入 nn，用于定义模型结构模块。
from torch import nn
# 导入分布式接口，用于读取 tensor parallel 世界大小。
import torch.distributed as dist
# 导入 Qwen3 的 Hugging Face 配置类型。
from transformers import Qwen3Config

# 导入门控激活模块。
from nanovllm.layers.activation import SiluAndMul
# 导入底层注意力模块。
from nanovllm.layers.attention import Attention
# 导入 RMSNorm 实现。
from nanovllm.layers.layernorm import RMSNorm
# 导入各类并行线性层。
from nanovllm.layers.linear import QKVParallelLinear, MergedColumnParallelLinear, RowParallelLinear
# 导入 RoPE 构造函数。
from nanovllm.layers.rotary_embedding import get_rope
# 导入词表并行 embedding 与输出头。
from nanovllm.layers.embed_head import VocabParallelEmbedding, ParallelLMHead


# ──────────────────────────────────────────────────────────────────────────
# Qwen3Attention —— 自注意力子模块
# ──────────────────────────────────────────────────────────────────────────
#
# ▸ 结构
#
#   hidden_states → [QKV 投影] → [RoPE] → [Q/K Norm] → [FlashAttention] → [O 投影]
#
# ▸ 关键设计
#
#   1. QKV 用一个 QKVParallelLinear 一次算出，
#      内部按 Q/K/V 各自的头数做不同比例的 tensor parallel 分片。
#      这样三路投影只需一次矩阵乘法 + 一次 kernel launch。
#
#   2. 如果没有 qkv_bias（Qwen3 默认），会在 RoPE 之前
#      分别对 Q 和 K 做 RMSNorm（QKNorm），稳定训练。
#
#   3. RoPE 在 forward 时按 positions 索引取 cos/sin，
#      然后旋转 Q/K 的每一对维度。
#
#   4. Attention 模块（Attention 类）自动选择 prefill/decode 路径，
#      并把 K/V 写入 Paged KV Cache。
#
#   5. O 投影用 RowParallelLinear，
#      它会在多卡场景下 allreduce，把各 rank 的注意力输出汇总。
#
# ──────────────────────────────────────────────────────────────────────────
class Qwen3Attention(nn.Module):

    # 初始化注意力投影、RoPE、FlashAttention 与输出投影。
    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        num_kv_heads: int,
        max_position: int = 4096 * 32,
        head_dim: int | None = None,
        rms_norm_eps: float = 1e-06,
        qkv_bias: bool = False,
        rope_theta: float = 10000,
        rope_scaling: tuple | None = None,
    ) -> None:
        super().__init__()
        tp_size = dist.get_world_size()
        self.total_num_heads = num_heads
        assert self.total_num_heads % tp_size == 0
        self.num_heads = self.total_num_heads // tp_size
        self.total_num_kv_heads = num_kv_heads
        assert self.total_num_kv_heads % tp_size == 0
        self.num_kv_heads = self.total_num_kv_heads // tp_size
        self.head_dim = head_dim or hidden_size // self.total_num_heads
        self.q_size = self.num_heads * self.head_dim
        self.kv_size = self.num_kv_heads * self.head_dim
        self.scaling = self.head_dim ** -0.5
        self.qkv_bias = qkv_bias

        self.qkv_proj = QKVParallelLinear(
            hidden_size,
            self.head_dim,
            self.total_num_heads,
            self.total_num_kv_heads,
            bias=qkv_bias,
        )
        self.o_proj = RowParallelLinear(
            self.total_num_heads * self.head_dim,
            hidden_size,
            bias=False,
        )
        self.rotary_emb = get_rope(
            self.head_dim,
            rotary_dim=self.head_dim,
            max_position=max_position,
            base=rope_theta,
            rope_scaling=rope_scaling,
        )
        self.attn = Attention(
            self.num_heads,
            self.head_dim,
            self.scaling,
            self.num_kv_heads,
        )
        if not self.qkv_bias:
            self.q_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)
            self.k_norm = RMSNorm(self.head_dim, eps=rms_norm_eps)

    # 执行一次自注意力前向。
    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        qkv = self.qkv_proj(hidden_states)
        q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
        q = q.view(-1, self.num_heads, self.head_dim)
        k = k.view(-1, self.num_kv_heads, self.head_dim)
        v = v.view(-1, self.num_kv_heads, self.head_dim)
        if not self.qkv_bias:
            q = self.q_norm(q)
            k = self.k_norm(k)
        q, k = self.rotary_emb(positions, q, k)
        o = self.attn(q, k, v)
        output = self.o_proj(o.flatten(1, -1))
        return output


# ──────────────────────────────────────────────────────────────────────────
# Qwen3MLP —— SwiGLU 风格的 MLP 子模块
# ──────────────────────────────────────────────────────────────────────────
#
# ▸ 结构
#
#   x → [gate_up_proj] → [SiluAndMul] → [down_proj] → output
#
#   gate_up_proj 是一个 MergedColumnParallelLinear，
#   把 gate_proj 和 up_proj 合并成一个大矩阵乘法，
#   输出沿最后一维拼成 [gate || up]，然后被 SiluAndMul 均分处理。
#   down_proj 是 RowParallelLinear，前向后 allreduce。
#
# ──────────────────────────────────────────────────────────────────────────
class Qwen3MLP(nn.Module):

    # 初始化门控上投影、激活和下投影。
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        hidden_act: str,
    ) -> None:
        super().__init__()
        self.gate_up_proj = MergedColumnParallelLinear(
            hidden_size,
            [intermediate_size] * 2,
            bias=False,
        )
        self.down_proj = RowParallelLinear(
            intermediate_size,
            hidden_size,
            bias=False,
        )
        assert hidden_act == "silu"
        self.act_fn = SiluAndMul()

    # 执行 MLP 前向。
    def forward(self, x):
        gate_up = self.gate_up_proj(x)
        x = self.act_fn(gate_up)
        x = self.down_proj(x)
        return x


# ──────────────────────────────────────────────────────────────────────────
# Qwen3DecoderLayer —— 单层 Decoder Block
# ──────────────────────────────────────────────────────────────────────────
#
# ▸ 结构（Pre-Norm + Residual）
#
#   (hidden, residual) = input_layernorm(hidden, residual)
#   hidden = self_attn(positions, hidden)
#   (hidden, residual) = post_attention_layernorm(hidden, residual)
#   hidden = mlp(hidden)
#
# ▸ Residual 融合
#
#   第一层的 residual 为 None，input_layernorm 会直接
#   把 hidden_states 本身当作 residual 传给下一步。
#   后续层则走 add_rms_forward 路径，把"加 residual"和
#   "做 RMSNorm"融合在一起，减少一次 elementwise 内核。
#
# ──────────────────────────────────────────────────────────────────────────
class Qwen3DecoderLayer(nn.Module):

    # 初始化注意力、MLP 和两处 RMSNorm。
    def __init__(
        self,
        config: Qwen3Config,
    ) -> None:
        super().__init__()
        self.self_attn = Qwen3Attention(
            hidden_size=config.hidden_size,
            num_heads=config.num_attention_heads,
            num_kv_heads=config.num_key_value_heads,
            max_position=config.max_position_embeddings,
            rms_norm_eps=config.rms_norm_eps,
            qkv_bias=getattr(config, 'attention_bias', True),
            head_dim=getattr(config, 'head_dim', None),
            rope_theta=getattr(config, "rope_theta", 1000000),
            rope_scaling=getattr(config, "rope_scaling", None),
        )
        self.mlp = Qwen3MLP(
            hidden_size=config.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    # 执行单层 Decoder 前向，维护 residual 融合路径。
    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            hidden_states, residual = self.input_layernorm(hidden_states), hidden_states
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(positions, hidden_states)
        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


# ──────────────────────────────────────────────────────────────────────────
# Qwen3Model —— Decoder-only Transformer 主体
# ──────────────────────────────────────────────────────────────────────────
#
# ▸ 结构
#
#   input_ids → [VocabParallelEmbedding] → hidden_states
#   for layer in layers:
#       hidden_states, residual = layer(positions, hidden_states, residual)
#   hidden_states = final_norm(hidden_states, residual)
#
#   最终输出的 hidden_states 会被 Qwen3ForCausalLM 的 lm_head
#   映射到词表空间得到 logits。
#
# ──────────────────────────────────────────────────────────────────────────
class Qwen3Model(nn.Module):

    # 初始化 embedding、层堆叠和最终归一化层。
    def __init__(
        self,
        config: Qwen3Config,
    ) -> None:
        super().__init__()
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([Qwen3DecoderLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    # 执行模型主体前向，输出最后一层隐藏状态。
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        hidden_states = self.embed_tokens(input_ids)
        residual = None
        for layer in self.layers:
            hidden_states, residual = layer(positions, hidden_states, residual)
        hidden_states, _ = self.norm(hidden_states, residual)
        return hidden_states


# ──────────────────────────────────────────────────────────────────────────
# Qwen3ForCausalLM —— 完整的因果语言模型封装
# ──────────────────────────────────────────────────────────────────────────
#
# ▸ 职责
#
#   1. 持有 Qwen3Model（Transformer 主体）和 ParallelLMHead（输出头）
#   2. forward 只返回 hidden_states，不直接算 logits
#      — 这样 CUDA Graph 只需要录制 forward，
#        compute_logits 可以在图之外执行
#   3. packed_modules_mapping 告诉 loader 如何把 HF 权重
#      的 q_proj / k_proj / v_proj / gate_proj / up_proj
#      正确加载到合并后的 QKVParallelLinear / MergedColumnParallelLinear
#
# ──────────────────────────────────────────────────────────────────────────
class Qwen3ForCausalLM(nn.Module):
    # 指定打包权重名到内部模块名的映射，供 loader 正确装载分片权重。
    packed_modules_mapping = {
        "q_proj": ("qkv_proj", "q"),
        "k_proj": ("qkv_proj", "k"),
        "v_proj": ("qkv_proj", "v"),
        "gate_proj": ("gate_up_proj", 0),
        "up_proj": ("gate_up_proj", 1),
    }

    # 初始化主体模型和输出头。
    def __init__(
        self,
        config: Qwen3Config
    ) -> None:
        super().__init__()
        self.model = Qwen3Model(config)
        self.lm_head = ParallelLMHead(config.vocab_size, config.hidden_size)
        if config.tie_word_embeddings:
            self.lm_head.weight.data = self.model.embed_tokens.weight.data

    # 前向时只返回隐藏状态，由 compute_logits 再映射到词表空间。
    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
    ) -> torch.Tensor:
        return self.model(input_ids, positions)

    # 将隐藏状态映射为词表 logits。
    def compute_logits(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        return self.lm_head(hidden_states)