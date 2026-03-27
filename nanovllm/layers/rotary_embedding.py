# 导入 torch，用于构建 RoPE 频率缓存与执行旋转变换。
import torch
# 导入 nn，用于定义 RotaryEmbedding 模块。
from torch import nn


# ──────────────────────────────────────────────────────────────────────────
# Rotary Position Embedding (RoPE)
# ──────────────────────────────────────────────────────────────────────────
#
# ▸ RoPE 原理概述
#
#   RoPE 把位置信息编码到 query 和 key 的旋转角度中，而不是像传统 PE
#   那样加到 embedding 上。具体做法是：
#     1. 预计算一组逆频率：inv_freq[i] = 1 / base^(2i / d)
#     2. 对每个位置 t 和频率 f 算出相位 θ = t × f
#     3. 把 query / key 的每一对相邻维度当作 2D 向量，
#        按角度 θ 做旋转：(x1', x2') = (x1·cosθ − x2·sinθ, x2·cosθ + x1·sinθ)
#
#   好处：
#     - 只改变 q/k，不改变 v 和 embedding
#     - 旋转后内积自然包含相对位置信息
#     - 可以精确外推到训练时没见过的位置（配合 NTK 等扩展）
#
# ▸ 实现细节
#
#   cos_sin_cache 在 __init__ 中一次性算好，shape = [max_pos, 1, d]。
#   forward 时按 positions 索引取 cos/sin，然后对 q/k 应用旋转。
#
# ──────────────────────────────────────────────────────────────────────────


# 对 query 或 key 应用旋转位置编码。
def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    # 将最后一维拆成两半，分别对应旋转前的两个分量。
    x1, x2 = torch.chunk(x.float(), 2, dim=-1)
    # 计算旋转后的前半部分。
    y1 = x1 * cos - x2 * sin
    # 计算旋转后的后半部分。
    y2 = x2 * cos + x1 * sin
    # 拼回完整向量，并恢复到原始 dtype。
    return torch.cat((y1, y2), dim=-1).to(x.dtype)


# 定义 RotaryEmbedding，负责预计算并缓存 cos/sin 表。
class RotaryEmbedding(nn.Module):

    # 初始化 RoPE 缓存。
    def __init__(
        self,
        head_size: int,
        rotary_dim: int,
        max_position_embeddings: int,
        base: float,
    ) -> None:
        # 调用父类初始化。
        super().__init__()
        # 保存头维度信息。
        self.head_size = head_size
        # 当前实现要求旋转维度等于头维度。
        assert rotary_dim == head_size
        # 计算 RoPE 逆频率。
        inv_freq = 1.0 / (base ** (torch.arange(0, rotary_dim, 2, dtype=torch.float) / rotary_dim))
        # 生成所有位置索引。
        t = torch.arange(max_position_embeddings, dtype=torch.float)
        # 计算每个位置与每个频率组合后的相位。
        freqs = torch.einsum("i,j -> ij", t, inv_freq)
        # 计算余弦缓存。
        cos = freqs.cos()
        # 计算正弦缓存。
        sin = freqs.sin()
        # 将 cos 与 sin 拼接并扩一维，便于后续按位置直接索引。
        cache = torch.cat((cos, sin), dim=-1).unsqueeze_(1)
        # 把缓存注册为 buffer，不参与持久化保存。
        self.register_buffer("cos_sin_cache", cache, persistent=False)

    # 编译 RoPE 前向，加速 query/key 旋转。
    @torch.compile
    def forward(
        self,
        positions: torch.Tensor,
        query: torch.Tensor,
        key: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # 按位置索引取出对应的 cos/sin 缓存。
        cos_sin = self.cos_sin_cache[positions]
        # 将缓存切分为 cos 与 sin 两部分。
        cos, sin = cos_sin.chunk(2, dim=-1)
        # 对 query 应用旋转位置编码。
        query = apply_rotary_emb(query, cos, sin)
        # 对 key 应用旋转位置编码。
        key = apply_rotary_emb(key, cos, sin)
        # 返回旋转后的 query 与 key。
        return query, key

# 构造 RoPE 模块，并兼容基础的 rope_scaling 配置。
def get_rope(
    head_size: int,
    rotary_dim: int,
    max_position: int,
    base: float,
    rope_scaling: dict | None = None,
):
    # 如果传入 rope_scaling，则从中读取 rope_theta 与 rope_type。
    if rope_scaling is not None:
        rope_theta = rope_scaling.get("rope_theta", base)
        rope_type = rope_scaling.get("rope_type", "default")
        assert rope_type in ["default"], f"不支持的 rope_type: {rope_type}"
    # 如果没有扩展配置，则使用默认值。
    else:
        rope_theta = base
    # 按解析后的参数创建 RotaryEmbedding。
    rotary_emb = RotaryEmbedding(
        head_size=head_size,
        rotary_dim=rotary_dim,
        max_position_embeddings=max_position,
        base=rope_theta,
    )
    # 返回构建好的 RoPE 模块。
    return rotary_emb