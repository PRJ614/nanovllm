# 导入 torch，用于张量运算与编译加速。
import torch
# 导入 nn，用于定义神经网络模块。
from torch import nn
# 导入函数式接口，用于调用 SiLU 激活函数。
import torch.nn.functional as F


# ──────────────────────────────────────────────────────────────────────────
# SiluAndMul —— SwiGLU 风格的门控激活
# ──────────────────────────────────────────────────────────────────────────
#
# ▸ 原理
#
#   Qwen3（和 LLaMA）的 MLP 使用 SwiGLU 激活：
#     output = SiLU(gate_proj(x)) ⊙ up_proj(x)
#
#   在实现中，gate_proj 和 up_proj 被合并成一个大的列并行线性层
#   （MergedColumnParallelLinear），输出沿最后一维拼成 [gate || up]。
#   SiluAndMul 把它均分成两半：前半做 SiLU，然后与后半逐元素相乘。
#
#   相比 ReLU，SiLU 更平滑（可导），门控机制则让网络可以学会
#   "选择性地放行"某些特征通道，提高表达能力。
#
# ──────────────────────────────────────────────────────────────────────────


# 定义融合的 SiLU + 逐元素乘法模块，对应 Qwen MLP 中的门控激活。
class SiluAndMul(nn.Module):

    # 初始化模块，本模块没有额外参数。
    def __init__(self):
        # 调用父类初始化逻辑。
        super().__init__()

    # 使用 torch.compile 对前向做编译优化，减少小算子开销。
    @torch.compile
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # 将最后一维均分成两半，分别作为门控分支和被调制分支。
        x, y = x.chunk(2, -1)
        # 对前半部分做 SiLU，再与后半部分逐元素相乘，形成 SwiGLU 风格输出。
        return F.silu(x) * y
