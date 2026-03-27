# 导入 torch，用于张量与数值计算。
import torch
# 导入 nn，用于定义可训练的归一化层。
from torch import nn


# ──────────────────────────────────────────────────────────────────────────
# RMSNorm —— Root Mean Square Layer Normalization
# ──────────────────────────────────────────────────────────────────────────
#
# ▸ 原理
#
#   RMSNorm 是 LayerNorm 的简化版本：
#     LayerNorm: y = (x − mean) / std × γ + β
#     RMSNorm:   y = x / RMS(x) × γ
#     其中 RMS(x) = √(mean(x²) + ε)
#
#   相比 LayerNorm，RMSNorm 省去了 mean-shift（减均值）和偏置 β，
#   计算更快，效果在大模型上几乎无损。
#   LLaMA / Qwen 系列模型都使用 RMSNorm。
#
# ▸ Residual 融合
#
#   Transformer 的 block 结构是 x + Attention(Norm(x))。
#   add_rms_forward 把"加 residual"和"做 RMS"融合在一起执行，
#   省掉一次额外的逐元素加法内核调用。
#
# ──────────────────────────────────────────────────────────────────────────


# 定义 RMSNorm，负责稳定 Transformer 中的隐藏状态幅值。
class RMSNorm(nn.Module):

    # 初始化 RMSNorm 的缩放参数与数值稳定项。
    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
    ) -> None:
        # 调用父类初始化。
        super().__init__()
        # 保存 epsilon，避免除零与数值不稳定。
        self.eps = eps
        # 创建可学习缩放参数。
        self.weight = nn.Parameter(torch.ones(hidden_size))

    # 编译纯 RMSNorm 路径，提高小算子执行效率。
    @torch.compile
    def rms_forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        # 记录原始 dtype，归一化结束后恢复。
        orig_dtype = x.dtype
        # 临时转成 float 以提升数值稳定性。
        x = x.float()
        # 计算每个向量的均方值。
        var = x.pow(2).mean(dim=-1, keepdim=True)
        # 用均方根的倒数对输入做归一化。
        x.mul_(torch.rsqrt(var + self.eps))
        # 转回原 dtype 并乘以可学习权重。
        x = x.to(orig_dtype).mul_(self.weight)
        # 返回归一化结果。
        return x

    # 编译带 residual 融合的 RMSNorm 路径，减少一次额外加法开销。
    @torch.compile
    def add_rms_forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # 记录原始 dtype。
        orig_dtype = x.dtype
        # 先把 residual 融合到输入中，并在 float 精度下执行。
        x = x.float().add_(residual.float())
        # 将融合后的结果保存成新的 residual，供后续层继续复用。
        residual = x.to(orig_dtype)
        # 计算融合后张量的均方值。
        var = x.pow(2).mean(dim=-1, keepdim=True)
        # 执行 RMS 归一化。
        x.mul_(torch.rsqrt(var + self.eps))
        # 恢复 dtype 并乘以缩放参数。
        x = x.to(orig_dtype).mul_(self.weight)
        # 同时返回归一化结果和更新后的 residual。
        return x, residual

    # 根据是否提供 residual 选择合适的 RMSNorm 执行路径。
    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # 如果没有 residual，就走普通 RMSNorm。
        if residual is None:
            return self.rms_forward(x)
        # 否则走融合 residual 的快速路径。
        else:
            return self.add_rms_forward(x, residual)
