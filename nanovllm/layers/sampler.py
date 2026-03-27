# 导入 torch，用于 softmax、随机采样与张量操作。
import torch
# 导入 nn，用于定义采样模块。
from torch import nn


# ──────────────────────────────────────────────────────────────────────────
# Sampler —— 从 logits 中采样下一个 token
# ──────────────────────────────────────────────────────────────────────────
#
# ▸ 采样策略
#
#   本采样器使用 Gumbel-Max trick 实现多项式采样：
#     1. logits 除以 temperature（温度越高分布越平缓，越随机）
#     2. softmax 得到概率分布
#     3. 用 probs / Exp(1) 的 argmax 等价于从 Categorical(probs) 中采样
#        （数学上 argmax_i [log(p_i) + G_i] 等价于抛骰子，
#         而 probs / Exp(1) 在 log 后就是 log(p_i) - Exp(1) ~ Gumbel）
#
#   这种写法比 torch.multinomial 更快，因为不需要全排序。
#
# ──────────────────────────────────────────────────────────────────────────


# 定义采样器，根据 logits 与温度生成下一个 token。
class Sampler(nn.Module):

    # 初始化采样器，本模块没有额外参数。
    def __init__(self):
        super().__init__()

    # 使用 torch.compile 编译采样路径，降低采样阶段的 Python 开销。
    @torch.compile
    def forward(self, logits: torch.Tensor, temperatures: torch.Tensor):
        # 按温度缩放 logits，温度越高分布越平缓。
        logits = logits.float().div_(temperatures.unsqueeze(dim=1))
        # 对缩放后的 logits 做 softmax，得到概率分布。
        probs = torch.softmax(logits, dim=-1)
        # 使用 Gumbel-Max 近似实现多项式采样，选出每行的下一个 token。
        sample_tokens = probs.div_(torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)).argmax(dim=-1)
        # 返回采样得到的 token id。
        return sample_tokens