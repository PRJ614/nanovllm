# 导入 torch，用于张量和参数定义。
import torch
# 导入 nn，用于定义线性层模块。
from torch import nn
# 导入函数式接口，用于调用 F.linear。
import torch.nn.functional as F
# 导入分布式通信，用于 tensor parallel 的规约操作。
import torch.distributed as dist


# ──────────────────────────────────────────────────────────────────────────
# Tensor Parallel 线性层
# ──────────────────────────────────────────────────────────────────────────
#
# ▸ 什么是 Tensor Parallel（张量并行）？
#
#   把一个大矩阵乘法切分到多张 GPU 上各算一部分，然后用 allreduce 合并结果。
#   这样单张卡不需要存储完整权重，可以运行超过单卡显存的大模型。
#
# ▸ 两种切分方式
#
#   ColumnParallelLinear（列并行）：
#     按输出维切分权重。每个 rank 只保留 output_size / tp_size 列。
#     前向时各 rank 独立算出部分输出，不需要通信。
#     后续的 RowParallelLinear 会负责 allreduce。
#
#   RowParallelLinear（行并行）：
#     按输入维切分权重。每个 rank 只保留 input_size / tp_size 行。
#     前向后各 rank 的结果是部分和，需要 allreduce 加起来才是完整输出。
#
# ▸ 派生类
#
#   MergedColumnParallelLinear：把同一输入的多个投影（如 gate + up）
#   合并成一个大的列并行层，减少 kernel launch 数量。
#
#   QKVParallelLinear：专门为 Q/K/V 三路投影设计，
#   按各自的头数做不同比例的分片，支持 GQA / MQA。
#
# ──────────────────────────────────────────────────────────────────────────


# 整除辅助函数，确保切分维度时不会出现余数。
def divide(numerator, denominator):
    # 要求 numerator 能被 denominator 整除。
    assert numerator % denominator == 0
    # 返回整除结果。
    return numerator // denominator


# 定义并行线性层的公共基类，统一管理分片信息与参数初始化。
class LinearBase(nn.Module):

    # 初始化基础线性层结构。
    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
        tp_dim: int | None = None,
    ):
        # 调用父类初始化。
        super().__init__()
        # 记录参数切分发生在哪个维度。
        self.tp_dim = tp_dim
        # 记录当前 rank。
        self.tp_rank = dist.get_rank()
        # 记录 tensor parallel 世界大小。
        self.tp_size = dist.get_world_size()
        # 创建当前 rank 持有的权重参数。
        self.weight = nn.Parameter(torch.empty(output_size, input_size))
        # 为权重挂上自定义加载器。
        self.weight.weight_loader = self.weight_loader
        # 如果启用 bias，则创建 bias 参数。
        if bias:
            self.bias = nn.Parameter(torch.empty(output_size))
            self.bias.weight_loader = self.weight_loader
        # 否则显式注册空 bias。
        else:
            self.register_parameter("bias", None)

    # 子类必须实现前向逻辑。
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


# 定义不做分片的普通线性层。
class ReplicatedLinear(LinearBase):

    # 初始化完整复制版线性层。
    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
    ):
        super().__init__(input_size, output_size, bias)

    # 加载完整权重，不做切分。
    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param.data.copy_(loaded_weight)

    # 执行普通线性映射。
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


# 定义按输出维切分的列并行线性层。
class ColumnParallelLinear(LinearBase):

    # 初始化列并行线性层，每个 rank 只保留部分输出通道。
    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
    ):
        tp_size = dist.get_world_size()
        super().__init__(input_size, divide(output_size, tp_size), bias, 0)

    # 只加载当前 rank 对应的输出分片权重。
    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param_data = param.data
        shard_size = param_data.size(self.tp_dim)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)
        param_data.copy_(loaded_weight)

    # 列并行的前向无需额外通信，直接计算本地分片输出。
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, self.weight, self.bias)


# 定义合并版列并行线性层，用于一次性承载多个逻辑投影。
class MergedColumnParallelLinear(ColumnParallelLinear):

    # 初始化多个输出分支合并后的列并行线性层。
    def __init__(
        self,
        input_size: int,
        output_sizes: list[int],
        bias: bool = False,
    ):
        self.output_sizes = output_sizes
        super().__init__(input_size, sum(output_sizes), bias)

    # 按逻辑分支和 rank 分片共同定位权重加载区域。
    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: int):
        param_data = param.data
        shard_offset = sum(self.output_sizes[:loaded_shard_id]) // self.tp_size
        shard_size = self.output_sizes[loaded_shard_id] // self.tp_size
        param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        param_data.copy_(loaded_weight)


# 定义专门用于 QKV 投影的列并行线性层。
class QKVParallelLinear(ColumnParallelLinear):

    # 初始化 QKV 并行投影层。
    def __init__(
        self,
        hidden_size: int,
        head_size: int,
        total_num_heads: int,
        total_num_kv_heads: int | None = None,
        bias: bool = False,
    ):
        tp_size = dist.get_world_size()
        total_num_kv_heads = total_num_kv_heads or total_num_heads
        self.head_size = head_size
        self.num_heads = divide(total_num_heads, tp_size)
        self.num_kv_heads = divide(total_num_kv_heads, tp_size)
        output_size = (total_num_heads + 2 * total_num_kv_heads) * self.head_size
        super().__init__(hidden_size, output_size, bias)

    # 根据 q/k/v 类型和 rank 共同确定应加载的权重切片。
    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor, loaded_shard_id: str):
        param_data = param.data
        assert loaded_shard_id in ["q", "k", "v"]
        if loaded_shard_id == "q":
            shard_size = self.num_heads * self.head_size
            shard_offset = 0
        elif loaded_shard_id == "k":
            shard_size = self.num_kv_heads * self.head_size
            shard_offset = self.num_heads * self.head_size
        else:
            shard_size = self.num_kv_heads * self.head_size
            shard_offset = self.num_heads * self.head_size + self.num_kv_heads * self.head_size
        param_data = param_data.narrow(self.tp_dim, shard_offset, shard_size)
        loaded_weight = loaded_weight.chunk(self.tp_size, self.tp_dim)[self.tp_rank]
        param_data.copy_(loaded_weight)


# 定义按输入维切分的行并行线性层。
class RowParallelLinear(LinearBase):

    # 初始化行并行线性层，每个 rank 只保留部分输入通道。
    def __init__(
        self,
        input_size: int,
        output_size: int,
        bias: bool = False,
    ):
        tp_size = dist.get_world_size()
        super().__init__(divide(input_size, tp_size), output_size, bias, 1)

    # 只加载当前 rank 对应的输入分片权重。
    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        param_data = param.data
        shard_size = param_data.size(self.tp_dim)
        start_idx = self.tp_rank * shard_size
        loaded_weight = loaded_weight.narrow(self.tp_dim, start_idx, shard_size)
        param_data.copy_(loaded_weight)

    # 行并行前向后需要 all_reduce，把各 rank 的部分结果求和成完整输出。
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.linear(x, self.weight, self.bias if self.tp_rank == 0 else None)
        if self.tp_size > 1:
            dist.all_reduce(y)
        return y
