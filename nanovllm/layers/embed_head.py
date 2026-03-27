# 导入 torch，用于张量操作。
import torch
# 导入 nn，用于定义 embedding 与输出头模块。
from torch import nn
# 导入函数式接口，用于 embedding 和线性映射。
import torch.nn.functional as F
# 导入分布式接口，用于 tensor parallel 通信。
import torch.distributed as dist

# 导入上下文，用于在 prefill 时只取每条序列最后一个位置做 logits。
from nanovllm.utils.context import get_context


# ──────────────────────────────────────────────────────────────────────────
# 词表并行的 Embedding 和 LM Head
# ──────────────────────────────────────────────────────────────────────────
#
# ▸ 为什么要对词表做并行？
#
#   大语言模型的词表通常很大（几万到几十万），
#   Embedding 和 LM Head 的权重形状是 [vocab_size, hidden_size]。
#   如果完整放在一张卡上占用大量显存。
#   词表并行把词表沿第一维平均切分到各 rank，每个 rank 只存一部分。
#
# ▸ VocabParallelEmbedding
#
#   forward 时先判断每个 input token 属于哪个 rank 的分片，
#   只在本地分片里查找，然后 allreduce 把各 rank 的结果汇总。
#
# ▸ ParallelLMHead
#
#   复用 VocabParallelEmbedding 的权重分片逻辑。
#   forward 时在本地分片上做线性映射得到局部 logits，
#   然后用 dist.gather 把各 rank 的局部 logits 收集到 rank0，
#   最后沿词表维拼接成完整 logits。
#
#   prefill 时只取每条序列最后一个 query 位置做 logits（
#   因为我们只关心下一个要生成的 token）。
#
# ──────────────────────────────────────────────────────────────────────────


# 定义词表并行的 embedding 层，每个 rank 只保存一段词表。
class VocabParallelEmbedding(nn.Module):

    # 初始化 embedding 并按 tensor parallel 维度切分词表。
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
    ):
        # 调用父类初始化。
        super().__init__()
        # 记录当前 tensor parallel rank。
        self.tp_rank = dist.get_rank()
        # 记录 tensor parallel 世界大小。
        self.tp_size = dist.get_world_size()
        # 确保词表大小能被并行数整除。
        assert num_embeddings % self.tp_size == 0
        # 保存总词表大小。
        self.num_embeddings = num_embeddings
        # 计算每个 rank 持有的词表分片大小。
        self.num_embeddings_per_partition = self.num_embeddings // self.tp_size
        # 计算当前 rank 负责的词表起始索引。
        self.vocab_start_idx = self.num_embeddings_per_partition * self.tp_rank
        # 计算当前 rank 负责的词表结束索引。
        self.vocab_end_idx = self.vocab_start_idx + self.num_embeddings_per_partition
        # 只为当前 rank 的词表分片创建权重参数。
        self.weight = nn.Parameter(torch.empty(self.num_embeddings_per_partition, embedding_dim))
        # 给参数挂上自定义加载器，供 loader 按分片加载权重。
        self.weight.weight_loader = self.weight_loader

    # 自定义权重加载逻辑，只拷贝当前 rank 对应的词表分片。
    def weight_loader(self, param: nn.Parameter, loaded_weight: torch.Tensor):
        # 取出参数底层数据张量。
        param_data = param.data
        # 当前 rank 的分片大小由参数第 0 维长度决定。
        shard_size = param_data.size(0)
        # 计算当前 rank 在完整词表中的起始偏移。
        start_idx = self.tp_rank * shard_size
        # 从完整权重中截取当前 rank 对应的分片。
        loaded_weight = loaded_weight.narrow(0, start_idx, shard_size)
        # 将分片权重拷贝到本地参数中。
        param_data.copy_(loaded_weight)

    # 执行词表并行 embedding 查找。
    def forward(self, x: torch.Tensor):
        # 多卡场景下先判断每个 token 是否属于当前 rank 的词表分片。
        if self.tp_size > 1:
            mask = (x >= self.vocab_start_idx) & (x < self.vocab_end_idx)
            # 将本 rank 负责的 token 映射到局部词表索引。
            x = mask * (x - self.vocab_start_idx)
        # 在局部词表分片上执行 embedding 查找。
        y = F.embedding(x, self.weight)
        # 多卡场景下需要把各 rank 的局部结果规约成完整输出。
        if self.tp_size > 1:
            # 先把不属于当前 rank 的位置清零。
            y = mask.unsqueeze(1) * y
            # 对所有 rank 做 all_reduce，得到完整 embedding 输出。
            dist.all_reduce(y)
        # 返回 embedding 结果。
        return y


# 定义词表并行的 LM Head，与 embedding 分片方式保持一致。
class ParallelLMHead(VocabParallelEmbedding):

    # 初始化 LM Head，当前实现不支持 bias。
    def __init__(
        self,
        num_embeddings: int,
        embedding_dim: int,
        bias: bool = False,
    ):
        # 确保不使用 bias，与当前权重布局设计保持一致。
        assert not bias
        # 复用 VocabParallelEmbedding 的分片初始化逻辑。
        super().__init__(num_embeddings, embedding_dim)

    # 计算 logits，并在多卡场景下把各 rank 的词表分片拼回完整词表维度。
    def forward(self, x: torch.Tensor):
        # 读取当前 attention 上下文。
        context = get_context()
        # prefill 时只取每条序列最后一个 query 位置做下一 token 的 logits。
        if context.is_prefill:
            last_indices = context.cu_seqlens_q[1:] - 1
            x = x[last_indices].contiguous()
        # 在当前 rank 的词表分片上计算局部 logits。
        logits = F.linear(x, self.weight)
        # 多卡场景下需要把各 rank 的局部 logits 收集到 rank0。
        if self.tp_size > 1:
            all_logits = [torch.empty_like(logits) for _ in range(self.tp_size)] if self.tp_rank == 0 else None
            # 将所有 rank 的局部词表 logits gather 到 rank0。
            dist.gather(logits, all_logits, 0)
            # rank0 将所有词表分片沿最后一维拼接成完整 logits。
            logits = torch.cat(all_logits, -1) if self.tp_rank == 0 else None
        # 返回 logits；在多卡下只有 rank0 会拿到完整结果。
        return logits
