# 导入 copy，用于复制输入 token 列表，避免外部数据被就地修改。
from copy import copy
# 导入 Enum 和 auto，用于定义请求状态枚举。
from enum import Enum, auto
# 导入 count，用于生成全局唯一的序列 id。
from itertools import count

# 导入采样参数类型，用于把温度、最大生成长度等信息绑定到序列上。
from nanovllm.sampling_params import SamplingParams


# ──────────────────────────────────────────────────────────────────────────
# SequenceStatus —— 序列在调度生命周期中的三种状态
# ──────────────────────────────────────────────────────────────────────────
#
#   WAITING  → 刚提交或被抢占后等待 prefill
#   RUNNING  → 已完成 prefill，正在逐步 decode
#   FINISHED → 生成完毕（命中 EOS 或达到 max_tokens）
#
# ──────────────────────────────────────────────────────────────────────────
class SequenceStatus(Enum):
    # 序列正在等待被调度。
    WAITING = auto()
    # 序列已经进入运行态，可能参与 decode。
    RUNNING = auto()
    # 序列已经生成完成。
    FINISHED = auto()


# ──────────────────────────────────────────────────────────────────────────
# Sequence —— 单个推理请求的核心数据结构
# ──────────────────────────────────────────────────────────────────────────
#
# ▸ 它在 vLLM 中的位置
#
#   用户提交的每条 prompt 会被封装成一个 Sequence 对象。
#   Scheduler 调度它、BlockManager 给它分配 KV Cache、ModelRunner 读取它
#   的 token 和采样参数来执行前向与采样。
#   Sequence 贯穿了一条请求从提交到完成的整个生命周期。
#
# ▸ 关键字段
#
#   • seq_id            —— 全局唯一编号，用于输出重排和调度跟踪
#   • status            —— WAITING / RUNNING / FINISHED
#   • token_ids         —— 完整 token 列表（prompt + 已生成）
#   • num_prompt_tokens —— prompt 的原始长度，用于区分输入和输出
#   • num_cached_tokens —— 前缀缓存命中的 token 数，可跳过 prefill
#   • block_table       —— 当前序列使用的物理块编号列表（Paged Attention 核心映射）
#   • last_token        —— 最后一个 token，decode 时直接作为模型输入
#
# ▸ 序列化优化（__getstate__ / __setstate__）
#
#   多卡场景下，Sequence 会通过共享内存传输。
#   decode 阶段只需要最后一个 token（而不是完整 token 列表），
#   所以 __getstate__ 在有 completion 时只传 last_token，减少序列化开销。
#
# ──────────────────────────────────────────────────────────────────────────
class Sequence:
    # 设置全局统一的缓存块大小，和 KV Cache 管理保持一致。
    block_size = 256
    # 创建一个全局递增计数器，为每个请求分配唯一 seq_id。
    counter = count()

    # 初始化单个请求的运行状态、token 数据和采样配置。
    def __init__(self, token_ids: list[int], sampling_params = SamplingParams()):
        # 为当前序列分配唯一编号，便于输出重排和调度跟踪。
        self.seq_id = next(Sequence.counter)
        # 新序列默认处于等待状态。
        self.status = SequenceStatus.WAITING
        # 复制一份 token 列表，避免外部引用影响内部状态。
        self.token_ids = copy(token_ids)
        # 记录当前最后一个 token，decode 阶段会直接使用它作为输入。
        self.last_token = token_ids[-1]
        # 保存当前序列总 token 数。
        self.num_tokens = len(self.token_ids)
        # 记录 prompt 部分 token 数，用于区分输入与生成内容。
        self.num_prompt_tokens = len(token_ids)
        # 记录已有多少 token 已被写入 KV Cache。
        self.num_cached_tokens = 0
        # 保存当前序列分配到的缓存块表。
        self.block_table = []
        # 保存采样温度，供采样器决定随机性。
        self.temperature = sampling_params.temperature
        # 保存最大生成 token 数限制。
        self.max_tokens = sampling_params.max_tokens
        # 保存是否忽略 EOS 的配置。
        self.ignore_eos = sampling_params.ignore_eos

    # 允许对 Sequence 直接调用 len() 获取当前 token 总数。
    def __len__(self):
        # 返回当前序列 token 总长度。
        return self.num_tokens

    # 允许像列表一样按索引读取序列中的 token。
    def __getitem__(self, key):
        # 返回指定位置的 token 或切片结果。
        return self.token_ids[key]

    # 以属性形式判断当前序列是否已经完成。
    @property
    def is_finished(self):
        # 当状态为 FINISHED 时返回真。
        return self.status == SequenceStatus.FINISHED

    # 计算当前已经生成了多少个 completion token。
    @property
    def num_completion_tokens(self):
        # 总长度减去 prompt 长度即可得到生成长度。
        return self.num_tokens - self.num_prompt_tokens

    # 返回 prompt 部分的 token 列表。
    @property
    def prompt_token_ids(self):
        # 按 prompt 长度切出输入部分 token。
        return self.token_ids[:self.num_prompt_tokens]

    # 返回 completion 部分的 token 列表。
    @property
    def completion_token_ids(self):
        # 从 prompt 末尾之后切出生成内容。
        return self.token_ids[self.num_prompt_tokens:]

    # 计算当前已有多少完整缓存块已经被写入。
    @property
    def num_cached_blocks(self):
        # 已缓存 token 数除以块大小即可得到完整块数。
        return self.num_cached_tokens // self.block_size

    # 计算当前序列一共需要多少个缓存块。
    @property
    def num_blocks(self):
        # 使用向上取整公式把 token 数转换为块数。
        return (self.num_tokens + self.block_size - 1) // self.block_size

    # 计算最后一个块中实际包含多少 token。
    @property
    def last_block_num_tokens(self):
        # 用总长度减去前面完整块的容量，得到最后一块长度。
        return self.num_tokens - (self.num_blocks - 1) * self.block_size

    # 返回第 i 个缓存块对应的 token 子序列。
    def block(self, i):
        # 确保块索引落在合法范围内。
        assert 0 <= i < self.num_blocks
        # 根据块大小切片返回对应 token 段。
        return self.token_ids[i*self.block_size: (i+1)*self.block_size]

    # 将一个新生成 token 追加到序列尾部。
    def append_token(self, token_id: int):
        # 把 token 追加到内部 token 列表。
        self.token_ids.append(token_id)
        # 更新最后一个 token 的缓存值。
        self.last_token = token_id
        # 序列总长度加一。
        self.num_tokens += 1

    # 自定义序列序列化逻辑，以便跨进程传输时减少开销。
    def __getstate__(self):
        # 对于尚未生成 completion 的序列保留完整 token 列表，否则只传最后一个 token 以减少数据量。
        return (self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.block_table,
                self.token_ids if self.num_completion_tokens == 0 else self.last_token)

    # 自定义反序列化逻辑，与 __getstate__ 配套使用。
    def __setstate__(self, state):
        # 先恢复序列的基础计数信息与块表。
        self.num_tokens, self.num_prompt_tokens, self.num_cached_tokens, self.block_table = state[:-1]
        # 如果还没有 completion，则恢复完整 token 列表。
        if self.num_completion_tokens == 0:
            # 直接恢复完整 token 序列。
            self.token_ids = state[-1]
        # 否则只恢复最后一个 token。
        else:
            # 恢复最后一个 token，供 decode 阶段使用。
            self.last_token = state[-1]