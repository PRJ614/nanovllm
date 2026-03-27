# 导入双端队列，用于高效维护 waiting 与 running 请求队列。
from collections import deque

# 导入全局配置对象，调度器会读取批大小、并发数和 EOS 等约束。
from nanovllm.config import Config
# 导入序列对象及其状态枚举，调度器需要读写请求状态。
from nanovllm.engine.sequence import Sequence, SequenceStatus
# 导入块管理器，用于控制 KV Cache 块的分配、追加和回收。
from nanovllm.engine.block_manager import BlockManager


# ──────────────────────────────────────────────────────────────────────────
# Scheduler —— nano-vllm 的请求调度器
# ──────────────────────────────────────────────────────────────────────────
#
# ▸ 调度器在 vLLM 架构中的位置
#
#   LLM 推理分为两个交替出现的阶段：
#     • Prefill（上下文填充）：一次性处理整段 prompt，把 K/V 写入缓存。
#     • Decode（逐 token 生成）：每步只输入 1 个 token，逐步自回归生成。
#
#   Scheduler 的职责是在每一步（step）决定：
#     1. 当前应该跑 prefill 还是 decode？
#     2. 哪些序列参与本轮计算？
#     3. 如果 KV Cache 不够用，抢占（preempt）哪些序列来腾出空间？
#
# ▸ 两个核心队列
#
#   waiting —— 等待 prefill 的请求。新请求一律先进这里。
#   running —— 已经完成 prefill、正在 decode 的请求。
#
# ▸ 调度优先级
#
#   Prefill 优先：只要 waiting 队列有请求且资源允许，就先跑 prefill；
#   如果没有 prefill 可跑，再从 running 队列调度 decode。
#
# ──────────────────────────────────────────────────────────────────────────
class Scheduler:

    # ──────────────────────────────────────────────────────────────────────
    # __init__ —— 初始化调度器
    # ──────────────────────────────────────────────────────────────────────
    def __init__(self, config: Config):
        # 单轮调度最多容纳多少条序列。超过这个上限的请求会留在 waiting 中等待。
        self.max_num_seqs = config.max_num_seqs
        # 单轮 prefill 最多处理多少个 token。这是控制 GPU 计算负载的关键旋钮：
        # 值越大，单轮 prefill 越"饱"，吞吐越高，但延迟也越大。
        self.max_num_batched_tokens = config.max_num_batched_tokens
        # EOS token 的 id，用于 postprocess 检查生成是否结束。
        self.eos = config.eos
        # 创建块管理器，统一管理 KV Cache 的物理块分配、复用和回收。
        self.block_manager = BlockManager(config.num_kvcache_blocks, config.kvcache_block_size)
        # waiting 队列：新到的请求先排在这里，等调度器安排 prefill。
        self.waiting: deque[Sequence] = deque()
        # running 队列：已经完成 prefill 的请求在这里，每一步 decode 生成一个 token。
        self.running: deque[Sequence] = deque()

    # ──────────────────────────────────────────────────────────────────────
    # is_finished —— 是否所有请求都已处理完毕
    # ──────────────────────────────────────────────────────────────────────
    def is_finished(self):
        # waiting 和 running 都空了，就说明没有任何还在排队或正在跑的请求。
        return not self.waiting and not self.running

    # ──────────────────────────────────────────────────────────────────────
    # add —— 向调度器提交一个新请求
    # ──────────────────────────────────────────────────────────────────────
    def add(self, seq: Sequence):
        # 新请求一律进入 waiting 队列尾部，保持 FIFO 公平性。
        self.waiting.append(seq)

    # ──────────────────────────────────────────────────────────────────────
    # schedule —— 执行一次调度决策，返回本轮要执行的序列
    # ──────────────────────────────────────────────────────────────────────
    #
    # ▸ 调度策略总结
    #
    #   1. 先看 waiting 队列——如果有请求在等，就尝试做 prefill：
    #      逐个取出队首请求，检查两个约束：
    #        a. 加入后总 token 数不超过 max_num_batched_tokens
    #        b. BlockManager 有足够空闲块（can_allocate）
    #      只要任一条件不满足就停止扩批。
    #
    #   2. 如果本轮成功调度了至少一个 prefill 请求，立刻返回，不再处理 decode。
    #      vLLM 中 prefill 和 decode 不混在同一个 batch 里执行
    #      （因为它们的 Attention 计算形状不同）。
    #
    #   3. 如果 waiting 为空或资源不足导致没调度到 prefill，就进入 decode 路径：
    #      从 running 队列取请求，逐个检查 can_append。
    #      如果某条请求的缓存空间不够追加一个 token，就启动"抢占"流程：
    #        - 优先抢占 running 队列尾部（较晚到达）的请求
    #        - 如果已经没有别的请求可抢了，就只能抢占自己（退回 waiting）
    #
    # ▸ 返回值
    #
    #   (scheduled_seqs, is_prefill)
    #     scheduled_seqs —— 本轮参与计算的序列列表
    #     is_prefill     —— True 表示 prefill，False 表示 decode
    #
    # ──────────────────────────────────────────────────────────────────────
    def schedule(self) -> tuple[list[Sequence], bool]:
        # 本轮被调度的序列列表。
        scheduled_seqs = []
        # 已调度序列数计数器。
        num_seqs = 0
        # 已调度 token 数计数器（prefill 时用）。
        num_batched_tokens = 0

        # ── Prefill 调度路径 ──
        # 只要 waiting 队列非空且还没达到序列数上限，就继续尝试调度。
        while self.waiting and num_seqs < self.max_num_seqs:
            # 看一眼队首请求（不取出），保持公平性。
            seq = self.waiting[0]

            # 检查两个约束：
            #   1. 加入这条请求后，总 token 数不能超过 max_num_batched_tokens
            #   2. BlockManager 必须有足够的空闲块来容纳整条请求的 KV Cache
            # 任一条件不满足就停止扩批，剩下的请求继续等下一轮。
            if num_batched_tokens + len(seq) > self.max_num_batched_tokens or not self.block_manager.can_allocate(seq):
                break

            # 约束满足，开始分配资源。
            num_seqs += 1

            # 为这条请求分配 KV Cache 块（同时做前缀缓存查找）。
            self.block_manager.allocate(seq)

            # 统计真正需要 prefill 的 token 数：总长度减去已缓存的 token 数。
            # 如果前缀缓存命中了一部分，num_cached_tokens > 0，实际 prefill 量更少。
            num_batched_tokens += len(seq) - seq.num_cached_tokens

            # 更新序列状态为 RUNNING。
            seq.status = SequenceStatus.RUNNING
            # 把请求从 waiting 队列头部正式取出。
            self.waiting.popleft()
            # 放入 running 队列，后续 decode 阶段会继续跟踪它。
            self.running.append(seq)
            # 加入本轮执行列表。
            scheduled_seqs.append(seq)

        # 如果本轮调度到了 prefill 请求，直接返回。
        # vLLM 中 prefill 和 decode 使用不同的 Attention 实现（矩阵形状不同），
        # 所以它们不会混在同一个 batch 中。
        if scheduled_seqs:
            return scheduled_seqs, True

        # ── Decode 调度路径 ──
        # 没有新的 prefill 可跑，改为从 running 队列调度 decode。
        while self.running and num_seqs < self.max_num_seqs:
            # 从 running 队首取出一条请求。
            seq = self.running.popleft()

            # 检查是否有足够空间追加一个 token。
            # 如果最后一个块刚好满了，需要一个新的空闲块。
            while not self.block_manager.can_append(seq):
                if self.running:
                    # ── 抢占（Preemption）──
                    # 显存不够了，把 running 队列尾部的请求牺牲掉，
                    # 释放它的 KV Cache 块，给当前请求腾出空间。
                    # 被抢占的请求会退回 waiting 队列头部，等待重新调度。
                    # 选择队尾是"后进先抢"策略：较晚到达的请求优先被牺牲。
                    self.preempt(self.running.pop())
                else:
                    # 当前请求已经是唯一的运行请求，没有别人可抢了，
                    # 只能把自己也退回 waiting 队列。
                    self.preempt(seq)
                    break
            else:
                # while 正常结束（没有 break），说明 can_append 已满足。
                num_seqs += 1
                # 预留追加空间：如果需要新块就分配，如果刚填满就封存哈希。
                self.block_manager.may_append(seq)
                # 加入本轮 decode 执行列表。
                scheduled_seqs.append(seq)

        # decode 路径下至少要调度到一条请求，否则调度器会空转。
        assert scheduled_seqs

        # 把本轮参与 decode 的请求按原顺序放回 running 队列前部，
        # 保证下一轮调度时它们仍然排在最前面。
        self.running.extendleft(reversed(scheduled_seqs))

        # 返回 decode 批次，标记 is_prefill=False。
        return scheduled_seqs, False

    # ──────────────────────────────────────────────────────────────────────
    # preempt —— 抢占一条序列，把它从运行态退回等待态
    # ──────────────────────────────────────────────────────────────────────
    #
    # ▸ 抢占是 vLLM 应对显存不足的核心机制
    #
    #   当 decode 阶段某条序列需要新的 KV Cache 块，但空闲池已经空了时，
    #   调度器会选择牺牲（抢占）另一条运行中的请求：
    #     1. 释放它所有的 KV Cache 块
    #     2. 把它退回 waiting 队列头部
    #   被抢占的请求下次被调度时，需要从头重新 prefill。
    #
    #   这种"先抢占、后重跑"的策略虽然浪费了一部分计算，
    #   但保证了当前正在进行的请求不会因为显存不足而卡死。
    #
    # ──────────────────────────────────────────────────────────────────────
    def preempt(self, seq: Sequence):
        # 把序列状态重置为 WAITING，表示它需要重新走 prefill 流程。
        seq.status = SequenceStatus.WAITING
        # 回收该序列占用的所有 KV Cache 块。
        self.block_manager.deallocate(seq)
        # 插回 waiting 队列头部——被抢占的请求享有优先调度权，
        # 这样它在下一轮 prefill 时会排在新请求前面。
        self.waiting.appendleft(seq)

    # ──────────────────────────────────────────────────────────────────────
    # postprocess —— 根据模型输出更新序列状态，处理生成结束
    # ──────────────────────────────────────────────────────────────────────
    #
    # ▸ 调用时机
    #
    #   LLMEngine.step() 在 model_runner 输出 token 后调用此方法。
    #   它做两件事：
    #     1. 把新 token 追加到序列中
    #     2. 检查是否应该结束生成（命中 EOS 或达到 max_tokens）
    #
    # ──────────────────────────────────────────────────────────────────────
    def postprocess(self, seqs: list[Sequence], token_ids: list[int]) -> list[bool]:
        for seq, token_id in zip(seqs, token_ids):
            # 把新生成的 token 追加到序列的 token_ids 列表中。
            seq.append_token(token_id)

            # 判断是否应该结束生成：
            #   条件 1：生成了 EOS 且没有设置 ignore_eos
            #   条件 2：已生成的 completion token 数达到了 max_tokens 上限
            if (not seq.ignore_eos and token_id == self.eos) or seq.num_completion_tokens == seq.max_tokens:
                # 标记为已完成。
                seq.status = SequenceStatus.FINISHED
                # 回收 KV Cache 块，释放显存给其他请求。
                self.block_manager.deallocate(seq)
                # 从 running 队列中移除，后续调度不再考虑它。
                self.running.remove(seq)