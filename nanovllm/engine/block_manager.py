# 导入双端队列，用于管理空闲块 id 列表。
from collections import deque
# 导入 xxhash，用于为块内容计算快速哈希，支持前缀缓存复用。
import xxhash
# 导入 numpy，用于把 token 列表转换成字节序列进行哈希。
import numpy as np

# 导入 Sequence，块管理器需要读取序列的 block 信息与缓存状态。
from nanovllm.engine.sequence import Sequence


# ──────────────────────────────────────────────────────────────────────────
# Block —— 单个 KV Cache 块的元数据
# ──────────────────────────────────────────────────────────────────────────
#
# ▸ 什么是"块"？
#
#   在 vLLM 的 Paged Attention 中，GPU 显存里的 KV Cache 被划分成
#   大小相同的物理块（类似操作系统中的内存页）。
#   每个 Block 对象并不直接存储 KV 张量数据，它只是这个物理块的"户口本"，
#   记录：
#     • block_id   —— 物理块编号，Attention 内核凭它去显存中定位 K/V 数据
#     • ref_count  —— 引用计数，有多少条序列正在共享这个块
#     • hash       —— 链式哈希值，用于前缀缓存命中判断（-1 表示未封存）
#     • token_ids  —— 块中存放的 token 内容，用于哈希碰撞时做二次校验
#
# ──────────────────────────────────────────────────────────────────────────
class Block:

    # 初始化一个块的元数据，所有字段都置为"空闲"状态。
    def __init__(self, block_id):
        # 物理块编号，对应显存中 KV Cache 的第 block_id 个槽位。
        self.block_id = block_id
        # 引用计数：当前有多少条序列在使用这个块。
        # 0 表示空闲，>= 1 表示至少有一条序列在引用。
        self.ref_count = 0
        # 链式哈希值：-1 表示块内容还不确定（未封存），
        # 非 -1 表示已封存，可被后续序列的前缀缓存匹配。
        self.hash = -1
        # 块中的 token 内容副本，用于在哈希命中时做内容校验（防止哈希碰撞）。
        self.token_ids = []

    # 封存块：把计算好的哈希值和实际 token 内容写入元数据。
    # 调用时机：块被填满时（allocate 或 may_append 中）。
    # 封存后，这个块就可以被后续序列的前缀缓存查找命中。
    def update(self, hash: int, token_ids: list[int]):
        self.hash = hash
        self.token_ids = token_ids

    # 重置块状态，用于把一个空闲块重新分配给新的使用者。
    # 引用计数置 1（刚分配给一个序列），哈希和内容清空（内容还不确定）。
    def reset(self):
        self.ref_count = 1
        self.hash = -1
        self.token_ids = []


# ──────────────────────────────────────────────────────────────────────────
# BlockManager —— KV Cache 块的分配器与前缀缓存管理器
# ──────────────────────────────────────────────────────────────────────────
#
# ▸ 它在 vLLM 架构中的位置
#
#   Scheduler 在决定"哪些序列参与本轮推理"时，会依赖 BlockManager 来判断
#   显存是否够用。BlockManager 管理的是 KV Cache 的"物理块池"，负责：
#     1. 分配（allocate）：给新序列划出一组块，同时做前缀缓存查找
#     2. 追加（may_append）：decode 阶段每生成一个 token，维护块的封存/新开
#     3. 回收（deallocate）：序列完成后释放块，降低引用计数
#
#   它内部维护四个核心数据结构：
#     • blocks           —— 全量 Block 元数据数组，按 block_id 索引
#     • free_block_ids   —— 空闲块 id 队列（deque），分配从头部取，回收放尾部
#     • used_block_ids   —— 已分配块 id 集合，O(1) 判断某块是否在用
#     • hash_to_block_id —— 哈希 → 块 id 映射表，前缀缓存的核心索引
#
# ──────────────────────────────────────────────────────────────────────────
class BlockManager:

    # 初始化块池和索引结构。
    def __init__(self, num_blocks: int, block_size: int):
        # 每个块最多容纳多少个 token（和 Sequence.block_size 保持一致）。
        self.block_size = block_size
        # 预创建所有 Block 元数据对象，编号从 0 到 num_blocks-1。
        # 这些对象只是"户口本"，真正的 KV 张量在 GPU 显存中按 block_id 索引。
        self.blocks: list[Block] = [Block(i) for i in range(num_blocks)]
        # 前缀缓存的核心查找表：hash → block_id。
        # allocate 时用它来判断某段前缀是否已经有缓存好的 KV Cache。
        self.hash_to_block_id: dict[int, int] = dict()
        # 空闲块 id 队列。分配时从头部取（FIFO），回收时追加到尾部。
        # FIFO 策略使得最近回收的块排在队列末尾，不会被马上覆盖，
        # 有利于前缀缓存的"惰性复用"——哈希和 KV 数据还在，下次 allocate 可以直接命中。
        self.free_block_ids: deque[int] = deque(range(num_blocks))
        # 已分配块 id 集合，用于 O(1) 判断某个块是否正在被使用。
        self.used_block_ids: set[int] = set()

    # ──────────────────────────────────────────────────────────────────────
    # compute_hash —— 计算一个块的链式哈希值
    # ──────────────────────────────────────────────────────────────────────
    #
    # ▸ 为什么叫"链式哈希"？
    #
    #   如果只对单个块的 token_ids 做哈希，那么两条序列只要某一块的内容相同
    #   就会命中，但它们的前缀可能完全不同——KV Cache 不能复用。
    #
    #   链式哈希把前一块的哈希值也纳入当前块的哈希计算，
    #   第 i 块的哈希 = hash(prefix_hash || token_ids[i])。
    #   这样只有"从第 0 块到第 i 块的全部内容都相同"时，哈希才会相同，
    #   保证前缀缓存只在真正连续匹配时生效。
    #
    # ▸ 为什么用 xxhash？
    #
    #   xxhash 是一个非加密的极快哈希算法（几 GB/s），
    #   在这里我们不需要抗碰撞安全性，只需要速度和低碰撞率，所以非常合适。
    #
    # ──────────────────────────────────────────────────────────────────────
    @classmethod
    def compute_hash(cls, token_ids: list[int], prefix: int = -1):
        # 创建一个 64 位 xxhash 实例。
        h = xxhash.xxh64()
        # 如果有前缀哈希（不是第一块），先把前缀哈希的 8 字节小端编码喂进去。
        # 这就是"链式"的关键：当前块的哈希依赖前一块的哈希。
        if prefix != -1:
            h.update(prefix.to_bytes(8, "little"))
        # 把当前块的 token_ids 转成 numpy 数组再转字节，喂给 xxhash。
        # numpy 的 tobytes() 比 Python list 的逐元素编码快得多。
        h.update(np.array(token_ids).tobytes())
        # 返回 64 位整数摘要。
        return h.intdigest()

    # ──────────────────────────────────────────────────────────────────────
    # _allocate_block —— 把一个空闲块正式标记为"已分配"
    # ──────────────────────────────────────────────────────────────────────
    #
    # ▸ 调用时机
    #
    #   allocate 和 may_append 需要一个新块时调用。
    #   它会把块从空闲池移到已用集合，并调用 block.reset() 重置元数据。
    #
    # ▸ 为什么要 assert ref_count == 0？
    #
    #   只有空闲块（没人引用）才能被分配。如果一个还在被别人用的块
    #   被重新分配了，会导致 KV Cache 数据被覆盖，推理结果会出错。
    #
    # ──────────────────────────────────────────────────────────────────────
    def _allocate_block(self, block_id: int) -> Block:
        block = self.blocks[block_id]
        # 安全校验：只有引用计数为 0 的块才能被分配。
        assert block.ref_count == 0
        # 重置块元数据：ref_count = 1，hash = -1，token_ids = []。
        block.reset()
        # 从空闲池中移除这个块。
        self.free_block_ids.remove(block_id)
        # 加入已用集合，方便后续 O(1) 判断这个块是否在使用中。
        self.used_block_ids.add(block_id)
        return self.blocks[block_id]

    # ──────────────────────────────────────────────────────────────────────
    # _deallocate_block —— 把一个不再被引用的块放回空闲池
    # ──────────────────────────────────────────────────────────────────────
    #
    # ▸ 注意："放回空闲池"不等于"清除数据"
    #
    #   块的 hash 和 token_ids 元数据仍然保留，KV Cache 显存也不会被清零。
    #   这是一种"惰性回收"策略：如果下次 allocate 时哈希命中了这个块，
    #   就可以直接从空闲池捞出来复用，省掉 prefill 计算。
    #
    #   块被放到空闲池的尾部（deque.append），分配时从头部取（deque[0]），
    #   所以最近回收的块不会被马上覆盖，有更多机会等到缓存命中。
    #
    # ──────────────────────────────────────────────────────────────────────
    def _deallocate_block(self, block_id: int) -> Block:
        # 安全校验：只有没人引用的块才能被回收。
        assert self.blocks[block_id].ref_count == 0
        # 从已用集合移除。
        self.used_block_ids.remove(block_id)
        # 放回空闲池尾部。
        self.free_block_ids.append(block_id)

    # ──────────────────────────────────────────────────────────────────────
    # can_allocate —— 判断当前空闲块是否足够容纳一条新序列
    # ──────────────────────────────────────────────────────────────────────
    #
    # ▸ 这里用的是"最坏情况"估计
    #
    #   seq.num_blocks 是序列按 block_size 向上取整后需要的块数。
    #   这个判断没有考虑前缀缓存命中的情况——实际上如果前缀命中了，
    #   需要的新块数会更少。但用最坏情况做门槛更安全，
    #   避免"以为缓存会命中，结果没命中，显存不够了"的尴尬局面。
    #
    # ──────────────────────────────────────────────────────────────────────
    def can_allocate(self, seq: Sequence) -> bool:
        return len(self.free_block_ids) >= seq.num_blocks

    # ──────────────────────────────────────────────────────────────────────
    # allocate —— 为一条新序列分配 KV Cache 块，同时尽可能复用前缀缓存
    # ──────────────────────────────────────────────────────────────────────
    #
    # ▸ vLLM 核心原理回顾（Paged Attention + Prefix Caching）
    #
    #   在 vLLM 中，KV Cache 并不是一整块连续显存，而是被切成大小固定的"块"
    #   （类似操作系统里的内存页）。每条序列用一张 block_table 记录自己依次用到
    #   的块编号，Attention 内核通过这张映射表去显存里查找对应的 K/V 数据。
    #
    #   "前缀缓存"是 vLLM 的进一步优化：如果两条请求的前缀 token 完全相同，
    #   它们对应块的 KV Cache 内容也完全一样，因此可以共享同一个物理块，
    #   跳过重复的 prefill 计算（seq.num_cached_tokens 会跳过这些已缓存的 token）。
    #
    #   判断"内容是否相同"靠的是哈希：把块中的 token_ids 连同前缀哈希一起算出
    #   一个 64 位哈希值（链式哈希），再到 hash_to_block_id 表中查找。
    #   这样即使只比较哈希就能快速判定前缀是否命中。
    #
    # ▸ allocate 的整体流程
    #
    #   从第 0 块到最后一块，依次尝试前缀缓存命中：
    #     命中 → 直接复用已有块（引用计数 +1），跳过这些 token 的 prefill
    #     未命中 → 从空闲池取一个新块；一旦出现未命中，后续所有块也必定未命中
    #              （因为链式哈希依赖前缀连续匹配）
    #
    # ──────────────────────────────────────────────────────────────────────
    def allocate(self, seq: Sequence):
        # 断言：这条序列还没有分配过块（block_table 应为空列表）。
        # 如果不为空，说明逻辑上重复分配了，属于 bug。
        assert not seq.block_table

        # h 是"到目前为止的链式前缀哈希值"。
        # 链式哈希的含义：第 i 块的哈希 = hash(第 i 块的 token_ids, 第 i-1 块的哈希)。
        # 这样只要前缀中任何一块内容不同，后续所有块的哈希都会不同，
        # 从而保证前缀缓存只在真正连续命中时才生效。
        # 初始值 -1 表示"没有前缀"。
        h = -1

        # cache_miss 是一个"单向开关"：一旦某一块缓存未命中，就永远为 True。
        # 原因：链式哈希要求前缀连续匹配，一旦中间断了，后面的哈希也全部对不上，
        # 所以后续的块不可能再命中缓存，直接走新分配即可。
        cache_miss = False

        # 逐块遍历：seq.num_blocks 是当前序列的 token 按 block_size 向上取整后的块数。
        for i in range(seq.num_blocks):
            # 取出第 i 块对应的 token_ids 子序列。
            # 例如 block_size=256 时，第 0 块是 token_ids[0:256]，第 1 块是 [256:512]，
            # 最后一块可能不满 256 个 token。
            token_ids = seq.block(i)

            # 只有"满块"才计算哈希；最后一块如果不满，则哈希置为 -1。
            # 原因：不满的块内容不确定（后续 decode 还会往里追加 token），
            # 用它做缓存键没有意义，所以跳过哈希计算。
            h = self.compute_hash(token_ids, h) if len(token_ids) == self.block_size else -1

            # 用当前哈希值到 hash_to_block_id 表中查找——看看有没有之前已缓存的块。
            # 如果 h 本身就是 -1（不满块），这里会查不到，返回 -1。
            block_id = self.hash_to_block_id.get(h, -1)

            # 判断是否缓存未命中。两种情况都算 miss：
            #   1. block_id == -1：哈希表里根本没这个条目，说明从没有人缓存过这段前缀。
            #   2. token_ids 不匹配：哈希碰撞——哈希值相同但实际内容不同，仍然不能复用。
            # 注意 cache_miss 是单向的：一旦为 True，后面就不会再变回 False。
            if block_id == -1 or self.blocks[block_id].token_ids != token_ids:
                cache_miss = True

            if cache_miss:
                # ── 缓存未命中路径 ──
                # 从空闲池的头部取出一个空闲块编号。
                # 这里只是"看一眼"头部的 id，真正的出队在 _allocate_block 里完成。
                block_id = self.free_block_ids[0]
                # 正式分配这个块：把它从空闲池移到已用集合，引用计数置 1，内容清空。
                block = self._allocate_block(block_id)
            else:
                # ── 缓存命中路径 ──
                # 这个块的 KV Cache 已经算好了，可以直接复用，跳过 prefill。
                # 把命中的 token 数累加到 seq.num_cached_tokens 上，
                # 后续 prefill 阶段会用这个值来跳过已有缓存的 token，节省计算量。
                seq.num_cached_tokens += self.block_size

                if block_id in self.used_block_ids:
                    # 这个块已经被别的序列占用（ref_count >= 1），
                    # 说明另一条请求正在用同样的前缀。
                    # 直接把引用计数 +1，表示"又多了一个序列在共享这个块"。
                    # 不需要重新填写 KV Cache，因为内容完全一样。
                    block = self.blocks[block_id]
                    block.ref_count += 1
                else:
                    # 块存在于 hash_to_block_id 表里，但当前处于空闲池中
                    # （之前的使用者已经释放了，但块内容还没被覆盖）。
                    # 把它重新"激活"：从空闲池移到已用集合，引用计数置 1。
                    # KV Cache 数据还在显存里，不需要重新计算。
                    block = self._allocate_block(block_id)

            # 如果当前块有有效哈希（即满块），则把哈希值和 token 内容写进块元数据，
            # 同时更新 hash_to_block_id 映射表，方便后续其他序列查找复用。
            # 不满块（h == -1）不写入，因为它的内容还不确定。
            if h != -1:
                block.update(h, token_ids)
                self.hash_to_block_id[h] = block_id

            # 把当前块的编号追加到序列的 block_table 中。
            # block_table 就是 vLLM Paged Attention 的核心映射：
            # Attention 内核会根据 block_table[i] 去显存中找到第 i 块的 K/V 数据。
            seq.block_table.append(block_id)

    # ──────────────────────────────────────────────────────────────────────
    # deallocate —— 回收一条序列占用的所有 KV Cache 块
    # ──────────────────────────────────────────────────────────────────────
    #
    # ▸ 为什么需要"回收"而不是直接删除？
    #
    #   vLLM 用引用计数（ref_count）来管理块的生命周期。
    #   同一个物理块可能被多条序列共享（前缀缓存命中时 ref_count > 1），
    #   所以释放时只能把引用计数 -1，只有当引用计数降到 0 时才能真正回收。
    #
    # ▸ 为什么倒序遍历 block_table？
    #
    #   倒序是为了"从尾到头"释放，先释放最新的块、后释放前缀块。
    #   这样如果前缀块的 hash 仍然有效，它会留在 hash_to_block_id 中，
    #   等待后续请求复用；而尾部的不满块（hash == -1）则优先回收。
    #   配合空闲池是 deque.append（放到尾部），FIFO 策略可以让前缀块
    #   尽可能晚被覆盖，提高缓存命中率。
    #
    # ──────────────────────────────────────────────────────────────────────
    def deallocate(self, seq: Sequence):
        # 从 block_table 的末尾向前逐块释放。
        for block_id in reversed(seq.block_table):
            block = self.blocks[block_id]
            # 把当前序列对该块的引用减掉。
            block.ref_count -= 1
            # 如果没有任何序列再引用这个块了，就把它放回空闲池。
            # 注意：块里的 KV Cache 数据和 hash 仍然保留在显存和元数据中，
            # 下次 allocate 时如果哈希命中，还可以直接复用（"惰性回收"）。
            if block.ref_count == 0:
                self._deallocate_block(block_id)
        # 将序列的已缓存 token 数清零，表示该序列不再拥有任何缓存。
        seq.num_cached_tokens = 0
        # 清空 block_table，表示这条序列不再占用任何块。
        seq.block_table.clear()

    # ──────────────────────────────────────────────────────────────────────
    # can_append —— 判断是否还有空间让这条序列再生成一个 token
    # ──────────────────────────────────────────────────────────────────────
    #
    # ▸ 什么时候需要新块？
    #
    #   每个块最多装 block_size 个 token。decode 阶段每步追加 1 个 token：
    #   - 如果当前最后一个块还没满，直接写进去就行，不需要新块。
    #   - 如果当前最后一个块刚好被填满了（上一步 may_append 已封存），
    #     这一步追加的 token 就需要写到一个全新的块里。
    #
    #   判断条件：len(seq) % block_size == 1
    #   含义是"当前序列总长度对块大小取余等于 1"——
    #   这说明上一步刚好填满了一个块（余数从 0 跳到了 1），
    #   新 token 需要落在一个新块的第 1 个位置，因此需要 1 个空闲块。
    #   如果余数不为 1，说明最后一块还有空位，不需要新块（需要 0 个）。
    #
    #   这里 (len(seq) % self.block_size == 1) 是一个布尔表达式：
    #   True == 1，False == 0，所以 >= 比较的右侧就是 0 或 1。
    #
    # ──────────────────────────────────────────────────────────────────────
    def can_append(self, seq: Sequence) -> bool:
        return len(self.free_block_ids) >= (len(seq) % self.block_size == 1)

    # ──────────────────────────────────────────────────────────────────────
    # may_append —— 在 decode 追加 token 之前，维护块的「封存 / 新开」状态
    # ──────────────────────────────────────────────────────────────────────
    #
    # ▸ 背景：块的两种状态
    #
    #   在 vLLM 中，一个块只有被完全填满后才会计算哈希并写入缓存表
    #   （我们把这个动作叫"封存"）。未满的块 hash == -1，表示内容还不确定。
    #
    # ▸ may_append 在什么时候被调用？
    #
    #   每次 decode 前（即将往序列尾部追加 1 个新 token 之前），调度器会
    #   对每条 running 序列调用一次 may_append，让块管理器提前做好准备。
    #
    # ▸ 三种情况
    #
    #   设当前序列总长度为 L = len(seq)，block_size = B：
    #
    #   情况 1：L % B == 1
    #     上一步 decode 追加的 token 让最后一块刚好填满并被封存了，
    #     现在新 token 需要一个全新的空块。
    #     → 从空闲池取一块，追加到 block_table。
    #
    #   情况 2：L % B == 0
    #     最后一块刚好被填满（B 个 token），但还没封存。
    #     → 算出哈希并写入缓存表，完成封存。
    #       下一步 decode 时就会走到情况 1，新开一块。
    #
    #   情况 3：其他
    #     最后一块还没满，也没有封存，直接往里写就行，什么都不用做。
    #
    # ──────────────────────────────────────────────────────────────────────
    def may_append(self, seq: Sequence):
        block_table = seq.block_table
        last_block = self.blocks[block_table[-1]]

        if len(seq) % self.block_size == 1:
            # ── 情况 1：最后一块已满且已封存，需要新开一块 ──
            # 上一步 decode 把最后一块填满了（情况 2 封存过），所以 hash != -1。
            assert last_block.hash != -1
            # 从空闲池头部取一个新块并分配。
            block_id = self.free_block_ids[0]
            self._allocate_block(block_id)
            # 把新块追加到序列的 block_table 末尾，后续 Attention 内核
            # 会把新 token 的 K/V 写到这个块对应的显存位置。
            block_table.append(block_id)

        elif len(seq) % self.block_size == 0:
            # ── 情况 2：最后一块刚好填满，但还没封存 ──
            # 块内容还不确定时 hash 应该是 -1。
            assert last_block.hash == -1
            # 取出最后一块对应的完整 token_ids。
            token_ids = seq.block(seq.num_blocks-1)
            # 取前一块的哈希作为链式哈希的前缀（第一块没有前缀，传 -1）。
            prefix = self.blocks[block_table[-2]].hash if len(block_table) > 1 else -1
            # 用块内容 + 前缀哈希计算出当前块的链式哈希。
            h = self.compute_hash(token_ids, prefix)
            # 把哈希和 token_ids 写进块的元数据，完成"封存"。
            last_block.update(h, token_ids)
            # 更新全局哈希表，后续其他序列如果有相同前缀就可以命中这个块。
            self.hash_to_block_id[h] = last_block.block_id

        else:
            # ── 情况 3：最后一块还没满，直接往里写即可 ──
            # 此时块还未被封存，hash 应为 -1。
            assert last_block.hash == -1
