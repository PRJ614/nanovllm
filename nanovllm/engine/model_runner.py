# 导入 pickle，用于在多进程共享内存中序列化方法名和参数。
import pickle
# 导入 torch，用于模型执行、显存管理和 CUDA Graph 等核心能力。
import torch
# 导入分布式通信模块，用于初始化 tensor parallel 进程组。
import torch.distributed as dist
# 导入 Event 类型，用于 rank0 与其他 worker 之间的同步。
from multiprocessing.synchronize import Event
# 导入共享内存对象，用于多进程之间传递调用命令。
from multiprocessing.shared_memory import SharedMemory

# 导入全局配置对象，提供模型路径、并行度、缓存参数等信息。
from nanovllm.config import Config
# 导入序列对象，模型执行前需要从中提取 token、块表与采样信息。
from nanovllm.engine.sequence import Sequence
# 导入 Qwen3 模型实现，这是当前 nano-vllm 的底层 CausalLM。
from nanovllm.models.qwen3 import Qwen3ForCausalLM
# 导入采样器，用于从 logits 中选择下一个 token。
from nanovllm.layers.sampler import Sampler
# 导入上下文工具，用于把 attention 所需元数据写入线程局部上下文。
from nanovllm.utils.context import set_context, get_context, reset_context
# 导入权重加载工具，用于把模型参数加载到构建好的网络中。
from nanovllm.utils.loader import load_model


# ──────────────────────────────────────────────────────────────────────────
# ModelRunner —— nano-vllm 的底层模型执行器
# ──────────────────────────────────────────────────────────────────────────
#
# ▸ 它在 vLLM 架构中的位置
#
#   LLMEngine 对外提供 generate / step 等高层 API，
#   Scheduler 负责"选人"——决定哪些序列参与本轮计算，
#   而 ModelRunner 负责"干活"——把选好的序列真正跑一遍模型前向并采样。
#
# ▸ 核心职责
#
#   1. 模型初始化
#      - 构建 Qwen3 模型并加载权重
#      - 按 tensor parallel 在多张 GPU 上各自加载自己的分片
#
#   2. KV Cache 管理
#      - warmup 预热后根据剩余显存计算可分配块数
#      - 创建一整块大张量作为 KV Cache 池，并切片绑定到各层 Attention
#
#   3. 输入准备
#      - prepare_prefill：从序列中提取未缓存的 token，拼成变长 batch
#      - prepare_decode：每条序列只取最后一个 token，拼成等长 batch
#      - prepare_sample：收集温度参数
#
#   4. 模型执行
#      - run_model：选择 eager 前向或 CUDA Graph 重放
#      - run：串联 prepare → forward → sample 完整流程
#
#   5. 多卡通信
#      - rank0 通过共享内存向其他 rank 广播调用指令
#      - 非 rank0 进入 loop 循环，等待指令并执行
#
#   6. CUDA Graph 捕获
#      - 预先为常见 batch size 录制 decode 前向图，
#        decode 时直接 replay，省去 kernel launch 开销
#
# ──────────────────────────────────────────────────────────────────────────
class ModelRunner:

    # ──────────────────────────────────────────────────────────────────────
    # __init__ —— 初始化当前 rank 的执行器
    # ──────────────────────────────────────────────────────────────────────
    #
    # ▸ 初始化流程（按执行顺序）
    #
    #   1. 保存配置参数
    #   2. 初始化 NCCL 进程组（多卡通信）
    #   3. 绑定 GPU 设备
    #   4. 确定模型 dtype（fp16 / bf16）
    #   5. 构建 Qwen3 模型骨架 → 加载权重
    #   6. 创建采样器
    #   7. warmup 预热 → 估算显存峰值
    #   8. 分配 KV Cache → 绑定到各层 Attention
    #   9. 捕获 CUDA Graph（可选）
    #   10. 恢复默认 dtype / device
    #   11. 多卡场景下建立共享内存和 worker 循环
    #
    # ▸ rank0 vs 非 rank0
    #
    #   rank0 留在主进程，由 LLMEngine 调用 self.call() 驱动。
    #   非 rank0 在 __init__ 末尾进入 self.loop()，变成"等命令→执行→等命令"
    #   的 worker，永远不会从 __init__ 返回。
    #
    # ──────────────────────────────────────────────────────────────────────
    def __init__(self, config: Config, rank: int, event: Event | list[Event]):
        # 保存全局配置对象，供后续所有运行阶段读取。
        self.config = config
        # 取出 Hugging Face 配置，方便后续频繁访问模型结构参数。
        hf_config = config.hf_config
        # 保存 KV Cache 的块大小。
        self.block_size = config.kvcache_block_size
        # 保存是否强制 eager 执行的标志。
        self.enforce_eager = config.enforce_eager
        # 保存 tensor parallel 的总 rank 数。
        self.world_size = config.tensor_parallel_size
        # 记录当前进程所属 rank。
        self.rank = rank
        # 保存事件对象或事件列表，用于进程间同步。
        self.event = event

        # 初始化 NCCL 进程组，使多个 rank 能够协同执行 tensor parallel。
        dist.init_process_group("nccl", "tcp://localhost:2333", world_size=self.world_size, rank=rank)
        # 将当前进程绑定到对应 GPU。
        torch.cuda.set_device(rank)
        # 尝试优先从配置中读取模型 dtype。
        model_dtype = getattr(hf_config, "dtype", None)
        # 如果没有显式 dtype，则退回到 torch_dtype 或 float16。
        if model_dtype is None:
            model_dtype = getattr(hf_config, "torch_dtype", torch.float16)
        # 如果 dtype 用字符串表示，则把它转换成 torch.dtype 对象。
        if isinstance(model_dtype, str):
            model_dtype = getattr(torch, model_dtype)
        # 如果仍不是合法的 torch.dtype，则直接报错。
        if not isinstance(model_dtype, torch.dtype):
            raise TypeError(f"Unsupported model dtype: {model_dtype!r}")
        # 记录当前默认 dtype，后面恢复环境时要用。
        default_dtype = torch.get_default_dtype()
        # 把默认 dtype 切换到模型 dtype，确保模型构建时参数类型正确。
        torch.set_default_dtype(model_dtype)
        # 将默认设备切到 CUDA，让模型构建和缓存分配直接落到 GPU。
        torch.set_default_device("cuda")
        # 根据 HF 配置构建 Qwen3 模型骨架。
        self.model = Qwen3ForCausalLM(hf_config)
        # 从模型目录加载权重到当前模型实例中。
        load_model(self.model, config.model)
        # 创建采样器实例，后续 rank0 用它从 logits 采样 token。
        self.sampler = Sampler()
        # 执行一次预热，触发 kernel 编译并估算显存峰值。
        self.warmup_model()
        # 根据剩余显存分配 KV Cache。
        self.allocate_kv_cache()
        # 如果允许使用 CUDA Graph，则预先捕获常见 batch size 的图。
        if not self.enforce_eager:
            self.capture_cudagraph()
        # 把默认设备切回 CPU，避免影响外部代码环境。
        torch.set_default_device("cpu")
        # 恢复调用前的默认 dtype。
        torch.set_default_dtype(default_dtype)

        # 只有在多卡场景下才需要建立共享内存和 worker 循环。
        if self.world_size > 1:
            # rank0 负责创建共享内存段。
            if rank == 0:
                # 创建一块固定大小的共享内存，作为 rank0 向其他 rank 下发命令的媒介。
                self.shm = SharedMemory(name="nanovllm", create=True, size=2**20)
                # 等待其他 rank 都准备好再继续。
                dist.barrier()
            # 非 rank0 作为被调度 worker 使用共享内存读取命令。
            else:
                # 等待 rank0 创建好共享内存。
                dist.barrier()
                # 连接到 rank0 创建的共享内存对象。
                self.shm = SharedMemory(name="nanovllm")
                # 进入常驻循环，等待 rank0 分发任务。
                self.loop()

    # ──────────────────────────────────────────────────────────────────────
    # exit —— 释放执行器持有的通信、CUDA Graph 与共享内存资源
    # ──────────────────────────────────────────────────────────────────────
    def exit(self):
        # 只有多卡时才需要回收共享内存。
        if self.world_size > 1:
            # 关闭当前进程持有的共享内存句柄。
            self.shm.close()
            # 等待所有 rank 都完成关闭动作。
            dist.barrier()
            # 只有 rank0 负责真正删除共享内存对象。
            if self.rank == 0:
                # 从系统中移除共享内存段。
                self.shm.unlink()
        # 如果启用了 CUDA Graph，则释放缓存的图对象。
        if not self.enforce_eager:
            # 删除图字典和图内存池引用。
            del self.graphs, self.graph_pool
        # 同步 CUDA，确保所有异步任务都已完成。
        torch.cuda.synchronize()
        # 销毁分布式进程组，结束当前 rank 的通信上下文。
        dist.destroy_process_group()

    # ──────────────────────────────────────────────────────────────────────
    # loop —— 非 rank0 worker 的常驻执行循环
    # ──────────────────────────────────────────────────────────────────────
    #
    # ▸ 原理
    #
    #   在 tensor parallel 中，rank0 是"指挥官"，其他 rank 是"士兵"。
    #   士兵进入 loop 后就不断执行三步：
    #     1. read_shm —— 从共享内存读出 rank0 下发的方法名和参数
    #     2. call      —— 在本地执行该方法（例如 run / exit）
    #     3. 检查是否收到 exit 指令，如果是就退出循环
    #
    #   每个 rank 的 NCCL allreduce 会在 model forward 内部自动同步，
    #   所以 loop 本身不需要额外的 barrier。
    #
    # ──────────────────────────────────────────────────────────────────────
    def loop(self):
        # 持续循环直到收到 exit 指令。
        while True:
            # 从共享内存中读取方法名与参数。
            method_name, args = self.read_shm()
            # 执行对应方法。
            self.call(method_name, *args)
            # 如果收到退出命令，则跳出循环。
            if method_name == "exit":
                break

    # ──────────────────────────────────────────────────────────────────────
    # read_shm / write_shm —— 基于共享内存的跨进程方法调用
    # ──────────────────────────────────────────────────────────────────────
    #
    # ▸ 通信协议
    #
    #   共享内存布局：[4 字节长度][pickle 序列化的 (method_name, *args)]
    #
    #   write_shm（rank0 调用）：
    #     1. 把 [method_name, *args] pickle 序列化
    #     2. 写入共享内存
    #     3. 逐个 set 事件，通知所有 worker
    #
    #   read_shm（worker 调用）：
    #     1. event.wait() 等待通知
    #     2. 从共享内存读出数据并反序列化
    #     3. event.clear() 重置，准备接收下一条命令
    #
    # ──────────────────────────────────────────────────────────────────────
    def read_shm(self):
        # 该方法只允许非 rank0 的多卡 worker 调用。
        assert self.world_size > 1 and self.rank > 0
        # 等待 rank0 发出事件通知。
        self.event.wait()
        # 读取前 4 个字节，得到序列化数据长度。
        n = int.from_bytes(self.shm.buf[0:4], "little")
        # 从共享内存读取指定长度的数据并反序列化。
        method_name, *args = pickle.loads(self.shm.buf[4:n+4])
        # 清理事件状态，为下一次调用做准备。
        self.event.clear()
        # 返回方法名和参数列表。
        return method_name, args

    # ──────────────────────────────────────────────────────────────────────
    # write_shm —— rank0 把一次方法调用写入共享内存并通知 worker
    # ──────────────────────────────────────────────────────────────────────
    def write_shm(self, method_name, *args):
        # 该方法只允许多卡场景下的 rank0 调用。
        assert self.world_size > 1 and self.rank == 0
        # 把方法名和参数打包序列化。
        data = pickle.dumps([method_name, *args])
        # 计算序列化后的字节长度。
        n = len(data)
        # 先把长度写到共享内存头部。
        self.shm.buf[0:4] = n.to_bytes(4, "little")
        # 再把实际数据写入共享内存正文区域。
        self.shm.buf[4:n+4] = data
        # 逐个触发事件，通知其他 rank 读取新命令。
        for event in self.event:
            event.set()

    # ──────────────────────────────────────────────────────────────────────
    # call —— 统一的方法调用入口
    # ──────────────────────────────────────────────────────────────────────
    #
    # ▸ 调用链
    #
    #   LLMEngine.step()
    #     → self.model_runner.call("run", seqs, is_prefill)
    #       → rank0: write_shm 广播给 worker → getattr(self, "run")(*args)
    #       → worker: read_shm → call("run", ...) → getattr(self, "run")(*args)
    #
    #   这样所有 rank 都会同步执行同一个方法，保证 tensor parallel 对齐。
    #
    # ──────────────────────────────────────────────────────────────────────
    def call(self, method_name, *args):
        # 如果是多卡场景下的 rank0，则先把调用广播给其他 rank。
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, *args)
        # 动态查找当前实例上的目标方法。
        method = getattr(self, method_name, None)
        # 执行目标方法并返回结果。
        return method(*args)

    # ──────────────────────────────────────────────────────────────────────
    # warmup_model —— 模型预热
    # ──────────────────────────────────────────────────────────────────────
    #
    # ▸ 为什么需要预热？
    #
    #   1. 首次执行会触发 kernel 编译（triton / torch.compile），
    #      让后续正式推理不再承受编译延迟。
    #   2. 通过跑一轮最大 batch 的 prefill，可以测量显存峰值，
    #      供 allocate_kv_cache 精确计算可分配的缓存块数。
    #
    # ──────────────────────────────────────────────────────────────────────
    def warmup_model(self):
        # 清空 CUDA 缓存，尽量让峰值统计更干净。
        torch.cuda.empty_cache()
        # 重置峰值显存统计。
        torch.cuda.reset_peak_memory_stats()
        # 取出批量 token 上限与模型最大长度。
        max_num_batched_tokens, max_model_len = self.config.max_num_batched_tokens, self.config.max_model_len
        # 根据最大长度估算预热时可并行的序列数。
        num_seqs = min(max_num_batched_tokens // max_model_len, self.config.max_num_seqs)
        # 构造一批全 0 的假序列作为预热输入。
        seqs = [Sequence([0] * max_model_len) for _ in range(num_seqs)]
        # 以 prefill 方式跑一轮，建立真实执行图谱。
        self.run(seqs, True)
        # 预热结束后再次清理缓存。
        torch.cuda.empty_cache()

    # ──────────────────────────────────────────────────────────────────────
    # allocate_kv_cache —— 根据剩余显存分配 KV Cache 池
    # ──────────────────────────────────────────────────────────────────────
    #
    # ▸ 分配公式
    #
    #   可用字节 = GPU总显存 × gpu_memory_utilization − 已占用 − (峰值 − 当前)
    #   可分配块数 = 可用字节 ÷ 单块字节数
    #
    #   单块字节数 = 2(K+V) × 层数 × block_size × kv_heads × head_dim × dtype_size
    #
    # ▸ KV Cache 张量布局
    #
    #   shape: [2, num_layers, num_blocks, block_size, num_kv_heads, head_dim]
    #   其中第一维 2 分别对应 K 和 V。
    #   每一层的 Attention 模块会拿到自己那层的二维切片作为 k_cache / v_cache。
    #
    # ──────────────────────────────────────────────────────────────────────
    def allocate_kv_cache(self):
        # 取出全局配置对象。
        config = self.config
        # 取出模型结构配置。
        hf_config = config.hf_config
        # 查询当前 GPU 空闲和总显存。
        free, total = torch.cuda.mem_get_info()
        # 计算当前已占用显存。
        used = total - free
        # 读取运行到当前时刻的峰值分配显存。
        peak = torch.cuda.memory_stats()["allocated_bytes.all.peak"]
        # 读取当前实际分配显存。
        current = torch.cuda.memory_stats()["allocated_bytes.all.current"]
        # 按 tensor parallel 切分后，计算当前 rank 负责的 KV 头数。
        num_kv_heads = hf_config.num_key_value_heads // self.world_size
        # 读取每个头的维度，如果配置中没有则用 hidden_size / num_attention_heads 推导。
        head_dim = getattr(hf_config, "head_dim", hf_config.hidden_size // hf_config.num_attention_heads)
        # 再次读取模型 dtype，供估算单个缓存块所需字节数。
        model_dtype = getattr(hf_config, "dtype", None)
        # 如果没有显式 dtype，则回退到 torch_dtype 或 float16。
        if model_dtype is None:
            model_dtype = getattr(hf_config, "torch_dtype", torch.float16)
        # 如果 dtype 用字符串表示，则转换成 torch.dtype。
        if isinstance(model_dtype, str):
            model_dtype = getattr(torch, model_dtype)
        # 如果 dtype 非法，则直接报错。
        if not isinstance(model_dtype, torch.dtype):
            raise TypeError(f"Unsupported model dtype: {model_dtype!r}")
        # 计算一个 KV Cache 块所占字节数，其中 2 表示同时包含 K 和 V。
        block_bytes = 2 * hf_config.num_hidden_layers * self.block_size * num_kv_heads * head_dim * model_dtype.itemsize
        # 根据显存预算估算可分配的块数，并写回配置对象。
        config.num_kvcache_blocks = int(total * config.gpu_memory_utilization - used - peak + current) // block_bytes
        # 至少要能分配一个块，否则引擎无法工作。
        assert config.num_kvcache_blocks > 0
        # 按 [K/V, 层数, 块数, 块内 token, KV 头数, 头维度] 的布局创建完整 KV Cache。
        self.kv_cache = torch.empty(2, hf_config.num_hidden_layers, config.num_kvcache_blocks, self.block_size, num_kv_heads, head_dim)
        # 初始化层索引，用于把缓存切片绑定到各层模块。
        layer_id = 0
        # 遍历模型的所有子模块。
        for module in self.model.modules():
            # 仅对带有 k_cache / v_cache 属性的注意力层注入缓存视图。
            if hasattr(module, "k_cache") and hasattr(module, "v_cache"):
                # 将当前层的 K 缓存视图绑定给模块。
                module.k_cache = self.kv_cache[0, layer_id]
                # 将当前层的 V 缓存视图绑定给模块。
                module.v_cache = self.kv_cache[1, layer_id]
                # 继续处理下一层。
                layer_id += 1

    # ──────────────────────────────────────────────────────────────────────
    # prepare_block_tables —— 对齐 block_table 成规则矩阵
    # ──────────────────────────────────────────────────────────────────────
    #
    # ▸ 为什么需要对齐？
    #
    #   不同序列的 block_table 长度不同（因为上下文长度不同）。
    #   但 Attention 内核需要一个规则的 [batch, max_blocks] 二维张量。
    #   所以用 -1 填充较短的 block_table。
    #   Attention 内核内部会根据 context_lens 跳过无效位置。
    #
    # ──────────────────────────────────────────────────────────────────────
    def prepare_block_tables(self, seqs: list[Sequence]):
        # 找到当前批次中最长的 block_table 长度。
        max_len = max(len(seq.block_table) for seq in seqs)
        # 用 -1 对齐较短的 block_table，形成规则矩阵。
        block_tables = [seq.block_table + [-1] * (max_len - len(seq.block_table)) for seq in seqs]
        # 将对齐后的 block_table 拷入 GPU。
        block_tables = torch.tensor(block_tables, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        # 返回准备好的 block_table 张量。
        return block_tables

    # ──────────────────────────────────────────────────────────────────────
    # prepare_prefill —— 为 prefill 阶段准备变长 batch 输入
    # ──────────────────────────────────────────────────────────────────────
    #
    # ▸ Prefill 的特点
    #
    #   每条序列会一次性把整段 prompt 送入模型（或跳过前缀缓存命中的部分）。
    #   不同序列的长度不同，所以用"变长 batch"（variable-length batch）：
    #   把所有序列的 token 拼接成一维数组，然后用 cu_seqlens 记录每条序列的边界。
    #
    #   Flash Attention 的 varlen 接口正是为这种输入格式设计的：
    #     cu_seqlens_q: query 侧的累积序列长度 — [0, q_len_0, q_len_0+q_len_1, ...]
    #     cu_seqlens_k: key 侧的累积序列长度 — [0, k_len_0, k_len_0+k_len_1, ...]
    #
    #   如果存在前缀缓存，q_len < k_len（query 只包含未缓存的 token，
    #   key 需要计算完整上下文的 Attention），此时还需要 block_tables
    #   告诉 Attention 内核去哪些物理块读取已缓存的 K/V。
    #
    # ▸ slot_mapping
    #
    #   slot_mapping 告诉模型"本轮每个 token 的 KV 应该写到缓存的哪个位置"。
    #   slot = block_id × block_size + 块内偏移
    #
    # ──────────────────────────────────────────────────────────────────────
    def prepare_prefill(self, seqs: list[Sequence]):
        # 收集本轮需要送入模型的 token。
        input_ids = []
        # 收集每个 token 对应的位置索引。
        positions = []
        # 初始化 query 侧的累积序列长度数组。
        cu_seqlens_q = [0]
        # 初始化 key/value 侧的累积序列长度数组。
        cu_seqlens_k = [0]
        # 记录批内最大 query 长度。
        max_seqlen_q = 0
        # 记录批内最大 key/value 长度。
        max_seqlen_k = 0
        # 收集 token 在 KV Cache 中应写入的位置映射。
        slot_mapping = []
        # 默认 block_tables 为空，仅在 prefix cache 场景下需要。
        block_tables = None
        # 逐条处理本轮的每个序列。
        for seq in seqs:
            # 读取当前序列总长度。
            seqlen = len(seq)
            # 仅把尚未缓存的 token 作为本轮 prefill 输入。
            input_ids.extend(seq[seq.num_cached_tokens:])
            # 为这些 token 生成对应的位置索引。
            positions.extend(list(range(seq.num_cached_tokens, seqlen)))
            # query 长度等于本轮新进入模型的 token 数。
            seqlen_q = seqlen - seq.num_cached_tokens
            # key/value 长度等于完整上下文长度。
            seqlen_k = seqlen
            # 更新 query 累积长度数组。
            cu_seqlens_q.append(cu_seqlens_q[-1] + seqlen_q)
            # 更新 key/value 累积长度数组。
            cu_seqlens_k.append(cu_seqlens_k[-1] + seqlen_k)
            # 更新批内最大 query 长度。
            max_seqlen_q = max(seqlen_q, max_seqlen_q)
            # 更新批内最大 key/value 长度。
            max_seqlen_k = max(seqlen_k, max_seqlen_k)
            # 如果还没有 block_table，说明这是 warmup 阶段，不需要生成 slot mapping。
            if not seq.block_table:
                continue
            # 仅遍历尚未写入缓存的块范围。
            for i in range(seq.num_cached_blocks, seq.num_blocks):
                # 计算当前块在 KV Cache 中的起始偏移。
                start = seq.block_table[i] * self.block_size
                # 如果不是最后一个块，则整个块都需要写满。
                if i != seq.num_blocks - 1:
                    # 非末块的结束位置就是起始位置加块大小。
                    end = start + self.block_size
                # 如果是最后一个块，则只写入实际 token 数量。
                else:
                    # 末块结束位置由末块有效 token 数决定。
                    end = start + seq.last_block_num_tokens
                # 把当前块内每个 token 的实际缓存位置加入映射表。
                slot_mapping.extend(list(range(start, end)))
        # 如果 key/value 总长度大于 query 总长度，说明存在 prefix cache，需要提供 block_tables。
        if cu_seqlens_k[-1] > cu_seqlens_q[-1]:
            # 构造 prefix cache 场景下要用的 block_table 张量。
            block_tables = self.prepare_block_tables(seqs)
        # 将 input_ids 拷入 GPU。
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        # 将 positions 拷入 GPU。
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        # 将 cu_seqlens_q 拷入 GPU。
        cu_seqlens_q = torch.tensor(cu_seqlens_q, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        # 将 cu_seqlens_k 拷入 GPU。
        cu_seqlens_k = torch.tensor(cu_seqlens_k, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        # 将 slot_mapping 拷入 GPU。
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        # 把 prefill 所需上下文写入全局上下文对象，供 attention 层读取。
        set_context(True, cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k, slot_mapping, None, block_tables)
        # 返回模型前向需要的 input_ids 与 positions。
        return input_ids, positions

    # ──────────────────────────────────────────────────────────────────────
    # prepare_decode —— 为 decode 阶段准备等长 batch 输入
    # ──────────────────────────────────────────────────────────────────────
    #
    # ▸ Decode 的特点
    #
    #   每条序列只输入最后一个 token（自回归），所以 batch 是等长的。
    #   Attention 需要：
    #     - block_tables：去哪些块读历史 K/V
    #     - context_lens：每条序列当前上下文长度
    #     - slot_mapping：新 token 的 KV 应写到缓存的哪个槽位
    #
    # ──────────────────────────────────────────────────────────────────────
    def prepare_decode(self, seqs: list[Sequence]):
        # 收集每条序列当前最后一个 token。
        input_ids = []
        # 收集这些 token 的位置索引。
        positions = []
        # 收集这些 token 应写入的缓存位置。
        slot_mapping = []
        # 收集每条序列当前上下文长度。
        context_lens = []
        # 逐条处理本轮 decode 序列。
        for seq in seqs:
            # decode 时输入就是每条序列的最后一个 token。
            input_ids.append(seq.last_token)
            # 位置索引等于当前总长度减一。
            positions.append(len(seq) - 1)
            # 记录当前上下文长度，供 attention 内核计算。
            context_lens.append(len(seq))
            # 计算该 token 在 KV Cache 中的目标槽位。
            slot_mapping.append(seq.block_table[-1] * self.block_size + seq.last_block_num_tokens  - 1)
        # 将 input_ids 拷入 GPU。
        input_ids = torch.tensor(input_ids, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        # 将 positions 拷入 GPU。
        positions = torch.tensor(positions, dtype=torch.int64, pin_memory=True).cuda(non_blocking=True)
        # 将 slot_mapping 拷入 GPU。
        slot_mapping = torch.tensor(slot_mapping, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        # 将 context_lens 拷入 GPU。
        context_lens = torch.tensor(context_lens, dtype=torch.int32, pin_memory=True).cuda(non_blocking=True)
        # 构造 decode 所需 block_table。
        block_tables = self.prepare_block_tables(seqs)
        # 把 decode 所需上下文写入全局上下文对象，供 attention 层读取。
        set_context(False, slot_mapping=slot_mapping, context_lens=context_lens, block_tables=block_tables)
        # 返回模型前向需要的 input_ids 与 positions。
        return input_ids, positions

    # ──────────────────────────────────────────────────────────────────────
    # prepare_sample —— 收集采样温度
    # ──────────────────────────────────────────────────────────────────────
    def prepare_sample(self, seqs: list[Sequence]):
        # 用列表暂存每条序列的温度值。
        temperatures = []
        # 逐条读取序列上的温度配置。
        for seq in seqs:
            # 把当前序列温度加入列表。
            temperatures.append(seq.temperature)
        # 将温度列表转换成 GPU 张量。
        temperatures = torch.tensor(temperatures, dtype=torch.float32, pin_memory=True).cuda(non_blocking=True)
        # 返回采样器要用的温度张量。
        return temperatures

    # ──────────────────────────────────────────────────────────────────────
    # run_model —— 执行模型前向，必要时走 CUDA Graph 加速路径
    # ──────────────────────────────────────────────────────────────────────
    #
    # ▸ CUDA Graph 是什么？
    #
    #   每次 kernel launch 都有微秒级的 CPU 端开销。
    #   对 decode 来说，每步只处理 1 个 token，计算量很小，
    #   kernel launch 的开销就显得很大（甚至超过 GPU 计算时间）。
    #
    #   CUDA Graph 把一整轮前向的所有 kernel call 录制成一张"图"，
    #   之后只需一次 replay() 调用就能一次性重放所有 kernel，
    #   大幅减少 CPU→GPU 的调度开销。
    #
    # ▸ 什么时候用 CUDA Graph？
    #
    #   - Prefill：batch 形状每次都不同，不适合图，走 eager。
    #   - Decode + batch size > 512：太大了，图录制成本高，走 eager。
    #   - Decode + batch size <= 512 + 没有 enforce_eager：走图。
    #
    # ──────────────────────────────────────────────────────────────────────
    @torch.inference_mode()
    def run_model(self, input_ids: torch.Tensor, positions: torch.Tensor, is_prefill: bool):
        # prefill、大 batch 或强制 eager 场景直接走普通前向。
        if is_prefill or self.enforce_eager or input_ids.size(0) > 512:
            # 先执行模型，再把隐藏状态转换成 logits。
            return self.model.compute_logits(self.model(input_ids, positions))
        # 其余小 batch decode 场景尝试复用预捕获的 CUDA Graph。
        else:
            # 读取当前 batch size。
            bs = input_ids.size(0)
            # 取出刚刚由 prepare_decode 写入的上下文对象。
            context = get_context()
            # 找到一个能够覆盖当前 batch size 的最小 CUDA Graph。
            graph = self.graphs[next(x for x in self.graph_bs if x >= bs)]
            # 读取图执行时复用的输入输出缓冲区。
            graph_vars = self.graph_vars
            # 把当前 batch 的 input_ids 拷入图缓冲区。
            graph_vars["input_ids"][:bs] = input_ids
            # 把当前 batch 的 positions 拷入图缓冲区。
            graph_vars["positions"][:bs] = positions
            # 先把 slot_mapping 全部填成 -1，避免残留旧数据。
            graph_vars["slot_mapping"].fill_(-1)
            # 再写入本轮实际使用的 slot_mapping。
            graph_vars["slot_mapping"][:bs] = context.slot_mapping
            # 先清零 context_lens 缓冲区。
            graph_vars["context_lens"].zero_()
            # 写入当前 batch 的上下文长度。
            graph_vars["context_lens"][:bs] = context.context_lens
            # 把当前 block_tables 拷入图缓冲区前半部分。
            graph_vars["block_tables"][:bs, :context.block_tables.size(1)] = context.block_tables
            # 重放已经捕获好的 CUDA Graph。
            graph.replay()
            # 对图输出的隐藏状态计算 logits 并返回。
            return self.model.compute_logits(graph_vars["outputs"][:bs])

    # ──────────────────────────────────────────────────────────────────────
    # run —— 一次完整的"准备输入 → 前向 → 采样"流程
    # ──────────────────────────────────────────────────────────────────────
    #
    # ▸ 注意
    #
    #   只有 rank0 需要做采样（因为只有 rank0 拥有完整 logits）。
    #   其他 rank 只参与模型前向中的 tensor parallel 计算（allreduce），
    #   采样和 token 回写由 rank0 统一完成。
    #
    # ──────────────────────────────────────────────────────────────────────
    def run(self, seqs: list[Sequence], is_prefill: bool) -> list[int]:
        # 根据当前阶段选择 prefill 或 decode 的输入准备逻辑。
        input_ids, positions = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
        # 只有 rank0 需要准备温度并执行采样，其余 rank 只参与前向。
        temperatures = self.prepare_sample(seqs) if self.rank == 0 else None
        # 执行模型前向，得到当前 batch 的 logits。
        logits = self.run_model(input_ids, positions, is_prefill)
        # 只有 rank0 将 logits 转成 token id，其余 rank 返回 None。
        token_ids = self.sampler(logits, temperatures).tolist() if self.rank == 0 else None
        # 清理上下文对象，避免污染下一轮调用。
        reset_context()
        # 返回采样得到的新 token 列表。
        return token_ids

    # ──────────────────────────────────────────────────────────────────────
    # capture_cudagraph —— 预先捕获不同 batch size 的 decode CUDA Graph
    # ──────────────────────────────────────────────────────────────────────
    #
    # ▸ 为什么需要多张图？
    #
    #   CUDA Graph 的输入形状在录制时就固定了。
    #   但 decode 时的 batch size 会随着请求的加入和完成而变化。
    #   所以这里预先为一组常见 batch size（1, 2, 4, 8, 16, 32, ...）
    #   各录制一张图，运行时选最小的能覆盖当前 batch size 的图。
    #
    # ▸ graph_pool
    #
    #   多张图共享同一个图内存池（graph_pool），
    #   这样不同 batch size 的图可以复用中间张量的显存，减少峰值占用。
    #
    # ▸ graph_vars
    #
    #   录制图时用的输入/输出缓冲区会被保存下来。
    #   之后每次 replay 前，先把当前 batch 的数据拷进这些缓冲区，
    #   然后 replay() 就会用新数据重跑已录制的所有 kernel。
    #
    # ──────────────────────────────────────────────────────────────────────
    @torch.inference_mode()
    def capture_cudagraph(self):
        # 读取全局配置对象。
        config = self.config
        # 读取模型结构配置。
        hf_config = config.hf_config
        # CUDA Graph 仅覆盖不超过 512 的 batch size。
        max_bs = min(self.config.max_num_seqs, 512)
        # 根据最大上下文长度估算 block_table 的最大列数。
        max_num_blocks = (config.max_model_len + self.block_size - 1) // self.block_size
        # 创建图执行时复用的 input_ids 缓冲区。
        input_ids = torch.zeros(max_bs, dtype=torch.int64)
        # 创建图执行时复用的 positions 缓冲区。
        positions = torch.zeros(max_bs, dtype=torch.int64)
        # 创建图执行时复用的 slot_mapping 缓冲区。
        slot_mapping = torch.zeros(max_bs, dtype=torch.int32)
        # 创建图执行时复用的 context_lens 缓冲区。
        context_lens = torch.zeros(max_bs, dtype=torch.int32)
        # 创建图执行时复用的 block_tables 缓冲区。
        block_tables = torch.zeros(max_bs, max_num_blocks, dtype=torch.int32)
        # 创建图执行时复用的输出隐藏状态缓冲区。
        outputs = torch.zeros(max_bs, hf_config.hidden_size)
        # 预定义一组常见 batch size 档位，供 decode 复用。
        self.graph_bs = [1, 2, 4, 8] + list(range(16, max_bs + 1, 16))
        # 用字典保存每个 batch size 对应的 CUDA Graph。
        self.graphs = {}
        # 图内存池初始为空，后续首次捕获后复用。
        self.graph_pool = None

        # 从大到小遍历目标 batch size，逐个捕获图。
        for bs in reversed(self.graph_bs):
            # 为当前 batch size 创建新的 CUDA Graph 对象。
            graph = torch.cuda.CUDAGraph()
            # 先写入对应 batch 大小的 decode 上下文。
            set_context(False, slot_mapping=slot_mapping[:bs], context_lens=context_lens[:bs], block_tables=block_tables[:bs])
            # 先做一次普通前向预热，确保图捕获更稳定。
            outputs[:bs] = self.model(input_ids[:bs], positions[:bs])
            # 在指定图和共享内存池中捕获一次前向执行过程。
            with torch.cuda.graph(graph, self.graph_pool):
                # 把当前 batch 的前向过程录制进 CUDA Graph。
                outputs[:bs] = self.model(input_ids[:bs], positions[:bs])
            # 第一次捕获后保存图内存池，以便后续图复用同一池。
            if self.graph_pool is None:
                # 保存当前图的内存池句柄。
                self.graph_pool = graph.pool()
            # 记录当前 batch size 对应的图对象。
            self.graphs[bs] = graph
            # 同步 CUDA，确保图捕获完成。
            torch.cuda.synchronize()
            # 清理上下文，为下一轮捕获做准备。
            reset_context()

        # 保存图执行时复用的各类缓冲区，便于 run_model 动态填充输入。
        self.graph_vars = dict(
            # 保存 input_ids 缓冲区。
            input_ids=input_ids,
            # 保存 positions 缓冲区。
            positions=positions,
            # 保存 slot_mapping 缓冲区。
            slot_mapping=slot_mapping,
            # 保存 context_lens 缓冲区。
            context_lens=context_lens,
            # 保存 block_tables 缓冲区。
            block_tables=block_tables,
            # 保存输出隐藏状态缓冲区。
            outputs=outputs,
        )