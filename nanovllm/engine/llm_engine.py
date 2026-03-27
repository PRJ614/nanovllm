# 导入 atexit，用于在 Python 进程退出时自动执行清理逻辑，保证推理引擎能优雅释放资源。
import atexit
# 导入 fields，用于读取 Config 数据类字段，过滤用户传入的初始化参数。
from dataclasses import fields
# 导入高精度计时器，用于统计 prefill / decode 吞吐，便于观察推理性能。
from time import perf_counter
# 导入 tqdm 进度条组件，用于在批量生成时实时展示完成进度和速度。
from tqdm.auto import tqdm
# 导入 Hugging Face 的自动分词器，用于把文本 prompt 编码成 token，并把输出 token 解码回文本。
from transformers import AutoTokenizer
# 导入 PyTorch 的多进程模块，用于拉起 tensor parallel 所需的多个工作进程。
import torch.multiprocessing as mp

# 导入全局配置对象，它统一描述模型路径、并行度、KV Cache 等运行参数。
from nanovllm.config import Config
# 导入采样参数类型，用于控制温度、最大生成长度、是否忽略 EOS 等采样行为。
from nanovllm.sampling_params import SamplingParams
# 导入 Sequence，请求在引擎内部会被封装为序列对象，记录 prompt、输出和状态。
from nanovllm.engine.sequence import Sequence
# 导入调度器，负责在 prefill / decode 阶段安排哪些序列进入本轮推理。
from nanovllm.engine.scheduler import Scheduler
# 导入模型执行器，负责真正调用模型前向、采样和多卡通信。
from nanovllm.engine.model_runner import ModelRunner


# 定义高层 LLMEngine，它是 nano-vllm 对外的核心入口，负责衔接配置、调度、执行与结果整理。
class LLMEngine:
    """nano-vllm 的高层推理引擎入口。

    初始化时会依次完成五件关键事情：
    1. 过滤并整理用户传入参数，构建统一的 `Config`；
    2. 按 tensor parallel 配置拉起非 rank0 的 worker 进程，并建立同步事件；
    3. 在主进程创建 rank0 对应的 `ModelRunner`，作为真正的执行控制入口；
    4. 加载 tokenizer，并把 EOS 信息回填到配置中；
    5. 初始化调度器并注册退出清理逻辑，补齐推理生命周期管理。
    """

    # 初始化引擎：解析配置、启动并行 worker、创建主执行器、分词器和调度器。
    def __init__(self, model, **kwargs):
        """构建一个可直接接收请求并执行生成的推理引擎实例。"""
        # 取出 Config 的全部合法字段名，后面只接受这些字段作为配置项。
        config_fields = {field.name for field in fields(Config)}
        # 过滤 kwargs，避免无关参数传入 Config 造成初始化失败。
        config_kwargs = {k: v for k, v in kwargs.items() if k in config_fields}
        # 构建运行时配置对象，这是整个 nano-vllm 引擎的配置源头。
        config = Config(model, **config_kwargs)
        # 保存拉起的子进程对象，便于退出时统一 join，确保 tensor parallel worker 正常回收。
        self.ps = []
        # 保存与子进程通信用的事件对象；主进程中的 rank0 会在每轮推理前后触发这些事件，
        # 让其他 rank 在正确的时间点一起前向、一起等待，从而把多卡计算步调对齐。
        self.events = []
        # 显式使用 spawn 启动方式，而不是默认的 fork。
        # 原理上，spawn 会让每个子进程从一个“干净”的 Python 解释器重新启动，
        # 更适合 CUDA 场景：可以避免父进程里已经初始化过的 CUDA 上下文被不安全地复制到子进程。
        ctx = mp.get_context("spawn")
        # 为除 rank0 外的每个 tensor parallel rank 创建一个独立进程。
        # 这里有意跳过 0，因为 rank0 留在主进程中，负责统一收发请求、调度 worker、汇总结果。
        for i in range(1, config.tensor_parallel_size):
            # 为当前 worker 创建一个事件对象。
            # 可以把它理解成“发车信号灯”：rank0 需要其他 rank 开始工作时就 set，
            # 需要它们继续等待时就不触发，从而保证多卡在同一轮算子上同步推进。
            event = ctx.Event()
            # 创建子进程，并让子进程一启动就构造对应 rank 的 ModelRunner。
            # 这样每个 rank 都会各自加载模型分片、占用自己的设备资源，并进入等待任务的循环。
            process = ctx.Process(target=ModelRunner, args=(config, i, event))
            # 真正启动子进程；执行后，这个 rank 会开始做自己的初始化，随后阻塞等待 rank0 派发工作。
            process.start()
            # 保存进程句柄，后面 exit() 时需要逐个 join，确保没有后台 worker 残留。
            self.ps.append(process)
            # 保存事件对象，稍后统一传给 rank0 的 ModelRunner；
            # rank0 会通过这组事件控制所有非 rank0 worker 的执行节奏。
            self.events.append(event)
        # 在主进程中创建 rank0 的执行器。
        # 原理上，rank0 既参与张量并行计算，又扮演“控制面”角色：
        # 它会接收 scheduler 派发的 batch，唤醒其他 rank，并在本地汇总前向与采样结果。
        self.model_runner = ModelRunner(config, 0, self.events)
        # 加载与模型匹配的 tokenizer，负责把文本转成 token id，也负责把生成结果再解码回文本。
        self.tokenizer = AutoTokenizer.from_pretrained(config.model, use_fast=True)
        # 将 tokenizer 的 EOS token 写回配置，供调度器判断序列何时结束。
        config.eos = self.tokenizer.eos_token_id
        # 初始化调度器，后续所有请求都会在这里做批处理、抢占和完成判定。
        self.scheduler = Scheduler(config)
        # 注册退出钩子，防止用户忘记手动关闭引擎时留下僵尸进程或共享资源。
        atexit.register(self.exit)

    # 关闭引擎并回收底层执行资源，属于整个推理生命周期的收尾步骤。
    def exit(self):
        # 通知 rank0 以及其他 worker 退出内部循环并释放底层模型相关资源。
        self.model_runner.call("exit")
        # 删除主执行器引用，帮助 Python 和底层 CUDA 资源尽快进入回收流程。
        del self.model_runner
        # 遍历所有子进程，确保每个 tensor parallel worker 都已停止。
        for p in self.ps:
            # 阻塞等待子进程结束，避免主进程提前退出导致后台进程悬挂。
            p.join()

    # 向引擎提交单个请求，把用户输入转换成内部可调度的序列。
    def add_request(self, prompt: str | list[int], sampling_params: SamplingParams):
        # 如果输入还是原始文本，则先做分词编码。
        if isinstance(prompt, str):
            # 将文本 prompt 转成 token id 列表，这是模型真正消费的输入格式。
            prompt = self.tokenizer.encode(prompt)
        # 用 prompt 和采样参数构造 Sequence，作为调度与状态跟踪的基本单位。
        seq = Sequence(prompt, sampling_params)
        # 把新序列放入等待队列，等待 scheduler 在后续 step 中批量调度执行。
        self.scheduler.add(seq)

    # 执行一次调度-推理-回写循环，是 nano-vllm 推理主循环的最小执行单元。
    def step(self):
        # 从调度器取出本轮要跑的序列，并标记当前是 prefill 还是 decode 阶段。
        seqs, is_prefill = self.scheduler.schedule()
        # 把本轮批次交给模型执行器，得到每条序列新生成的 token。
        token_ids = self.model_runner.call("run", seqs, is_prefill)
        # 将新 token 回写到序列中，并更新完成状态、KV Cache 分配等调度元数据。
        self.scheduler.postprocess(seqs, token_ids)
        # 收集本轮刚刚完成的序列输出，供上层返回给用户。
        outputs = [(seq.seq_id, seq.completion_token_ids) for seq in seqs if seq.is_finished]
        # 统计本轮吞吐：prefill 记总 token 数，decode 用负值编码为“每序列一 token”。
        num_tokens = sum(len(seq) for seq in seqs) if is_prefill else -len(seqs)
        # 返回完成结果和吞吐统计，供 generate 循环做聚合与进度显示。
        return outputs, num_tokens

    # 查询当前是否所有请求都已处理完成，用于驱动 generate 主循环退出。
    def is_finished(self):
        # 实际完成判定委托给调度器，它最清楚 waiting / running 队列是否为空。
        return self.scheduler.is_finished()

    # 对外提供批量生成接口，把多条请求串成完整的推理生命周期。
    def generate(
        # self 表示当前引擎实例，贯穿配置、调度、执行和输出整理全流程。
        self,
        # 接收多条输入，既支持原始文本，也支持已经分词好的 token id 序列。
        prompts: list[str] | list[list[int]],
        # 接收一组或单个采样参数，支持所有请求共享或逐请求定制。
        sampling_params: SamplingParams | list[SamplingParams],
        # 是否显示进度条，主要影响交互体验，不改变推理逻辑本身。
        use_tqdm: bool = True,
    ) -> list[str]:
        # 如果启用进度条，就创建一个批量生成过程的可视化统计器。
        if use_tqdm:
            # 进度条总数等于请求条数，并自适应终端宽度显示。
            pbar = tqdm(total=len(prompts), desc="Generating", dynamic_ncols=True)
        # 如果只传入一个采样配置，则将其广播到全部请求。
        if not isinstance(sampling_params, list):
            # 把单个 SamplingParams 扩展成与 prompts 等长的列表，便于后续 zip。
            sampling_params = [sampling_params] * len(prompts)
        # 遍历每条 prompt 及其对应采样参数，逐条注入调度器。
        for prompt, sp in zip(prompts, sampling_params):
            # 将请求封装成 Sequence 并放入等待队列，为后续批处理做准备。
            self.add_request(prompt, sp)
        # 用字典暂存完成结果，键为 seq_id，保证最后可按请求顺序重排。
        outputs = {}
        # 初始化两类吞吐指标，分别对应上下文填充阶段和逐 token 解码阶段。
        prefill_throughput = decode_throughput = 0.
        # 只要还有请求未完成，就持续推进调度与执行循环。
        while not self.is_finished():
            # 记录本轮 step 开始时间，用于计算当前轮次的即时吞吐。
            t = perf_counter()
            # 执行一轮 step，拿到本轮完成的输出以及吞吐统计值。
            output, num_tokens = self.step()
            # 只有开启进度条时，才更新速度指标和界面展示。
            if use_tqdm:
                # 正数表示当前轮是 prefill，吞吐按总 token 数计算。
                if num_tokens > 0:
                    # 用 token 数除以耗时，得到 prefill tok/s。
                    prefill_throughput = num_tokens / (perf_counter() - t)
                # 非正数表示当前轮是 decode，绝对值代表本轮生成的 token 数。
                else:
                    # 取负号还原 token 数，计算 decode tok/s。
                    decode_throughput = -num_tokens / (perf_counter() - t)
                # 将即时 prefill / decode 吞吐写到进度条后缀，便于观察引擎当前工作状态。
                pbar.set_postfix({
                    # 显示 prefill 阶段的即时吞吐，反映批量上下文编码速度。
                    "Prefill": f"{int(prefill_throughput)}tok/s",
                    # 显示 decode 阶段的即时吞吐，反映逐 token 生成速度。
                    "Decode": f"{int(decode_throughput)}tok/s",
                })
            # 遍历本轮刚结束的请求，把结果写入总输出映射。
            for seq_id, token_ids in output:
                # 以序列 id 为键存储完整生成 token，避免异步完成导致顺序错乱。
                outputs[seq_id] = token_ids
                # 如果启用了进度条，则每完成一个请求就推进一次总进度。
                if use_tqdm:
                    # 将进度条加一，表示有一条请求已经完整生成结束。
                    pbar.update(1)
        # 按 seq_id 排序重建结果列表，恢复与输入请求一致的顺序。
        outputs = [outputs[seq_id] for seq_id in sorted(outputs.keys())]
        # 把 token 输出同时整理成可读文本与原始 token id，形成最终返回结构。
        outputs = [{"text": self.tokenizer.decode(token_ids), "token_ids": token_ids} for token_ids in outputs]
        # 如果使用了进度条，则在结束时主动关闭，避免终端残留刷新状态。
        if use_tqdm:
            # 关闭 tqdm，完成这次批量生成的界面收尾。
            pbar.close()
        # 将全部请求的生成结果返回给上层 API / 用户调用方。
        return outputs
