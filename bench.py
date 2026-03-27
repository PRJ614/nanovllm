# 导入 os，用于展开本地模型目录路径。
import os
# 导入 time，用于统计压测耗时。
import time
# 导入随机数工具，用于构造随机长度的测试输入。
from random import randint, seed
# 导入 nano-vllm 的高层接口与采样参数类型。
from nanovllm import LLM, SamplingParams
# 下面这行保留为对照 vLLM 的可选写法。
# from vllm import LLM, SamplingParams


# 运行一个简单压测，测量 nano-vllm 的总生成吞吐。
def main():
    # 固定随机种子，保证压测输入可复现。
    seed(0)
    # 设置并发序列数。
    num_seqs = 256
    # 设置输入长度上限。n
    max_input_len = 1024
    # 设置输出长度上限。
    max_ouput_len = 1024

    # 指向本地模型目录。
    path = os.path.expanduser("~/huggingface/Qwen3-0.6B/")
    # 创建 LLM 实例，这里启用 CUDA Graph 路径进行性能测试。
    llm = LLM(path, enforce_eager=False, max_model_len=4096)

    # 随机生成一批 token id 形式的输入序列。
    prompt_token_ids = [[randint(0, 10000) for _ in range(randint(100, max_input_len))] for _ in range(num_seqs)]
    # 为每条序列随机生成采样参数，统一忽略 EOS 以尽量跑满 max_tokens。
    sampling_params = [SamplingParams(temperature=0.6, ignore_eos=True, max_tokens=randint(100, max_ouput_len)) for _ in range(num_seqs)]
    # 如果用官方 vLLM 做对照，可以改用它期望的输入格式。
    # prompt_token_ids = [dict(prompt_token_ids=p) for p in prompt_token_ids]

    # 先执行一次预热生成，避免首次运行的额外开销影响计时。
    llm.generate(["Benchmark: "], SamplingParams())
    # 记录压测开始时间。
    t = time.time()
    # 执行正式压测，关闭进度条避免干扰终端与统计。
    llm.generate(prompt_token_ids, sampling_params, use_tqdm=False)
    # 计算总耗时。
    t = (time.time() - t)
    # 统计总共计划生成的 token 数。
    total_tokens = sum(sp.max_tokens for sp in sampling_params)
    # 计算平均吞吐。
    throughput = total_tokens / t
    # 打印压测结果。
    print(f"Total: {total_tokens}tok, Time: {t:.2f}s, Throughput: {throughput:.2f}tok/s")


# 作为脚本直接运行时，执行主函数。
if __name__ == "__main__":
    main()