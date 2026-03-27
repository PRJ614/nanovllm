# 导入 os，用于展开本地模型目录路径。
import os
# 导入 nano-vllm 的高层接口与采样参数类型。
from nanovllm import LLM, SamplingParams
# 导入 Hugging Face tokenizer，用于把普通文本包装成聊天模板。
from transformers import AutoTokenizer


# 运行一个最小可用示例，展示如何使用 nano-vllm 做文本生成。
def main():
    # 指向本地 Qwen3 模型目录。
    path = os.path.expanduser("/workspace/panrj1/huggingface/Qwen3-0.6B/")
    # 加载与模型配套的 tokenizer。
    tokenizer = AutoTokenizer.from_pretrained(path)
    # 创建 LLM 实例；这里使用 eager 模式和单卡，便于示例运行。eager会禁用cuda加速
    llm = LLM(path, enforce_eager=False, tensor_parallel_size=1)

    # 设置采样参数。
    sampling_params = SamplingParams(temperature=0.6, max_tokens=256)
    # 准备几条演示用 prompt。
    prompts = [
        "introduce yourself",
        "list all prime numbers within 100",
        "what is the capital of France?",
    ]
    # 将普通 prompt 包装成聊天模板，以符合 Qwen3 的对话输入格式。
    prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        for prompt in prompts
    ]
    # 调用 nano-vllm 执行批量生成。
    outputs = llm.generate(prompts, sampling_params)

    # 逐条打印输入与生成结果。
    for prompt, output in zip(prompts, outputs):
        print("\n")
        print(f"Prompt: {prompt!r}")
        print(f"Completion: {output['text']!r}")


# 作为脚本直接运行时，执行主函数。
if __name__ == "__main__":
    main()
