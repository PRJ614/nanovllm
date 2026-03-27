from transformers import AutoModelForCausalLM, AutoTokenizer

# 替换为你的模型实际路径
model_path = "~/huggingface/Qwen3-0.6B/"
# 禁用GPU（先测试CPU加载，排除CUDA问题）
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    device_map="cpu",  # 强制CPU加载
    trust_remote_code=True  # Qwen模型需要此参数
)
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
print("模型加载成功！")