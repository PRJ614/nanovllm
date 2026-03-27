# 导入 os，用于拼接模型文件路径。
import os
# 导入 glob，用于扫描目录下的 safetensors 权重文件。
from glob import glob
# 导入 torch，用于权重张量类型标注。
import torch
# 导入 nn，用于参数类型标注与模型遍历。
from torch import nn
# 导入 safetensors 读取接口，用于安全地加载模型权重。
from safetensors import safe_open


# ──────────────────────────────────────────────────────────────────────────
# 权重加载器
# ──────────────────────────────────────────────────────────────────────────
#
# ▸ 加载流程
#
#   1. 扫描模型目录下所有 .safetensors 文件
#   2. 对每个权重名，先检查是否属于"打包模块"（packed_modules_mapping）
#      - 如果是（如 q_proj → qkv_proj），则把权重名映射到内部合并参数名，
#        并调用参数上的 weight_loader(param, tensor, shard_id)
#        按分片方式加载到正确位置
#      - 如果不是，则直接按参数名加载
#   3. weight_loader 是参数上的自定义钩子：
#      - ColumnParallelLinear 按 rank 取输出分片
#      - RowParallelLinear 按 rank 取输入分片
#      - QKVParallelLinear 按 q/k/v 和 rank 联合定位
#      - 普通参数用 default_weight_loader 直接拷贝
#
# ▸ packed_modules_mapping 的作用
#
#   Hugging Face 的权重文件中，q_proj / k_proj / v_proj 是三个独立参数。
#   但 nano-vllm 把它们合并成了一个 QKVParallelLinear（qkv_proj）。
#   mapping 告诉 loader：遇到 "q_proj" 就去找 "qkv_proj"，shard_id="q"。
#   同理 gate_proj / up_proj → gate_up_proj。
#
# ──────────────────────────────────────────────────────────────────────────


# 默认权重加载器，直接把完整权重拷贝到参数中。
def default_weight_loader(param: nn.Parameter, loaded_weight: torch.Tensor):
    param.data.copy_(loaded_weight)


# 从 safetensors 文件中加载模型权重，并兼容并行分片与打包模块。
def load_model(model: nn.Module, path: str):
    # 读取模型上定义的打包模块映射表，供合并权重名解析使用。
    packed_modules_mapping = getattr(model, "packed_modules_mapping", {})
    # 遍历模型目录下所有 safetensors 文件。
    for file in glob(os.path.join(path, "*.safetensors")):
        # 以 PyTorch 张量格式在 CPU 上打开权重文件。
        with safe_open(file, "pt", "cpu") as f:
            # 逐个遍历文件中的权重名。
            for weight_name in f.keys():
                # 先检查该权重是否属于打包模块中的一部分。
                for k in packed_modules_mapping:
                    if k in weight_name:
                        # 取出内部模块名与分片标识。
                        v, shard_id = packed_modules_mapping[k]
                        # 把外部权重名映射到模型内部参数名。
                        param_name = weight_name.replace(k, v)
                        # 根据内部参数名取到目标参数。
                        param = model.get_parameter(param_name)
                        # 读取参数上的自定义加载器。
                        weight_loader = getattr(param, "weight_loader")
                        # 将当前权重张量按指定分片方式加载进去。
                        weight_loader(param, f.get_tensor(weight_name), shard_id)
                        break
                # 如果不属于打包权重，则按普通参数方式加载。
                else:
                    param = model.get_parameter(weight_name)
                    weight_loader = getattr(param, "weight_loader", default_weight_loader)
                    weight_loader(param, f.get_tensor(weight_name))