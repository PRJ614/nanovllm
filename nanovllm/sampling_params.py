# 导入 dataclass，用于定义轻量级采样参数配置对象。
from dataclasses import dataclass


# 定义采样参数，控制模型生成阶段的随机性、长度与停止条件。
@dataclass
class SamplingParams:
    # 温度参数，用于缩放 logits；值越大越随机，值越小越保守。
    temperature: float = 1.0
    # 最多生成多少个新 token，用于限制 completion 长度。
    max_tokens: int = 64
    # 是否忽略 EOS；为 True 时即使命中结束符也会继续生成直到达到 max_tokens。
    ignore_eos: bool = False

    # 在参数初始化完成后做基础合法性检查。
    def __post_init__(self):
        # 当前实现不允许 temperature 过小到退化成严格 greedy sampling。
        assert self.temperature > 1e-10, "greedy sampling is not permitted"
