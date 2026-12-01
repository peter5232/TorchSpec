# Copyright (c) 2026 LightSeek Foundation

from types import SimpleNamespace

import torch
import torch.nn as nn

from torchspec.models.target_hidden import capture_final_norm_boundary


# 两层真实线性残差块，每层保持 [B,S,4]；前后两份隐藏状态形状相同，必须用数值区分。
class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(4, 4)

    def forward(self, hidden):
        return hidden + self.linear(hidden)


# 复刻捕获接口需要的 layers、norm 和 last_hidden_state，RMSNorm 用 PyTorch 真模块，返回容器代替 HF 输出。
class _Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(_Block() for _ in range(2))
        self.norm = nn.RMSNorm(4)

    def forward(self, hidden):
        for layer in self.layers:
            hidden = layer(hidden)
        return SimpleNamespace(last_hidden_state=self.norm(hidden))


# 输入 [1,3,4] 经过两层得到 pre-norm；再做一次 RMSNorm 得到 post-norm。两者都与同一模型重放逐元素精确比较。
# 这个 CPU 测试覆盖 hook 捕获的正常路径，未调用 Hugging Face 或推理引擎。
def test_capture_returns_both_sides_of_the_final_norm():
    decoder = _Decoder()
    inputs = torch.randn(1, 3, 4)

    boundary = capture_final_norm_boundary(decoder, hidden=inputs)

    with torch.no_grad():
        pre_norm = decoder.layers[1](decoder.layers[0](inputs))
    torch.testing.assert_close(boundary.pre_norm, pre_norm, rtol=0, atol=0)
    torch.testing.assert_close(boundary.post_norm, decoder.norm(pre_norm), rtol=0, atol=0)
