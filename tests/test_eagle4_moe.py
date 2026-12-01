# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

"""EAGLE-4 MoE draft MLPs against a per-token reference."""

import unittest

import torch
import torch.nn.functional as F
from transformers import LlamaConfig

from torchspec.models.draft.eagle4_moe import (
    LATENT_MOE,
    Eagle4MoE,
    split_latent_experts,
    stack_latent_experts,
)

_MOE = dict(
    hidden_size=32,
    initializer_range=0.5,
    enable_moe=True,
    n_routed_experts=8,
    num_experts_per_tok=2,
    moe_intermediate_size=16,
    n_shared_experts=1,
    n_group=4,
    topk_group=2,
    routed_scaling_factor=2.5,
    hidden_act="silu",
)
_LATENT = {
    **_MOE,
    "moe_architecture": LATENT_MOE,
    "hidden_act": "relu2",
    "moe_latent_size": 24,
    "moe_shared_expert_intermediate_size": 40,
}


# 8 个专家分 4 组，每 token 选 2 个专家。人为把专家参数随机化，避免默认零 down 投影令路由分支输出和梯度退化。
def _moe(**overrides):
    torch.manual_seed(0)
    moe = Eagle4MoE(LlamaConfig(**{**_MOE, **overrides}))
    with torch.no_grad():
        for p in moe.experts.values():
            p.normal_()
        moe.gate.e_score_correction_bias.normal_(std=0.3)
    return moe


# 逐 token/专家显式矩阵乘法做基准。先用含偏置的 top-2 分数和选组，再在保留组内选专家。
# 混合系数用原 sigmoid 分数归一化并乘 2.5；偏置只决定选择，两种架构都另外加共享专家。
def _reference(moe, x):
    up, down = (moe.experts[name] for name in moe.expert_names)
    out = []
    for t in x:
        scores = (moe.gate.weight @ t).sigmoid()
        biased = (scores + moe.gate.e_score_correction_bias).view(moe.n_group, -1)
        groups = biased.topk(2).values.sum(-1).topk(moe.topk_group).indices
        allowed = torch.full_like(biased, float("-inf"))
        allowed[groups] = biased[groups]
        idx = allowed.flatten().topk(moe.top_k).indices
        weights = scores[idx] / scores[idx].sum() * moe.routed_scaling_factor
        # SwiGLU 在 H=32 直接计算 gate×value；latent 模式先映到 24 维，以 ReLU² 激活再投回 H。
        h = moe.fc1_latent_proj(t) if moe.latent else t
        y = 0
        for e, w in zip(idx, weights):
            inner = up[e] @ h
            if moe.latent:
                inner = F.relu(inner) ** 2
            else:
                gate, value = inner.chunk(2)
                inner = F.silu(gate) * value
            y = y + w * (down[e] @ inner)
        y = moe.fc2_latent_proj(y) if moe.latent else y
        out.append(y + moe.shared_experts(t))
    return torch.stack(out)


class TestEagle4MoE(unittest.TestCase):
    # 将 [3,5,32] 拉成 15 个 token 跑逐行基准，对照真实 grouped_mm 路径，最后恢复原布局比较。
    def test_matches_reference(self):
        for config in (_MOE, _LATENT):
            with self.subTest(architecture=config.get("moe_architecture", "sparse_swiglu")):
                moe = _moe(**config)
                x = torch.randn(3, 5, 32)
                torch.testing.assert_close(
                    moe(x), _reference(moe, x.view(-1, 32)).view_as(x), rtol=1e-4, atol=1e-4
                )

    # 两条实现用同一组非均匀 [3,5,32] 上游梯度，分别清梯度再反传。
    # 逐一核对输入与参数梯度非零且接近；FP32 加和顺序不同，容差放宽至 1e-3。
    def test_gradients_match_reference(self):
        for config in (_MOE, _LATENT):
            with self.subTest(architecture=config.get("moe_architecture", "sparse_swiglu")):
                moe = _moe(**config)
                x = torch.randn(3, 5, 32, requires_grad=True)
                upstream = torch.randn(3, 5, 32)
                grads = []
                for forward in (moe, lambda x: _reference(moe, x.view(-1, 32)).view_as(x)):
                    moe.zero_grad()
                    x.grad = None
                    (forward(x) * upstream).sum().backward()
                    grads.append(
                        {"input": x.grad, **{n: p.grad for n, p in moe.named_parameters()}}
                    )
                for name, grad in grads[0].items():
                    self.assertGreater(grad.abs().sum().item(), 0, name)
                    # ReLU^2 gradients are large; fp32 sums them in a different order.
                    torch.testing.assert_close(grad, grads[1][name], rtol=1e-3, atol=1e-3)

    # SwiGLU 以 [E,2I,H]、[E,H,I] 打包。latent 发布时沿 E 解包，up/down 形状是 [I,L]=[16,24] 和 [L,I]。
    # 主要契约是逐专家键导出后可精确合回原状态字典，这里未启动 SGLang。
    def test_serving_layout(self):
        swiglu, latent = _moe(), _moe(**_LATENT)
        self.assertEqual(swiglu.experts["w13_weight"].shape, (8, 32, 32))
        self.assertEqual(swiglu.experts["w2_weight"].shape, (8, 32, 16))
        state = {f"layers.0.mlp.{k}": v for k, v in latent.state_dict().items()}
        served = split_latent_experts(state)
        self.assertEqual(served["layers.0.mlp.experts.7.up_proj.weight"].shape, (16, 24))
        self.assertEqual(served["layers.0.mlp.experts.0.down_proj.weight"].shape, (24, 16))
        self.assertNotIn("layers.0.mlp.experts.up_proj", served)
        restored = stack_latent_experts(served)
        self.assertEqual(restored.keys(), state.keys())
        for key, value in state.items():
            self.assertTrue(torch.equal(restored[key], value), key)

    # BF16 模型的校正偏置仍必须为 FP32；64 token×top-2 给训练累计 128 次选择，eval 不计数。
    # 更新步进符号应等于 sign(平均负载−专家负载)，随后清空计数；单进程不检验跨 rank 汇总或长期均衡。
    def test_bias_steps_towards_balanced_load(self):
        moe = _moe(n_group=1, topk_group=1).to(torch.bfloat16)
        self.assertEqual(moe.gate.e_score_correction_bias.dtype, torch.float32)
        bias = moe.gate.e_score_correction_bias.clone()
        x = torch.randn(64, 32, dtype=torch.bfloat16)
        moe.eval()(x)
        self.assertEqual(int(moe.gate.load.sum()), 0)
        moe.train()(x)
        load = moe.gate.load.clone()
        self.assertEqual(int(load.sum()), 64 * 2)
        moe.gate.update_bias()
        step = moe.gate.e_score_correction_bias - bias
        self.assertTrue(torch.equal(step.sign(), (load.float().mean() - load).sign()))
        self.assertEqual(int(moe.gate.load.sum()), 0)


if __name__ == "__main__":
    unittest.main()
