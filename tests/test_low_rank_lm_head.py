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

"""Factorized draft lm_head (``lm_head_rank``)."""

import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import save_file

from torchspec.models.draft.auto import AutoDraftModelConfig, AutoEagle3DraftModel
from torchspec.models.draft.base import LowRankHead, build_lm_head
from torchspec.models.ops.loss import _project

H, V, DIVISOR = 64, 128, 8
RANK = H // DIVISOR

_EAGLE3 = {
    "architectures": ["LlamaForCausalLMEagle3"],
    "model_type": "llama",
    "hidden_size": H,
    "intermediate_size": 128,
    "num_hidden_layers": 1,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "vocab_size": V,
    "max_position_embeddings": 256,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
    "pad_token_id": 0,
    "tie_word_embeddings": False,
}


# H=64、V=128 的真实单层 EAGLE3，比较时只改 head 配置，避免骨干参数差异。
def _build(**overrides):
    torch.manual_seed(0)
    config = AutoDraftModelConfig.from_dict({**_EAGLE3, **overrides})
    return AutoEagle3DraftModel.from_config(config, torch_dtype=torch.float32)


# 为教师头拒绝加载测试创建隔离目录，并注册 unittest 清理；只存本地合成权重，不访问 Hub。
def _tmpdir(test: unittest.TestCase) -> Path:
    directory = tempfile.TemporaryDirectory()
    test.addCleanup(directory.cleanup)
    return Path(directory.name)


# divisor=8 得 rank=8；down [8,64]、up [128,8] 共 1536 个参数，比稠密头少 6656 个。
class TestLowRankHead(unittest.TestCase):
    # H=64、V=128、divisor=8 应产生秩8的两段参数；检查尺寸和总数，只验证构造几何，数值等价由下一测试覆盖。
    def test_shapes_and_parameter_count(self):
        head = LowRankHead(H, V, DIVISOR)

        self.assertEqual(tuple(head.down.weight.shape), (RANK, H))
        self.assertEqual(tuple(head.up.weight.shape), (V, RANK))
        self.assertEqual(sum(p.numel() for p in head.parameters()), RANK * (H + V))

    # 用 [5,64] 输入比较两段投影与显式计算 up@down 后的一次线性，两条路径均输出 [5,128]。
    def test_forward_matches_the_materialized_product(self):
        head = LowRankHead(H, V, DIVISOR)
        hidden = torch.randn(5, H)

        dense = head.up.weight @ head.down.weight
        torch.testing.assert_close(head(hidden), F.linear(hidden, dense), atol=1e-5, rtol=1e-5)

    # 直接构造因子头时 divisor 必须 ≥2；超过 H 又会使整数除法的 rank 降成 0。
    def test_divisor_must_shrink_the_head(self):
        for bad in (0, 1, -1):
            with self.assertRaisesRegex(ValueError, "at least 2"):
                LowRankHead(H, V, bad)

    # 传 divisor=65 使整数秩变零；要求 LowRankHead 立即拒绝，不能创建零宽投影后延迟报错。
    def test_divisor_larger_than_hidden_size_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "leaves no rank"):
            LowRankHead(H, V, H + 1)

    # 使用不同于共享常量的 divisor=4，确认 rank 真正由 H//divisor 推导，而不是固定为测试默认8。
    def test_rank_is_hidden_size_over_divisor(self):
        self.assertEqual(LowRankHead(H, V, 4).rank, H // 4)

    # 保存两个有明确应用顺序的权重键，供加载方区别 down/up。
    def test_state_dict_uses_the_down_up_convention(self):
        keys = set(LowRankHead(H, V, DIVISOR).state_dict())

        self.assertEqual(keys, {"down.weight", "up.weight"})


# 未配置除数时走 dense，配置除数时走因子头；低秩组合要求完整输出词表，32 对 128 显式拒绝。
class TestBuildLmHead(unittest.TestCase):
    # 未设置 rank 字段且词表尺寸相同，调用生产 build_lm_head；断言默认结构仍是稠密 Linear。
    def test_no_rank_gives_a_dense_linear(self):
        config = AutoDraftModelConfig.from_dict(dict(_EAGLE3))

        head = build_lm_head(config, H, V, V)

        self.assertIsInstance(head, nn.Linear)

    # 在同一配置仅增加 divisor=8；检查工厂把显式选项路由到 LowRankHead，不在这里比较前向数值。
    def test_rank_gives_a_factorized_head(self):
        config = AutoDraftModelConfig.from_dict({**_EAGLE3, "lm_head_rank_divisor": DIVISOR})

        head = build_lm_head(config, H, V, V)

        self.assertIsInstance(head, LowRankHead)

    # 输出32行、教师128词且配置低秩，要求工厂拒绝未经定义的低秩+裁剪组合。
    def test_pruned_vocabulary_is_rejected(self):
        config = AutoDraftModelConfig.from_dict({**_EAGLE3, "lm_head_rank_divisor": DIVISOR})

        with self.assertRaisesRegex(ValueError, "pruned draft vocabulary"):
            build_lm_head(config, H, 32, V)


# loss 接口直接接权重。稠密情况做一次 F.linear；低秩中间结果 [5,8]，最终 logits 仍是 [5,128]。
class TestProject(unittest.TestCase):
    """The loss path takes the two factors rather than a materialized head."""

    # [5,64] hidden 与 [128,64] 权重、up=None 进入生产损失 helper；与一次 F.linear 比较守住稠密分支。
    def test_dense_path_is_a_single_projection(self):
        hidden, weight = torch.randn(5, H), torch.randn(V, H)

        torch.testing.assert_close(_project(hidden, weight, None), F.linear(hidden, weight))

    # 给独立随机 down/up，参考显式 up@down；比较 [5,128] logits，防止把两段顺序或转置方向写反。
    def test_factorized_path_matches_the_dense_equivalent(self):
        hidden = torch.randn(5, H)
        down, up = torch.randn(RANK, H), torch.randn(V, RANK)

        torch.testing.assert_close(
            _project(hidden, down, up), F.linear(hidden, up @ down), atol=1e-5, rtol=1e-5
        )


# 检查 loss 能拿到可选 up 因子、冻结覆盖两段、全模型可训练参数之差等于两种 head 的参数差。
class TestModelIntegration(unittest.TestCase):
    # 真实 Auto 草稿启用低秩后读取两个 getter；断言交给 fused loss 的第一段为 [8,64]、第二段为 [128,8]。
    def test_draft_exposes_both_factors_to_the_loss(self):
        model = _build(lm_head_rank_divisor=DIVISOR)

        _, projection, _ = model.get_lm_head_params()
        up = model.get_lm_head_up_weight()

        self.assertTrue(model.is_lm_head_factorized)
        self.assertEqual(tuple(projection.shape), (RANK, H))
        self.assertEqual(tuple(up.shape), (V, RANK))

    # 同一草稿不配 divisor，检查第二段 getter 返回 None，防止 loss 将普通 head 再投影一次。
    def test_dense_draft_reports_no_second_factor(self):
        model = _build()

        self.assertFalse(model.is_lm_head_factorized)
        self.assertIsNone(model.get_lm_head_up_weight())

    # freeze_lm_head 后两段权重都不可训练，而 Q 投影仍可训练；验证冻结范围没有漏掉 up 或误覆盖骨干。
    def test_freeze_covers_both_factors(self):
        model = _build(lm_head_rank_divisor=DIVISOR)

        model.freeze_lm_head()

        self.assertFalse(model.lm_head.down.weight.requires_grad)
        self.assertFalse(model.lm_head.up.weight.requires_grad)
        self.assertTrue(model.midlayer.self_attn.q_proj.weight.requires_grad)

    # 两个真实草稿只改 head 配置，参数差应为 V*H-R*(H+V)；排除模型集成时暗中保留了额外稠密头。
    def test_factorized_head_shrinks_the_trainable_set(self):
        dense = sum(p.numel() for p in _build().parameters() if p.requires_grad)
        low_rank = sum(
            p.numel() for p in _build(lm_head_rank_divisor=DIVISOR).parameters() if p.requires_grad
        )

        self.assertEqual(dense - low_rank, V * H - RANK * (H + V))


class TestSeeding(unittest.TestCase):
    # 临时目标只存稠密 [V,H]，当前加载入口不会做矩阵分解，必须拒绝直接初始化因子头。
    def test_seeding_a_factorized_head_from_the_target_is_refused(self):
        directory = _tmpdir(self) / "target"
        directory.mkdir(parents=True, exist_ok=True)
        save_file({"lm_head.weight": torch.randn(V, H)}, str(directory / "model.safetensors"))
        model = _build(lm_head_rank_divisor=DIVISOR)

        with self.assertRaisesRegex(ValueError, "factorized lm_head"):
            model.load_lm_head(str(directory))


if __name__ == "__main__":
    unittest.main()
