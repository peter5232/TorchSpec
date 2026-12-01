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

"""fp32 master params are checkpointed by parameter name, not by position."""

import unittest

import torch
import torch.nn as nn

from torchspec.training.checkpoint import OptimizerState, _fp32_param_names


# body.weight、lm_head.weight、tail_norm 的形状各不同，因此配对出错时容易被发现。
# 遍历顺序以 PyTorch parameters() 为准，直接注册在根模块上的 tail_norm 并不一定排在两个子模块后面。
class _Model(nn.Module):
    """Ordered like a draft: a body, then the head that freezing removes."""

    def __init__(self):
        super().__init__()
        self.body = nn.Linear(4, 4, bias=False)
        self.lm_head = nn.Linear(4, 8, bias=False)
        self.tail_norm = nn.Parameter(torch.ones(4))


# 在 CPU 张量上复制可训练参数作为 FP32 master，并保存最小状态字典。真实 fused 更新和 FSDP 分片均未执行。
class _StubBF16Optimizer:
    """Mimics the BF16Optimizer surface OptimizerState relies on.

    The real one builds fused AdamW, which requires CUDA params, so it cannot be
    constructed in a CPU-only test.
    """

    def __init__(self, model):
        self.model = model
        self.model_params = [p for p in model.parameters() if p.requires_grad]
        self.fp32_params = [p.detach().clone().float() for p in self.model_params]
        self._optim_state = {"step": 7}

    def sync_fp32_params_from_model(self):  # marks this as a BF16Optimizer to OptimizerState
        pass

    def state_dict(self):
        return self._optim_state

    def load_state_dict(self, state_dict):
        self._optim_state = state_dict


class TestFp32ParamNames(unittest.TestCase):
    def test_names_pair_with_fp32_params_positionally(self):
        """Order is whatever ``model.parameters()`` walks; the pairing just has to agree."""
        model = _Model()
        opt = _StubBF16Optimizer(model)
        by_name = dict(model.named_parameters())

        names = _fp32_param_names(opt)

        self.assertEqual(set(names), {"body.weight", "lm_head.weight", "tail_norm"})
        self.assertEqual(len(names), len(opt.fp32_params))
        # 一边按模型名称查回原参数，一边取同位置 master，逐对比 shape；集合相等只能检查名称齐全，不能检查顺序对应。
        for name, master in zip(names, opt.fp32_params, strict=True):
            self.assertEqual(by_name[name].shape, master.shape)

    def test_freezing_the_head_drops_only_its_name(self):
        model = _Model()
        model.lm_head.weight.requires_grad = False

        names = _fp32_param_names(_StubBF16Optimizer(model))

        self.assertEqual(set(names), {"body.weight", "tail_norm"})


# 这里检查生产 OptimizerState 的保存与加载。master 由参数名定位，保存前后使用的 Python 对象身份无关。
class TestOptimizerStateKeying(unittest.TestCase):
    def test_state_dict_is_keyed_by_name(self):
        state = OptimizerState(_Model(), _StubBF16Optimizer(_Model()))

        keys = set(state.state_dict()["fp32_params"])

        self.assertEqual(keys, {"body.weight", "lm_head.weight", "tail_norm"})

    # 先克隆保存值、再把当前 master 清零，确保加载确实写回每个 master 而不是比对同一对象。
    def test_round_trip_restores_each_master_copy(self):
        model = _Model()
        opt = _StubBF16Optimizer(model)
        saved = OptimizerState(model, opt).state_dict()
        saved = {
            "optim": saved["optim"],
            "fp32_params": {k: v.clone() for k, v in saved["fp32_params"].items()},
        }

        for master in opt.fp32_params:
            master.zero_()
        OptimizerState(model, opt).load_state_dict(saved)

        for name, master in zip(_fp32_param_names(opt), opt.fp32_params):
            torch.testing.assert_close(master, saved["fp32_params"][name])

    # 旧阶段冻结 head，检查点没有它。新阶段解冻后完整恢复缺少指定名称必须报错，避免默默错配或使用未恢复的 master。
    def test_unfreezing_a_parameter_is_rejected_rather_than_misaligned(self):
        """The two-stage case: stage 1 froze the head, stage 2 does not.

        Under positional keys, every parameter after the head would silently receive
        another parameter's saved tensor.
        """
        frozen_model = _Model()
        frozen_model.lm_head.weight.requires_grad = False
        frozen_opt = _StubBF16Optimizer(frozen_model)
        saved = OptimizerState(frozen_model, frozen_opt).state_dict()
        self.assertNotIn("lm_head.weight", saved["fp32_params"])

        thawed_model = _Model()  # head trainable again
        thawed_opt = _StubBF16Optimizer(thawed_model)

        with self.assertRaisesRegex(ValueError, "lm_head.weight"):
            OptimizerState(thawed_model, thawed_opt).load_state_dict(saved)


if __name__ == "__main__":
    unittest.main()
