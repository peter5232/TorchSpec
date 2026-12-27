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

    # 不同形状的真实 Linear 与根参数形成可辨认的参数集合，供 _fp32_param_names/OptimizerState 对照名称与 master 顺序。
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

    # 按真实封装的 requires_grad 筛选建立 CPU master，只保留 checkpoint 所需接口；不声称覆盖 fused 更新行为。
    def __init__(self, model):
        self.model = model
        self.model_params = [p for p in model.parameters() if p.requires_grad]
        self.fp32_params = [p.detach().clone().float() for p in self.model_params]
        self._optim_state = {"step": 7}

    # 空方法仅使 OptimizerState 识别 BF16 协议；这些用例通过已有 master 保存/恢复，不调用此同步回退。
    def sync_fp32_params_from_model(self):  # marks this as a BF16Optimizer to OptimizerState
        pass

    # 返回最小 step 字典给生产保存包装器；独立 master 字典仍由 OptimizerState 生成。
    def state_dict(self):
        return self._optim_state

    # 生产恢复路径将旧 optim 子字典交到这里；直接替换状态，权重恢复是否正确仍由真实命名复制代码决定。
    def load_state_dict(self, state_dict):
        self._optim_state = state_dict


class TestFp32ParamNames(unittest.TestCase):
    # 用真实模型遍历与生产名称函数交叉比形状，既检查名称齐全，也检查每个名称配对的 master 没错位。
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

    # 只冻结 lm_head，再重新构造 master 集合；要求名称筛选同步移除 head 而保留 body 和 tail_norm。
    def test_freezing_the_head_drops_only_its_name(self):
        model = _Model()
        model.lm_head.weight.requires_grad = False

        names = _fp32_param_names(_StubBF16Optimizer(model))

        self.assertEqual(set(names), {"body.weight", "tail_norm"})


# 这里检查生产 OptimizerState 的保存与加载。master 由参数名定位，保存前后使用的 Python 对象身份无关。
class TestOptimizerStateKeying(unittest.TestCase):
    # 生产 OptimizerState 导出后要求 master 键是参数名称；这个断言不依赖参数在 Python 列表中的数值索引。
    def test_state_dict_is_keyed_by_name(self):
        state = OptimizerState(_Model(), _StubBF16Optimizer(_Model()))

        keys = set(state.state_dict()["fp32_params"])

        self.assertEqual(keys, {"body.weight", "lm_head.weight", "tail_norm"})

    # 先克隆保存值、再把当前 master 清零，确保加载确实写回每个 master 而不是比对同一对象。
    # 清零真实 CPU master 后再调用生产 load_state_dict，按名称逐个比保存克隆，确保不是靠对象别名通过。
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
    # 冻结 head 的旧快照用于全可训练新模型，要求缺失名称报错；测试不接受把相邻位置的权重错装给解冻参数。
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
