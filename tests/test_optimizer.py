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

from unittest import mock

import pytest
import torch
import torch.distributed as dist

from torchspec.training.optimizer import BF16Optimizer

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="fused AdamW found_inf handling requires CUDA",
)


# 以 [1, -2] 的 BF16 权重和两个梯度元素驱动真实 CUDA fused AdamW，保留模型参数与 FP32 master 两份副本。
# 此文件需要 GPU，和只检查状态字典结构的 CPU 测试互补。
# 各更新用例复用真实 BF16Optimizer，固定 lr 与无 warmup 消除调度曲线对分支比较的干扰。
def _make_optimizer() -> BF16Optimizer:
    model = torch.nn.Linear(
        2,
        1,
        bias=False,
        device="cuda",
        dtype=torch.bfloat16,
    )
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[1.0, -2.0]], device="cuda"))

    return BF16Optimizer(
        model,
        lr=0.1,
        weight_decay=0.1,
        max_grad_norm=10.0,
        total_steps=10,
        warmup_ratio=0.0,
        decay_style="constant",
    )


# 直接给模型 BF16 参数设置 [first_value,0.25]，隔离反向网络；非有限用例只替换第一项以验证整体跳过。
def _set_grad(optimizer: BF16Optimizer, first_value: float) -> None:
    optimizer.model_params[0].grad = torch.tensor(
        [[first_value, 0.25]],
        device="cuda",
        dtype=torch.bfloat16,
    )


# 先完成一次有效更新，确保 step 和动量张量已存在，否则跳过首次更新也不会暴露错误地推进已有状态。
# 非有限用例先调用真实 step 积累历史状态；这样之后的快照比较同时覆盖动量和参数步数不被推进。
def _initialize_adam_state(optimizer: BF16Optimizer) -> None:
    _set_grad(optimizer, 0.5)
    grad_norm = optimizer.step()
    assert torch.isfinite(grad_norm).item()


# 对权重与 AdamW 状态逐个克隆，避免快照和原张量别名导致原地修改未被发现。
# 后续 _assert_snapshot_equal 消费返回的三元组；克隆张量保证生产 step 的原地更新不会同时篡改期望值。
def _snapshot(optimizer: BF16Optimizer):
    model_params = [p.detach().clone() for p in optimizer.model_params]
    master_params = [p.detach().clone() for p in optimizer.fp32_params]
    states = []
    for master_param in optimizer.fp32_params:
        states.append(
            {
                key: value.detach().clone() if isinstance(value, torch.Tensor) else value
                for key, value in optimizer.optimizer.state[master_param].items()
            }
        )
    return model_params, master_params, states


# 跳过更新要求 BF16 权重、FP32 权重、动量与步数逐元素相同，因此容差设为 0。
# 这组断言的范围限于所保存的优化器数据，不涵盖学习率调度器状态。
# 逐模型/master/Adam 字段做精确比较；调用方另外断言 found_inf 与梯度清理，不能只凭参数未变判断全部状态正确。
def _assert_snapshot_equal(optimizer: BF16Optimizer, snapshot) -> None:
    model_params, master_params, states = snapshot
    for actual, expected in zip(optimizer.model_params, model_params):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for actual, expected in zip(optimizer.fp32_params, master_params):
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    for master_param, expected_state in zip(optimizer.fp32_params, states):
        actual_state = optimizer.optimizer.state[master_param]
        assert actual_state.keys() == expected_state.keys()
        for key, expected in expected_state.items():
            actual = actual_state[key]
            if isinstance(expected, torch.Tensor):
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
            else:
                assert actual == expected


# 正常梯度下范数有限，found_inf 应为 0，FP32 参数必须变化。这是非有限分支的成功对照。
# 真实 CUDA fused AdamW 正常分支要求 master 确实变化；这是坏梯度跳过用例必须配套的可更新基线。
def test_finite_gradient_updates_parameters() -> None:
    optimizer = _make_optimizer()
    master_before = optimizer.fp32_params[0].detach().clone()

    _set_grad(optimizer, 0.5)
    grad_norm = optimizer.step()

    assert torch.isfinite(grad_norm).item()
    assert optimizer.optimizer.found_inf.item() == 0.0
    assert not torch.equal(optimizer.fp32_params[0], master_before)


# NaN、正 Inf、负 Inf 分别进入梯度第一个元素，第二个仍正常。任何一项非有限都使整个更新跳过，且模型梯度被清除。
# 参数化 NaN/±Inf 验证 BF16Optimizer.step 对三种非有限值统一跳过；快照包含已有动量，避免只测试空优化器。
@pytest.mark.parametrize(
    "bad_value",
    [float("nan"), float("inf"), float("-inf")],
    ids=["nan", "positive_inf", "negative_inf"],
)
def test_nonfinite_gradient_skips_entire_adamw_update(bad_value: float) -> None:
    optimizer = _make_optimizer()
    _initialize_adam_state(optimizer)
    before = _snapshot(optimizer)

    _set_grad(optimizer, bad_value)
    grad_norm = optimizer.step()

    assert not torch.isfinite(grad_norm).item()
    assert optimizer.optimizer.found_inf.item() == 1.0
    _assert_snapshot_equal(optimizer, before)
    assert all(param.grad is None for param in optimizer.model_params)


# 本 rank 梯度正常而伪 all_reduce 写入远端失败标记，要求本地范数仍有限、Adam 状态不变，区分局部诊断与全局更新决策。
def test_remote_nonfinite_signal_skips_local_finite_update() -> None:
    optimizer = _make_optimizer()
    _initialize_adam_state(optimizer)
    before = _snapshot(optimizer)
    _set_grad(optimizer, 0.5)

    # 用原地写 1 代替来自另一 rank 的 MAX all_reduce，保留 CUDA 上实际优化器处理 found_inf 的逻辑。
    # 不创建分布式进程组，因此不能证明多 GPU 的 collective 本身按顺序完成。
    # 替代跨 rank MAX 通信，仅把设备标量设为 1；fused AdamW 的设备端跳过逻辑仍是真实实现。
    def mark_remote_nonfinite(found_inf: torch.Tensor, op) -> None:
        assert op == dist.ReduceOp.MAX
        found_inf.fill_(1.0)

    with (
        mock.patch.object(dist, "is_initialized", return_value=True),
        mock.patch.object(dist, "get_world_size", return_value=2),
        mock.patch.object(dist, "all_reduce", side_effect=mark_remote_nonfinite) as all_reduce,
    ):
        grad_norm = optimizer.step()

    assert torch.isfinite(grad_norm).item()
    assert optimizer.optimizer.found_inf.item() == 1.0
    # 本地范数有限仍要遵循全局 found_inf。一次 collective 的约束与完全相同的更新前后快照共同防止局部步进。
    all_reduce.assert_called_once()
    _assert_snapshot_equal(optimizer, before)
