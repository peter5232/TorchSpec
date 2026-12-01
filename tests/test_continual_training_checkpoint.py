from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from torchspec.training import checkpoint


# 用一个 FP32 参数与真实 AdamW 表示 BF16 包装器的 master 权重与优化器状态。模型和分片权重由替身隔离。
class DummyBF16Optimizer:
    def __init__(self, *, lr: float, betas: tuple[float, float], weight_decay: float) -> None:
        self.fp32_params = [torch.nn.Parameter(torch.tensor([1.0], dtype=torch.float32))]
        self.optimizer = torch.optim.AdamW(
            self.fp32_params,
            lr=lr,
            betas=betas,
            weight_decay=weight_decay,
        )

    def load_state_dict(self, state_dict):
        self.optimizer.load_state_dict(state_dict)

    def sync_fp32_params_from_model(self):
        raise AssertionError("fallback path should not run in this test")


# 把权重 42 和 step 7 放进旧状态，新任务则拥有不同的学习率、动量系数和权重衰减。
# 连续训练在这里指用旧的高精度权重开始新优化过程，避免把旧 AdamW 的时间步也带进来。
def test_restore_fp32_master_params_keeps_fresh_optimizer_hparams():
    optimizer = DummyBF16Optimizer(lr=0.123, betas=(0.7, 0.8), weight_decay=0.456)
    actor = SimpleNamespace(model=mock.MagicMock(), optimizer=optimizer)

    checkpoint_optimizer = DummyBF16Optimizer(lr=0.999, betas=(0.1, 0.2), weight_decay=0.0)
    with torch.no_grad():
        checkpoint_optimizer.fp32_params[0].copy_(torch.tensor([42.0], dtype=torch.float32))
    checkpoint_optimizer.optimizer.state[checkpoint_optimizer.fp32_params[0]]["step"] = (
        torch.tensor(7.0)
    )

    checkpoint_state = {
        "optim": checkpoint_optimizer.optimizer.state_dict(),
        "fp32_params": {"0": checkpoint_optimizer.fp32_params[0].detach().clone()},
    }

    # 替代分布式 checkpoint I/O，把预构造的状态送进生产恢复代码的 Stateful 接口。
    # 路径存在性同样来自替身，因此实际磁盘格式与多 rank 文件可读性没有在这里验证。
    def fake_dcp_load(*, state_dict, checkpoint_id):
        assert checkpoint_id == "/tmp/fake_optim"
        state_dict["optim_state"].load_state_dict(checkpoint_state)

    def fake_exists(self):
        return str(self) in {"/tmp/fake_optim", "/tmp/fake_optim/.metadata"}

    with (
        mock.patch("torchspec.training.checkpoint.dcp.load", side_effect=fake_dcp_load),
        mock.patch("pathlib.Path.exists", new=fake_exists),
    ):
        checkpoint._restore_fp32_master_params(actor, Path("/tmp/fake_optim"))

    # 同时断言 master 值、超参数和空 optimizer state，区分只恢复模型参数、完整恢复旧优化器、只恢复 FP32 master 三种结果。
    group = optimizer.optimizer.param_groups[0]
    assert group["lr"] == 0.123
    assert group["betas"] == (0.7, 0.8)
    assert group["weight_decay"] == 0.456
    assert optimizer.optimizer.state == {}
    assert torch.equal(optimizer.fp32_params[0].detach(), torch.tensor([42.0], dtype=torch.float32))
