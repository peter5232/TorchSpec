"""Regression tests for training-config validation at config load.

Guards the empty-dispatch NCCL-hang root cause behind the issue #126 surface:
a ``training.micro_batch_size`` of 0 makes the derived ``dispatch_batch_size`` 0,
so ``try_dispatch_batch`` no-op-dispatches (returns True while queuing nothing)
and every rank blocks on the data-fetcher queue, surfacing as an NCCL
all-gather timeout. The validator rejects non-positive sizes at config load,
before any training process starts.

Extends the same fail-closed-at-load idiom (PR #171) to four more numeric
fields whose non-positive values currently fail *silently* (flat loss from
``learning_rate=0`` / ``max_grad_norm=0``, sign-flipped gradients from
``max_grad_norm<0``, inference-pool starvation from ``inference_batch_size=0``)
or crash *opaquely and late* (post-init ``ZeroDivisionError`` / bare
``total_steps`` assert from ``draft_accumulation_steps<=0``). Rejecting at
load surfaces the misconfig before Ray/mooncake/vLLM init.
"""

import pytest
from omegaconf import OmegaConf

from torchspec.config.train_config import Config, load_config


# 从真实结构化 schema 构造完整输入，每例只改变被测字段，避免缺少无关字段先触发错误。
# 用真实 OmegaConf schema 补全其他字段，只覆盖 micro_batch_size，让错误归因到目标字段而非缺配置。
def _resolved_config(micro_batch_size: int):
    """Build a fully-resolved config from the schema defaults + a batch-size override."""
    config = OmegaConf.structured(Config)
    config.training.micro_batch_size = micro_batch_size
    return config


# 零条每 rank 样本可让分发函数报告成功却没有写入训练队列。此处验证配置入口提前报错，不复现 NCCL 卡住。
# load_config 必须在 Ray/队列创建前拒绝零 batch，并在异常中指明字段，避免下游空投递阻塞。
def test_load_config_rejects_zero_micro_batch_size():
    """micro_batch_size=0 must fail at load: empty dispatch -> NCCL hang."""
    base = _resolved_config(micro_batch_size=0)
    with pytest.raises(ValueError, match="micro_batch_size"):
        load_config(base_config=base)


# 将 batch 设 -4 触发相同入口校验；断言 ValueError 与字段名，未启动训练复现负数派生行为。
def test_load_config_rejects_negative_micro_batch_size():
    """Negative sizes are rejected for the same reason."""
    base = _resolved_config(micro_batch_size=-4)
    with pytest.raises(ValueError, match="micro_batch_size"):
        load_config(base_config=base)


# 正数是成功对照，断言解析结果仍为调用方指定的 2，避免校验器一律拒绝或悄悄替换非法值。
# 正例 2 经真实 load_config 保持原值，防止校验器误拒绝正常配置或自动改写用户选择。
def test_load_config_accepts_positive_micro_batch_size():
    """Positive control: a valid size loads without raising."""
    base = _resolved_config(micro_batch_size=2)
    config = load_config(base_config=base)
    assert config.training.micro_batch_size == 2


# 直接调用校验函数，区分 validator 本体和 load_config 是否正确接入该校验。
# 直接调用 validator 区别于 load_config 接线测试；零值仍须主动抛可读字段错误。
def test_validate_training_batch_config_raises_on_zero():
    """Directly exercise the module-level validator, not just the load_config wiring."""
    from torchspec.config.train_config import _validate_training_batch_config

    config = _resolved_config(micro_batch_size=0)
    with pytest.raises(ValueError, match="micro_batch_size"):
        _validate_training_batch_config(config)


# 直接校验 batch=8 不抛异常，与零值负例配对证明验证范围没有扩大到全部输入。
def test_validate_training_batch_config_accepts_positive():
    """Positive control for the direct validator call."""
    from torchspec.config.train_config import _validate_training_batch_config

    config = _resolved_config(micro_batch_size=8)
    _validate_training_batch_config(config)  # must not raise


# --- Numeric training-config fields (draft_accumulation_steps, learning_rate,
#     max_grad_norm) and inference_batch_size — PR #171 idiom extended. ---


# 下面每对测试分别传 0 与负数并匹配字段名。累积步数、学习率和梯度裁剪上限分别影响整批大小、更新幅度与裁剪。
# 此处只证明配置被拒绝，任何优化器效果均未在这些测试执行。
# 按关键字覆盖结构化 training 节点，用于分别隔离累积次数、学习率、裁剪阈值三类配置边界。
def _resolved_training_config(**overrides):
    """Build a fully-resolved config from the schema defaults + training overrides."""
    config = OmegaConf.structured(Config)
    for key, value in overrides.items():
        setattr(config.training, key, value)
    return config


# 训练每 rank 的 micro batch 与推理端一次取出多少请求是两个独立计数。以下测试覆盖推理侧的非正数拒绝路径。
# 仅改 inference 节点的 batch 数；保证此限制独立于训练 micro_batch_size 校验。
def _resolved_inference_config(inference_batch_size: int):
    """Build a fully-resolved config from the schema defaults + an inference-batch override."""
    config = OmegaConf.structured(Config)
    config.inference.inference_batch_size = inference_batch_size
    return config


# 累积 0 会破坏 global_batch 与步数分母；真实 load_config 必须在初始化前拒绝，测试只走配置层。
def test_load_config_rejects_zero_draft_accumulation_steps():
    """draft_accumulation_steps=0 must fail at load: propagates to global_batch_size=0
    and crashes post-init (ZeroDivisionError or bare total_steps assert)."""
    base = _resolved_training_config(draft_accumulation_steps=0)
    with pytest.raises(ValueError, match="draft_accumulation_steps"):
        load_config(base_config=base)


# 累积 -2 也应报同字段错误，不能只检测等于零而放过负全局 batch。
def test_load_config_rejects_negative_draft_accumulation_steps():
    """Negative values propagate the same way and must be rejected at load."""
    base = _resolved_training_config(draft_accumulation_steps=-2)
    with pytest.raises(ValueError, match="draft_accumulation_steps"):
        load_config(base_config=base)


# 构造 lr=0，要求配置入口报错而不是合法创建永不按梯度移动的优化器；未运行 AdamW。
def test_load_config_rejects_zero_learning_rate():
    """learning_rate=0 yields silent flat loss (AdamW+scheduler at lr=0) and an
    untrained checkpoint; reject at load."""
    base = _resolved_training_config(learning_rate=0)
    with pytest.raises(ValueError, match="learning_rate"):
        load_config(base_config=base)


# lr=-1e-4 应在 load_config 失败，防止留到 scheduler 构造时才暴露难定位的断言。
def test_load_config_rejects_negative_learning_rate():
    """Negative learning rates hit a late scheduler assert; reject at load."""
    base = _resolved_training_config(learning_rate=-1e-4)
    with pytest.raises(ValueError, match="learning_rate"):
        load_config(base_config=base)


# 阈值 0 会消除正常梯度，要求前置拒绝并指明 max_grad_norm；不把平坦训练损失当作校验手段。
def test_load_config_rejects_zero_max_grad_norm():
    """max_grad_norm=0 zeroes all grads via clip_grad_norm_ (silent flat loss);
    reject at load."""
    base = _resolved_training_config(max_grad_norm=0)
    with pytest.raises(ValueError, match="max_grad_norm"):
        load_config(base_config=base)


# 阈值 -0.5 不是关闭裁剪的合法标志，真实配置校验须拒绝，避免后续裁剪尺度变号。
def test_load_config_rejects_negative_max_grad_norm():
    """Negative max_grad_norm sign-flips grads (silent gradient ascent); reject at load."""
    base = _resolved_training_config(max_grad_norm=-0.5)
    with pytest.raises(ValueError, match="max_grad_norm"):
        load_config(base_config=base)


# 推理批数 0 不应进入请求池循环，load_config 必须报告 inference_batch_size，独立于训练 batch 正常值。
def test_load_config_rejects_zero_inference_batch_size():
    """inference_batch_size=0 starves the inference pool (silent dispatch spin) and
    vLLM rejects max_num_seqs=0 late after init; reject at load."""
    base = _resolved_inference_config(inference_batch_size=0)
    with pytest.raises(ValueError, match="inference_batch_size"):
        load_config(base_config=base)


# 推理 -1 也须被配置入口拒绝，保证检查是正数契约而非仅特判零。
def test_load_config_rejects_negative_inference_batch_size():
    """Negative inference batch sizes starve the pool the same way; reject at load."""
    base = _resolved_inference_config(inference_batch_size=-1)
    with pytest.raises(ValueError, match="inference_batch_size"):
        load_config(base_config=base)
