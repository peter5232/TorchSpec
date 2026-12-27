import json
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from torchspec.models.target import target_utils
from torchspec.models.target.target_utils import TargetLMHead, load_synced_target_lm_head

NORM_KEY = "language_model.model.norm.weight"


# 替身复刻多模态配置嵌套。外层保留供架构重建，内层 H=8、V=16 与 epsilon 决定局部模块形状。
def _multimodal_config(hidden_size: int = 8, vocab_size: int = 16):
    """A config whose text sub-config carries the sizes, as multimodal targets do."""
    text_config = SimpleNamespace(
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        rms_norm_eps=1.0e-5,
        model_type="fake_multimodal_text",
    )
    return SimpleNamespace(text_config=text_config, model_type="fake_multimodal")


# 故意让原生架构提取失败，迫使 _create_norm_module 走配置驱动 RMSNorm；异常只模拟远程架构依赖，不替代归一化计算。
def _unbuildable_architecture(_self=None):
    raise ValueError("invalid remote module name")


# 写真实分片和 weight_map，使加载器沿索引找到带 language_model 前缀的 norm 键。
def _write_norm_checkpoint(tmp_path, weight: torch.Tensor) -> None:
    shard = "model-00001-of-00001.safetensors"
    save_file({NORM_KEY: weight}, tmp_path / shard)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {NORM_KEY: shard}})
    )


# 模拟原生架构提取抛错，改用配置创建 RMSNorm。读取 0.5 到 1.5 的 8 个缩放后再测数学。
# [1,8] BF16 输入的均方为 25.5；FP32 归一化后先转回输入精度，再乘权重。
def test_rms_norm_fallback_loads_weight_and_matches_reference(tmp_path, monkeypatch):
    config = _multimodal_config()
    target = TargetLMHead(config)
    monkeypatch.setattr(target, "_extract_norm_from_architecture", _unbuildable_architecture)
    weight = torch.linspace(0.5, 1.5, config.text_config.hidden_size)
    _write_norm_checkpoint(tmp_path, weight)

    target._init_and_load_norm(str(tmp_path), NORM_KEY)

    assert target.model_config is config
    assert target.config is config.text_config
    assert target.norm is not None
    torch.testing.assert_close(target.norm.weight, weight)

    hidden = torch.tensor(
        [[1.0, -2.0, 3.0, -4.0, 5.0, -6.0, 7.0, -8.0]],
        dtype=torch.bfloat16,
    )
    variance = hidden.float().pow(2).mean(dim=-1, keepdim=True)
    expected = weight * (
        hidden.float() * torch.rsqrt(variance + config.text_config.rms_norm_eps)
    ).to(hidden.dtype)
    torch.testing.assert_close(target.norm(hidden), expected)


# 非零 rank 只建接收结构，norm 初值为 1；参数顺序与形状应为 head [16,8] 再 norm [8]。
def test_rms_norm_fallback_creates_matching_non_rank_zero_structure(monkeypatch):
    target = TargetLMHead(_multimodal_config())
    monkeypatch.setattr(target, "_extract_norm_from_architecture", _unbuildable_architecture)

    target._init_norm_structure()

    assert target.norm is not None
    torch.testing.assert_close(target.norm.weight, torch.ones_like(target.norm.weight))
    assert [tuple(param.shape) for param in target.parameters()] == [(16, 8), (8,)]


# 原生 norm 不可用且配置无 epsilon，显式请求 norm 时必须报错。
def test_explicit_norm_load_fails_closed_without_a_supported_norm(tmp_path, monkeypatch):
    config = SimpleNamespace(hidden_size=8, vocab_size=16, model_type="unsupported")
    target = TargetLMHead(config)
    monkeypatch.setattr(target, "_extract_norm_from_architecture", lambda: None)

    with pytest.raises(RuntimeError, match="Failed to load verifier norm"):
        target._init_and_load_norm(str(tmp_path), "model.norm.weight")

    assert target.norm is None


# 刻意用通用键读取只有嵌套键的文件；缺键抛错后清空半初始化的 norm。
def test_explicit_norm_load_fails_closed_on_a_missing_checkpoint_key(tmp_path, monkeypatch):
    target = TargetLMHead(_multimodal_config())
    monkeypatch.setattr(target, "_extract_norm_from_architecture", _unbuildable_architecture)
    _write_norm_checkpoint(tmp_path, torch.ones(8))

    with pytest.raises(RuntimeError, match="Failed to load verifier norm"):
        target._init_and_load_norm(str(tmp_path), "model.norm.weight")

    assert target.norm is None


# 跟随 rank 即使不读权重，也需要构造 norm，否则其参数广播次数会少一次。
def test_norm_structure_creation_fails_closed_without_a_supported_norm(monkeypatch):
    target = TargetLMHead(SimpleNamespace(hidden_size=8, vocab_size=16, model_type="unsupported"))
    monkeypatch.setattr(target, "_extract_norm_from_architecture", lambda: None)

    with pytest.raises(RuntimeError, match="No final norm structure is available"):
        target._init_norm_structure()


# 替身返回 meta 上的 PyTorch 原生 RMSNorm，有原生结构就优先用它，再分配实际 CPU 存储。
def test_architecture_norm_is_preferred_over_the_config_fallback(monkeypatch):
    target = TargetLMHead(_multimodal_config())
    architecture_norm = torch.nn.RMSNorm(8, eps=1.0e-5, device="meta")
    monkeypatch.setattr(target, "_extract_norm_from_architecture", lambda: architecture_norm)

    target._init_norm_structure()

    assert isinstance(target.norm, torch.nn.RMSNorm)


# CPU 替身记录 collective，并以状态张量清零模拟对端初始化失败；没有实际通信。
class _RecordingDist:
    """Stands in for ``torch.distributed``, recording collectives in order.

    ``peer_failed`` simulates another rank reporting a failed initialization
    through the status all-reduce.
    """

    ReduceOp = SimpleNamespace(MIN="min")

    # 保存模拟 rank、对端失败开关和空调用记录；各测试独立实例，避免前一个测试的通信记录污染本次断言。
    def __init__(self, rank: int, peer_failed: bool = False):
        self._rank = rank
        self._peer_failed = peer_failed
        self.calls: list[str] = []

    # 让 load_synced_target_lm_head 进入 rank0 读权重或 follower 建结构分支；不初始化真实进程组。
    def get_rank(self) -> int:
        return self._rank

    # 记录成功标志规约，peer_failed 时清零输入模拟 MIN 收到失败；不模拟一般 tensor 求和或真实网络行为。
    def all_reduce(self, tensor, op=None) -> None:
        self.calls.append("all_reduce")
        if self._peer_failed:
            tensor.zero_()

    # 只记录参数广播请求，不修改参数值；因此相关测试证明调用顺序和参数数量，不证明跨进程数值同步。
    def broadcast(self, tensor, src: int = 0) -> None:
        self.calls.append("broadcast")


# 只替换 target_utils 模块使用的 dist，返回记录器供断言；其他模块仍保留原 torch.distributed。
def _patch_dist(monkeypatch, rank: int, peer_failed: bool = False) -> _RecordingDist:
    fake_dist = _RecordingDist(rank=rank, peer_failed=peer_failed)
    monkeypatch.setattr(target_utils, "dist", fake_dist)
    return fake_dist


# 阻断 follower 的 AutoConfig 外部读取，用固定文本嵌套配置建真实 TargetLMHead；测试无需存在实际模型目录。
def _patch_follower_config(monkeypatch) -> None:
    monkeypatch.setattr(
        target_utils,
        "AutoConfig",
        SimpleNamespace(from_pretrained=lambda *args, **kwargs: _multimodal_config()),
    )


# rank 0 读权重失败也必须先参加状态归约，再抛出原错误，防止其他 rank 等待 collective。
def test_rank_zero_load_failure_is_agreed_before_the_parameter_broadcast(monkeypatch):
    fake_dist = _patch_dist(monkeypatch, rank=0)

    # rank0 加载替身直接抛 norm 错误；外层必须先发布失败标志再重抛，测试不涉及真实文件缺失异常的格式。
    def _fail(**kwargs):
        raise RuntimeError("Failed to load verifier norm key 'model.norm.weight'")

    monkeypatch.setattr(TargetLMHead, "from_pretrained", staticmethod(_fail))

    with pytest.raises(RuntimeError, match="Failed to load verifier norm"):
        load_synced_target_lm_head("/nonexistent/target", load_norm=True, device="cpu")

    # The status all-reduce has to happen even on the failing path, or the peer
    # ranks sit in it until the process-group timeout.
    assert fake_dist.calls == ["all_reduce"]


# 加载函数返回却缺少请求的 norm，同样在一次状态归约后报错。
def test_rank_zero_missing_norm_fails_closed_after_the_status_all_reduce(monkeypatch):
    fake_dist = _patch_dist(monkeypatch, rank=0)
    head = TargetLMHead(_multimodal_config())
    monkeypatch.setattr(TargetLMHead, "from_pretrained", staticmethod(lambda **kwargs: head))

    with pytest.raises(RuntimeError, match="requires a loaded verifier norm"):
        load_synced_target_lm_head("/nonexistent/target", load_norm=True, device="cpu")

    assert fake_dist.calls == ["all_reduce"]


# rank 1 本地构造成功，但收到对端失败状态；只归约，不广播参数。
def test_follower_rank_reports_a_peer_failure_instead_of_broadcasting(monkeypatch):
    fake_dist = _patch_dist(monkeypatch, rank=1, peer_failed=True)
    _patch_follower_config(monkeypatch)

    with pytest.raises(RuntimeError, match="failed on another rank"):
        load_synced_target_lm_head("/nonexistent/target", load_norm=True, device="cpu")

    assert fake_dist.calls == ["all_reduce"]


# 全体成功时先归约，再请求两个参数广播。替身只能核实顺序和次数。
def test_follower_rank_broadcasts_every_parameter_including_the_norm(monkeypatch):
    fake_dist = _patch_dist(monkeypatch, rank=1)
    _patch_follower_config(monkeypatch)

    head = load_synced_target_lm_head(
        "/nonexistent/target", load_norm=True, device="cpu", dtype=torch.float32
    )

    assert head.norm is not None
    assert fake_dist.calls == ["all_reduce", "broadcast", "broadcast"]
