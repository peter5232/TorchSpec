"""Tests for HFEngine Ray actor wrapper."""

from dataclasses import dataclass
from typing import Optional
from unittest.mock import MagicMock, patch

import pytest
import torch


@dataclass
class MockArgs:
    """Mock args for HFEngine initialization."""

    target_model_path: str = "/fake/model/path"
    max_seq_length: int = 8192
    trust_remote_code: bool = True
    aux_hidden_states_layers: Optional[list] = None


# HFEngine 是由工厂放进 Ray 的普通 Python 类，这里直接导入并在本地构造。依赖缺失时跳过，不下载 HF 权重。
def _import_hf_engine():
    """Import HFEngine, skipping test if dependencies unavailable."""
    # 在测试调用时导入纯 Python actor 类，依赖缺失转 skip；避免把未装推理栈当作生命周期失败。
    try:
        from torchspec.inference.engine.hf_engine import HFEngine

        return HFEngine
    except ImportError as e:
        pytest.skip(f"HFEngine import failed (missing deps): {e}")


def _get_engine_module():
    """Get the hf_engine module, skipping test if unavailable."""
    # 返回模块供 monkeypatch 替换其已绑定依赖，补丁须打在调用处而非原定义模块才能影响 init。
    try:
        import torchspec.inference.engine.hf_engine as engine_module

        return engine_module
    except ImportError as e:
        pytest.skip(f"HFEngine module import failed (missing deps): {e}")


# 构造阶段只保留配置、rank 与可选 GPU 基址，runner 仍为空；多个 rank 的编号应逐个直通。
class TestHFEngineInit:
    """Tests for HFEngine initialization."""

    def test_init_stores_config(self):
        """Test constructor stores configuration without loading model."""
        # 构造函数仅持有原 args 身份和 rank/GPU 编号，runner 与 Mooncake 配置仍为空，模型加载应留待 init。
        HFEngine = _import_hf_engine()

        args = MockArgs()
        engine = HFEngine(args, rank=0, base_gpu_id=0)

        assert engine.args is args
        assert engine.rank == 0
        assert engine.base_gpu_id == 0
        assert engine._engine is None
        assert engine._mooncake_config is None

    def test_init_with_different_ranks(self):
        """Test initialization with various rank values."""
        # 逐个构造 rank 0、1、7，要求不重映射为局部设备号；actor 身份与 CUDA 编号是不同概念。
        HFEngine = _import_hf_engine()

        args = MockArgs()

        for rank in [0, 1, 7]:
            engine = HFEngine(args, rank=rank)
            assert engine.rank == rank

    def test_init_without_base_gpu_id(self):
        """Test initialization without specifying base_gpu_id."""
        # 显式 None 应保留，不能偷偷替成设备 0；后续 init 据此决定是否需要设备映射。
        HFEngine = _import_hf_engine()

        args = MockArgs()
        engine = HFEngine(args, rank=0, base_gpu_id=None)

        assert engine.base_gpu_id is None


# 未设置 runner 与注入 runner 分别给出 False/True。这里的健康标志没有发模型请求。
class TestHFEngineHealthCheck:
    """Tests for HFEngine health check."""

    def test_health_check_before_init(self):
        """Test health_check returns False before initialization."""
        # 只完成构造还没有 runner，健康状态须 False，避免 manager 把未就绪 actor 当可接收任务。
        HFEngine = _import_hf_engine()

        args = MockArgs()
        engine = HFEngine(args, rank=0)

        assert engine.health_check() is False

    def test_health_check_after_init(self):
        """Test health_check returns True after initialization."""
        # 此健康状态仅依据 _engine 非空；MagicMock 并没有真实模型、CUDA 或存储健康探测能力。
        HFEngine = _import_hf_engine()

        args = MockArgs()
        engine = HFEngine(args, rank=0)
        engine._engine = MagicMock()

        assert engine.health_check() is True


# rank 和 GPU 基址由同一个对象暴露，initialized 反映是否已挂接 runner。
class TestHFEngineStatus:
    """Tests for HFEngine status reporting."""

    def test_get_status_before_init(self):
        """Test get_status before initialization."""
        # rank=1 与 base_gpu_id=2 刻意不同，状态同时保留二者并报告未初始化。
        HFEngine = _import_hf_engine()

        args = MockArgs()
        engine = HFEngine(args, rank=1, base_gpu_id=2)

        status = engine.get_status()

        assert status["rank"] == 1
        assert status["initialized"] is False
        assert status["base_gpu_id"] == 2

    def test_get_status_after_init(self):
        """Test get_status after initialization."""
        # 注入非空 runner 后 initialized 转 True，但 rank=3/GPU=4 不变；状态接口未探测模型实际推理能力。
        HFEngine = _import_hf_engine()

        args = MockArgs()
        engine = HFEngine(args, rank=3, base_gpu_id=4)
        engine._engine = MagicMock()

        status = engine.get_status()

        assert status["rank"] == 3
        assert status["initialized"] is True
        assert status["base_gpu_id"] == 4


# 初始化前没有存储配置；设置后应返回原配置对象，为上层传递同一初始化信息。
class TestHFEngineMooncakeConfig:
    """Tests for HFEngine mooncake configuration."""

    def test_get_mooncake_config_returns_none_initially(self):
        """Test mooncake config is None before init."""
        # 未调用 init 时没有存储配置，getter 返回 None 供调用方区分尚未配置状态。
        HFEngine = _import_hf_engine()

        args = MockArgs()
        engine = HFEngine(args, rank=0)

        assert engine.get_mooncake_config() is None

    def test_get_mooncake_config_after_init(self):
        """Test mooncake config is stored after init."""
        # 直接注入配置后要求返回同一对象，而非重建仅含地址的副本；本例未执行真实 init。
        HFEngine = _import_hf_engine()
        from torchspec.config.mooncake_config import MooncakeConfig

        args = MockArgs()
        engine = HFEngine(args, rank=0)

        mooncake_config = MooncakeConfig(master_server_address="localhost:50051")
        engine._mooncake_config = mooncake_config

        assert engine.get_mooncake_config() is mooncake_config


# 把 HFRunner.from_pretrained 替换成记录器，分别覆盖无 Mooncake 和透传真实配置对象的分支。
# 有存储配置时也替换 master 可达性检查，不连接网络。
class TestHFEngineSetup:
    """Tests for HFEngine init() method."""

    def test_init_creates_engine_without_mooncake(self):
        """Test init() creates engine without mooncake config."""
        # 替换 HFRunner.from_pretrained 的结果，验证 init 持有该 runner 且不凭空生成 Mooncake 配置。
        HFEngine = _import_hf_engine()

        args = MockArgs()
        engine = HFEngine(args, rank=0, base_gpu_id=None)

        mock_inference_engine = MagicMock()
        mock_engine_class = MagicMock()
        mock_engine_class.from_pretrained.return_value = mock_inference_engine

        with patch(
            "torchspec.inference.engine.hf_runner.HFRunner",
            mock_engine_class,
        ):
            engine.init(mooncake_config=None)

        assert engine._engine is mock_inference_engine
        assert engine._mooncake_config is None
        mock_engine_class.from_pretrained.assert_called_once()

    def test_init_creates_engine_with_mooncake(self):
        """Test init() creates engine with mooncake config."""
        # master 可用性检查被替换，重点是同一个配置对象既保存于 actor 又传到 runner 构造参数。
        HFEngine = _import_hf_engine()
        from torchspec.config.mooncake_config import MooncakeConfig

        args = MockArgs()
        engine = HFEngine(args, rank=0, base_gpu_id=None)

        mock_inference_engine = MagicMock()
        mock_engine_class = MagicMock()
        mock_engine_class.from_pretrained.return_value = mock_inference_engine

        mooncake_config = MooncakeConfig(master_server_address="localhost:50051")

        with patch(
            "torchspec.inference.engine.hf_runner.HFRunner",
            mock_engine_class,
        ):
            with patch(
                "torchspec.transfer.mooncake.utils.check_mooncake_master_available",
            ):
                engine.init(mooncake_config=mooncake_config)

        assert engine._engine is mock_inference_engine
        assert engine._mooncake_config is mooncake_config
        # Verify from_pretrained was called with the MooncakeConfig object directly
        call_kwargs = mock_engine_class.from_pretrained.call_args[1]
        assert call_kwargs["mooncake_config"] is mooncake_config

    # Ray 所见全局设备 2 在 actor 的可见集合被映射到本地 0；映射和 set_device 都是替身，验证它们的衔接。
    def test_init_sets_cuda_device_with_base_gpu_id(self):
        """Test init() sets CUDA device when base_gpu_id is provided."""
        # base_gpu_id 是集群分配编号，Ray 屏蔽后的进程可见设备从 0 编号；断言约束这次编号转换。
        HFEngine = _import_hf_engine()

        args = MockArgs()
        engine = HFEngine(args, rank=0, base_gpu_id=2)

        mock_engine_class = MagicMock()
        mock_engine_class.from_pretrained.return_value = MagicMock()

        with patch(
            "torchspec.inference.engine.hf_runner.HFRunner",
            mock_engine_class,
        ):
            with patch("torch.cuda.set_device") as mock_set_device:
                with patch("torchspec.ray.ray_actor._to_local_gpu_id", return_value=0):
                    engine.init(mooncake_config=None)

        mock_set_device.assert_called_once_with(0)


# 构造未 init 应报错。已 init 的例把 [1,2,3] 和 RLE "0,3" 传给假 runner，检查参数与返回协议。
# 测试没有执行模型前向或实际存储。
class TestHFEngineGenerate:
    """Tests for HFEngine generate() method."""

    def test_generate_raises_if_not_initialized(self):
        """Test generate() raises RuntimeError if engine not initialized."""
        # 虽给出 token 与压缩 mask，缺 runner 仍必须在入口抛 not initialized，不能静默返回空样本。
        HFEngine = _import_hf_engine()

        args = MockArgs()
        engine = HFEngine(args, rank=0)

        with pytest.raises(RuntimeError, match="not initialized"):
            engine.generate(
                data_id="test",
                input_ids_ref=[torch.tensor([1, 2, 3])],
                packed_loss_mask_list=["0,3"],
            )

    def test_generate_with_list_inputs(self):
        """Test generate() works with list inputs."""
        # 包装器将外部批量字段交给 HFRunner；runner 输出为替身给定值，因此本例不验证 hidden states 的数值。
        HFEngine = _import_hf_engine()

        args = MockArgs()
        engine = HFEngine(args, rank=0)

        mock_inner_engine = MagicMock()
        mock_inner_engine.generate.return_value = [{"result": "data"}]
        engine._engine = mock_inner_engine

        input_ids = [torch.tensor([1, 2, 3])]
        packed_loss_mask = ["0,3"]

        result = engine.generate(
            data_id="test",
            input_ids_ref=input_ids,
            packed_loss_mask_list=packed_loss_mask,
        )

        mock_inner_engine.generate.assert_called_once_with(
            data_id="test",
            input_ids_list=input_ids,
            packed_loss_mask_list=packed_loss_mask,
        )
        assert result == [{"result": "data"}]


# 有 runner 时向其发 shutdown 并清除引用；没有 runner 也能结束。实际显存与客户端释放不在这项覆盖内。
class TestHFEngineShutdown:
    """Tests for HFEngine shutdown() method."""

    def test_shutdown_cleans_up_engine(self):
        """Test shutdown() calls engine shutdown and clears reference."""
        # 先让 runner 释放其资源，再清空 actor 引用；只有 mock 调用与引用变化被观测，没有真实显存回收。
        HFEngine = _import_hf_engine()

        args = MockArgs()
        engine = HFEngine(args, rank=0)

        mock_inner_engine = MagicMock()
        engine._engine = mock_inner_engine

        engine.shutdown()

        mock_inner_engine.shutdown.assert_called_once()
        assert engine._engine is None

    def test_shutdown_handles_no_engine(self):
        """Test shutdown() works when engine is None."""
        # 从未初始化的 actor 也可关闭，空 runner 分支保持 None；这是生命周期清理的空状态用例。
        HFEngine = _import_hf_engine()

        args = MockArgs()
        engine = HFEngine(args, rank=0)

        engine.shutdown()

        assert engine._engine is None


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
