# Copyright (c) 2026 LightSeek Foundation
# MIT License

"""Tests for Mooncake Store force delete + hard pin refactoring.

Depends on conftest.py (project root) to stub torch and mooncake when
running on environments without GPU dependencies (e.g. Mac dev machines).
"""

import os
import sys
from unittest.mock import MagicMock, patch

import pytest

from torchspec.config.mooncake_config import MooncakeConfig
from torchspec.transfer.mooncake.buffers import AsyncPutManager
from torchspec.transfer.mooncake.eagle_store import EagleMooncakeStore
from torchspec.transfer.mooncake.store import MooncakeHiddenStateStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
# 直接连接原生 store 替身，真实鹰式存储封装负责拼键、重试与异常优先级。没有运行存储服务。
def _make_eagle_store(mock_raw_store):
    """Create an EagleMooncakeStore with a mocked internal _store."""
    config = MooncakeConfig()
    store = EagleMooncakeStore(config)
    store._store = mock_raw_store
    store._initialized = True
    return store


def _make_base_store(mock_raw_store, enable_hard_pin=False):
    """Create a MooncakeHiddenStateStore subclass with a mocked internal _store."""
    config = MooncakeConfig(enable_hard_pin=enable_hard_pin)

    class ConcreteStore(MooncakeHiddenStateStore):
        pass

    store = ConcreteStore(config)
    store._store = mock_raw_store
    return store


# ---------------------------------------------------------------------------
# Test 1: enable_hard_pin env roundtrip
# ---------------------------------------------------------------------------
# 硬钉住控制键是否可被普通回收。这里仅验证 Python 配置与环境变量字符串 1/0 双向保持，未测实际键的生存期。
class TestEnableHardPinConfig:
    def test_enable_hard_pin_env_roundtrip(self):
        config = MooncakeConfig(enable_hard_pin=True)
        assert config.enable_hard_pin is True

        with patch.dict(os.environ, {}, clear=False):
            config.export_env()
            assert os.environ["MOONCAKE_ENABLE_HARD_PIN"] == "1"
            restored = MooncakeConfig.from_env()
            assert restored.enable_hard_pin is True

    def test_enable_hard_pin_default_off(self):
        config = MooncakeConfig()
        assert config.enable_hard_pin is False

        with patch.dict(os.environ, {}, clear=False):
            config.export_env()
            assert os.environ["MOONCAKE_ENABLE_HARD_PIN"] == "0"
            restored = MooncakeConfig.from_env()
            assert restored.enable_hard_pin is False


# TCP 时提供 MC_STORE_MEMCPY 缺省值，显式环境配置优先，RDMA 不注入此 TCP 设置。
class TestMooncakeEnvDefaults:
    def test_tcp_memcpy_default_is_applied_by_export_env(self):
        config = MooncakeConfig(protocol="tcp")

        with patch.dict(os.environ, {}, clear=True):
            config.export_env()

            assert os.environ["MC_STORE_MEMCPY"] == "0"

    def test_tcp_memcpy_default_preserves_user_override(self):
        config = MooncakeConfig(protocol="tcp")

        with patch.dict(os.environ, {"MC_STORE_MEMCPY": "1"}, clear=True):
            config.apply_env_defaults()

            assert os.environ["MC_STORE_MEMCPY"] == "1"

    def test_tcp_memcpy_default_not_applied_for_rdma(self):
        config = MooncakeConfig(protocol="rdma")

        with patch.dict(os.environ, {}, clear=True):
            config.apply_env_defaults()

            assert "MC_STORE_MEMCPY" not in os.environ

    # 假原生客户端 setup 被调用时就读取环境变量，能区别初始化前配置与事后设置。
    def test_direct_store_setup_applies_tcp_memcpy_before_mooncake_client_setup(self):
        config = MooncakeConfig(protocol="tcp", async_put_pool_size=0)
        mock_raw_store = MagicMock()
        mock_raw_store.setup.return_value = 0

        class ConcreteStore(MooncakeHiddenStateStore):
            pass

        def make_raw_store():
            assert os.environ["MC_STORE_MEMCPY"] == "0"
            return mock_raw_store

        store = ConcreteStore(config)
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("torchspec.transfer.mooncake.store.MooncakeDistributedStore", make_raw_store),
            patch.object(ConcreteStore, "_verify_force_delete"),
            patch.object(ConcreteStore, "_build_replicate_config"),
            patch("torch.cuda.is_available", return_value=False),
        ):
            store.setup()

        mock_raw_store.setup.assert_called_once()


# ---------------------------------------------------------------------------
# Tests 2-3: _verify_force_delete
# ---------------------------------------------------------------------------
# Python 包装器需识别原生 batch_remove 支持 force。分别模拟方法缺失、参数缺失与兼容签名，只测能力检测。
class TestVerifyForceDelete:
    def test_missing_batch_remove_method(self):
        mock_raw = MagicMock(spec=[])  # no batch_remove attr
        store = _make_base_store(mock_raw)
        with pytest.raises(RuntimeError, match="batch_remove.*not found"):
            store._verify_force_delete()

    def test_missing_force_param(self):
        mock_raw = MagicMock()
        mock_raw.batch_remove = MagicMock()
        mock_raw.batch_remove.__doc__ = "batch_remove(keys) -> list[int]"
        store = _make_base_store(mock_raw)
        # Patch importlib.metadata.version to force fallback to docstring check
        with patch.dict(
            sys.modules, {"importlib.metadata": MagicMock(version=MagicMock(side_effect=Exception))}
        ):
            with pytest.raises(RuntimeError, match="batch_remove.*force.*not supported"):
                store._verify_force_delete()

    def test_valid_batch_remove(self):
        mock_raw = MagicMock()
        mock_raw.batch_remove = MagicMock()
        mock_raw.batch_remove.__doc__ = "batch_remove(keys, force=False) -> list[int]"
        store = _make_base_store(mock_raw)
        store._verify_force_delete()  # should not raise


# ---------------------------------------------------------------------------
# Tests 4-9: remove_eagle3_tensors
# ---------------------------------------------------------------------------
# 用原生返回码或异常模拟单批删除。删除成功和键已不存在都视为幂等成功，
# 失败时按限额重试；断言看参数或调用次数，无法证明远端释放或复制一致性。
class TestRemoveEagle3Tensors:
    def test_success(self):
        mock_raw = MagicMock()
        mock_raw.batch_remove.return_value = [0, 0]
        store = _make_eagle_store(mock_raw)
        store.remove_eagle3_tensors("k1")
        mock_raw.batch_remove.assert_called_once_with(["k1_hs", "k1_ids"], force=True)

    def test_not_found_is_success(self):
        mock_raw = MagicMock()
        mock_raw.batch_remove.return_value = [-704, 0]
        store = _make_eagle_store(mock_raw)
        store.remove_eagle3_tensors("k1")
        assert mock_raw.batch_remove.call_count == 1

    # 第一次模拟失败，第二次成功，测试重试后结束；旁边耗尽例防止删除永远重试。
    def test_retry_then_succeed(self):
        mock_raw = MagicMock()
        mock_raw.batch_remove.side_effect = [
            [-1, 0],  # first: k1_hs fails
            [0],  # second: k1_hs succeeds
        ]
        store = _make_eagle_store(mock_raw)
        store.remove_eagle3_tensors("k1")
        assert mock_raw.batch_remove.call_count == 2

    def test_exhaust_retries(self):
        mock_raw = MagicMock()
        mock_raw.batch_remove.return_value = [-1, -1]
        store = _make_eagle_store(mock_raw)
        # Should not raise
        store.remove_eagle3_tensors("k1")
        assert mock_raw.batch_remove.call_count == 3

    # 原生 `batch_remove` 抛异常也进入重试，与返回失败码共用同一边界。
    def test_exception_is_retried(self):
        mock_raw = MagicMock()
        mock_raw.batch_remove.side_effect = [
            RuntimeError("connection lost"),
            [0, 0],
        ]
        store = _make_eagle_store(mock_raw)
        store.remove_eagle3_tensors("k1")
        assert mock_raw.batch_remove.call_count == 2

    def test_all_exceptions(self):
        mock_raw = MagicMock()
        mock_raw.batch_remove.side_effect = RuntimeError("down")
        store = _make_eagle_store(mock_raw)
        # Should not raise
        store.remove_eagle3_tensors("k1")
        assert mock_raw.batch_remove.call_count == 3


# ---------------------------------------------------------------------------
# Tests 10-11: cleanup does not mask put error
# ---------------------------------------------------------------------------
# 写入失败后尝试清理已写键。即使清理也出错，调用者仍应看到同步或异步 put 的初始错误，定位第一故障。
class TestCleanupDoesNotMaskPutError:
    def test_sync_put_cleanup_does_not_mask_put_error(self):
        mock_raw = MagicMock()
        mock_raw.batch_put_from.return_value = [-1, 0]
        mock_raw.batch_remove.side_effect = RuntimeError("cleanup failed")
        store = _make_eagle_store(mock_raw)
        store._replicate_config = None

        with pytest.raises(RuntimeError, match="batch_put_from failed"):
            store._do_sync_batch_put(["k_hs", "k_ids"], [100, 200], [64, 32])

    def test_async_put_cleanup_does_not_mask_put_error(self):
        mock_raw = MagicMock()
        mock_raw.batch_put_from.return_value = [-1, 0]
        mock_raw.batch_remove.side_effect = RuntimeError("cleanup failed")
        mgr = AsyncPutManager(store=mock_raw, max_workers=1)
        with pytest.raises(RuntimeError, match="async batch_put_from failed"):
            mgr._do_put(["k_hs", "k_ids"], [100, 200], [64, 32])
        mgr.shutdown()


# ---------------------------------------------------------------------------
# Tests 12-13: _build_replicate_config
# ---------------------------------------------------------------------------
# 启用 hard pin 且原生支持 replicate config 时设置 with_hard_pin；不支持时不构造无效配置。
class TestBuildReplicateConfig:
    def test_supported(self):
        mock_config_instance = MagicMock()
        mock_config_instance.with_hard_pin = False
        mock_store_module = MagicMock()
        mock_store_module.ReplicateConfig.return_value = mock_config_instance

        with patch.dict(sys.modules, {"mooncake.store": mock_store_module}):
            mock_raw = MagicMock()
            store = _make_base_store(mock_raw, enable_hard_pin=True)
            store._build_replicate_config()
            assert store._replicate_config is not None
            assert store._replicate_config.with_hard_pin is True

    def test_unsupported(self):
        mock_config_instance = MagicMock(spec=[])  # no with_hard_pin attr
        mock_store_module = MagicMock()
        mock_store_module.ReplicateConfig.return_value = mock_config_instance

        with patch.dict(sys.modules, {"mooncake.store": mock_store_module}):
            mock_raw = MagicMock()
            store = _make_base_store(mock_raw, enable_hard_pin=True)
            store._build_replicate_config()
            assert store._replicate_config is None


# ---------------------------------------------------------------------------
# Tests 14-15: replicate_config passed through put paths
# ---------------------------------------------------------------------------
# 同步与异步写入都应把有值的复制配置交给原生客户端，缺配置则走无附加参数调用。
# 这些是绑定协议断言，不运行真实复制或数据传输。
class TestReplicateConfigPassthrough:
    def test_sync_put_passes_replicate_config(self):
        mock_raw = MagicMock()
        mock_raw.batch_put_from.return_value = [0, 0]
        store = _make_eagle_store(mock_raw)
        mock_cfg = MagicMock()
        store._replicate_config = mock_cfg

        store._do_sync_batch_put(["k_hs", "k_ids"], [100, 200], [64, 32])
        mock_raw.batch_put_from.assert_called_once_with(
            ["k_hs", "k_ids"], [100, 200], [64, 32], config=mock_cfg
        )

    def test_sync_put_no_config_when_none(self):
        mock_raw = MagicMock()
        mock_raw.batch_put_from.return_value = [0, 0]
        store = _make_eagle_store(mock_raw)
        store._replicate_config = None

        store._do_sync_batch_put(["k_hs", "k_ids"], [100, 200], [64, 32])
        mock_raw.batch_put_from.assert_called_once_with(["k_hs", "k_ids"], [100, 200], [64, 32])

    def test_async_put_passes_replicate_config(self):
        mock_raw = MagicMock()
        mock_raw.batch_put_from.return_value = [0, 0]
        mock_cfg = MagicMock()
        mgr = AsyncPutManager(store=mock_raw, max_workers=1, replicate_config=mock_cfg)
        mgr._do_put(["k_hs", "k_ids"], [100, 200], [64, 32])
        mock_raw.batch_put_from.assert_called_once_with(
            ["k_hs", "k_ids"], [100, 200], [64, 32], config=mock_cfg
        )
        mgr.shutdown()
