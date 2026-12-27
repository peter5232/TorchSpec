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
    # 绕过 setup 注入 raw store，测试仅调用删除/直接底层写路径；没有初始化 Event，不能当成完整就绪 store。
    config = MooncakeConfig()
    store = EagleMooncakeStore(config)
    store._store = mock_raw_store
    store._initialized = True
    return store


def _make_base_store(mock_raw_store, enable_hard_pin=False):
    """Create a MooncakeHiddenStateStore subclass with a mocked internal _store."""
    # 用最小具体子类暴露基类配置/发布行为，所有原生调用由 MagicMock 承接。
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
    # 显式启用 hard pin，经真实 export_env 写字符串 1，再由 from_env 还原 True；环境替换由 patch.dict 收尾。
    # 这里只验证配置往返，不创建原生 store 或检查键是否真的被固定。
    def test_enable_hard_pin_env_roundtrip(self):
        config = MooncakeConfig(enable_hard_pin=True)
        assert config.enable_hard_pin is True

        with patch.dict(os.environ, {}, clear=False):
            config.export_env()
            assert os.environ["MOONCAKE_ENABLE_HARD_PIN"] == "1"
            restored = MooncakeConfig.from_env()
            assert restored.enable_hard_pin is True

    # 缺省配置应关闭 hard pin，导出必须明确写 0，再读取仍为 False，避免残留环境值意外启用。
    # 测试作用于真实配置类，未执行 PUT 或删除。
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
    # 清空进程环境后选择 TCP，真实 export_env 应补 MC_STORE_MEMCPY=0，验证导出入口接入缺省设置。
    # 不调用原生客户端，故不证明 memcpy 开关对传输性能的效果。
    def test_tcp_memcpy_default_is_applied_by_export_env(self):
        config = MooncakeConfig(protocol="tcp")

        with patch.dict(os.environ, {}, clear=True):
            config.export_env()

            assert os.environ["MC_STORE_MEMCPY"] == "0"

    # 预设 MC_STORE_MEMCPY=1，再调用 TCP 配置的 apply_env_defaults，要求显式值保留而非被缺省 0 覆盖。
    def test_tcp_memcpy_default_preserves_user_override(self):
        config = MooncakeConfig(protocol="tcp")

        with patch.dict(os.environ, {"MC_STORE_MEMCPY": "1"}, clear=True):
            config.apply_env_defaults()

            assert os.environ["MC_STORE_MEMCPY"] == "1"

    # 空环境选择 RDMA 后运行真实 apply_env_defaults，要求完全不注入 TCP 专用变量；检查变量缺失而非取值为 0。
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
            # 在构造原生客户端那一刻检查环境值，防止把 setup 返回后的环境状态误当作初始化时序保证。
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
    # 用 spec=[] 的原生替身明确去掉 batch_remove，真实 _verify_force_delete 应报接口缺失错误。
    # 这与方法存在但不支持 force 参数的兼容性失败不同，不执行实际删除。
    def test_missing_batch_remove_method(self):
        mock_raw = MagicMock(spec=[])  # no batch_remove attr
        store = _make_base_store(mock_raw)
        with pytest.raises(RuntimeError, match="batch_remove.*not found"):
            store._verify_force_delete()

    def test_missing_force_param(self):
        # 同时屏蔽包版本查询让验证落到方法文档解析；否则已知版本可能使测试根本不走该回退。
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

    # 替身方法文档明确包含 force=False，真实能力检查应正常返回；验证绑定接口声明被接受。
    # 没有向服务发送删除请求，不能据此证明 force 在原生实现中已生效。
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
    # 原生替身给两键成功码，真实 remove_eagle3_tensors 将基础键扩为 hs/ids 并一次传 force=True。
    # 精确调用参数覆盖拼键与强制删除协议，不涉及远端内存回收。
    def test_success(self):
        mock_raw = MagicMock()
        mock_raw.batch_remove.return_value = [0, 0]
        store = _make_eagle_store(mock_raw)
        store.remove_eagle3_tensors("k1")
        mock_raw.batch_remove.assert_called_once_with(["k1_hs", "k1_ids"], force=True)

    # 第一键返回 -704、第二键成功，真实删除包装应把已不存在视为幂等成功，只调用一次而不重试。
    def test_not_found_is_success(self):
        mock_raw = MagicMock()
        mock_raw.batch_remove.return_value = [-704, 0]
        store = _make_eagle_store(mock_raw)
        store.remove_eagle3_tensors("k1")
        assert mock_raw.batch_remove.call_count == 1

    # 第一次模拟失败，第二次成功，测试重试后结束；旁边耗尽例防止删除永远重试。
    def test_retry_then_succeed(self):
        # 首轮失败键才进入重试，已经删除成功的对象不再重复提交；-704 被视为目标已不存在的幂等成功。
        mock_raw = MagicMock()
        mock_raw.batch_remove.side_effect = [
            [-1, 0],  # first: k1_hs fails
            [0],  # second: k1_hs succeeds
        ]
        store = _make_eagle_store(mock_raw)
        store.remove_eagle3_tensors("k1")
        assert mock_raw.batch_remove.call_count == 2

    # 两键持续返回失败码 -1，真实删除逻辑最多尝试三次且不向外抛错，保护清理的尽力执行契约。
    # 只核对次数和正常返回，不证明任一键最终删除。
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

    # 原生 batch_remove 每次抛 down，真实包装仍三次重试后返回，异常路径与失败码路径有同一上限。
    # 替身不触发真实网络断连，也未断言日志文本。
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
        # 清理也是失败路径，不得用清理异常覆盖最初的 put 错误，否则上层失去真正失败原因。
        mock_raw = MagicMock()
        mock_raw.batch_put_from.return_value = [-1, 0]
        mock_raw.batch_remove.side_effect = RuntimeError("cleanup failed")
        store = _make_eagle_store(mock_raw)
        store._replicate_config = None

        with pytest.raises(RuntimeError, match="batch_put_from failed"):
            store._do_sync_batch_put(["k_hs", "k_ids"], [100, 200], [64, 32])

    def test_async_put_cleanup_does_not_mask_put_error(self):
        # 直接调用 _do_put 验证 worker 内部异常保持；未通过 executor 排队，因此不覆盖 Future 的传播时序。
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
    # 临时提供带 with_hard_pin 字段的 ReplicateConfig，真实 _build_replicate_config 在启用时设为 True。
    # 检查保存的配置非空及字段值；原生模块与复制行为均由替身隔离。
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
        # 旧绑定缺少 hard_pin 字段时返回 None，不构造假配置对象；这是兼容退化，不证明硬固定生效。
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
    # 两个伪地址/长度进入真实同步 PUT 包装，底层成功码由替身返回，断言同一配置对象通过 config 关键字传入。
    # 地址只是调用协议数据，不会读取进程内存或执行真实复制。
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

    # _replicate_config=None 时同一同步路径必须省略 config 关键字，保持不支持复制配置的绑定调用形式。
    # 底层两键都返回成功，测试只约束转发协议，不覆盖失败后的清理。
    def test_sync_put_no_config_when_none(self):
        mock_raw = MagicMock()
        mock_raw.batch_put_from.return_value = [0, 0]
        store = _make_eagle_store(mock_raw)
        store._replicate_config = None

        store._do_sync_batch_put(["k_hs", "k_ids"], [100, 200], [64, 32])
        mock_raw.batch_put_from.assert_called_once_with(["k_hs", "k_ids"], [100, 200], [64, 32])

    def test_async_put_passes_replicate_config(self):
        # 直接执行异步管理器的 worker 方法，只核对原生 put 收到同一个配置，未验证线程间所有权。
        mock_raw = MagicMock()
        mock_raw.batch_put_from.return_value = [0, 0]
        mock_cfg = MagicMock()
        mgr = AsyncPutManager(store=mock_raw, max_workers=1, replicate_config=mock_cfg)
        mgr._do_put(["k_hs", "k_ids"], [100, 200], [64, 32])
        mock_raw.batch_put_from.assert_called_once_with(
            ["k_hs", "k_ids"], [100, 200], [64, 32], config=mock_cfg
        )
        mgr.shutdown()
