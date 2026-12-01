# Copyright (c) 2026 LightSeek Foundation
# MIT License

"""Inference-side contract for asynchronous Mooncake publication."""

import sys
from concurrent.futures import Future
from types import ModuleType
from unittest.mock import MagicMock, patch

import pytest

from torchspec.config.mooncake_config import MooncakeConfig
from torchspec.inference.engine.mooncake_hidden_states_connector import (
    MooncakeHiddenStatesConnector,
)
from torchspec.transfer.mooncake.buffers import AsyncPutManager, HostBuffer
from torchspec.transfer.mooncake.eagle_store import EagleMooncakeStore
from torchspec.transfer.mooncake.store import MooncakeHiddenStateStore


class _ConcreteStore(MooncakeHiddenStateStore):
    pass


# 保留 Python 存储封装，注入原生客户端替身并手动设置就绪事件。测试可以瞄准协议而无需安装或启动 Mooncake。
def _make_store(raw_store, **config_kwargs):
    store = _ConcreteStore(MooncakeConfig(**config_kwargs))
    store._store = raw_store
    store._initialized = True
    store._init_event.set()
    return store


# 推理侧此钩子只探测已经完成的异步写错误，不应 flush 等待所有请求。消费者之后仍需等待键可见。
def test_connector_wait_for_save_checks_errors_without_flush():
    connector = object.__new__(MooncakeHiddenStatesConnector)
    connector._mooncake_store = MagicMock()

    connector.wait_for_save()

    connector._mooncake_store.check_async_errors.assert_called_once_with()
    connector._mooncake_store.flush.assert_not_called()


# 验证公开接口触发初始化检查并把键与张量列表原样传给内部方法。两者被分别记录，未验证字节复制或先后顺序。
def test_eagle_raw_put_validates_then_delegates():
    store = object.__new__(EagleMooncakeStore)
    store._ensure_initialized = MagicMock()
    store._put_raw_tensors = MagicMock()
    keys = ["req_layer2_hs", "req_layer2_ids"]
    tensors = [MagicMock(), MagicMock()]

    store.put_raw_tensors(keys, tensors)

    store._ensure_initialized.assert_called_once_with()
    store._put_raw_tensors.assert_called_once_with(keys, tensors)


# 把 GPU stream、staging 与同步 put 换成事件记录器。客户端读指针之前必须等同一设备的 copy 完成，否则可能读到旧内容。
# 事件顺序只验证 Python 调用，无法证明实际 CUDA stream 或 RDMA 完成事件。
def test_gpu_direct_put_waits_for_staging_before_rdma_read():
    store = object.__new__(EagleMooncakeStore)
    store._gpu_direct_available = True
    store._gpu_send_buffer = MagicMock(ptr=123, device="cuda:0")
    store._stage_tensors_into_buffer = MagicMock(return_value=([123], [8]))
    events = []
    stream = MagicMock()
    stream.synchronize.side_effect = lambda: events.append("staging complete")
    store._do_sync_batch_put = MagicMock(side_effect=lambda *_: events.append("rdma put"))

    with patch(
        "torchspec.transfer.mooncake.eagle_store.torch.cuda.current_stream",
        return_value=stream,
    ) as current_stream:
        store._put_raw_tensors(["key"], [MagicMock()])

    current_stream.assert_called_once_with("cuda:0")
    assert events == ["staging complete", "rdma put"]


# Future 尚未完成时仍保留在 in-flight，检查函数能够返回。该例没有启动真实 put 线程任务。
def test_async_error_check_does_not_wait_for_running_put():
    manager = AsyncPutManager(MagicMock(), max_workers=1)
    pending = Future()
    manager._in_flight[123] = pending

    manager.check_errors()

    assert manager._in_flight[123] is pending
    pending.set_result(None)
    manager.shutdown()


# 已完成 Future 含异常时抛出原错误，并从 in-flight 移除该项。旁边的代理测试确保 store 只查错误。
def test_async_error_check_surfaces_completed_failure():
    manager = AsyncPutManager(MagicMock(), max_workers=1)
    failed = Future()
    failed.set_exception(RuntimeError("put failed"))
    manager._in_flight[123] = failed

    with pytest.raises(RuntimeError, match="put failed"):
        manager.check_errors()

    assert 123 not in manager._in_flight
    manager.shutdown()


def test_store_check_async_errors_delegates_without_drain():
    store = _make_store(MagicMock())
    store._async_put_manager = MagicMock()

    store.check_async_errors()

    store._async_put_manager.check_errors.assert_called_once_with()
    store._async_put_manager.drain.assert_not_called()


# 将原生 [1,0,True] 归一成每键布尔值，调用一次批量元数据查询，不逐键读取或搬运张量。
def test_batch_exists_uses_single_metadata_census():
    raw_store = MagicMock(spec=["batch_is_exist", "is_exist"])
    raw_store.batch_is_exist.return_value = [1, 0, True]
    store = _make_store(raw_store)

    assert store.batch_exists(["a", "b", "c"]) == {
        "a": True,
        "b": False,
        "c": True,
    }
    raw_store.batch_is_exist.assert_called_once_with(["a", "b", "c"])
    raw_store.is_exist.assert_not_called()


# 第一次只有 layer0，第二次两键都可见，记录一次 0.01 秒的等待请求。计时替身不产生真实轮询间隔。
def test_wait_for_keys_retries_metadata_only_until_complete():
    raw_store = MagicMock(spec=["batch_is_exist"])
    raw_store.batch_is_exist.side_effect = [[1, 0], [1, 1]]
    store = _make_store(raw_store)

    with patch("torchspec.transfer.mooncake.store.time.sleep") as sleep:
        store.wait_for_keys(["layer0", "layer1"], timeout=1.0, poll_interval=0.01)

    assert raw_store.batch_is_exist.call_count == 2
    sleep.assert_called_once_with(0.01)


# 单调时间从 10.0 到 10.2，超过 0.1 秒预算。错误列出两个还缺的键，帮助区别哪个 PP 片段没有发布。
def test_wait_for_keys_timeout_names_every_missing_fragment():
    raw_store = MagicMock(spec=["batch_is_exist"])
    raw_store.batch_is_exist.return_value = [1, 0, 0]
    store = _make_store(raw_store)

    with patch(
        "torchspec.transfer.mooncake.store.time.monotonic",
        side_effect=[10.0, 10.2],
    ):
        with pytest.raises(TimeoutError, match=r"missing: layer1, layer2"):
            store.wait_for_keys(
                ["layer0", "layer1", "layer2"],
                timeout=0.1,
                poll_interval=0.01,
            )


def test_eagle_get_waits_for_all_keys_before_moving_bytes():
    trace = []
    store = object.__new__(EagleMooncakeStore)
    store._initialized = True
    store._init_event = MagicMock()
    store._init_event.is_set.return_value = True
    store._gpu_direct_available = False
    store._gpu_receive_buffer = None
    store.wait_for_keys = MagicMock(side_effect=lambda keys: trace.append(("wait", keys)))
    store._get_tensors_via_host_buffer = MagicMock(
        side_effect=lambda keys, specs, device: (
            trace.append(("get", keys)) or {"hidden_states": "hs", "input_ids": "ids"}
        )
    )

    target_module = ModuleType("torchspec.models.target.eagle3_target_model")

    class Eagle3TargetOutput:
        def __init__(self, **kwargs):
            self.__dict__.update(kwargs)

    target_module.Eagle3TargetOutput = Eagle3TargetOutput
    with patch.dict(
        sys.modules,
        {"torchspec.models.target.eagle3_target_model": target_module},
    ):
        store.get(
            "req",
            shapes={"hidden_states": (2, 3), "input_ids": (2,)},
            dtypes={},
            device="cuda",
        )

    # 读取请求的 req_hs 和 req_ids 需先一起等齐，再按相同顺序传给 host buffer 读取。替身只记顺序，未接触字节。
    assert trace == [
        ("wait", ["req_hs", "req_ids"]),
        ("get", ["req_hs", "req_ids"]),
    ]


# 四个 2 字节元素从 offset=4 处复制，返回 8 字节并请求 non_blocking。fake Storage/Tensor 只记录参数，不创建 pinned memory 或 CUDA 任务。
def test_host_buffer_copy_is_non_blocking():
    copied = {}

    class View:
        def copy_(self, source, **kwargs):
            copied["source"] = source
            copied.update(kwargs)

    class Storage:
        def __getitem__(self, item):
            return View()

    class Tensor:
        def contiguous(self):
            return self

        def numel(self):
            return 4

        def element_size(self):
            return 2

        def view(self, *args):
            return self

    buffer = object.__new__(HostBuffer)
    buffer.size = 32
    buffer._tensor = Storage()

    assert buffer.copy_from_tensor(Tensor(), offset=4) == 8
    assert copied["non_blocking"] is True


# 每个对象可由几个不连续缓冲段拼成：layer2 两段 64+32、layer46 一段 96 字节。真实封装必须保留指针顺序与副本配置。
def test_registered_multi_buffer_put_delegates_with_replicate_config():
    raw_store = MagicMock(spec=["batch_put_from_multi_buffers", "batch_remove"])
    raw_store.batch_put_from_multi_buffers.return_value = [0, 0]
    store = _make_store(raw_store)
    store._replicate_config = MagicMock()

    store.put_from_registered_multi_buffers(
        ["layer2", "layer46"],
        [[100, 200], [300]],
        [[64, 32], [96]],
    )

    raw_store.batch_put_from_multi_buffers.assert_called_once_with(
        ["layer2", "layer46"],
        [[100, 200], [300]],
        [[64, 32], [96]],
        config=store._replicate_config,
    )


# 注入状态 [0,-600]，期望先成功的键也一起强制清理，并报告失败键和错误码。这只验证补偿调用，未证明远端实际释放。
def test_registered_multi_buffer_put_cleans_partial_failure():
    raw_store = MagicMock(spec=["batch_put_from_multi_buffers", "batch_remove"])
    raw_store.batch_put_from_multi_buffers.return_value = [0, -600]
    store = _make_store(raw_store)

    with pytest.raises(RuntimeError, match=r"layer46 \(code=-600\)"):
        store.put_from_registered_multi_buffers(
            ["layer2", "layer46"],
            [[100], [200]],
            [[64], [64]],
        )

    raw_store.batch_remove.assert_called_once_with(["layer2", "layer46"], force=True)
