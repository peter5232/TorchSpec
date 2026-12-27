"""Completed-request publication lifecycle for the vLLM Mooncake connector."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from torchspec.inference.engine.mooncake_hidden_states_connector import (
    MooncakeConnectorMetadata,
    MooncakeHiddenStatesConnector,
    _cache_layer_fragments,
    _PendingSave,
)


# 直接构造一份小 scheduler 状态：请求 req 有三个 token，隐藏状态用缓存组编号 1，模型抽取四个层号。
# 不启动 vLLM scheduler，方法调用仍是实际 connector 逻辑。
def _scheduler_connector() -> MooncakeHiddenStatesConnector:
    # 使用 __new__ 绕过 vLLM 构造，只初始化请求结束路径所需字段；没有真实 scheduler 持有这些页。
    connector = MooncakeHiddenStatesConnector.__new__(MooncakeHiddenStatesConnector)
    connector._cache_layer_group_id = 1
    connector._request_token_ids = {"req": [10, 20, 30]}
    connector._req_metadata = {"req": {"mooncake_key": "req"}}
    connector._pending_saves = {}
    connector._num_training_layers = 3
    connector._hidden_size = 8
    connector.num_hidden_states = 4
    connector._pp_size = 2
    connector._layer_ids = [2, 46, 90, 93]
    connector._num_target_layers = 93
    return connector


# 结束时返回延迟释放信号，并保存 token 与物理 block 列表。后续工作者取片段前页不能回收给别的请求。
def test_request_finished_queues_completed_save_and_delays_blocks():
    # delay_free 表示 worker 还要从 cache 读数据；它不表示 Mooncake 已写完，后续 get_finished 才返回本轮发送请求集合。
    connector = _scheduler_connector()
    request = SimpleNamespace(request_id="req", prompt_token_ids=[10, 20, 30])

    delay_free, metadata = connector.request_finished(request, [7, 11])

    assert delay_free is True
    assert metadata == {"mooncake_key": "req"}
    pending = connector._pending_saves["req"]
    assert pending.req_id == "req"
    assert pending.token_ids.tolist() == [10, 20, 30]
    assert pending.block_ids == [7, 11]


# 三个 KV cache group 的 block ID 特意不同，只应选择组 1 的 [7,11] 给 hidden-state 保存使用。
def test_request_finished_all_groups_selects_hidden_state_group():
    connector = _scheduler_connector()
    request = SimpleNamespace(request_id="req", prompt_token_ids=[10, 20, 30])

    connector.request_finished_all_groups(request, ([1], [7, 11], [99]))

    assert connector._pending_saves["req"].block_ids == [7, 11]


# 本轮待写项移动进 connector metadata，scheduler 本地待办清空。避免同一份请求被下一轮重复提交。
def test_build_connector_meta_moves_pending_saves_to_worker():
    # 把 pending 列表交给 worker 后清 scheduler 的待办字典，但 pending 对象和 token 张量仍由返回 metadata 持有。
    connector = _scheduler_connector()
    pending = _PendingSave("req", torch.tensor([1, 2]), [3])
    connector._pending_saves = {"req": pending}
    scheduler_output = SimpleNamespace(scheduled_new_reqs=[])

    metadata = connector.build_connector_meta(scheduler_output)

    assert metadata.pending_saves == [pending]
    assert connector._pending_saves == {}


# 只构造空 connector 测旧 per-layer 回调可返回，当前发布走请求完成后的待办。未运行 vLLM 回调调度。
def test_save_kv_layer_is_noop_for_latest_vllm_lifecycle():
    connector = MooncakeHiddenStatesConnector.__new__(MooncakeHiddenStatesConnector)
    connector.save_kv_layer("cache_only_layers.93", MagicMock(), MagicMock())


# CPU cache 模拟 [页, 本地层索引, 页内 token, 宽度]，选本地位置 0、1 写全局层 2、46 的对象，存储 I/O 替换为参数记录。
def test_publish_pending_saves_pack_pipeline_fragments(monkeypatch):
    # local position 0/1 对应全局槽 2/46，不能把位置 1 当作全局层 1；这个例子只核对 shape/dtype，没有核对特征逐值。
    connector = MooncakeHiddenStatesConnector.__new__(MooncakeHiddenStatesConnector)
    connector._block_size = 3
    connector._kv_cache = torch.arange(2 * 4 * 3 * 2, dtype=torch.float16).view(2, 4, 3, 2)
    connector._pp_size = 2
    connector._layer_ids = [2, 46, 90, 93]
    connector._mooncake_store = MagicMock()
    connector._mooncake_store.config.host_buffer_size = 1024
    monkeypatch.setattr(connector, "_ensure_mooncake_store", lambda: True)
    monkeypatch.setattr(connector, "_local_layer_positions", lambda: [0, 1])
    pending = _PendingSave("req", torch.tensor([10, 20, 30]), [1])

    connector._publish_pending_saves([pending])

    connector._mooncake_store.put_raw_tensors.assert_called_once()
    keys, tensors = connector._mooncake_store.put_raw_tensors.call_args.args
    assert keys == [
        "req_layer2_hs",
        "req_layer2_ids",
        "req_layer46_hs",
        "req_layer46_ids",
    ]
    # 一层三 token、每 token 两个值，保存 BF16 特征及独立 int64 ID。此例只核对给出的字段、类型与 ID。
    assert tensors[0].shape == (3, 2)
    assert tensors[0].dtype == torch.bfloat16
    assert tensors[1].tolist() == [10, 20, 30]
    assert tensors[2].dtype == torch.bfloat16


# 即使 PP=1，只做 TP 时也按层生成 hs 与 ids 两个键，四层合计八个对象。这不是 TP collective 的实现测试。
def test_pending_save_tensors_uses_layer_objects_for_tp():
    connector = MooncakeHiddenStatesConnector.__new__(MooncakeHiddenStatesConnector)
    connector._block_size = 3
    connector._kv_cache = torch.arange(2 * 4 * 3 * 2, dtype=torch.float16).view(2, 4, 3, 2)
    connector._pp_size = 1
    connector._layer_ids = [2, 46, 90, 93]
    pending = _PendingSave("req", torch.tensor([10, 20, 30]), [1])

    tensors = connector._pending_save_tensors(pending, [0, 1, 2, 3])

    assert [key for key, _ in tensors] == [
        "req_layer2_hs",
        "req_layer2_ids",
        "req_layer46_hs",
        "req_layer46_ids",
        "req_layer90_hs",
        "req_layer90_ids",
        "req_layer93_hs",
        "req_layer93_ids",
    ]
    assert tensors[0][1].dtype == torch.bfloat16
    assert tensors[1][1].dtype == torch.int64
    assert tensors[2][1].dtype == torch.bfloat16


def test_publish_pending_saves_splits_at_host_buffer_capacity(monkeypatch):
    connector = MooncakeHiddenStatesConnector.__new__(MooncakeHiddenStatesConnector)
    connector._block_size = 3
    connector._kv_cache = torch.randn(4, 4, 3, 2, dtype=torch.bfloat16)
    connector._pp_size = 2
    connector._layer_ids = [2, 46, 90, 93]
    connector._mooncake_store = MagicMock()
    connector._mooncake_store.config.host_buffer_size = 60
    monkeypatch.setattr(connector, "_ensure_mooncake_store", lambda: True)
    monkeypatch.setattr(connector, "_local_layer_positions", lambda: [0, 1])
    pending = [
        _PendingSave("req0", torch.tensor([1, 2, 3]), [1]),
        _PendingSave("req1", torch.tensor([4, 5, 6]), [2]),
    ]

    connector._publish_pending_saves(pending)

    calls = connector._mooncake_store.put_raw_tensors.call_args_list
    # 每个 hs 3×2×2=12 字节，ids 3×8=24 字节。60 字节缓冲把两请求共 144 字节分成 48、60、36，
    # 块边界可落在某层 hs 和 ids 中间，所以消费者不能从一个键可见推断所有对象都齐。
    assert len(calls) == 3
    assert calls[0].args[0] == [
        "req0_layer2_hs",
        "req0_layer2_ids",
        "req0_layer46_hs",
    ]
    assert calls[1].args[0] == [
        "req0_layer46_ids",
        "req1_layer2_hs",
        "req1_layer2_ids",
    ]
    assert calls[2].args[0] == [
        "req1_layer46_hs",
        "req1_layer46_ids",
    ]


def test_cache_layer_fragments_preserve_token_order_across_blocks():
    # 散段指针仍引用原 cache，不复制数据；消费者完成读取前调用者必须保持页内容与注册内存有效。
    cache = torch.empty((5, 4, 3, 2), dtype=torch.bfloat16)

    ptrs, sizes = _cache_layer_fragments(
        cache,
        block_ids=[3, 1],
        layer_position=2,
        num_tokens=5,
    )

    # 页序 [3,1] 不得按物理编号排序；第 1 页只取 2 个 token。用 stride 的元素数乘元素字节，独立算两个指针及长度。
    element_size = cache.element_size()
    assert ptrs == [
        cache.data_ptr() + (3 * cache.stride(0) + 2 * cache.stride(1)) * element_size,
        cache.data_ptr() + (1 * cache.stride(0) + 2 * cache.stride(1)) * element_size,
    ]
    assert sizes == [3 * 2 * element_size, 2 * 2 * element_size]


# 已注册 cache 可以按块段直接给存储层指针。隐藏状态键按每层 [12,8] 字节两段上报，ID 仍以张量另行提交。
# 真实 RDMA 被替代，CPU 指针只为验证切片规划。
def test_registered_cache_publish_uses_scatter_put_for_hidden_states():
    connector = MooncakeHiddenStatesConnector.__new__(MooncakeHiddenStatesConnector)
    connector._kv_cache = torch.empty((5, 4, 3, 2), dtype=torch.bfloat16)
    connector._layer_ids = [2, 46, 90, 93]
    connector._mooncake_store = MagicMock()
    connector._mooncake_store.config.host_buffer_size = 1024
    pending = _PendingSave("req", torch.tensor([10, 20, 30, 40, 50]), [3, 1])

    connector._publish_pending_saves_from_registered_cache([pending], [0, 2])

    direct = connector._mooncake_store.put_from_registered_multi_buffers
    direct.assert_called_once()
    keys, all_ptrs, all_sizes = direct.call_args.args
    assert keys == ["req_layer2_hs", "req_layer90_hs"]
    assert len(all_ptrs) == 2
    assert all_sizes == [[12, 8], [12, 8]]
    connector._mooncake_store.put_raw_tensors.assert_called_once()
    id_keys, id_tensors = connector._mooncake_store.put_raw_tensors.call_args.args
    assert id_keys == ["req_layer2_ids", "req_layer90_ids"]
    assert [tensor.tolist() for tensor in id_tensors] == [
        [10, 20, 30, 40, 50],
        [10, 20, 30, 40, 50],
    ]


# PP 分支例只选择本地两层；这里用四层确认 TP-only 同样为每层组织两段 scatter put。
def test_registered_cache_publish_uses_scatter_put_for_tp_hidden_states():
    connector = MooncakeHiddenStatesConnector.__new__(MooncakeHiddenStatesConnector)
    connector._kv_cache = torch.empty((5, 4, 3, 2), dtype=torch.bfloat16)
    connector._layer_ids = [2, 46, 90, 93]
    connector._mooncake_store = MagicMock()
    connector._mooncake_store.config.host_buffer_size = 1024
    pending = _PendingSave("req", torch.tensor([10, 20, 30, 40, 50]), [3, 1])

    connector._publish_pending_saves_from_registered_cache([pending], [0, 1, 2, 3])

    direct = connector._mooncake_store.put_from_registered_multi_buffers
    direct.assert_called_once()
    keys, all_ptrs, all_sizes = direct.call_args.args
    assert keys == [
        "req_layer2_hs",
        "req_layer46_hs",
        "req_layer90_hs",
        "req_layer93_hs",
    ]
    assert len(all_ptrs) == 4
    assert all_sizes == [[12, 8], [12, 8], [12, 8], [12, 8]]


# 假 CUDA 张量声明 1024 个 BF16 元素，注册参数是地址 4096 与总长 2048 字节。
# mock 客户端报告成功后设置可直传标志，无硬件注册。
def test_tp_registers_hidden_state_cache_for_gpu_direct(monkeypatch):
    connector = MooncakeHiddenStatesConnector.__new__(MooncakeHiddenStatesConnector)
    connector._pp_size = 1
    connector._kv_cache = MagicMock()
    connector._kv_cache.is_cuda = True
    connector._kv_cache.dtype = torch.bfloat16
    connector._kv_cache.numel.return_value = 1024
    connector._kv_cache.element_size.return_value = 2
    connector._kv_cache.data_ptr.return_value = 4096
    connector._mooncake_store = MagicMock()
    connector._mooncake_store.config.enable_gpu_direct = True
    connector._mooncake_store.config.protocol = "rdma"
    connector._mooncake_store.supports_multi_buffer_put = True
    connector._mooncake_store.register_external_buffer.return_value = True
    monkeypatch.setattr(connector, "_ensure_mooncake_store", lambda: True)
    monkeypatch.setattr(
        "torchspec.inference.engine.mooncake_hidden_states_connector._cache_layer_fragments",
        lambda *_args: ([4096], [2]),
    )

    connector._register_hidden_state_cache_for_gpu_direct()

    connector._mooncake_store.register_external_buffer.assert_called_once_with(4096, 2048)
    assert connector._cache_gpu_direct_registered is True


def test_build_connector_meta_includes_layer_manifest_for_tp():
    connector = _scheduler_connector()
    connector._pp_size = 1
    scheduler_output = SimpleNamespace(
        scheduled_new_reqs=[SimpleNamespace(req_id="req", prompt_token_ids=[10, 20, 30])]
    )

    connector.build_connector_meta(scheduler_output)

    # 清单为训练端提供层号、逻辑键和用途；2、46、90 用于拼接辅助特征，93 作为末层单独读取。
    assert connector._req_metadata["req"]["pp_layer_manifest"] == [
        {"layer_id": 2, "mooncake_key": "req_layer2", "role": "hidden_states"},
        {"layer_id": 46, "mooncake_key": "req_layer46", "role": "hidden_states"},
        {"layer_id": 90, "mooncake_key": "req_layer90", "role": "hidden_states"},
        {"layer_id": 93, "mooncake_key": "req_layer93", "role": "last_hidden_states"},
    ]


def test_get_finished_checks_errors_without_drain_before_pipeline_barrier(monkeypatch):
    # check_async_errors 不等待仍运行 Future，barrier 只同步各 stage 到达；返回 finished 不应被理解为所有对象此刻可见，读端须等待键齐全。
    connector = MooncakeHiddenStatesConnector.__new__(MooncakeHiddenStatesConnector)
    connector._pp_size = 2
    connector._mooncake_store = MagicMock()
    pending = _PendingSave("req", torch.tensor([1]), [2])
    metadata = MooncakeConnectorMetadata(pending_saves=[pending])
    monkeypatch.setattr(connector, "has_connector_metadata", lambda: True)
    monkeypatch.setattr(connector, "_get_connector_metadata", lambda: metadata)
    events = []
    monkeypatch.setattr(connector, "_publish_pending_saves", lambda items: events.append("put"))
    connector._mooncake_store.check_async_errors.side_effect = lambda: events.append("check")
    pp_group = MagicMock()
    pp_group.barrier.side_effect = lambda: events.append("barrier")
    monkeypatch.setattr("vllm.distributed.get_pp_group", lambda: pp_group)

    finished_sending, finished_receiving = connector.get_finished(set())

    # 生产代码的控制顺序是开始提交、探测现有错误、到达 PP barrier；不强制异步 put 完成。
    # 两个断言分别约束 PP 完成信号和 flush 未调用，barrier 只是本地替身。
    assert events == ["put", "check", "barrier"]
    connector._mooncake_store.flush.assert_not_called()
    assert finished_sending == {"req"}
    assert finished_receiving is None


# 本地提交失败也需先走 PP barrier，再抛原异常，减少同一 group 其他 stage 等不到对端的风险。
# 测试使用假 group 检查回调，不能证明真实分布式故障时不会挂住。
def test_get_finished_reaches_barrier_then_propagates_put_failure(monkeypatch):
    connector = MooncakeHiddenStatesConnector.__new__(MooncakeHiddenStatesConnector)
    connector._pp_size = 2
    connector._mooncake_store = MagicMock()
    pending = _PendingSave("req", torch.tensor([1]), [2])
    metadata = MooncakeConnectorMetadata(pending_saves=[pending])
    monkeypatch.setattr(connector, "has_connector_metadata", lambda: True)
    monkeypatch.setattr(connector, "_get_connector_metadata", lambda: metadata)
    monkeypatch.setattr(
        connector,
        "_publish_pending_saves",
        MagicMock(side_effect=RuntimeError("put failed")),
    )
    pp_group = MagicMock()
    monkeypatch.setattr("vllm.distributed.get_pp_group", lambda: pp_group)

    with pytest.raises(RuntimeError, match="put failed"):
        connector.get_finished(set())

    connector._mooncake_store.check_async_errors.assert_not_called()
    connector._mooncake_store.flush.assert_not_called()
    pp_group.barrier.assert_called_once_with()


# 检查 connector 向引擎请求约定的 LBNHC 布局字符串，实际 CUDA cache 分配与布局转换未执行。
def test_latest_vllm_hidden_state_layout_is_requested():
    assert MooncakeHiddenStatesConnector.get_required_kvcache_layout(MagicMock()) == "LBNHC"
