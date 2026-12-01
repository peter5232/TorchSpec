"""Tests for Mooncake capacity handling and backpressure mechanism.

Tests cover:
- estimate_tensor_bytes utility function
- AsyncTrainingController pool byte tracking
- Backpressure integration between controller and inference manager
"""

import threading
from dataclasses import dataclass
from unittest.mock import patch

import pytest
import torch

from torchspec.utils.memory import estimate_tensor_bytes


# 仅从 shape 与 dtype 估算元素载荷字节，不分配对应的模型张量。单张量例刻画各 dtype 的元素宽度，
# 例如 BF16 [1,128,4096] 需要 1,048,576 字节，bool 每元素 1 字节，不按 bit 压缩。
class TestEstimateTensorBytes:
    """Tests for estimate_tensor_bytes utility function."""

    def test_single_tensor_float32(self):
        shapes = {"hidden": (1, 128, 4096)}
        dtypes = {"hidden": torch.float32}
        expected = 1 * 128 * 4096 * 4
        assert estimate_tensor_bytes(shapes, dtypes) == expected

    def test_single_tensor_float16(self):
        shapes = {"hidden": (1, 128, 4096)}
        dtypes = {"hidden": torch.float16}
        expected = 1 * 128 * 4096 * 2
        assert estimate_tensor_bytes(shapes, dtypes) == expected

    def test_single_tensor_bfloat16(self):
        shapes = {"hidden": (1, 128, 4096)}
        dtypes = {"hidden": torch.bfloat16}
        expected = 1 * 128 * 4096 * 2
        assert estimate_tensor_bytes(shapes, dtypes) == expected

    def test_single_tensor_int64(self):
        shapes = {"input_ids": (1, 512)}
        dtypes = {"input_ids": torch.int64}
        expected = 1 * 512 * 8
        assert estimate_tensor_bytes(shapes, dtypes) == expected

    def test_single_tensor_int32(self):
        shapes = {"labels": (1, 512)}
        dtypes = {"labels": torch.int32}
        expected = 1 * 512 * 4
        assert estimate_tensor_bytes(shapes, dtypes) == expected

    def test_single_tensor_bool(self):
        shapes = {"mask": (1, 512)}
        dtypes = {"mask": torch.bool}
        expected = 1 * 512 * 1
        assert estimate_tensor_bytes(shapes, dtypes) == expected

    # 总量逐张量加和。logits 的 32000 是词表宽度、input_ids 无特征维，各自必须用对应 dtype 字节数。
    def test_multiple_tensors(self):
        shapes = {
            "hidden": (1, 128, 4096),
            "logits": (1, 128, 32000),
            "input_ids": (1, 128),
        }
        dtypes = {
            "hidden": torch.bfloat16,
            "logits": torch.float32,
            "input_ids": torch.int64,
        }
        expected = 1 * 128 * 4096 * 2 + 1 * 128 * 32000 * 4 + 1 * 128 * 8
        assert estimate_tensor_bytes(shapes, dtypes) == expected

    # 未标 dtype 走 2 字节估算；后续也检查字符串 dtype、空字典的零值与大形状。没有测真实 allocator、对齐或网络开销。
    def test_missing_dtype_defaults_to_bfloat16(self):
        shapes = {"hidden": (1, 128, 4096)}
        dtypes = {}
        expected = 1 * 128 * 4096 * 2
        assert estimate_tensor_bytes(shapes, dtypes) == expected

    def test_string_dtype_float32(self):
        shapes = {"hidden": (1, 128, 4096)}
        dtypes = {"hidden": "float32"}
        expected = 1 * 128 * 4096 * 4
        assert estimate_tensor_bytes(shapes, dtypes) == expected

    def test_string_dtype_bfloat16(self):
        shapes = {"hidden": (1, 128, 4096)}
        dtypes = {"hidden": "bfloat16"}
        expected = 1 * 128 * 4096 * 2
        assert estimate_tensor_bytes(shapes, dtypes) == expected

    def test_empty_shapes(self):
        assert estimate_tensor_bytes({}, {}) == 0

    def test_large_tensor(self):
        shapes = {"weights": (8192, 8192)}
        dtypes = {"weights": torch.float32}
        expected = 8192 * 8192 * 4
        assert estimate_tensor_bytes(shapes, dtypes) == expected

    def test_scalar_tensor(self):
        shapes = {"loss": (1,)}
        dtypes = {"loss": torch.float32}
        expected = 1 * 4
        assert estimate_tensor_bytes(shapes, dtypes) == expected

    def test_high_dimensional_tensor(self):
        shapes = {"attention": (2, 32, 128, 128)}
        dtypes = {"attention": torch.float16}
        expected = 2 * 32 * 128 * 128 * 2
        assert estimate_tensor_bytes(shapes, dtypes) == expected


@dataclass
class MockControllerArgs:
    """Mock args for AsyncTrainingController."""

    per_dp_rank_batch_size: int = 4
    max_sample_pool_size: int = 0


def _create_mock_inference_output(
    data_id: str,
    mooncake_key: str,
    tensor_shapes: dict,
    tensor_dtypes: dict,
):
    """Create a mock InferenceOutput."""
    from torchspec.utils.types import InferenceOutput

    return InferenceOutput(
        data_id=data_id,
        mooncake_key=mooncake_key,
        tensor_shapes=tensor_shapes,
        tensor_dtypes=tensor_dtypes,
    )


# 仅绕开 ray.remote 装饰，直接调用本地 AsyncTrainingController。用张量描述而非存储内容驱动池计数，
# 这里无法测跨进程背压时延、实际 Mooncake 空间占用或网络吞吐。
def _create_controller_class():
    """Import and return un-decorated AsyncTrainingController class."""
    import importlib
    import sys

    module_name = "torchspec.controller.training_controller"
    if module_name in sys.modules:
        del sys.modules[module_name]

    with patch("ray.remote", lambda cls: cls):
        module = importlib.import_module(module_name)
        return module.AsyncTrainingController


# 结果到达时把该请求所有张量的估算字节加到结果池。除直接 getter 外也校验 push 的返回值代表累计量。
class TestAsyncTrainingControllerPoolBytes:
    """Tests for pool byte tracking in AsyncTrainingController."""

    def _create_controller(self, per_dp_rank_batch_size: int = 4):
        """Create controller without Ray remote decorator."""
        AsyncTrainingController = _create_controller_class()
        args = MockControllerArgs(per_dp_rank_batch_size=per_dp_rank_batch_size)
        return AsyncTrainingController(args, dp_size=1)

    def test_initial_pool_bytes_is_zero(self):
        controller = self._create_controller()
        assert controller.get_pool_bytes() == 0

    def test_push_single_result_updates_bytes(self):
        controller = self._create_controller()

        result = _create_mock_inference_output(
            data_id="test-001",
            mooncake_key="key-001",
            tensor_shapes={"hidden": (1, 128, 4096)},
            tensor_dtypes={"hidden": torch.bfloat16},
        )

        returned_bytes = controller.push_inference_results([result])
        expected_bytes = 1 * 128 * 4096 * 2

        assert returned_bytes == expected_bytes
        assert controller.get_pool_bytes() == expected_bytes

    def test_push_multiple_results_accumulates_bytes(self):
        controller = self._create_controller()

        results = [
            _create_mock_inference_output(
                data_id=f"test-{i}",
                mooncake_key=f"key-{i}",
                tensor_shapes={"hidden": (1, 128, 4096)},
                tensor_dtypes={"hidden": torch.bfloat16},
            )
            for i in range(3)
        ]

        returned_bytes = controller.push_inference_results(results)
        expected_bytes = 3 * (1 * 128 * 4096 * 2)

        assert returned_bytes == expected_bytes
        assert controller.get_pool_bytes() == expected_bytes

    def test_push_results_with_different_shapes(self):
        controller = self._create_controller()

        results = [
            _create_mock_inference_output(
                data_id="test-0",
                mooncake_key="key-0",
                tensor_shapes={"hidden": (1, 128, 4096)},
                tensor_dtypes={"hidden": torch.bfloat16},
            ),
            _create_mock_inference_output(
                data_id="test-1",
                mooncake_key="key-1",
                tensor_shapes={"hidden": (1, 256, 4096)},
                tensor_dtypes={"hidden": torch.bfloat16},
            ),
        ]

        returned_bytes = controller.push_inference_results(results)
        expected_bytes = (1 * 128 * 4096 * 2) + (1 * 256 * 4096 * 2)

        assert returned_bytes == expected_bytes

    def test_push_results_with_multiple_tensors_per_sample(self):
        controller = self._create_controller()

        result = _create_mock_inference_output(
            data_id="test-0",
            mooncake_key="key-0",
            tensor_shapes={
                "hidden": (1, 128, 4096),
                "logits": (1, 128, 32000),
            },
            tensor_dtypes={
                "hidden": torch.bfloat16,
                "logits": torch.float32,
            },
        )

        returned_bytes = controller.push_inference_results([result])
        expected_bytes = (1 * 128 * 4096 * 2) + (1 * 128 * 32000 * 4)

        assert returned_bytes == expected_bytes

    def test_push_results_returns_cumulative_bytes(self):
        controller = self._create_controller()

        result1 = _create_mock_inference_output(
            data_id="test-0",
            mooncake_key="key-0",
            tensor_shapes={"hidden": (1, 128, 4096)},
            tensor_dtypes={"hidden": torch.bfloat16},
        )

        result2 = _create_mock_inference_output(
            data_id="test-1",
            mooncake_key="key-1",
            tensor_shapes={"hidden": (1, 256, 4096)},
            tensor_dtypes={"hidden": torch.bfloat16},
        )

        bytes1 = controller.push_inference_results([result1])
        bytes2 = controller.push_inference_results([result2])

        expected_bytes1 = 1 * 128 * 4096 * 2
        # 后一次 push 返回旧数据的字节加新数据的字节，避免生产者把单次增量误当作池当前总量。
        expected_bytes2 = expected_bytes1 + (1 * 256 * 4096 * 2)

        assert bytes1 == expected_bytes1
        assert bytes2 == expected_bytes2


# 训练分发从结果池取出一批。这里从池计数减去被取出的 payload 大小，不能据此认为 Mooncake 中键已经被消费者删除。
class TestAsyncTrainingControllerDispatchDecreasesBytes:
    """Tests that dispatch reduces pool bytes."""

    def _create_controller(self, per_dp_rank_batch_size: int = 2):
        AsyncTrainingController = _create_controller_class()
        args = MockControllerArgs(per_dp_rank_batch_size=per_dp_rank_batch_size)
        return AsyncTrainingController(args, dp_size=1)

    def test_dispatch_reduces_pool_bytes(self):
        controller = self._create_controller(per_dp_rank_batch_size=2)

        results = [
            _create_mock_inference_output(
                data_id=f"test-{i}",
                mooncake_key=f"key-{i}",
                tensor_shapes={"hidden": (1, 128, 4096)},
                tensor_dtypes={"hidden": torch.bfloat16},
            )
            for i in range(4)
        ]

        controller.push_inference_results(results)
        initial_bytes = controller.get_pool_bytes()
        per_sample_bytes = 1 * 128 * 4096 * 2

        assert initial_bytes == 4 * per_sample_bytes

        dispatched = controller.try_dispatch_batch()
        assert dispatched is True

        remaining_bytes = controller.get_pool_bytes()
        assert remaining_bytes == 2 * per_sample_bytes

    def test_dispatch_removes_correct_bytes_for_varying_sizes(self):
        controller = self._create_controller(per_dp_rank_batch_size=2)

        results = [
            _create_mock_inference_output(
                data_id="test-0",
                mooncake_key="key-0",
                tensor_shapes={"hidden": (1, 128, 4096)},
                tensor_dtypes={"hidden": torch.bfloat16},
            ),
            _create_mock_inference_output(
                data_id="test-1",
                mooncake_key="key-1",
                tensor_shapes={"hidden": (1, 256, 4096)},
                tensor_dtypes={"hidden": torch.bfloat16},
            ),
            _create_mock_inference_output(
                data_id="test-2",
                mooncake_key="key-2",
                tensor_shapes={"hidden": (1, 512, 4096)},
                tensor_dtypes={"hidden": torch.bfloat16},
            ),
        ]

        controller.push_inference_results(results)

        bytes_sample0 = 1 * 128 * 4096 * 2
        bytes_sample1 = 1 * 256 * 4096 * 2
        bytes_sample2 = 1 * 512 * 4096 * 2

        initial_bytes = controller.get_pool_bytes()
        assert initial_bytes == bytes_sample0 + bytes_sample1 + bytes_sample2

        controller.try_dispatch_batch()

        remaining_bytes = controller.get_pool_bytes()
        # 异长样本 128、256、512 按次到达，先派两条时恰好剩最后一条的字节；乘批大小乘平均值会出错。
        assert remaining_bytes == bytes_sample2

    def test_dispatch_all_samples_returns_zero_bytes(self):
        controller = self._create_controller(per_dp_rank_batch_size=2)

        results = [
            _create_mock_inference_output(
                data_id=f"test-{i}",
                mooncake_key=f"key-{i}",
                tensor_shapes={"hidden": (1, 128, 4096)},
                tensor_dtypes={"hidden": torch.bfloat16},
            )
            for i in range(2)
        ]

        controller.push_inference_results(results)
        controller.try_dispatch_batch()

        assert controller.get_pool_bytes() == 0

    # 六条等长样本、两条一拨，依次只剩 4、2、0 条对应的字节量，检查多次派发不产生负数或丢计量。
    def test_multiple_dispatches_reduce_bytes_correctly(self):
        controller = self._create_controller(per_dp_rank_batch_size=2)

        results = [
            _create_mock_inference_output(
                data_id=f"test-{i}",
                mooncake_key=f"key-{i}",
                tensor_shapes={"hidden": (1, 128, 4096)},
                tensor_dtypes={"hidden": torch.bfloat16},
            )
            for i in range(6)
        ]

        controller.push_inference_results(results)
        per_sample_bytes = 1 * 128 * 4096 * 2

        assert controller.get_pool_bytes() == 6 * per_sample_bytes

        controller.try_dispatch_batch()
        assert controller.get_pool_bytes() == 4 * per_sample_bytes

        controller.try_dispatch_batch()
        assert controller.get_pool_bytes() == 2 * per_sample_bytes

        controller.try_dispatch_batch()
        assert controller.get_pool_bytes() == 0

    # 只到达两条但批大小为四时，返回 False 且字节守恒。空转不能假装完成任务或扣减未取出的数据。
    def test_failed_dispatch_does_not_change_bytes(self):
        controller = self._create_controller(per_dp_rank_batch_size=4)

        results = [
            _create_mock_inference_output(
                data_id=f"test-{i}",
                mooncake_key=f"key-{i}",
                tensor_shapes={"hidden": (1, 128, 4096)},
                tensor_dtypes={"hidden": torch.bfloat16},
            )
            for i in range(2)
        ]

        controller.push_inference_results(results)
        initial_bytes = controller.get_pool_bytes()

        dispatched = controller.try_dispatch_batch()
        assert dispatched is False
        assert controller.get_pool_bytes() == initial_bytes


# 真实本地线程同时推送，检查并发后的池计数守恒。只观察合并后的计数，不复现 Ray 或网络乱序。
class TestPoolBytesThreadSafety:
    """Tests for thread safety of pool byte tracking."""

    def _create_controller(self, per_dp_rank_batch_size: int = 4):
        AsyncTrainingController = _create_controller_class()
        args = MockControllerArgs(per_dp_rank_batch_size=per_dp_rank_batch_size)
        return AsyncTrainingController(args, dp_size=1)

    def test_concurrent_pushes_maintain_consistency(self):
        controller = self._create_controller()
        num_threads = 4
        samples_per_thread = 10
        per_sample_bytes = 1 * 128 * 4096 * 2

        def push_samples(thread_id: int):
            for i in range(samples_per_thread):
                result = _create_mock_inference_output(
                    data_id=f"thread-{thread_id}-sample-{i}",
                    mooncake_key=f"key-{thread_id}-{i}",
                    tensor_shapes={"hidden": (1, 128, 4096)},
                    tensor_dtypes={"hidden": torch.bfloat16},
                )
                controller.push_inference_results([result])

        threads = [threading.Thread(target=push_samples, args=(i,)) for i in range(num_threads)]

        for t in threads:
            t.start()
        for t in threads:
            t.join()

        expected_total = num_threads * samples_per_thread * per_sample_bytes
        assert controller.get_pool_bytes() == expected_total
        assert controller.get_pool_size() == num_threads * samples_per_thread


# 没有 shape 或 shape 为 None 时没有可估算载荷。结果仍按样本条数计数，不能把零字节当作没有结果。
class TestEmptyTensorShapes:
    """Tests for edge cases with empty tensor shapes."""

    def _create_controller(self, per_dp_rank_batch_size: int = 2):
        AsyncTrainingController = _create_controller_class()
        args = MockControllerArgs(per_dp_rank_batch_size=per_dp_rank_batch_size)
        return AsyncTrainingController(args, dp_size=1)

    def test_push_result_with_empty_shapes(self):
        controller = self._create_controller()

        result = _create_mock_inference_output(
            data_id="test-0",
            mooncake_key="key-0",
            tensor_shapes={},
            tensor_dtypes={},
        )

        returned_bytes = controller.push_inference_results([result])
        assert returned_bytes == 0
        assert controller.get_pool_bytes() == 0
        assert controller.get_pool_size() == 1

    def test_push_result_with_none_shapes(self):
        from torchspec.utils.types import InferenceOutput

        controller = self._create_controller()

        result = InferenceOutput(
            data_id="test-0",
            mooncake_key="key-0",
            tensor_shapes=None,
            tensor_dtypes=None,
        )

        returned_bytes = controller.push_inference_results([result])
        assert returned_bytes == 0
        assert controller.get_pool_size() == 1


# eval 与 train 共享容量观察，但有独立的池和队列。用预构造 eval ID 让真实控制器将收到的元数据送进 eval 路径。
class TestEvalDispatch:
    """Tests for eval dispatch pipeline in AsyncTrainingController."""

    def _create_controller(self, per_dp_rank_batch_size=4, max_sample_pool_size=4, dp_size=4):
        AsyncTrainingController = _create_controller_class()
        args = MockControllerArgs(
            per_dp_rank_batch_size=per_dp_rank_batch_size,
            max_sample_pool_size=max_sample_pool_size,
        )
        return AsyncTrainingController(args, dp_size=dp_size)

    def _setup_eval_and_push(self, controller, num_samples):
        """Set up eval dataset, push all inference results, return the eval data_ids."""
        dataset = [{"prompt": f"eval prompt {i}", "data_id": f"s{i}"} for i in range(num_samples)]
        eval_entries = controller._build_eval_entries(dataset)
        controller._eval_expected_count = num_samples
        controller._eval_dispatched_samples = 0
        with controller._prompt_lock:
            controller.prompt_buffer.extendleft(reversed(eval_entries))

        eval_data_ids = sorted(controller._eval_data_ids)
        results = [
            _create_mock_inference_output(
                data_id=data_id,
                mooncake_key=f"mc_{data_id}",
                tensor_shapes={"hidden": (1, 128, 4096)},
                tensor_dtypes={"hidden": torch.bfloat16},
            )
            for data_id in eval_data_ids
        ]
        controller.push_inference_results(results)
        return eval_data_ids

    def test_get_pool_size_includes_eval(self):
        controller = self._create_controller()

        train_results = [
            _create_mock_inference_output(
                data_id=f"train-{i}",
                mooncake_key=f"key-train-{i}",
                tensor_shapes={"hidden": (1, 128, 4096)},
                tensor_dtypes={"hidden": torch.bfloat16},
            )
            for i in range(2)
        ]
        controller.push_inference_results(train_results)

        self._setup_eval_and_push(controller, 3)

        # 池总条数包括 2 条 train 与 3 条 eval，另有用例保证评估结果并不进入训练池。
        assert controller.get_pool_size() == 2 + 3

    def test_try_dispatch_eval_batch_happy_path(self):
        controller = self._create_controller(max_sample_pool_size=4)
        self._setup_eval_and_push(controller, 4)

        assert controller.try_dispatch_eval_batch() is True

        from torchspec.training.data_fetcher import TrainSample

        for q in controller.eval_queues:
            sample = q.get(timeout=5)
            assert isinstance(sample, TrainSample)

    def test_try_dispatch_eval_batch_insufficient_samples(self):
        controller = self._create_controller(max_sample_pool_size=4)
        self._setup_eval_and_push(controller, 2)

        assert controller.try_dispatch_eval_batch() is False

    def test_finalize_eval_dispatch_all_arrived_and_drained(self):
        controller = self._create_controller(max_sample_pool_size=4, dp_size=4)
        self._setup_eval_and_push(controller, 4)

        assert controller.try_dispatch_eval_batch() is True
        controller.finalize_eval_dispatch()

        assert controller.get_eval_pool_size() == 0
        assert len(controller._eval_data_ids) == 0
        assert controller._eval_expected_count == 0

    # 计划收 8 个结果只注入了 4 个，虽然第一个完整批已可派发，仍不能 finalize 这轮评估。
    def test_finalize_eval_dispatch_fails_when_still_in_flight(self):
        controller = self._create_controller(max_sample_pool_size=4)

        dataset = [{"prompt": f"eval prompt {i}", "data_id": f"s{i}"} for i in range(8)]
        eval_entries = controller._build_eval_entries(dataset)
        controller._eval_expected_count = 8
        controller._eval_dispatched_samples = 0
        with controller._prompt_lock:
            controller.prompt_buffer.extendleft(reversed(eval_entries))

        partial_ids = sorted(controller._eval_data_ids)[:4]
        results = [
            _create_mock_inference_output(
                data_id=data_id,
                mooncake_key=f"mc_{data_id}",
                tensor_shapes={"hidden": (1, 128, 4096)},
                tensor_dtypes={"hidden": torch.bfloat16},
            )
            for data_id in partial_ids
        ]
        controller.push_inference_results(results)

        assert controller.try_dispatch_eval_batch() is True
        with pytest.raises(AssertionError, match="before all samples arrived"):
            controller.finalize_eval_dispatch()

    # 6 条全部到达且 DP=4 时只派出一整批，2 条尾数在 finalize 时清理，并重置评估身份和计数。
    def test_finalize_eval_dispatch_drops_remainder(self):
        controller = self._create_controller(max_sample_pool_size=4, dp_size=4)
        self._setup_eval_and_push(controller, 6)

        controller.try_dispatch_eval_batch()

        assert controller.get_eval_pool_size() == 2
        assert len(controller._eval_data_ids) > 0

        controller.finalize_eval_dispatch()

        assert controller.get_eval_pool_size() == 0
        assert len(controller._eval_data_ids) == 0
        assert controller._eval_expected_count == 0
        assert controller._eval_dispatched_samples == 0

    def test_eval_does_not_contaminate_training_pool(self):
        controller = self._create_controller()
        self._setup_eval_and_push(controller, 4)

        assert len(controller.sample_pool) == 0
        assert len(controller.eval_pool) == 4


# 控制器本地集成：7 条、DP=2 → 三拨共六条，每个 rank 队列有三份 TrainSample，余一条清理。
# 该例一次注入全部推理结果，无法证明真实生产端按池容量分块提交。
class TestEvalEndToEnd:
    """End-to-end eval flow: submit chunks → push results → dispatch batches → finalize."""

    def _create_controller(self, max_sample_pool_size=2, dp_size=2):
        AsyncTrainingController = _create_controller_class()
        args = MockControllerArgs(
            per_dp_rank_batch_size=4,
            max_sample_pool_size=max_sample_pool_size,
        )
        return AsyncTrainingController(args, dp_size=dp_size)

    def test_full_chunked_drain(self):
        controller = self._create_controller(max_sample_pool_size=2)

        num_samples = 7
        dataset = [{"prompt": f"eval prompt {i}", "data_id": f"e{i}"} for i in range(num_samples)]
        eval_entries = controller._build_eval_entries(dataset)
        controller._eval_expected_count = num_samples
        controller._eval_dispatched_samples = 0
        with controller._prompt_lock:
            controller.prompt_buffer.extendleft(reversed(eval_entries))

        eval_data_ids = sorted(controller._eval_data_ids)
        results = [
            _create_mock_inference_output(
                data_id=data_id,
                mooncake_key=f"mc_{data_id}",
                tensor_shapes={"hidden": (1, 128, 4096)},
                tensor_dtypes={"hidden": torch.bfloat16},
            )
            for data_id in eval_data_ids
        ]
        controller.push_inference_results(results)

        dispatched_count = 0
        while controller.try_dispatch_eval_batch():
            dispatched_count += 1

        assert dispatched_count == 3
        assert controller._eval_dispatched_samples == 6

        assert controller.get_eval_pool_size() == 1

        controller.finalize_eval_dispatch()

        assert controller.get_eval_pool_size() == 0
        assert len(controller._eval_data_ids) == 0
        assert controller._eval_expected_count == 0
        assert controller._eval_dispatched_samples == 0

        from torchspec.training.data_fetcher import TrainSample

        for q in controller.eval_queues:
            for _ in range(3):
                sample = q.get(timeout=5)
                assert isinstance(sample, TrainSample)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
