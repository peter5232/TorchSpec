import importlib
import sys
from dataclasses import dataclass
from unittest.mock import patch

import torch

from torchspec.utils.types import InferenceOutput


@dataclass
class MockControllerArgs:
    per_dp_rank_batch_size: int = 2
    max_sample_pool_size: int = 0


# 替代 ray.remote 装饰器让控制器变为本地类；仍然运行真实分区方法。Ray actor 之间没有通信。
# 导入时替换 ray.remote，获得可本地调用的真实 AsyncTrainingController；只绕开 actor 装饰，不替换分区算法。
def _create_controller_class():
    module_name = "torchspec.controller.training_controller"
    if module_name in sys.modules:
        del sys.modules[module_name]
    with patch("ray.remote", lambda cls: cls):
        module = importlib.import_module(module_name)
        return module.AsyncTrainingController


# 模拟推理已把张量写入 Mooncake 后送回的描述信息。序列长取自 input_ids 的末维，4096 只是示例特征宽度，
# 测试只分配 Python 元数据，不构造实际隐藏状态或调用 Mooncake。
# 各用例以 seq_len 写入 input_ids 形状，这是 _seq_len 实际读取的负载依据；无需分配大特征张量。
def _make_output(data_id: str, seq_len: int) -> InferenceOutput:
    return InferenceOutput(
        data_id=data_id,
        mooncake_key=f"key-{data_id}",
        tensor_shapes={"input_ids": (1, seq_len), "hidden_states": (1, seq_len, 4096)},
        tensor_dtypes={"input_ids": torch.int64, "hidden_states": torch.bfloat16},
    )


# 固定 DP 数与每 rank 容量后构造真实控制器，用例直接调用 _partition_results，不走训练 RPC/实际推理。
def _make_controller(dp_size: int, per_dp_rank_batch_size: int):
    AsyncTrainingController = _create_controller_class()
    args = MockControllerArgs(per_dp_rank_batch_size=per_dp_rank_batch_size)
    return AsyncTrainingController(args, dp_size=dp_size)


# 单 rank 保持全部顺序；每 rank 一条时按输入顺序轮转；空输入仍为每个 rank 留一个分区。
class TestPartitionFallback:
    """When at most one sample per rank, partition is round-robin."""

    # DP=1 放入四个递增长度样本，要求一个分区且原 ID 顺序不变，检验回退分支不会无故长度排序。
    def test_single_dp_rank_keeps_all_samples_together(self):
        controller = _make_controller(dp_size=1, per_dp_rank_batch_size=4)
        results = [_make_output(f"s{i}", seq_len=100 + i) for i in range(4)]

        partitions = controller._partition_results(results)

        assert len(partitions) == 1
        assert [r.data_id for r in partitions[0]] == ["s0", "s1", "s2", "s3"]

    # 四 rank 各一条时输入长度递减，断言 ID 与 rank 顺序一致，避免进入不必要的贪心重排。
    def test_one_sample_per_rank_uses_round_robin(self):
        controller = _make_controller(dp_size=4, per_dp_rank_batch_size=1)
        results = [_make_output(f"s{i}", seq_len=1000 - 100 * i) for i in range(4)]

        partitions = controller._partition_results(results)

        assert [p[0].data_id for p in partitions] == ["s0", "s1", "s2", "s3"]

    # 空结果仍需四个空列表，调用者才能保持每个 DP rank 都有对应分区槽位。
    def test_empty_results_returns_empty_partitions(self):
        controller = _make_controller(dp_size=4, per_dp_rank_batch_size=2)

        partitions = controller._partition_results([])

        assert partitions == [[], [], [], []]

    # 五条不能均分两 rank，逐 ID 验证偶数/奇数位置分配；回退保全条目，不代表训练允许不等长 batch 数。
    def test_non_divisible_batch_falls_back_to_round_robin(self):
        # 5 results over 2 ranks: capacity would floor to 2 and the
        # greedy generator would empty out on the 5th item. Fall back
        # to round-robin instead of crashing.
        controller = _make_controller(dp_size=2, per_dp_rank_batch_size=2)
        results = [_make_output(f"s{i}", seq_len=100 + i) for i in range(5)]

        partitions = controller._partition_results(results)

        # 5 条输入轮转到 2 个 rank，允许这里形成 3+2 的分区；验证保留结果的降级行为，这个异常输入不能推出训练支持不等大的 rank batch。
        assert [r.data_id for r in partitions[0]] == ["s0", "s2", "s4"]
        assert [r.data_id for r in partitions[1]] == ["s1", "s3"]


# 正常批次必须同时满足每 rank 条数与长度负载两个约束。长度最长的样本优先放入还有容量且当前 token 总数最少的 rank。
class TestPartitionBinPacking:
    """When per-rank capacity > 1, partition balances total sequence load."""

    # 四条等长样本分两 rank，断言每侧两条；相同负载也必须遵守条数上限而非全部堆给先选 rank。
    def test_capacity_is_exactly_results_per_rank(self):
        controller = _make_controller(dp_size=2, per_dp_rank_batch_size=2)
        results = [_make_output(f"s{i}", seq_len=100) for i in range(4)]

        partitions = controller._partition_results(results)

        assert len(partitions) == 2
        assert len(partitions[0]) == 2
        assert len(partitions[1]) == 2

    # 长度 1000/800/200/100 通过真实贪心得到负载 1100 与 1000；检查的是 token 代理成本，不测 GPU 时间。
    def test_longest_first_balances_load_across_ranks(self):
        # Lengths 1000, 800, 200, 100 across dp=2 mbs=2:
        # Greedy LPT pairs 1000+100 and 800+200 (loads 1100 and 1000),
        # which is more balanced than round-robin's (1000+200, 800+100) = (1200, 900).
        controller = _make_controller(dp_size=2, per_dp_rank_batch_size=2)
        results = [
            _make_output("a", 1000),
            _make_output("b", 800),
            _make_output("c", 200),
            _make_output("d", 100),
        ]

        partitions = controller._partition_results(results)

        loads = [sum(r.tensor_shapes["input_ids"][-1] for r in p) for p in partitions]
        # 排序后只约束两侧总 token 数；哪个编号得到 1100 不重要，也没有测 GPU 用时。
        assert sorted(loads) == [1000, 1100]

    # 一条 2000 与十一条 100 分四 rank，容量均为三；同时核对 ID 多重集合，防止满容量但重复/漏派样本。
    def test_each_rank_receives_exactly_capacity_samples(self):
        # Stress test: skewed lengths must not violate per-rank capacity.
        controller = _make_controller(dp_size=4, per_dp_rank_batch_size=3)
        lengths = [2000, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100]
        results = [_make_output(f"s{i}", L) for i, L in enumerate(lengths)]

        partitions = controller._partition_results(results)

        assert len(partitions) == 4
        for p in partitions:
            assert len(p) == 3
        # Every sample is assigned exactly once.
        assigned = sorted(r.data_id for p in partitions for r in p)
        # 比较 ID 多重集合可发现丢样本或重复分配，单看每个列表长度会漏掉这两类错误。
        assert assigned == sorted(r.data_id for r in results)

    # 5000 的离群样本配七条 100，要求每 rank 四条；算法不能为追平 token 负载牺牲同步消费的条数契约。
    def test_outlier_does_not_starve_other_ranks(self):
        # One huge sample plus many small ones — the rank holding the
        # outlier should still receive `capacity` samples, not all of them.
        controller = _make_controller(dp_size=2, per_dp_rank_batch_size=4)
        results = [_make_output("big", 5000)] + [_make_output(f"s{i}", 100) for i in range(7)]

        partitions = controller._partition_results(results)

        assert len(partitions[0]) == 4
        assert len(partitions[1]) == 4

    # 同一输入列表连续分两次并比较各 rank ID 顺序，检查方法没有隐含轮转状态或随机决策。
    def test_partition_is_deterministic_for_fixed_input(self):
        controller = _make_controller(dp_size=2, per_dp_rank_batch_size=2)
        results = [_make_output(f"s{i}", L) for i, L in enumerate([300, 200, 400, 100])]

        p1 = controller._partition_results(results)
        p2 = controller._partition_results(results)

        ids1 = [[r.data_id for r in part] for part in p1]
        ids2 = [[r.data_id for r in part] for part in p2]
        assert ids1 == ids2


# 缺少 input_ids shape 或整份 shapes 都是 None 时，不能据其他张量维度猜序列长。这里断言仍能分配完，
# 断言没有直接读内部长度值，因此只能说明这些输入成功回退并保留条数。
class TestPartitionDefensiveFallback:
    """`_partition_results` should not crash when `input_ids` shape is missing."""

    # 只提供 hidden_states 元数据，真实 _seq_len 返回兜底值；断言仍得到两份各两条，不尝试读取不存在 token 形状。
    def test_missing_input_ids_shape_treated_as_zero_length(self):
        controller = _make_controller(dp_size=2, per_dp_rank_batch_size=2)
        results = [
            InferenceOutput(
                data_id=f"s{i}",
                mooncake_key=f"k{i}",
                tensor_shapes={"hidden_states": (1, 100, 4096)},  # no "input_ids"
                tensor_dtypes={"hidden_states": torch.bfloat16},
            )
            for i in range(4)
        ]

        partitions = controller._partition_results(results)

        assert len(partitions) == 2
        assert len(partitions[0]) == 2
        assert len(partitions[1]) == 2

    # 整份 shapes=None 的四项仍须全部分配；检查防御路径保留数量，未断言具体 rank 顺序或负载估计。
    def test_none_tensor_shapes_treated_as_zero_length(self):
        controller = _make_controller(dp_size=2, per_dp_rank_batch_size=2)
        results = [
            InferenceOutput(data_id=f"s{i}", mooncake_key=f"k{i}", tensor_shapes=None)
            for i in range(4)
        ]

        partitions = controller._partition_results(results)

        assert sum(len(p) for p in partitions) == 4
