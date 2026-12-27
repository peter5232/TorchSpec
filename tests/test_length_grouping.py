"""Tests for length grouping."""

import importlib
import sys
from dataclasses import dataclass
from unittest.mock import patch

import pytest
import torch

from torchspec.data.utils import length_grouped_order, sample_length_hint


# 构造只有 data_id/seq_len 的离线式描述，后续排序只看长度提示，不需要 tokenizer 或大张量。
def samples(*lengths):
    return [{"data_id": f"s{i}", "seq_len": n} for i, n in enumerate(lengths)]


# 用生产 sample_length_hint 读取列表，作为各排序断言的统一观察口，避免测试私自读取另一种长度字段。
def lengths_of(entries):
    return [sample_length_hint(e) for e in entries]


# 离线回放提供 seq_len，已 tokenize 的样本直接数 token，推迟 tokenize 的样本只能用字符数估长度。
# 同时提供 ID 和 prompt 时取 ID 长度。字符数在此只用于分组，无法保证和模型的 token 数相同。
# 三类样本分别覆盖离线长度、真实 CPU token 数和延迟分词字符数；第二例同时提供 prompt，验证 ID 优先。
@pytest.mark.parametrize(
    "sample, expected",
    [
        ({"seq_len": 512}, 512),  # offline replay row
        ({"input_ids": torch.zeros(128), "formatted_prompt": "ignored"}, 128),  # tokenized
        ({"formatted_prompt": "hello"}, 5),  # defer_tokenization: chars stand in
    ],
)
def test_length_hint_reads_whichever_field_is_present(sample, expected):
    assert sample_length_hint(sample) == expected


# 把 [1, 2, 100, 3] 切成两个连续窗口，各自降序为 [2, 1] 和 [100, 3]。100 留在第二个窗口。
# 窗口 2 的真实 length_grouped_order 应只重排各窗口，100 留在第二段，防止实现误做全局排序。
def test_sorts_longest_first_within_each_chunk():
    # Chunks are positional, so the 100 in the second chunk stays there.
    assert lengths_of(length_grouped_order(samples(1, 2, 100, 3), 2)) == [2, 1, 100, 3]


# 最后不足一个窗口的 [9, 5] 也参与局部排序。此对尾项本身已降序，单靠这条断言不能发现尾部未排序。
# 六条输入配窗口 4，核对前四条降序及尾部保留；尾两条已降序，覆盖尾项不丢失但不能独立证明尾项会排序。
def test_trailing_partial_chunk_is_sorted_too():
    assert lengths_of(length_grouped_order(samples(1, 2, 3, 4, 9, 5), 4)) == [4, 3, 2, 1, 9, 5]


# 窗口远大于三条输入时只有一个窗口，等价于对整个列表降序排列。
# 窗口 1024 大于三条样本，要求 [1,5,3]→[5,3,1]，验证越过末尾仍处理完整剩余段。
def test_small_dataset_becomes_a_full_sort():
    assert lengths_of(length_grouped_order(samples(1, 5, 3), 1024)) == [5, 3, 1]


# 0 和 1 都保持原始顺序，分别覆盖关闭分组与每个窗口只有一条记录。
# 分别以 0/1 调生产排序入口，结果值应保持输入顺序；这里没有断言返回列表与输入是同一对象。
@pytest.mark.parametrize("group_size", [0, 1])
def test_group_size_of_one_or_less_disables_grouping(group_size):
    entries = samples(1, 5, 3)
    assert length_grouped_order(entries, group_size) == entries


# 调用方会跨 epoch 复用数据，分组后原列表的 1、5、3 顺序仍保留。
# 忽略排序返回值后再检查原列表，保护 controller 跨 epoch 复用数据时不被原地排序污染。
def test_leaves_the_input_list_untouched():
    entries = samples(1, 5, 3)
    length_grouped_order(entries, 3)
    assert lengths_of(entries) == [1, 5, 3]


# 600 条模运算长度构成离散分布，128 项局部分组后每四条跨度应明显下降；这是确定性代理指标，非真实性能压测。
def test_groups_similar_lengths_into_neighbouring_dispatches():
    # The property that matters: a dispatch-sized window should span a narrow
    # range of lengths after grouping.
    entries = samples(*((i * 37) % 1000 for i in range(600)))

    # 每次 dispatch 取连续 4 条，用 max(length)-min(length) 估计长度不齐。断言平均跨度降低到五分之一以下，
    # 只测此人工长度分布上的邻近性，不测 padding 总量、显存峰值或吞吐。
    # 把固定 600 项按 dispatch=4 切片，平均每片极差作为 padding 不齐的粗略度量，供分组前后比较。
    def mean_spread(ordered, dispatch=4):
        windows = [lengths_of(ordered[i : i + dispatch]) for i in range(0, 600, dispatch)]
        return sum(max(w) - min(w) for w in windows) / len(windows)

    assert mean_spread(length_grouped_order(entries, 128)) < mean_spread(entries) / 5


# --- controller wiring ------------------------------------------------------


@dataclass
class MockArgs:
    per_dp_rank_batch_size: int = 1
    max_sample_pool_size: int = 0
    seed: int = 0
    shuffle_dataset: bool = True
    length_group_size: int = 8


# 只去掉 Ray 的远程类包装，在本进程实例化真实控制器。直接塞入带长度提示的小数据集，省去数据读取、推理与 RPC。
# 绕开 Ray actor 装饰后运行真实 _prepare_dataset，替身只提供配置与存储数据，不替换 shuffle/长度排序。
def controller(dataset, **overrides):
    module_name = "torchspec.controller.training_controller"
    sys.modules.pop(module_name, None)
    with patch("ray.remote", lambda cls: cls):
        module = importlib.import_module(module_name)
    actor = module.AsyncTrainingController(MockArgs(**overrides), dp_size=2)
    actor._stored_dataset = dataset
    return actor


SHUFFLE_ME = samples(*((i * 13) % 100 for i in range(32)))


# 把准备结果按 8 条切段并检查每段长度降序。此断言固定最终局部顺序，同一文件的 epoch 测试补充随机成员变化。
# 真实控制器输出 32 项，各连续八项按长度降序；检查局部排序接线，不单靠此断言证明 shuffle 成员分布。
def test_grouping_runs_after_the_shuffle():
    data = controller(SHUFFLE_ME)._prepare_dataset()

    assert len(data) == 32
    for start in range(0, 32, 8):
        chunk = lengths_of(data[start : start + 8])
        assert chunk == sorted(chunk, reverse=True)


# 同 seed 的两个控制器只改变 length_group_size，输出长度序列应不同，验证关闭开关确实影响准备路径。
def test_disabled_grouping_leaves_the_shuffled_order():
    grouped = controller(SHUFFLE_ME)._prepare_dataset()
    plain = controller(SHUFFLE_ME, length_group_size=0)._prepare_dataset()
    assert lengths_of(grouped) != lengths_of(plain)


# 训练中途恢复按已消费记录数切片，因此同 seed、同 epoch 两次创建控制器要得到相同的 data_id 顺序。
# 分别构造同配置控制器并比完整 ID 顺序，保护 resume 能根据 seed+epoch 重建输入游标。
def test_same_epoch_rebuilds_the_same_order():
    # Mid-epoch resume slices this order, so it has to be reproducible.
    first = controller(SHUFFLE_ME)._prepare_dataset()
    second = controller(SHUFFLE_ME)._prepare_dataset()
    assert [e["data_id"] for e in first] == [e["data_id"] for e in second]


# 先完成 shuffle 与分组，再跳过已消费的前 10 条。先切输入再排序会重新划分分组窗口。
# 比较 skip=10 与完整结果的后缀，约束跳过发生在 shuffle/分组之后，而不是先截原数据。
def test_skip_slices_the_grouped_order():
    actor = controller(SHUFFLE_ME)
    assert actor._prepare_dataset(skip=10) == actor._prepare_dataset()[10:]


# 固定输入和 seed，只改 epoch，比较第一个窗口内的样本集合，避免只测到同一批样本的重排。
# 只改变 epoch 并比首八项 ID 集合，检查随机成员变化，避免同一窗口仅内部重排伪装新 epoch。
def test_each_epoch_groups_different_samples_together():
    actor = controller(SHUFFLE_ME)
    epoch0 = actor._prepare_dataset()
    actor._dataset_epoch = 1
    epoch1 = actor._prepare_dataset()

    assert {e["data_id"] for e in epoch0[:8]} != {e["data_id"] for e in epoch1[:8]}
