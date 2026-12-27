"""Test generate_vocab_mapping and _count_token_frequencies from torchspec.data.preprocessing.

Verifies that:
  - Token counting via packed_loss_mask matches a reference implementation.
  - Only tokens where loss_mask == 1 are counted.
  - generate_vocab_mapping produces correct d2t/t2d shapes and values.
"""

from collections import Counter

import pytest
import torch

from torchspec.data.preprocessing import (
    _count_token_frequencies,
    generate_vocab_mapping,
    process_token_dict_to_mappings,
)
from torchspec.data.utils import pack_loss_mask, serialize_packed_loss_mask


# 经生产 pack/serialize 得到训练条目的字符串格式；独立参考计数直接消费原始 mask 列表。
def _make_prompts(input_ids_list, loss_mask_list):
    """Build prompts in the same format as load_conversation_dataset."""
    prompts = []
    for ids, mask in zip(input_ids_list, loss_mask_list):
        packed = pack_loss_mask(torch.tensor(mask))
        prompts.append(
            {
                "input_ids": torch.tensor(ids),
                "packed_loss_mask": serialize_packed_loss_mask(packed),
            }
        )
    return prompts


# 三条各 5 token。30、40 各监督两次，20、50、60、100 各一次；10、70、80、90 只出现在 mask=0 的位置。
@pytest.fixture
def sample_data():
    input_ids_list = [
        [10, 20, 30, 40, 50],
        [10, 20, 60, 70, 80],
        [30, 40, 50, 90, 100],
    ]
    loss_mask_list = [
        [0, 0, 1, 1, 1],
        [0, 1, 1, 0, 0],
        [1, 1, 0, 0, 1],
    ]
    return input_ids_list, loss_mask_list


# 两条序列各 10 token，分别有不相邻的监督区间，能发现区间边界偏一或只统计最后一段。
@pytest.fixture
def multi_turn_data():
    """Simulate multi-turn conversations with alternating prompt/response segments."""
    input_ids_list = [
        [1, 2, 3, 4, 5, 6, 7, 8, 9, 10],
        [11, 12, 13, 14, 15, 16, 17, 18, 19, 20],
    ]
    loss_mask_list = [
        [0, 0, 1, 1, 0, 0, 1, 1, 1, 0],
        [0, 0, 0, 1, 1, 1, 0, 0, 1, 1],
    ]
    return input_ids_list, loss_mask_list


# 直接按原始逐位置 mask 计数，不调用 pack/unpack；与生产压缩掩码扫描比较，才能独立发现区间解析偏一。
def _count_expected(input_ids_list, loss_mask_list):
    """Reference implementation: straightforward per-token counting."""
    counts = Counter()
    for ids, mask in zip(input_ids_list, loss_mask_list):
        for token_id, m in zip(ids, mask):
            if m == 1:
                counts[token_id] += 1
    return counts


# 同一个 ID 可以出现在不同位置，必须先按位置掩码筛选，再聚合其计数。
class TestCountTokenFrequencies:
    """Tests for _count_token_frequencies."""

    # 三条含重复 token 的数据经 pack/serialize 进入生产计数器；完整 Counter 比较同时保护频次和入选 token 集合。
    def test_packed_loss_mask_format(self, sample_data):
        """Counting with packed_loss_mask should match the reference."""
        input_ids_list, loss_mask_list = sample_data
        prompts = _make_prompts(input_ids_list, loss_mask_list)

        result = _count_token_frequencies(prompts)
        expected = _count_expected(input_ids_list, loss_mask_list)

        assert result == expected

    # 每条数据包含两段不相邻监督区间；与逐 token 参考比较，防止扫描器跳过前轮或把间隔 prompt 计入。
    def test_multi_turn_packed_loss_mask(self, multi_turn_data):
        """Multi-turn conversations with alternating segments should count correctly."""
        input_ids_list, loss_mask_list = multi_turn_data
        prompts = _make_prompts(input_ids_list, loss_mask_list)

        result = _count_token_frequencies(prompts)
        expected = _count_expected(input_ids_list, loss_mask_list)

        assert result == expected

    # 先扣掉也曾出现在监督区的 ID，只检查“从未被监督”的 token 不出现；同一 ID 在 mask=0 出现并不要求全局禁用它。
    def test_only_masked_tokens_counted(self, sample_data):
        """Tokens where loss_mask == 0 must not appear in the result."""
        input_ids_list, loss_mask_list = sample_data
        prompts = _make_prompts(input_ids_list, loss_mask_list)

        result = _count_token_frequencies(prompts)

        unmasked_ids = set()
        for ids, mask in zip(input_ids_list, loss_mask_list):
            for token_id, m in zip(ids, mask):
                if m == 0:
                    unmasked_ids.add(token_id)
        masked_ids = set()
        for ids, mask in zip(input_ids_list, loss_mask_list):
            for token_id, m in zip(ids, mask):
                if m == 1:
                    masked_ids.add(token_id)

        only_unmasked = unmasked_ids - masked_ids
        for token_id in only_unmasked:
            assert token_id not in result, f"Token {token_id} should not be counted (loss_mask=0)"

    # 全 0 显式忽略全部位置；紧邻的全 1 对照需要将重复的 10 计两次。
    def test_all_zeros_loss_mask(self):
        """All-zero loss_mask should produce empty counts."""
        prompts = _make_prompts([[10, 20, 30]], [[0, 0, 0]])
        result = _count_token_frequencies(prompts)
        assert len(result) == 0

    # [10,20,10] 全监督应把10计两次；生产计数不能退化成只记录唯一 ID 的集合。
    def test_all_ones_loss_mask(self):
        """All-ones loss_mask should count every token."""
        prompts = _make_prompts([[10, 20, 10]], [[1, 1, 1]])
        result = _count_token_frequencies(prompts)
        assert result == Counter({10: 2, 20: 1})

    # 把 token 容器换成普通列表，仍走同一 packed 字符串接口。
    def test_input_ids_as_list(self, sample_data):
        """input_ids stored as plain lists (not tensors) should work."""
        input_ids_list, loss_mask_list = sample_data
        prompts = []
        for ids, mask in zip(input_ids_list, loss_mask_list):
            packed = pack_loss_mask(torch.tensor(mask))
            prompts.append(
                {
                    "input_ids": ids,
                    "packed_loss_mask": serialize_packed_loss_mask(packed),
                }
            )

        result = _count_token_frequencies(prompts)
        expected = _count_expected(input_ids_list, loss_mask_list)

        assert result == expected

    # 缺失 packed mask 才视作全 1，和显式全 0 不同。
    def test_no_packed_loss_mask_defaults_to_all_ones(self):
        """When packed_loss_mask is absent, count all tokens."""
        prompts = [{"input_ids": torch.tensor([10, 20, 10])}]
        result = _count_token_frequencies(prompts)
        assert result == Counter({10: 2, 20: 1})


# 目标词表宽 200、草稿宽 5；d2t 是目标 ID 减草稿列号，t2d 是长度 200 的选择掩码。
class TestGenerateVocabMapping:
    """Tests for generate_vocab_mapping end-to-end."""

    # 目标200词、草稿5词进入真实 generate_vocab_mapping；只锁定 d2t/t2d 的长度，词义一致性由后两个测试检查。
    def test_output_shapes(self, sample_data):
        input_ids_list, loss_mask_list = sample_data
        prompts = _make_prompts(input_ids_list, loss_mask_list)

        target_vocab_size = 200
        draft_vocab_size = 5

        d2t, t2d = generate_vocab_mapping(
            prompts=prompts,
            target_vocab_size=target_vocab_size,
            draft_vocab_size=draft_vocab_size,
        )

        assert d2t.shape == (draft_vocab_size,)
        assert t2d.shape == (target_vocab_size,)

    # arange(5)+d2t 应还原严格递增的范围内 ID；此处未锁定同频时选哪一个。
    def test_d2t_maps_correctly(self, sample_data):
        """d2t[i] + i should give the target token id for draft token i."""
        input_ids_list, loss_mask_list = sample_data
        prompts = _make_prompts(input_ids_list, loss_mask_list)

        target_vocab_size = 200
        draft_vocab_size = 5

        d2t, t2d = generate_vocab_mapping(
            prompts=prompts,
            target_vocab_size=target_vocab_size,
            draft_vocab_size=draft_vocab_size,
        )

        target_ids = torch.arange(draft_vocab_size) + d2t
        assert torch.all(target_ids[1:] > target_ids[:-1])
        assert torch.all(target_ids >= 0)
        assert torch.all(target_ids < target_vocab_size)

    # t2d 中恰好 5 个 True，且每个恢复出的 ID 都为 True，才能排除额外入选列。
    def test_t2d_consistency_with_d2t(self, sample_data):
        """t2d should mark exactly the target ids that d2t maps to."""
        input_ids_list, loss_mask_list = sample_data
        prompts = _make_prompts(input_ids_list, loss_mask_list)

        target_vocab_size = 200
        draft_vocab_size = 5

        d2t, t2d = generate_vocab_mapping(
            prompts=prompts,
            target_vocab_size=target_vocab_size,
            draft_vocab_size=draft_vocab_size,
        )

        target_ids = torch.arange(draft_vocab_size) + d2t
        assert t2d.sum() == draft_vocab_size
        for tid in target_ids:
            assert t2d[tid], f"t2d[{tid}] should be True"


# 直接给 Counter，跳过序列扫描。10、20、30 对应 d2t=[10,19,28]，断言按集合核对还原的 ID。
class TestProcessTokenDictToMappings:
    """Tests for process_token_dict_to_mappings."""

    # 直接 Counter(10:5,20:3,30:1) 跳过采样扫描；恢复 arange+d2t 后必须恰好得到这三词，防止把 offset 当绝对 ID。
    def test_basic(self):
        token_dict = Counter({10: 5, 20: 3, 30: 1})
        d2t, t2d = process_token_dict_to_mappings(
            token_dict, draft_vocab_size=3, target_vocab_size=50
        )

        assert d2t.shape == (3,)
        assert t2d.shape == (50,)

        target_ids = torch.arange(3) + d2t
        assert set(target_ids.tolist()) == {10, 20, 30}

    # 只有 ID 100 有非零计数时从 0…3 补零频项；这个断言只锁定长度和 True 数。
    def test_fills_missing_when_fewer_unique_tokens(self):
        token_dict = Counter({100: 5})
        d2t, t2d = process_token_dict_to_mappings(
            token_dict, draft_vocab_size=4, target_vocab_size=200
        )

        assert d2t.shape == (4,)
        assert t2d.sum() == 4


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
