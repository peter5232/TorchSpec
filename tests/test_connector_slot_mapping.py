"""Unit tests for slot-mapping and chunked prefill in MooncakeHiddenStatesConnector.

Tests _slot_mapping_from_block_ids (the sole slot-mapping strategy, matching
upstream's design of always computing from block_ids) and _extract_from_kv_cache.
"""

import pytest
import torch

from torchspec.inference.engine.mooncake_hidden_states_connector import (
    _extract_from_kv_cache,
    _slot_mapping_from_block_ids,
)


# 物理页的编号由引擎调度器分配。序列 position 按 block_ids 的顺序展开，物理 slot = 页号 × 每页 token 数 + 页内偏移。
class TestSlotMappingFromBlockIds:
    # 页号 5、页长 4，起点为 20；逐元素比较 int64 索引，保护页号乘页宽的换算。
    def test_single_block(self):
        # 逻辑第 0 个 token 不在 cache 起点：页 5、页宽 4 对应物理槽 20，后续抽取据此索引。
        result = _slot_mapping_from_block_ids(
            block_ids=[5],
            page_size=4,
            num_tokens=4,
            device=torch.device("cpu"),
        )
        expected = torch.tensor([20, 21, 22, 23], dtype=torch.int64)
        assert torch.equal(result, expected)

    # 页 2 与页 7 在物理上隔开，逻辑序列却连续。期望 [6, 7, 8, 21, 22, 23] 抓住把第二页误当作相邻页的错误。
    def test_multiple_blocks(self):
        # 输出顺序沿请求的 block_ids，而不是将物理页排序；第二页 7 从槽 21 接续逻辑 token 3。
        result = _slot_mapping_from_block_ids(
            block_ids=[2, 7],
            page_size=3,
            num_tokens=6,
            device=torch.device("cpu"),
        )
        expected = torch.tensor([6, 7, 8, 21, 22, 23], dtype=torch.int64)
        assert torch.equal(result, expected)

    # 需要 5 个 token 但预留了 8 个 slot，结果只取前 5，避免把最后页的未使用位置当成真实 token。
    def test_partial_last_block(self):
        # 请求长度 5 只消费第二页的首槽；页容量 8 不等于可发布 token 数 5。
        result = _slot_mapping_from_block_ids(
            block_ids=[0, 1],
            page_size=4,
            num_tokens=5,
            device=torch.device("cpu"),
        )
        expected = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int64)
        assert torch.equal(result, expected)

    # 页号 10 在 3 前，期望索引先大后小。按页号排序会打乱原序列。
    def test_non_contiguous_blocks(self):
        # 页 10 后接页 3 是合法逻辑顺序，槽号可以从 21 降到 6；禁止按槽地址排序。
        result = _slot_mapping_from_block_ids(
            block_ids=[10, 3],
            page_size=2,
            num_tokens=4,
            device=torch.device("cpu"),
        )
        expected = torch.tensor([20, 21, 6, 7], dtype=torch.int64)
        assert torch.equal(result, expected)

    @pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
    def test_gpu_device(self):
        # 只有这一例要求 CUDA；它检查映射结果驻留设备，不检验 cache 注册或 GPU Direct 传输。
        result = _slot_mapping_from_block_ids(
            block_ids=[1, 2],
            page_size=3,
            num_tokens=5,
            device=torch.device("cuda:0"),
        )
        assert result.device.type == "cuda"
        expected = torch.tensor([3, 4, 5, 6, 7], dtype=torch.int64, device="cuda:0")
        assert torch.equal(result, expected)

    # 两页仅容纳 32 个 token，而完整 prompt 有 200 个。断言检查触发跳过所需的长度条件，生产保存钩子未在该例执行。
    def test_chunked_prefill_partial_skip(self):
        """With fewer blocks than needed, num_slots < num_tokens — the
        chunked prefill guard in save_kv_layer should skip this request."""
        # 这里只比较可覆盖槽数与总 token 数，没有调用发布函数；当前 _pending_save_tensors 对覆盖不足会报错，不能从本例推出会静默跳过。
        block_ids = [0, 1]
        page_size = 16
        num_tokens = 200
        slot_mapping = _slot_mapping_from_block_ids(
            block_ids,
            page_size,
            num_tokens,
            device=torch.device("cpu"),
        )
        assert slot_mapping.shape[0] < num_tokens

    # 13 页足以容纳 200 个 token，函数会把展开结果截到需求长度。这里检查达到保存门槛，不检查实际写入。
    def test_chunked_prefill_full_store(self):
        """With enough blocks, num_slots >= num_tokens — store proceeds."""
        block_ids = list(range(13))
        page_size = 16
        num_tokens = 200
        slot_mapping = _slot_mapping_from_block_ids(
            block_ids,
            page_size,
            num_tokens,
            device=torch.device("cpu"),
        )
        assert slot_mapping.shape[0] >= num_tokens

    def test_hma_page_size_vs_block_size(self):
        """On HMA models, page_size (from tensor shape) differs from
        cache_config.block_size.  Using the tensor's page_size produces
        indices within the KV cache's flat size."""
        block_ids = [3, 7]
        actual_page_size = 16
        # HMA 配置的 block_size 和此张量的物理页宽可以不同。把 1056 当宽度会让页 3 起始 slot 变成 3168，
        # 而真实页宽 16 给出的起点是 48。此例只演示索引范围，没有构造真实混合注意力模型。
        wrong_block_size = 1056
        num_tokens = 20

        correct = _slot_mapping_from_block_ids(
            block_ids,
            actual_page_size,
            num_tokens,
            device=torch.device("cpu"),
        )
        assert correct.max().item() < 200

        wrong = _slot_mapping_from_block_ids(
            block_ids,
            wrong_block_size,
            num_tokens,
            device=torch.device("cpu"),
        )
        assert wrong.max().item() > 3000


# 用 PyTorch 高级索引基准验证从 [页, head, 页内 token, head_dim] 收集成 [token, head, head_dim]。
class TestExtractFromKvCache:
    def test_basic_extraction(self):
        num_pages, page_size, num_heads, head_size = 4, 3, 2, 4
        kv_cache = torch.arange(num_pages * page_size * num_heads * head_size, dtype=torch.float32)
        kv_cache = kv_cache.view(num_pages, num_heads, page_size, head_size)

        slot_mapping = torch.tensor([0, 1, 5], dtype=torch.int64)
        result = _extract_from_kv_cache(kv_cache, slot_mapping, num_tokens=3)

        # 用整除找页，用取模找页内偏移。slot=5 且页宽 3 时取页 1 内偏移 2，两个 head 都保留。
        expected = kv_cache[
            slot_mapping // page_size,
            :,
            slot_mapping % page_size,
        ][:3]
        assert torch.equal(result, expected)

    def test_with_block_ids_mapping(self):
        """End-to-end: block_ids -> slot_mapping -> extract."""
        # 组合实际映射与实际高级索引：页宽 4、页序 [3,7] 的第 5 个 token 来自物理页 7 的页内位置 0。
        num_pages, page_size, num_heads, head_size = 10, 4, 2, 8
        kv_cache = torch.randn(num_pages, num_heads, page_size, head_size)

        block_ids = [3, 7]
        num_tokens = 6
        slot_mapping = _slot_mapping_from_block_ids(
            block_ids,
            page_size,
            num_tokens,
            device=torch.device("cpu"),
        )
        result = _extract_from_kv_cache(kv_cache, slot_mapping, num_tokens)
        # 仅检查 shape 会漏掉跨页时的错位。随后抽查页 3 的开头与末尾、页 7 的前两个 token，覆盖跨页与截断。
        assert result.shape == (num_tokens, num_heads, head_size)

        assert torch.equal(result[0], kv_cache[3, :, 0])
        assert torch.equal(result[3], kv_cache[3, :, 3])
        assert torch.equal(result[4], kv_cache[7, :, 0])
        assert torch.equal(result[5], kv_cache[7, :, 1])


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
