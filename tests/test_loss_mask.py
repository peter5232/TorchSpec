"""Tests for compute_assistant_loss_mask: correctness across token sequence shapes and edge cases."""

import pytest
import torch

from torchspec.models.ops.loss_mask import compute_assistant_loss_mask


# 逐 token 搜索完整 header，随后把结束标记前的正文置 1；未找到结束标记时把正文标到序列末尾。
# 它是易读的扫描基准，_check 同时用手写结果检查参考与生产实现，避免两者有同样的边界错误。
def _reference_loss_mask(input_ids, assistant_header_ids, end_token_ids):
    """Reference implementation using Python loops for correctness checking."""
    header_len = len(assistant_header_ids)
    end_len = len(end_token_ids)

    ids = input_ids.tolist() if isinstance(input_ids, torch.Tensor) else input_ids
    loss_mask = torch.zeros(len(ids), dtype=torch.long)

    i = 0
    while i < len(ids) - header_len + 1:
        if ids[i : i + header_len] == assistant_header_ids:
            j = i + header_len
            while j <= len(ids) - end_len:
                if ids[j : j + end_len] == end_token_ids:
                    break
                loss_mask[j] = 1
                j += 1
            else:
                for k in range(j, len(ids)):
                    loss_mask[k] = 1
            i = j + end_len
        else:
            i += 1

    return loss_mask


def _check(input_ids, header_ids, end_ids, expected):
    ids = torch.tensor(input_ids, dtype=torch.long)
    expected_t = torch.tensor(expected, dtype=torch.long)

    ref = _reference_loss_mask(ids, header_ids, end_ids)
    result = compute_assistant_loss_mask(ids, header_ids, end_ids)

    assert torch.equal(ref, expected_t), f"reference mismatch: {ref.tolist()} != {expected}"
    assert torch.equal(result, expected_t), f"numba mismatch: {result.tolist()} != {expected}"


# 此辅助函数比较 CUDA 输入经生产计算后得到的掩码值，比较前移回 CPU。
# 现有文件没有调用它，也没有 test_ 命名，不能计入实际 pytest GPU 覆盖。
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def _check_gpu(input_ids, header_ids, end_ids, expected):
    ids = torch.tensor(input_ids, dtype=torch.long, device="cuda")
    expected_t = torch.tensor(expected, dtype=torch.long)
    result = compute_assistant_loss_mask(ids, header_ids, end_ids)
    assert torch.equal(result.cpu(), expected_t), (
        f"GPU mismatch: {result.cpu().tolist()} != {expected}"
    )


# ── Multi-token header, multi-token end ──────────────────────────────


# 用 [10, 20] 和 [30, 40] 表示成对控制符，只有两者之间的正文 token 计入监督。
class TestMultiTokenHeaderMultiTokenEnd:
    H = [10, 20]
    E = [30, 40]

    def test_single_turn(self):
        _check([10, 20, 1, 2, 3, 30, 40], self.H, self.E, [0, 0, 1, 1, 1, 0, 0])

    def test_two_turns(self):
        _check(
            [10, 20, 1, 2, 30, 40, 10, 20, 3, 4, 30, 40],
            self.H,
            self.E,
            [0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0],
        )

    def test_no_end_token(self):
        _check([10, 20, 1, 2, 3], self.H, self.E, [0, 0, 1, 1, 1])

    def test_no_header(self):
        _check([5, 6, 7, 8], self.H, self.E, [0, 0, 0, 0])

    def test_empty_input(self):
        _check([], self.H, self.E, [])

    def test_header_immediately_followed_by_end(self):
        _check([10, 20, 30, 40], self.H, self.E, [0, 0, 0, 0])

    # 第一轮完整而第二轮被截断：第一轮仍只标正文，末轮则从 header 之后一直标到末尾。
    def test_second_turn_no_end(self):
        _check([10, 20, 1, 30, 40, 10, 20, 2, 3], self.H, self.E, [0, 0, 1, 0, 0, 0, 0, 1, 1])


# ── Single-token header, single-token end ────────────────────────────


# 单 token 控制符检查同一契约，末尾未闭合和空答案仍有单独样例。
class TestSingleTokenHeaderSingleTokenEnd:
    H = [10]
    E = [30]

    def test_single_turn(self):
        _check([10, 1, 2, 3, 30], self.H, self.E, [0, 1, 1, 1, 0])

    def test_two_turns(self):
        _check([10, 1, 30, 10, 2, 30], self.H, self.E, [0, 1, 0, 0, 1, 0])

    def test_no_end_token(self):
        _check([10, 1, 2, 3], self.H, self.E, [0, 1, 1, 1])

    def test_header_immediately_followed_by_end(self):
        _check([10, 30], self.H, self.E, [0, 0])


# ── Mixed: multi-token header + single-token end ────────────────────


# header 与 end 长度不同，搜索位置必须分别按各自长度推进。下一组交换哪一端使用多 token。
class TestMultiTokenHeaderSingleTokenEnd:
    def test_two_turns(self):
        _check([10, 20, 1, 2, 30, 10, 20, 3, 30], [10, 20], [30], [0, 0, 1, 1, 0, 0, 0, 1, 0])


# ── Mixed: single-token header + multi-token end ────────────────────


class TestSingleTokenHeaderMultiTokenEnd:
    def test_two_turns(self):
        _check([10, 1, 2, 30, 40, 10, 3, 30, 40], [10], [30, 40], [0, 1, 1, 0, 0, 0, 1, 0, 0])


# ── Edge cases ───────────────────────────────────────────────────────


# 控制符与正文范围独立：恰好是 header、残缺 header、游离结束符、相邻空轮次都不产生额外监督。
class TestEdgeCases:
    H = [10, 20]
    E = [30, 40]

    def test_input_is_exactly_header(self):
        _check([10, 20], self.H, self.E, [0, 0])

    def test_input_shorter_than_header(self):
        _check([10], self.H, [30], [0])

    def test_end_tokens_before_any_header(self):
        # 没有进入助手正文前，完整结束标记也只是上下文，整条只有 token 1 对应掩码 1。
        _check([30, 40, 30, 40, 10, 20, 1, 30, 40], self.H, self.E, [0, 0, 0, 0, 0, 0, 1, 0, 0])

    def test_extra_end_tokens_between_turns(self):
        _check(
            [10, 20, 1, 30, 40, 30, 40, 10, 20, 2, 30, 40],
            self.H,
            self.E,
            [0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],
        )

    def test_long_assistant_content(self):
        _check(
            [10, 20, 1, 2, 3, 4, 5, 6, 7, 8, 9, 30, 40],
            self.H,
            self.E,
            [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0],
        )

    def test_three_turns_all_empty_content(self):
        _check(
            [10, 20, 30, 40, 10, 20, 30, 40, 10, 20, 30, 40],
            self.H,
            self.E,
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        )

    def test_mixed_content_empty_content(self):
        _check(
            [10, 20, 1, 30, 40, 10, 20, 30, 40, 10, 20, 2, 3, 30, 40],
            self.H,
            self.E,
            [0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0],
        )


# ── Long context (200k tokens) correctness ───────────────────────────


# 随机正文 token 的取值避开控制符，固定种子构造 20 万 token 并逐位置比对扫描基准。
# 这些是长序列正确性测试，未测复杂度、峰值内存或 GPU 吞吐。
class TestLongContext:
    H = [128006, 77091, 128007, 271]
    E = [128009]

    @staticmethod
    def _make_input_ids(seq_len, num_turns, seed=42):
        rng = torch.Generator().manual_seed(seed)
        header = TestLongContext.H
        end = TestLongContext.E
        ids: list[int] = []
        content_len = max(1, (seq_len - num_turns * (len(header) + len(end))) // num_turns)
        for _ in range(num_turns):
            ids.extend(header)
            ids.extend(torch.randint(1000, 30000, (content_len,), generator=rng).tolist())
            ids.extend(end)
        if len(ids) < seq_len:
            ids.extend(torch.randint(1000, 30000, (seq_len - len(ids),), generator=rng).tolist())
        return torch.tensor(ids[:seq_len], dtype=torch.long)

    def test_200k_multiturn(self):
        ids = self._make_input_ids(200_000, num_turns=10)
        ref = _reference_loss_mask(ids, self.H, self.E)
        result = compute_assistant_loss_mask(ids, self.H, self.E)
        assert torch.equal(result, ref)

    def test_200k_no_header(self):
        rng = torch.Generator().manual_seed(99)
        ids = torch.randint(1000, 30000, (200_000,), generator=rng)
        result = compute_assistant_loss_mask(ids, self.H, self.E)
        assert result.sum() == 0

    def test_200k_trailing_open_turn(self):
        ids = self._make_input_ids(200_000, num_turns=5)
        ids_list = ids.tolist()
        ids_list.extend(self.H)
        ids_list.extend(list(range(1000, 1100)))
        ids_open = torch.tensor(ids_list, dtype=torch.long)
        ref = _reference_loss_mask(ids_open, self.H, self.E)
        result = compute_assistant_loss_mask(ids_open, self.H, self.E)
        assert torch.equal(result, ref)
        # 额外加了未闭合的助手轮，最后 100 个 token 都是正文，避免逐项比较两种实现时同样漏掉尾巴。
        assert result[-100:].sum() == 100


# ── last_turn_only ───────────────────────────────────────────────────


# 同一逻辑位置可选择所有轮或末轮。多个助手段时把之前正文变为 0，单轮保持正常；末轮若截断仍监督现有正文。
class TestLastTurnOnly:
    H = [10, 20]
    E = [30, 40]

    def test_single_turn_unchanged(self):
        ids = torch.tensor([10, 20, 1, 2, 3, 30, 40], dtype=torch.long)
        result = compute_assistant_loss_mask(ids, self.H, self.E, last_turn_only=True)
        assert result.tolist() == [0, 0, 1, 1, 1, 0, 0]

    def test_two_turns_keeps_last(self):
        ids = torch.tensor([10, 20, 1, 2, 30, 40, 10, 20, 3, 4, 30, 40], dtype=torch.long)
        result = compute_assistant_loss_mask(ids, self.H, self.E, last_turn_only=True)
        assert result.tolist() == [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0]

    def test_three_turns_keeps_last(self):
        ids = torch.tensor(
            [10, 20, 1, 30, 40, 10, 20, 2, 30, 40, 10, 20, 3, 4, 5, 30, 40], dtype=torch.long
        )
        result = compute_assistant_loss_mask(ids, self.H, self.E, last_turn_only=True)
        assert result.tolist() == [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0]

    def test_truncated_last_turn(self):
        """Sequence cut mid-response — last turn has no end token."""
        ids = torch.tensor([10, 20, 1, 30, 40, 10, 20, 2, 3], dtype=torch.long)
        result = compute_assistant_loss_mask(ids, self.H, self.E, last_turn_only=True)
        # 末轮开头两个 header token 仍为 0，前面各轮的正文也清零，只保留最后两项。
        assert result.tolist() == [0, 0, 0, 0, 0, 0, 0, 1, 1]

    def test_no_assistant_turns(self):
        ids = torch.tensor([5, 6, 7, 8], dtype=torch.long)
        result = compute_assistant_loss_mask(ids, self.H, self.E, last_turn_only=True)
        assert result.tolist() == [0, 0, 0, 0]

    def test_empty_input(self):
        ids = torch.tensor([], dtype=torch.long)
        result = compute_assistant_loss_mask(ids, self.H, self.E, last_turn_only=True)
        assert result.tolist() == []

    def test_false_flag_returns_all_turns(self):
        ids = torch.tensor([10, 20, 1, 2, 30, 40, 10, 20, 3, 4, 30, 40], dtype=torch.long)
        result = compute_assistant_loss_mask(ids, self.H, self.E, last_turn_only=False)
        assert result.tolist() == [0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0]
