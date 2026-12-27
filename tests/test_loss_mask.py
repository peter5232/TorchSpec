"""Tests for compute_assistant_loss_mask: correctness across token sequence shapes and edge cases."""

import pytest
import torch

from torchspec.models.ops.loss_mask import compute_assistant_loss_mask


# 逐 token 搜索完整 header，随后把结束标记前的正文置 1；未找到结束标记时把正文标到序列末尾。
# 它是易读的扫描基准，_check 同时用手写结果检查参考与生产实现，避免两者有同样的边界错误。
# _check 和长上下文用例使用独立 Python 扫描基准；逐段 header/end 匹配不调用生产 numba 实现，避免自我对照。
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


# 把手写预期同时对照扫描参考与真实 compute_assistant_loss_mask；全向量相等能发现边界平移，非仅计数相同。
def _check(input_ids, header_ids, end_ids, expected):
    ids = torch.tensor(input_ids, dtype=torch.long)
    expected_t = torch.tensor(expected, dtype=torch.long)

    ref = _reference_loss_mask(ids, header_ids, end_ids)
    result = compute_assistant_loss_mask(ids, header_ids, end_ids)

    assert torch.equal(ref, expected_t), f"reference mismatch: {ref.tolist()} != {expected}"
    assert torch.equal(result, expected_t), f"numba mismatch: {result.tolist()} != {expected}"


# 此辅助函数比较 CUDA 输入经生产计算后得到的掩码值，比较前移回 CPU。
# 现有文件没有调用它，也没有 test_ 命名，不能计入实际 pytest GPU 覆盖。
# 预留 CUDA 输入比较 helper，当前无测试调用；不能把 skipif 装饰当作已执行 GPU 覆盖。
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

    # 双 token header/end 中间三项应为1，两端控制符全0；_check 同时验证参考与生产路径。
    def test_single_turn(self):
        _check([10, 20, 1, 2, 3, 30, 40], self.H, self.E, [0, 0, 1, 1, 1, 0, 0])

    # 两段正文各两项，要求第二个 header 能重新开启监督，不把轮间控制符计入 loss。
    def test_two_turns(self):
        _check(
            [10, 20, 1, 2, 30, 40, 10, 20, 3, 4, 30, 40],
            self.H,
            self.E,
            [0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0],
        )

    # 完整 header 后正文在 EOF 截断，三项仍监督，验证扫描未找到 end 时的尾段处理。
    def test_no_end_token(self):
        _check([10, 20, 1, 2, 3], self.H, self.E, [0, 0, 1, 1, 1])

    # 普通四 token 没有助手起点，掩码全0；生产函数不能仅因不存在结束符就监督全文。
    def test_no_header(self):
        _check([5, 6, 7, 8], self.H, self.E, [0, 0, 0, 0])

    # 空整数列表经真实函数返回等长空 mask，保护短输入边界不越界。
    def test_empty_input(self):
        _check([], self.H, self.E, [])

    # 两个控制符相邻，正文长度为0；不能把 end 的任何一项误标为监督。
    def test_header_immediately_followed_by_end(self):
        _check([10, 20, 30, 40], self.H, self.E, [0, 0, 0, 0])

    # 第一轮完整而第二轮被截断：第一轮仍只标正文，末轮则从 header 之后一直标到末尾。
    # 第一轮闭合、第二轮开放，手写向量同时约束第一轮边界与 EOF 监督，防止只处理首段。
    def test_second_turn_no_end(self):
        _check([10, 20, 1, 30, 40, 10, 20, 2, 3], self.H, self.E, [0, 0, 1, 0, 0, 0, 0, 1, 1])


# ── Single-token header, single-token end ────────────────────────────


# 单 token 控制符检查同一契约，末尾未闭合和空答案仍有单独样例。
class TestSingleTokenHeaderSingleTokenEnd:
    H = [10]
    E = [30]

    # 单 token 控制符中间三正文，检查同一生产扫描在长度1边界不漏首尾正文。
    def test_single_turn(self):
        _check([10, 1, 2, 3, 30], self.H, self.E, [0, 1, 1, 1, 0])

    # 两个单词答案各自闭合，要求两位置都为1，避免结束首轮后未继续搜索。
    def test_two_turns(self):
        _check([10, 1, 30, 10, 2, 30], self.H, self.E, [0, 1, 0, 0, 1, 0])

    # 单 token header 后直接到EOF，三正文全部保留监督，不能必须遇到end才提交整段。
    def test_no_end_token(self):
        _check([10, 1, 2, 3], self.H, self.E, [0, 1, 1, 1])

    # 单token header/end相邻，结果[0,0]，覆盖最短空答案而非空输入。
    def test_header_immediately_followed_by_end(self):
        _check([10, 30], self.H, self.E, [0, 0])


# ── Mixed: multi-token header + single-token end ────────────────────


# header 与 end 长度不同，搜索位置必须分别按各自长度推进。下一组交换哪一端使用多 token。
class TestMultiTokenHeaderSingleTokenEnd:
    # header长2/end长1，手写两轮掩码验证推进距离分别使用各控制符长度。
    def test_two_turns(self):
        _check([10, 20, 1, 2, 30, 10, 20, 3, 30], [10, 20], [30], [0, 0, 1, 1, 0, 0, 0, 1, 0])


# ── Mixed: single-token header + multi-token end ────────────────────


class TestSingleTokenHeaderMultiTokenEnd:
    # 反向长度组合header1/end2，要求结束符两项都排除，第二轮仍正确开启。
    def test_two_turns(self):
        _check([10, 1, 2, 30, 40, 10, 3, 30, 40], [10], [30, 40], [0, 1, 1, 0, 0, 0, 1, 0, 0])


# ── Edge cases ───────────────────────────────────────────────────────


# 控制符与正文范围独立：恰好是 header、残缺 header、游离结束符、相邻空轮次都不产生额外监督。
class TestEdgeCases:
    H = [10, 20]
    E = [30, 40]

    # 输入只有完整header，无正文，输出全0；不能在匹配成功后越过序列尾部写入。
    def test_input_is_exactly_header(self):
        _check([10, 20], self.H, self.E, [0, 0])

    # 残缺header只有第一项，不算有效起点，真实扫描应返回一个0而非误匹配前缀。
    def test_input_shorter_than_header(self):
        _check([10], self.H, [30], [0])

    # 两个游离end在助手出现前保持0，只有后续真正正文被监督，避免结束符改变未开启状态。
    def test_end_tokens_before_any_header(self):
        # 没有进入助手正文前，完整结束标记也只是上下文，整条只有 token 1 对应掩码 1。
        _check([30, 40, 30, 40, 10, 20, 1, 30, 40], self.H, self.E, [0, 0, 0, 0, 0, 0, 1, 0, 0])

    # 闭合第一轮后又来一个end，重复结束符不得吞掉后续header或制造监督区域。
    def test_extra_end_tokens_between_turns(self):
        _check(
            [10, 20, 1, 30, 40, 30, 40, 10, 20, 2, 30, 40],
            self.H,
            self.E,
            [0, 0, 1, 0, 0, 0, 0, 0, 0, 1, 0, 0],
        )

    # 一段九正文全部连续为1，检验扫描不会按控制符长度截断正常正文。
    def test_long_assistant_content(self):
        _check(
            [10, 20, 1, 2, 3, 4, 5, 6, 7, 8, 9, 30, 40],
            self.H,
            self.E,
            [0, 0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0],
        )

    # 三个相邻空助手段输出全0，防止跨段把控制符间隙误判正文。
    def test_three_turns_all_empty_content(self):
        _check(
            [10, 20, 30, 40, 10, 20, 30, 40, 10, 20, 30, 40],
            self.H,
            self.E,
            [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0],
        )

    # 有答案、空答案、两token答案混合，逐位置比较让空轮既不贡献loss也不阻断后轮识别。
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

    # 固定 CPU 随机种子插入真实控制符ID，正文范围避开它们；截到目标长度供长序列正确性测试。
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

    # 20万token十轮输入逐项对照独立参考，覆盖大量扫描但未对运行时间或内存设断言。
    def test_200k_multiturn(self):
        ids = self._make_input_ids(200_000, num_turns=10)
        ref = _reference_loss_mask(ids, self.H, self.E)
        result = compute_assistant_loss_mask(ids, self.H, self.E)
        assert torch.equal(result, ref)

    # 随机范围排除header首ID，生产mask监督和必须0，防止长序列中误匹配。
    def test_200k_no_header(self):
        rng = torch.Generator().manual_seed(99)
        ids = torch.randint(1000, 30000, (200_000,), generator=rng)
        result = compute_assistant_loss_mask(ids, self.H, self.E)
        assert result.sum() == 0

    # 长序列额外追加开放header及100正文，既比参考也单独查尾100和为100，防止双方共同漏掉EOF。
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

    # 单轮开启 last_turn_only 后仍保留三正文，避免末轮筛选错误清空唯一答案。
    def test_single_turn_unchanged(self):
        ids = torch.tensor([10, 20, 1, 2, 3, 30, 40], dtype=torch.long)
        result = compute_assistant_loss_mask(ids, self.H, self.E, last_turn_only=True)
        assert result.tolist() == [0, 0, 1, 1, 1, 0, 0]

    # 两轮各两正文，显式True只保留第二轮下标8/9，前轮与所有控制符应清零。
    def test_two_turns_keeps_last(self):
        ids = torch.tensor([10, 20, 1, 2, 30, 40, 10, 20, 3, 4, 30, 40], dtype=torch.long)
        result = compute_assistant_loss_mask(ids, self.H, self.E, last_turn_only=True)
        assert result.tolist() == [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0]

    # 三轮正文长度不同，只最后三项正文监督，验证筛选依据最后header而非固定跳过一轮。
    def test_three_turns_keeps_last(self):
        ids = torch.tensor(
            [10, 20, 1, 30, 40, 10, 20, 2, 30, 40, 10, 20, 3, 4, 5, 30, 40], dtype=torch.long
        )
        result = compute_assistant_loss_mask(ids, self.H, self.E, last_turn_only=True)
        assert result.tolist() == [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 0, 0]

    # 末轮未闭合仍保留两token正文且清前轮，保护长文本截断时的最后轮选择。
    def test_truncated_last_turn(self):
        """Sequence cut mid-response — last turn has no end token."""
        ids = torch.tensor([10, 20, 1, 30, 40, 10, 20, 2, 3], dtype=torch.long)
        result = compute_assistant_loss_mask(ids, self.H, self.E, last_turn_only=True)
        # 末轮开头两个 header token 仍为 0，前面各轮的正文也清零，只保留最后两项。
        assert result.tolist() == [0, 0, 0, 0, 0, 0, 0, 1, 1]

    # 启用末轮模式但不存在header，输出全0，不能把全文当作隐式末轮。
    def test_no_assistant_turns(self):
        ids = torch.tensor([5, 6, 7, 8], dtype=torch.long)
        result = compute_assistant_loss_mask(ids, self.H, self.E, last_turn_only=True)
        assert result.tolist() == [0, 0, 0, 0]

    # 空tensor在末轮模式也返回空列表，覆盖与全轮模式不同分支的无数据边界。
    def test_empty_input(self):
        ids = torch.tensor([], dtype=torch.long)
        result = compute_assistant_loss_mask(ids, self.H, self.E, last_turn_only=True)
        assert result.tolist() == []

    # 显式False保持两轮正文，作为True用例的对照，防止实现无条件只保留末轮。
    def test_false_flag_returns_all_turns(self):
        ids = torch.tensor([10, 20, 1, 2, 30, 40, 10, 20, 3, 4, 30, 40], dtype=torch.long)
        result = compute_assistant_loss_mask(ids, self.H, self.E, last_turn_only=False)
        assert result.tolist() == [0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0]
