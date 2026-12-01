"""Tests for dynamic per-sample last_turn_loss_only based on thinking content detection."""

import torch

from torchspec.data.parse import has_thinking_content
from torchspec.data.utils import DataCollatorWithPadding, resolve_loss_mask

# ── has_thinking_content detection ────────────────────────────────────


# 从助手的非空 think 标签或 thinking/reasoning 别名找推理内容。空白、None、用户或 system 插入的标签都不算。
# 多轮时，一条较早的助手消息也足以改变样本级决策。杂项类型与多模态正文作为容错输入。
class TestHasThinkingContent:
    def test_think_tag_with_content(self):
        conv = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "<think>reasoning here</think>Hello!"},
        ]
        assert has_thinking_content(conv) is True

    def test_empty_think_tag(self):
        conv = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "<think></think>Hello!"},
        ]
        assert has_thinking_content(conv) is False

    def test_think_tag_whitespace_only(self):
        conv = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "<think>   \n\t  </think>Hello!"},
        ]
        assert has_thinking_content(conv) is False

    def test_think_tag_with_single_char(self):
        conv = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "<think> x</think>answer"},
        ]
        assert has_thinking_content(conv) is True

    def test_no_think_tag(self):
        conv = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello there!"},
        ]
        assert has_thinking_content(conv) is False

    def test_thinking_field(self):
        conv = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!", "thinking": "some reasoning"},
        ]
        assert has_thinking_content(conv) is True

    def test_thinking_content_field(self):
        conv = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!", "thinking_content": "reasoning"},
        ]
        assert has_thinking_content(conv) is True

    def test_empty_thinking_field(self):
        conv = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!", "thinking": ""},
        ]
        assert has_thinking_content(conv) is False

    def test_none_thinking_field(self):
        conv = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!", "thinking": None},
        ]
        assert has_thinking_content(conv) is False

    def test_user_message_with_think_tag_ignored(self):
        conv = [
            {"role": "user", "content": "<think>user put this here</think>Hi"},
            {"role": "assistant", "content": "Hello!"},
        ]
        assert has_thinking_content(conv) is False

    def test_multi_turn_thinking_in_earlier_turn(self):
        conv = [
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "<think>thought</think>A1"},
            {"role": "user", "content": "Q2"},
            {"role": "assistant", "content": "<think></think>A2"},
        ]
        assert has_thinking_content(conv) is True

    def test_multi_turn_no_thinking(self):
        conv = [
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "A1"},
            {"role": "user", "content": "Q2"},
            {"role": "assistant", "content": "A2"},
        ]
        assert has_thinking_content(conv) is False

    def test_empty_conversation(self):
        assert has_thinking_content([]) is False

    def test_non_dict_messages(self):
        assert has_thinking_content(["not a dict"]) is False

    def test_multimodal_content_no_thinking(self):
        conv = [
            {"role": "user", "content": [{"type": "text", "text": "Describe"}]},
            {"role": "assistant", "content": "A cat."},
        ]
        assert has_thinking_content(conv) is False

    def test_system_message_ignored(self):
        conv = [
            {"role": "system", "content": "<think>system thinking</think>"},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
        ]
        assert has_thinking_content(conv) is False

    def test_reasoning_content_field(self):
        conv = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!", "reasoning_content": "Let me think..."},
        ]
        assert has_thinking_content(conv) is True

    def test_reasoning_field(self):
        conv = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!", "reasoning": "step by step"},
        ]
        assert has_thinking_content(conv) is True

    def test_empty_reasoning_content_field(self):
        conv = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!", "reasoning_content": ""},
        ]
        assert has_thinking_content(conv) is False

    def test_none_reasoning_content_field(self):
        conv = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!", "reasoning_content": None},
        ]
        assert has_thinking_content(conv) is False


# ── Collator reads pre-computed loss_mask from MooncakeDataset ────────


# DataCollator 读取上游已算好的 [1, 12] mask，缺失时应报 KeyError。只检查取值接口，未测试批次拼接或实际 Mooncake 读取。
class TestCollatorPrecomputedMask:
    def _make_collator(self):
        return DataCollatorWithPadding()

    def test_precomputed_loss_mask_used(self):
        collator = self._make_collator()
        mask_tensor = torch.tensor([[0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0]], dtype=torch.long)
        item = {
            "input_ids": torch.zeros(1, 12, dtype=torch.long),
            "loss_mask": mask_tensor,
        }
        result = collator._get_loss_mask(item)
        assert torch.equal(result, mask_tensor)

    def test_missing_loss_mask_raises(self):
        import pytest

        collator = self._make_collator()
        item = {"input_ids": torch.zeros(1, 4, dtype=torch.long)}
        with pytest.raises(KeyError):
            collator._get_loss_mask(item)


# ── resolve_loss_mask (single source of truth in data/utils.py) ───────

_HEADER = [10, 20]
_END = [30, 40]


# 在数据样本层统一解包静态 mask 或据 input_ids 计算动态 mask，成功时保存 loss_mask，
# 监督为空则返回 None 让上游按自己的策略跳过或占位。
class TestResolveLossMask:
    """Test that resolve_loss_mask computes, stores, and skips correctly."""

    # RLE "2,3,2" 表示前两项不监督、接着三项监督、最后两项不监督；旁边 "10" 是十项全零的反例。
    def test_packed_loss_mask_nonzero(self):
        data = {"packed_loss_mask": "2,3,2"}
        mask = resolve_loss_mask(data)
        assert mask is not None
        assert mask.tolist() == [0, 0, 1, 1, 1, 0, 0]
        assert "loss_mask" in data

    def test_packed_loss_mask_zero(self):
        data = {"packed_loss_mask": "10"}
        assert resolve_loss_mask(data) is None

    def test_dynamic_mask_nonzero(self):
        data = {"input_ids": torch.tensor([10, 20, 1, 2, 30, 40], dtype=torch.long)}
        mask = resolve_loss_mask(
            data,
            dynamic_loss_mask=True,
            assistant_header_ids=_HEADER,
            end_token_ids=_END,
        )
        assert mask is not None
        assert mask.tolist() == [0, 0, 1, 1, 0, 0]
        assert "loss_mask" in data

    def test_dynamic_mask_zero(self):
        data = {"input_ids": torch.tensor([5, 6, 7, 8], dtype=torch.long)}
        assert (
            resolve_loss_mask(
                data,
                dynamic_loss_mask=True,
                assistant_header_ids=_HEADER,
                end_token_ids=_END,
            )
            is None
        )

    # 两轮各一个正文 token，全局 False 却有样本 True，所以只监督下标 7。
    # 后一个测试反向设置，保护同样的优先级在 False 方向也成立。
    def test_dynamic_mask_per_sample_last_turn_only(self):
        ids = [10, 20, 1, 30, 40, 10, 20, 2, 30, 40]
        data = {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "last_turn_loss_only": True,
        }
        mask = resolve_loss_mask(
            data,
            dynamic_loss_mask=True,
            assistant_header_ids=_HEADER,
            end_token_ids=_END,
            last_turn_loss_only=False,
        )
        assert mask is not None
        assert mask.tolist() == [0, 0, 0, 0, 0, 0, 0, 1, 0, 0]
        assert "loss_mask" in data

    def test_dynamic_mask_per_sample_all_turns(self):
        ids = [10, 20, 1, 2, 30, 40, 10, 20, 3, 4, 30, 40]
        data = {
            "input_ids": torch.tensor(ids, dtype=torch.long),
            "last_turn_loss_only": False,
        }
        mask = resolve_loss_mask(
            data,
            dynamic_loss_mask=True,
            assistant_header_ids=_HEADER,
            end_token_ids=_END,
            last_turn_loss_only=True,
        )
        assert mask is not None
        assert mask.tolist() == [0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0]

    # 到这里缺少每样本布尔决定时，auto 按全轮处理，不能把非空字符串 auto 隐式转成 True。
    def test_unresolved_auto_global_supervises_all_turns(self):
        ids = [10, 20, 1, 2, 30, 40, 10, 20, 3, 4, 30, 40]
        data = {"input_ids": torch.tensor(ids, dtype=torch.long)}
        mask = resolve_loss_mask(
            data,
            dynamic_loss_mask=True,
            assistant_header_ids=_HEADER,
            end_token_ids=_END,
            last_turn_loss_only="auto",
        )
        assert mask is not None
        assert mask.tolist() == [0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0]

    def test_per_sample_decision_overrides_auto_global(self):
        ids = [10, 20, 1, 2, 30, 40, 10, 20, 3, 4, 30, 40]
        data = {"input_ids": torch.tensor(ids, dtype=torch.long), "last_turn_loss_only": True}
        mask = resolve_loss_mask(
            data,
            dynamic_loss_mask=True,
            assistant_header_ids=_HEADER,
            end_token_ids=_END,
            last_turn_loss_only="auto",
        )
        assert mask is not None
        assert mask.tolist() == [0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 0, 0]

    # 仅有 input_ids 时检查回退仍给出有效 mask，此例不逐值检查其默认内容。
    def test_no_params_defaults_nonzero(self):
        data = {"input_ids": torch.tensor([1, 2, 3], dtype=torch.long)}
        assert resolve_loss_mask(data) is not None

    def test_empty_packed_loss_mask(self):
        data = {"packed_loss_mask": ""}
        assert resolve_loss_mask(data) is None


# ── auto decisions survive the multimodal mask drop ───────────────────


_THINKING_CONV = [
    {"role": "user", "content": "Hi"},
    {"role": "assistant", "content": "<think>reasoning</think>Hello!"},
]
_PLAIN_CONV = [
    {"role": "user", "content": "Hi"},
    {"role": "assistant", "content": "Hello!"},
]


# 固定返回四个 token 和中间两位的监督，隔离真实模板分词。
# 后续 worker 测试只用正文差异验证 has_thinking 元数据是否透传。
class _StubRenderer:
    """Minimal ConversationRenderer stand-in returning a fixed token stream."""

    def render(self, messages, tools, max_seq_length, last_turn_only, generation_config):
        return [1, 2, 3, 4], [0, 1, 1, 0]


class TestTokenizeWorkerAutoMetadata:
    # 暂时设置真实 tokenizer worker 的进程局部状态，调用结束后恢复原状态。
    # 显式布尔开关无需写自动判定元数据，auto 模式两种真值都要保留。
    def _run(self, conversation, last_turn_loss_only):
        from torchspec.data import dataset as dataset_mod

        saved = dict(dataset_mod._worker_state)
        dataset_mod._worker_state.clear()
        dataset_mod._worker_state.update(
            {
                "renderer": _StubRenderer(),
                "last_turn_loss_only": last_turn_loss_only,
                "min_loss_tokens": 0,
            }
        )
        try:
            return dataset_mod._tokenize_single((conversation, None, None, 128, False))
        finally:
            dataset_mod._worker_state.clear()
            dataset_mod._worker_state.update(saved)

    def test_auto_records_thinking_decision(self):
        assert self._run(_THINKING_CONV, "auto")["has_thinking"] is True

    def test_auto_records_non_thinking_decision(self):
        assert self._run(_PLAIN_CONV, "auto")["has_thinking"] is False

    def test_explicit_flag_records_nothing(self):
        assert "has_thinking" not in self._run(_THINKING_CONV, True)


# 图片占位符可能扩成不同数量的实际 token，缓存中的旧 mask 长度无法直接对应新序列。
# 动态重算前先验收 auto 所需的 has_thinking；显式开关跳过这项元数据检查，纯文本仍保留已有 mask。
class TestDropStaleMultimodalMasks:
    def _prompt(self, metadata=None):
        return {
            "data_id": "s0",
            "multimodal_inputs": [{"type": "image", "url": "x"}],
            "packed_loss_mask": "1,2,1",
            "metadata": metadata or {},
        }

    def test_mask_dropped_when_decision_recorded(self):
        from torchspec.data.dataset import _drop_stale_multimodal_masks

        # False 表示已完成判定且无 reasoning，仍是有效元数据。删掉它与判定缺失具有不同含义。
        prompts = [self._prompt({"has_thinking": False})]
        _drop_stale_multimodal_masks(prompts, True, last_turn_loss_only="auto")
        assert "packed_loss_mask" not in prompts[0]

    def test_missing_decision_under_auto_raises(self):
        import pytest

        from torchspec.data.dataset import _drop_stale_multimodal_masks

        with pytest.raises(ValueError, match="last_turn_loss_only"):
            _drop_stale_multimodal_masks([self._prompt()], True, last_turn_loss_only="auto")

    def test_missing_decision_under_explicit_flag_allowed(self):
        from torchspec.data.dataset import _drop_stale_multimodal_masks

        prompts = [self._prompt()]
        _drop_stale_multimodal_masks(prompts, True, last_turn_loss_only=False)
        assert "packed_loss_mask" not in prompts[0]

    def test_text_rows_keep_their_mask(self):
        from torchspec.data.dataset import _drop_stale_multimodal_masks

        prompts = [{"data_id": "s0", "multimodal_inputs": None, "packed_loss_mask": "1,2,1"}]
        _drop_stale_multimodal_masks(prompts, True, last_turn_loss_only="auto")
        assert prompts[0]["packed_loss_mask"] == "1,2,1"
