"""Tests for dynamic per-sample last_turn_loss_only based on thinking content detection."""

import torch

from torchspec.data.parse import has_thinking_content
from torchspec.data.utils import DataCollatorWithPadding, resolve_loss_mask

# ── has_thinking_content detection ────────────────────────────────────


# 从助手的非空 think 标签或 thinking/reasoning 别名找推理内容。空白、None、用户或 system 插入的标签都不算。
# 多轮时，一条较早的助手消息也足以改变样本级决策。杂项类型与多模态正文作为容错输入。
class TestHasThinkingContent:
    # 助手正文含非空think段，真实 has_thinking_content 应为True，作为auto末轮监督的正例。
    def test_think_tag_with_content(self):
        conv = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "<think>reasoning here</think>Hello!"},
        ]
        assert has_thinking_content(conv) is True

    # 空think标签包裹无字符，结果False，避免仅匹配标签存在就启用thinking策略。
    def test_empty_think_tag(self):
        conv = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "<think></think>Hello!"},
        ]
        assert has_thinking_content(conv) is False

    # think段只含空格换行制表符，strip后无内容，必须False而非视空白为推理。
    def test_think_tag_whitespace_only(self):
        conv = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "<think>   \n\t  </think>Hello!"},
        ]
        assert has_thinking_content(conv) is False

    # think段只有一个非空字符仍True，验证没有任意长度门槛过滤合法短推理。
    def test_think_tag_with_single_char(self):
        conv = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "<think> x</think>answer"},
        ]
        assert has_thinking_content(conv) is True

    # 普通助手答案返回False，防止把全部assistant内容都当作thinking。
    def test_no_think_tag(self):
        conv = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello there!"},
        ]
        assert has_thinking_content(conv) is False

    # 助手的独立thinking字段非空，即使正文没有标签也要识别，覆盖来源字段入口。
    def test_thinking_field(self):
        conv = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!", "thinking": "some reasoning"},
        ]
        assert has_thinking_content(conv) is True

    # 替换为thinking_content别名，真实函数仍返回True，保护不同数据格式兼容。
    def test_thinking_content_field(self):
        conv = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!", "thinking_content": "reasoning"},
        ]
        assert has_thinking_content(conv) is True

    # thinking存在但为空串应False，区别字段存在与有效推理内容。
    def test_empty_thinking_field(self):
        conv = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!", "thinking": ""},
        ]
        assert has_thinking_content(conv) is False

    # thinking=None不应报字符串操作错误或返回True，检验空值容错。
    def test_none_thinking_field(self):
        conv = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!", "thinking": None},
        ]
        assert has_thinking_content(conv) is False

    # 只有user嵌入think标签时False，防止用户文本影响助手监督策略。
    def test_user_message_with_think_tag_ignored(self):
        conv = [
            {"role": "user", "content": "<think>user put this here</think>Hi"},
            {"role": "assistant", "content": "Hello!"},
        ]
        assert has_thinking_content(conv) is False

    # 较早助手含推理、末轮think为空，仍返回True；决策范围是整样本，不只末条消息。
    def test_multi_turn_thinking_in_earlier_turn(self):
        conv = [
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "<think>thought</think>A1"},
            {"role": "user", "content": "Q2"},
            {"role": "assistant", "content": "<think></think>A2"},
        ]
        assert has_thinking_content(conv) is True

    # 两轮普通答案均无推理时False，作为跨轮扫描不会凭轮数误触发的对照。
    def test_multi_turn_no_thinking(self):
        conv = [
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "A1"},
            {"role": "user", "content": "Q2"},
            {"role": "assistant", "content": "A2"},
        ]
        assert has_thinking_content(conv) is False

    # 空列表返回False，允许前处理安全处理尚无消息的输入。
    def test_empty_conversation(self):
        assert has_thinking_content([]) is False

    # 字符串条目不是消息dict，要求忽略返回False而非属性访问异常。
    def test_non_dict_messages(self):
        assert has_thinking_content(["not a dict"]) is False

    # 用户content是文本块列表、助手普通回答，返回False；容忍多模态结构不等于自动判为thinking。
    def test_multimodal_content_no_thinking(self):
        conv = [
            {"role": "user", "content": [{"type": "text", "text": "Describe"}]},
            {"role": "assistant", "content": "A cat."},
        ]
        assert has_thinking_content(conv) is False

    # system含think而助手无推理，False保护角色筛选，不让系统提示影响自动训练标记。
    def test_system_message_ignored(self):
        conv = [
            {"role": "system", "content": "<think>system thinking</think>"},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
        ]
        assert has_thinking_content(conv) is False

    # 标准reasoning_content非空应True，覆盖规范化后生产renderer使用的字段。
    def test_reasoning_content_field(self):
        conv = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!", "reasoning_content": "Let me think..."},
        ]
        assert has_thinking_content(conv) is True

    # reasoning短别名同样True，避免仅接受一种供应方字段名。
    def test_reasoning_field(self):
        conv = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!", "reasoning": "step by step"},
        ]
        assert has_thinking_content(conv) is True

    # 规范字段为空串仍False，保持与thinking别名相同的有效内容判定。
    def test_empty_reasoning_content_field(self):
        conv = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!", "reasoning_content": ""},
        ]
        assert has_thinking_content(conv) is False

    # 规范字段None被当作没有推理，不将缺失内容的对象真值误用为启用信号。
    def test_none_reasoning_content_field(self):
        conv = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!", "reasoning_content": None},
        ]
        assert has_thinking_content(conv) is False


# ── Collator reads pre-computed loss_mask from MooncakeDataset ────────


# DataCollator 读取上游已算好的 [1, 12] mask，缺失时应报 KeyError。只检查取值接口，未测试批次拼接或实际 Mooncake 读取。
class TestCollatorPrecomputedMask:
    # 构造真实 DataCollatorWithPadding，只测试 _get_loss_mask 读取接口，不创建数据加载线程。
    def _make_collator(self):
        return DataCollatorWithPadding()

    # 预设[1,12]掩码交真实读取方法，必须数值原样返回，不能根据全零input_ids重新覆盖监督。
    def test_precomputed_loss_mask_used(self):
        collator = self._make_collator()
        mask_tensor = torch.tensor([[0, 0, 1, 1, 0, 0, 0, 0, 1, 1, 0, 0]], dtype=torch.long)
        item = {
            "input_ids": torch.zeros(1, 12, dtype=torch.long),
            "loss_mask": mask_tensor,
        }
        result = collator._get_loss_mask(item)
        assert torch.equal(result, mask_tensor)

    # 只有input_ids而缺mask，要求KeyError，明确collator依赖上游已完成监督解析。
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
    # RLE 2,3,2经真实resolver展开为七位且写回data，保护压缩协议与原地缓存行为。
    def test_packed_loss_mask_nonzero(self):
        data = {"packed_loss_mask": "2,3,2"}
        mask = resolve_loss_mask(data)
        assert mask is not None
        assert mask.tolist() == [0, 0, 1, 1, 1, 0, 0]
        assert "loss_mask" in data

    # RLE 10只包含零段，返回None标识无监督，不能当作有效训练mask返回。
    def test_packed_loss_mask_zero(self):
        data = {"packed_loss_mask": "10"}
        assert resolve_loss_mask(data) is None

    # 双token header/end围住两正文，动态路径生成精确mask并写回data，无tokenizer参与。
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

    # input_ids没有header，动态结果无监督应None，交由取数层决定中和而非自行丢样本。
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
    # 样本True覆盖全局False，两轮仅末轮一个token监督，验证样本元数据优先级。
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

    # 样本False覆盖全局True，两轮正文都保留；False必须作为显式决定而非缺省值被吞掉。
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
    # 没有样本布尔值且全局auto，要求全轮监督，避免把非空字符串直接转bool当True。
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

    # auto下样本True只保留末轮，验证预处理决定能穿过队列元数据在取数时生效。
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
    # 仅提供三个ID，真实resolver无策略参数返回非None；本断言不验证默认mask逐项取值。
    def test_no_params_defaults_nonzero(self):
        data = {"input_ids": torch.tensor([1, 2, 3], dtype=torch.long)}
        assert resolve_loss_mask(data) is not None

    # 显式空RLE串返回None，覆盖存在字段但没有任何监督段的边界。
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

    # 固定返回四token及中间两监督位，隔离真实分词，仅让 _tokenize_single 的thinking元数据路径运行。
    def render(self, messages, tools, max_seq_length, last_turn_only, generation_config):
        return [1, 2, 3, 4], [0, 1, 1, 0]


class TestTokenizeWorkerAutoMetadata:
    # 暂时设置真实 tokenizer worker 的进程局部状态，调用结束后恢复原状态。
    # 显式布尔开关无需写自动判定元数据，auto 模式两种真值都要保留。
    # 临时替换生产进程局部worker状态后调用真实 _tokenize_single，finally恢复，避免各用例配置相互污染。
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

    # 有推理对话与auto组合应写has_thinking=True，保证后续多模态丢旧mask后仍保留决策依据。
    def test_auto_records_thinking_decision(self):
        assert self._run(_THINKING_CONV, "auto")["has_thinking"] is True

    # 普通对话auto必须显式记录False，不能省略字段让下游误判决策未完成。
    def test_auto_records_non_thinking_decision(self):
        assert self._run(_PLAIN_CONV, "auto")["has_thinking"] is False

    # 显式True无需auto探测标记，要求返回结果没有has_thinking，区分用户选择与数据推断。
    def test_explicit_flag_records_nothing(self):
        assert "has_thinking" not in self._run(_THINKING_CONV, True)


# 图片占位符可能扩成不同数量的实际 token，缓存中的旧 mask 长度无法直接对应新序列。
# 动态重算前先验收 auto 所需的 has_thinking；显式开关跳过这项元数据检查，纯文本仍保留已有 mask。
class TestDropStaleMultimodalMasks:
    # 构造图片描述、旧RLE与可选metadata，供真实 _drop_stale_multimodal_masks 检查丢弃策略。
    def _prompt(self, metadata=None):
        return {
            "data_id": "s0",
            "multimodal_inputs": [{"type": "image", "url": "x"}],
            "packed_loss_mask": "1,2,1",
            "metadata": metadata or {},
        }

    # metadata含False仍表示已判定，auto路径应允许删除旧mask，为引擎实际展开token后的动态重算准备。
    def test_mask_dropped_when_decision_recorded(self):
        from torchspec.data.dataset import _drop_stale_multimodal_masks

        # False 表示已完成判定且无 reasoning，仍是有效元数据。删掉它与判定缺失具有不同含义。
        prompts = [self._prompt({"has_thinking": False})]
        _drop_stale_multimodal_masks(prompts, True, last_turn_loss_only="auto")
        assert "packed_loss_mask" not in prompts[0]

    # 多模态auto缺has_thinking，要求字段相关错误，避免删mask后无法恢复正确末轮选择。
    def test_missing_decision_under_auto_raises(self):
        import pytest

        from torchspec.data.dataset import _drop_stale_multimodal_masks

        with pytest.raises(ValueError, match="last_turn_loss_only"):
            _drop_stale_multimodal_masks([self._prompt()], True, last_turn_loss_only="auto")

    # 显式False不需要auto元数据，仍删除旧多模态mask，验证检查不误拦合法显式配置。
    def test_missing_decision_under_explicit_flag_allowed(self):
        from torchspec.data.dataset import _drop_stale_multimodal_masks

        prompts = [self._prompt()]
        _drop_stale_multimodal_masks(prompts, True, last_turn_loss_only=False)
        assert "packed_loss_mask" not in prompts[0]

    # multimodal_inputs=None的纯文本保留RLE，即使开启动态处理也不能无差别删除已对齐监督。
    def test_text_rows_keep_their_mask(self):
        from torchspec.data.dataset import _drop_stale_multimodal_masks

        prompts = [{"data_id": "s0", "multimodal_inputs": None, "packed_loss_mask": "1,2,1"}]
        _drop_stale_multimodal_masks(prompts, True, last_turn_loss_only="auto")
        assert prompts[0]["packed_loss_mask"] == "1,2,1"
