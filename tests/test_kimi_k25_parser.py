"""Tests for KimiK25Parser and kimi-k25-vlm template."""

from unittest.mock import MagicMock

import pytest
import torch

from torchspec.data.parse import KimiK25Parser
from torchspec.data.template import TEMPLATE_REGISTRY


# 以固定 ID 识别角色、图片与 think 控制符，其他文字分段后动态编号。MagicMock 只包装 tokenizer 返回的 input_ids。
# 验证真实 parser 的逻辑，不能用这些 ID 推断实际 Kimi BPE 分段。
class MockKimiTokenizer:
    """Mock tokenizer that behaves like Kimi-K2.5 tokenizer for testing."""

    def __init__(self):
        self.pad_token_id = 0
        self.unk_token_id = 0
        self._vocab = {
            "<|im_user|>": 163600,
            "<|im_assistant|>": 163601,
            "<|media_begin|>": 163602,
            "<|media_content|>": 163603,
            "<|media_end|>": 163604,
            "<|media_pad|>": 163605,
            "<think>": 163606,
            "</think>": 163607,
            "<|im_middle|>": 163608,
            "<|im_end|>": 163609,
            "<|im_system|>": 163610,
            "user": 1000,
            "assistant": 1001,
            "system": 1002,
            "image": 1003,
            "\n": 1004,
        }
        self._next_id = 2000

    def _get_token_id(self, token: str) -> int:
        if token in self._vocab:
            return self._vocab[token]
        self._vocab[token] = self._next_id
        self._next_id += 1
        return self._vocab[token]

    # 优先匹配当前词表中最长的字符串，再给新段编号，使后续对同一字符串的 token 对照可复现。
    def encode(self, text: str, add_special_tokens: bool = True) -> list:
        tokens = []
        i = 0
        while i < len(text):
            matched = False
            for special in sorted(self._vocab.keys(), key=len, reverse=True):
                if text[i:].startswith(special):
                    tokens.append(self._vocab[special])
                    i += len(special)
                    matched = True
                    break
            if not matched:
                word_end = i + 1
                while word_end < len(text) and text[word_end] not in " \n<>":
                    word_end += 1
                word = text[i:word_end]
                tokens.append(self._get_token_id(word))
                i = word_end
        return tokens

    def __call__(
        self,
        text: str,
        max_length: int = None,
        truncation: bool = False,
        return_tensors: str = None,
        add_special_tokens: bool = True,
    ):
        tokens = self.encode(text, add_special_tokens)
        if truncation and max_length and len(tokens) > max_length:
            tokens = tokens[:max_length]
        result = MagicMock()
        if return_tensors == "pt":
            result.input_ids = torch.tensor([tokens])
        else:
            result.input_ids = [tokens]
        return result

    def decode(self, token_ids: list) -> str:
        id_to_token = {v: k for k, v in self._vocab.items()}
        return "".join(id_to_token.get(tid, f"[{tid}]") for tid in token_ids)

    def convert_tokens_to_ids(self, token: str) -> int:
        return self._vocab.get(token, self.unk_token_id)


@pytest.fixture
def mock_tokenizer():
    return MockKimiTokenizer()


@pytest.fixture
def kimi_template():
    return TEMPLATE_REGISTRY.get("kimi-k25-vlm")


# 配置把 kimi-k25-vlm 绑定到专用 parser，并指定角色头、轮末标记及无默认系统消息。
class TestKimiK25TemplateRegistration:
    """Tests for kimi-k25-vlm template registration."""

    def test_template_registered(self):
        assert "kimi-k25-vlm" in TEMPLATE_REGISTRY.get_all_template_names()

    def test_template_attributes(self):
        template = TEMPLATE_REGISTRY.get("kimi-k25-vlm")
        assert template.assistant_header == "<|im_assistant|>assistant<|im_middle|>"
        assert template.user_header == "<|im_user|>user<|im_middle|>"
        assert template.end_of_turn_token == "<|im_end|>"
        assert template.parser_type == "kimi-k25"
        assert template.system_prompt is None


# 先检查 parser 使用模板协议。给一轮或两轮对话应产出非空监督，测试没有逐 token 验证所有标记位置。
class TestKimiK25ParserBasic:
    """Basic tests for KimiK25Parser."""

    def test_parser_initialization(self, mock_tokenizer, kimi_template):
        parser = KimiK25Parser(mock_tokenizer, kimi_template)
        assert (
            parser.MEDIA_TOKEN == "<|media_begin|>image<|media_content|><|media_pad|><|media_end|>"
        )
        assert parser.USER_HEADER == "<|im_user|>user<|im_middle|>"
        assert parser.ASSISTANT_HEADER == "<|im_assistant|>assistant<|im_middle|>"
        assert parser.END_TOKEN == "<|im_end|>"

    def test_single_turn_conversation(self, mock_tokenizer, kimi_template):
        parser = KimiK25Parser(mock_tokenizer, kimi_template)
        conversation = [
            {"role": "user", "content": "Hello!"},
            {"role": "assistant", "content": "Hi there!"},
        ]
        input_ids, loss_mask = parser.parse(conversation, max_length=512)

        assert isinstance(input_ids, torch.Tensor)
        assert isinstance(loss_mask, torch.Tensor)
        assert len(input_ids) == len(loss_mask)
        assert loss_mask.sum() > 0

    # 仅提供待回答的用户消息并请求 generation prompt 时，渲染尾部进入助手角色与已打开的 think 块。
    def test_generation_prompt_enters_thinking_block(self, mock_tokenizer, kimi_template):
        parser = KimiK25Parser(mock_tokenizer, kimi_template)
        conversation = [{"role": "user", "content": "Hello!"}]

        formatted = parser.format(conversation, add_generation_prompt=True)

        assert formatted.endswith("<|im_assistant|>assistant<|im_middle|><think>")

    def test_multi_turn_conversation(self, mock_tokenizer, kimi_template):
        parser = KimiK25Parser(mock_tokenizer, kimi_template)
        conversation = [
            {"role": "user", "content": "Hello!"},
            {"role": "assistant", "content": "Hi!"},
            {"role": "user", "content": "How are you?"},
            {"role": "assistant", "content": "I am fine."},
        ]
        input_ids, loss_mask = parser.parse(conversation, max_length=512)

        assert isinstance(input_ids, torch.Tensor)
        assert loss_mask.sum() > 0


# 用 <|image|> 或结构化图片内容表示占位，替换成媒体开始、内容、pad、结束控制符。
# 这里检查字符串边界与出现次数，无图像解码或视觉编码。
class TestKimiK25ParserImageHandling:
    """Tests for image placeholder handling."""

    def test_image_placeholder_replacement(self, mock_tokenizer, kimi_template):
        parser = KimiK25Parser(mock_tokenizer, kimi_template)
        conversation = [
            {"role": "user", "content": "<|image|> What is this?"},
            {"role": "assistant", "content": "A cat."},
        ]

        formatted = parser.format(conversation)

        assert "<|image|>" not in formatted
        assert "<|media_begin|>" in formatted
        assert "<|media_content|>" in formatted
        assert "<|media_end|>" in formatted
        assert "<|media_pad|>" in formatted

    def test_multiple_images(self, mock_tokenizer, kimi_template):
        parser = KimiK25Parser(mock_tokenizer, kimi_template)
        conversation = [
            {
                "role": "user",
                "content": "<|image|> First image. <|image|> Second image. Compare them.",
            },
            {"role": "assistant", "content": "They are different."},
        ]

        formatted = parser.format(conversation)

        assert formatted.count("<|media_begin|>") == 2
        assert formatted.count("<|media_end|>") == 2

    def test_multimodal_content_format(self, mock_tokenizer, kimi_template):
        """Test content as list of dicts (OpenAI multimodal format)."""
        parser = KimiK25Parser(mock_tokenizer, kimi_template)
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "http://example.com/img.jpg"}},
                    {"type": "text", "text": "What is this?"},
                ],
            },
            {"role": "assistant", "content": "A cat."},
        ]

        formatted = parser.format(conversation)

        assert "<|media_begin|>" in formatted
        assert "What is this?" in formatted


# 关闭展开时，把占位符留给下游 multimodal processor；显式和默认展开结果相同，无图片时两种模式输出一致。
class TestKimiK25ParserMediaTokenPassthrough:
    """Tests for expand_media_tokens=False (sglang inference passthrough)."""

    def test_string_placeholder_kept(self, mock_tokenizer, kimi_template):
        parser = KimiK25Parser(mock_tokenizer, kimi_template)
        conversation = [
            {"role": "user", "content": "<|image|> What is this?"},
            {"role": "assistant", "content": "A cat."},
        ]
        formatted = parser.format(conversation, expand_media_tokens=False)

        assert "<|image|>" in formatted
        assert "<|media_begin|>" not in formatted
        assert "<|media_pad|>" not in formatted

    def test_multiple_placeholders_kept(self, mock_tokenizer, kimi_template):
        parser = KimiK25Parser(mock_tokenizer, kimi_template)
        conversation = [
            {"role": "user", "content": "<|image|> First. <|image|> Second."},
            {"role": "assistant", "content": "Two images."},
        ]
        formatted = parser.format(conversation, expand_media_tokens=False)

        assert formatted.count("<|image|>") == 2
        assert "<|media_begin|>" not in formatted

    def test_list_content_placeholder_kept(self, mock_tokenizer, kimi_template):
        parser = KimiK25Parser(mock_tokenizer, kimi_template)
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "http://example.com/img.jpg"}},
                    {"type": "text", "text": "Describe this."},
                ],
            },
            {"role": "assistant", "content": "A photo."},
        ]
        formatted = parser.format(conversation, expand_media_tokens=False)

        assert "<|image|>" in formatted
        assert "<|media_begin|>" not in formatted
        assert "Describe this." in formatted

    def test_default_expands_media_tokens(self, mock_tokenizer, kimi_template):
        parser = KimiK25Parser(mock_tokenizer, kimi_template)
        conversation = [
            {"role": "user", "content": "<|image|> What is this?"},
            {"role": "assistant", "content": "A cat."},
        ]
        formatted_default = parser.format(conversation)
        formatted_explicit = parser.format(conversation, expand_media_tokens=True)

        assert "<|media_begin|>" in formatted_default
        assert formatted_default == formatted_explicit

    def test_no_images_unaffected(self, mock_tokenizer, kimi_template):
        parser = KimiK25Parser(mock_tokenizer, kimi_template)
        conversation = [
            {"role": "user", "content": "Hello!"},
            {"role": "assistant", "content": "Hi!"},
        ]
        fmt_expand = parser.format(conversation, expand_media_tokens=True)
        fmt_passthrough = parser.format(conversation, expand_media_tokens=False)

        assert fmt_expand == fmt_passthrough


# 历史回答仍作为上下文保留，历史 reasoning 在渲染时剥去，最后一轮保留 think 与答案。下面用一轮、两轮和三轮分别定位。
class TestKimiK25ParserThinkingBlocks:
    """Tests for thinking block handling."""

    def test_thinking_block_preserved(self, mock_tokenizer, kimi_template):
        parser = KimiK25Parser(mock_tokenizer, kimi_template)
        conversation = [
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "<think>Let me calculate...</think>The answer is 4."},
        ]

        formatted = parser.format(conversation)

        assert "<think>Let me calculate...</think>" in formatted

    # 该例只断言 mask 的和大于 0，无法单独证明 think span 确实受到监督。标签是否保留由相邻渲染用例补充。
    def test_thinking_block_in_loss_mask(self, mock_tokenizer, kimi_template):
        parser = KimiK25Parser(mock_tokenizer, kimi_template)
        conversation = [
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": "<think>thinking</think>answer"},
        ]

        input_ids, loss_mask = parser.parse(conversation, max_length=512)

        assert loss_mask.sum() > 0

    def test_multi_turn_with_thinking_strips_history(self, mock_tokenizer, kimi_template):
        """Only the last assistant turn keeps its thinking block."""
        parser = KimiK25Parser(mock_tokenizer, kimi_template)
        conversation = [
            {"role": "user", "content": "First question"},
            {"role": "assistant", "content": "<think>thinking1</think>answer1"},
            {"role": "user", "content": "Second question"},
            {"role": "assistant", "content": "<think>thinking2</think>answer2"},
        ]

        formatted = parser.format(conversation)
        input_ids, loss_mask = parser.parse(conversation, max_length=512)

        # 拆成三个独立检查：较早 thinking 消失、较早回答留下、末轮 thinking 留下。
        assert "<think>thinking1</think>" not in formatted
        assert "answer1" in formatted
        assert "<think>thinking2</think>" in formatted
        assert loss_mask.sum() > 0

    def test_single_turn_thinking_preserved(self, mock_tokenizer, kimi_template):
        parser = KimiK25Parser(mock_tokenizer, kimi_template)
        conversation = [
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "<think>Let me calculate...</think>The answer is 4."},
        ]

        formatted = parser.format(conversation)
        assert "<think>Let me calculate...</think>" in formatted

    def test_three_turns_only_last_thinking_kept(self, mock_tokenizer, kimi_template):
        parser = KimiK25Parser(mock_tokenizer, kimi_template)
        conversation = [
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "<think>t1</think>A1"},
            {"role": "user", "content": "Q2"},
            {"role": "assistant", "content": "<think>t2</think>A2"},
            {"role": "user", "content": "Q3"},
            {"role": "assistant", "content": "<think>t3</think>A3"},
        ]

        formatted = parser.format(conversation)
        assert "<think>t1</think>" not in formatted
        assert "<think>t2</think>" not in formatted
        assert "<think>t3</think>" in formatted
        assert "A1" in formatted
        assert "A2" in formatted
        assert "A3" in formatted


# 单轮例见到用户轮结束标记并有监督，双轮例也有监督。两例均未逐位验证用户 mask 全 0。
class TestKimiK25ParserLossMask:
    """Tests for loss mask generation."""

    def test_loss_mask_only_on_assistant(self, mock_tokenizer, kimi_template):
        parser = KimiK25Parser(mock_tokenizer, kimi_template)
        conversation = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ]

        input_ids, loss_mask = parser.parse(conversation, max_length=512)

        formatted = parser.format(conversation)
        assert loss_mask.sum() > 0
        user_part_end = formatted.find("<|im_end|>")
        assert user_part_end > 0

    def test_loss_mask_multi_turn(self, mock_tokenizer, kimi_template):
        parser = KimiK25Parser(mock_tokenizer, kimi_template)
        conversation = [
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "A1"},
            {"role": "user", "content": "Q2"},
            {"role": "assistant", "content": "A2"},
        ]

        input_ids, loss_mask = parser.parse(conversation, max_length=512)

        assert loss_mask.sum() > 0


# 有显式 system 消息时检查角色标记与正文仍进入格式化结果，保持可供模型读取的提示上下文。
class TestKimiK25ParserSystemMessage:
    """Tests for system message handling."""

    def test_with_system_message(self, mock_tokenizer, kimi_template):
        parser = KimiK25Parser(mock_tokenizer, kimi_template)
        conversation = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ]

        formatted = parser.format(conversation)

        assert "<|im_system|>" in formatted
        assert "You are helpful." in formatted


# 长输入设置 max_length=100，只断言 ID/掩码长度都不超过上限，未检查截断时边界 token 是否全部正确。
class TestKimiK25ParserTruncation:
    """Tests for max_length truncation."""

    def test_truncation(self, mock_tokenizer, kimi_template):
        parser = KimiK25Parser(mock_tokenizer, kimi_template)
        conversation = [
            {"role": "user", "content": "A" * 1000},
            {"role": "assistant", "content": "B" * 1000},
        ]

        input_ids, loss_mask = parser.parse(conversation, max_length=100)

        assert len(input_ids) <= 100
        assert len(loss_mask) <= 100


# 已经有 Kimi 角色控制符的字符串可以直接 parse，避免将预先格式化的行重复格式化。
class TestKimiK25ParserPreformatted:
    """Tests for preformatted text parsing."""

    def test_preformatted_text(self, mock_tokenizer, kimi_template):
        parser = KimiK25Parser(mock_tokenizer, kimi_template)
        preformatted = (
            "<|im_user|>user<|im_middle|>Hello<|im_end|>"
            "<|im_assistant|>assistant<|im_middle|>Hi there!<|im_end|>"
        )

        input_ids, loss_mask = parser.parse(preformatted, max_length=512, preformatted=True)

        assert isinstance(input_ids, torch.Tensor)
        assert loss_mask.sum() > 0


# 构造 OpenAI 风格函数调用和工具返回，无真实工具执行。验证文本把调用放在助手段，并把工具返回编码到独立角色。
class TestKimiK25ParserToolCalls:
    """Tests for tool/function call handling."""

    # 工具结果使用 call_1 与调用配对；无 ID 用例保留工具正文而省略返回标题，多调用用例以标记计数约束两次往返。
    def test_tool_role_formatted(self, mock_tokenizer, kimi_template):
        parser = KimiK25Parser(mock_tokenizer, kimi_template)
        conversation = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "What is the weather?"},
            {
                "role": "assistant",
                "content": "Let me check.",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city": "NYC"}'},
                    }
                ],
            },
            {"role": "tool", "content": '{"temp": 72}', "tool_call_id": "call_1"},
            {"role": "assistant", "content": "It is 72 degrees."},
        ]

        formatted = parser.format(conversation)

        assert "<|im_system|>tool<|im_middle|>" in formatted
        assert "## Return of call_1" in formatted
        assert '{"temp": 72}' in formatted
        assert "<|tool_calls_section_begin|>" in formatted
        assert "<|tool_call_begin|>call_1" in formatted
        assert '<|tool_call_argument_begin|>{"city": "NYC"}' in formatted
        assert "<|tool_call_end|>" in formatted
        assert "<|tool_calls_section_end|>" in formatted

    # 这条用例只要求对话产生某些监督，现有断言没有定位工具结果的掩码位。
    def test_tool_role_no_loss_mask(self, mock_tokenizer, kimi_template):
        """Tool messages should not have loss — only assistant turns do."""
        parser = KimiK25Parser(mock_tokenizer, kimi_template)
        conversation = [
            {"role": "user", "content": "Check weather"},
            {
                "role": "assistant",
                "content": "Checking.",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "content": '{"temp": 72}', "tool_call_id": "call_1"},
            {"role": "assistant", "content": "72 degrees."},
        ]

        input_ids, loss_mask = parser.parse(conversation, max_length=512)

        assert loss_mask.sum() > 0

    def test_tool_without_call_id(self, mock_tokenizer, kimi_template):
        parser = KimiK25Parser(mock_tokenizer, kimi_template)
        conversation = [
            {"role": "user", "content": "Do something"},
            {"role": "assistant", "content": "Ok."},
            {"role": "tool", "content": '{"result": "done"}'},
            {"role": "assistant", "content": "Done."},
        ]

        formatted = parser.format(conversation)

        assert "<|im_system|>tool<|im_middle|>" in formatted
        assert '{"result": "done"}' in formatted
        assert "## Return of" not in formatted

    def test_multiple_tool_calls(self, mock_tokenizer, kimi_template):
        parser = KimiK25Parser(mock_tokenizer, kimi_template)
        conversation = [
            {"role": "user", "content": "Compare weather"},
            {
                "role": "assistant",
                "content": "Checking both.",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city": "NYC"}'},
                    },
                    {
                        "id": "call_2",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": '{"city": "LA"}'},
                    },
                ],
            },
            {"role": "tool", "content": '{"temp": 72}', "tool_call_id": "call_1"},
            {"role": "tool", "content": '{"temp": 85}', "tool_call_id": "call_2"},
            {"role": "assistant", "content": "NYC is 72, LA is 85."},
        ]

        formatted = parser.format(conversation)

        assert formatted.count("<|tool_call_begin|>") == 2
        assert formatted.count("<|tool_call_end|>") == 2
        assert formatted.count("<|im_system|>tool<|im_middle|>") == 2
        assert "## Return of call_1" in formatted
        assert "## Return of call_2" in formatted

    def test_assistant_with_tool_calls_gets_loss(self, mock_tokenizer, kimi_template):
        """Assistant turns that include tool_calls should still have loss computed."""
        parser = KimiK25Parser(mock_tokenizer, kimi_template)
        conversation = [
            {"role": "user", "content": "Weather?"},
            {
                "role": "assistant",
                "content": "Checking.",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": "{}"},
                    }
                ],
            },
            {"role": "tool", "content": '{"temp": 72}', "tool_call_id": "call_1"},
            {"role": "assistant", "content": "72 degrees."},
        ]

        input_ids, loss_mask = parser.parse(conversation, max_length=1024)

        assert loss_mask.sum() > 0
        assert isinstance(input_ids, torch.Tensor)


# 兼容只含关闭标签的推理，给末轮补一个 opener，普通回答补空 think，合规 think 不重复包装。
class TestKimiK25ThinkRecovery:
    def test_recovers_missing_open_think(self, mock_tokenizer, kimi_template):
        parser = KimiK25Parser(mock_tokenizer, kimi_template)
        conversation = [
            {"role": "user", "content": "What is flash attention"},
            {"role": "assistant", "content": "let me think</think>It is fast attention."},
        ]
        formatted = parser.format(conversation)
        assistant = formatted.split("<|im_assistant|>assistant<|im_middle|>", 1)[1]
        assert "<think></think>" not in assistant
        assert assistant.count("<think>") == 1
        assert assistant.count("</think>") == 1
        assert assistant.startswith("<think>let me think</think>It is fast attention.")

    def test_plain_answer_still_gets_empty_think(self, mock_tokenizer, kimi_template):
        parser = KimiK25Parser(mock_tokenizer, kimi_template)
        conversation = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
        ]
        formatted = parser.format(conversation)
        assistant = formatted.split("<|im_assistant|>assistant<|im_middle|>", 1)[1]
        assert assistant.startswith("<think></think>Hello!")

    def test_wellformed_think_unchanged(self, mock_tokenizer, kimi_template):
        parser = KimiK25Parser(mock_tokenizer, kimi_template)
        conversation = [
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "<think>reason</think>answer"},
        ]
        formatted = parser.format(conversation)
        assistant = formatted.split("<|im_assistant|>assistant<|im_middle|>", 1)[1]
        assert assistant.count("<think>") == 1
        assert assistant.startswith("<think>reason</think>answer")


# 直接输入开闭不平衡、匹配及无标签三种字符串，再验证真实 parser 的复原输出通过同一检查。
class TestThinkBalanceCheck:
    def test_flags_dropped_open_think(self):
        from torchspec.data.parse import has_unbalanced_thinking_tags

        assert has_unbalanced_thinking_tags("<think></think>reasoning</think>answer") is True

    def test_wellformed_think_ok(self):
        from torchspec.data.parse import has_unbalanced_thinking_tags

        assert has_unbalanced_thinking_tags("<think>reasoning</think>answer") is False

    def test_plain_empty_think_ok(self):
        from torchspec.data.parse import has_unbalanced_thinking_tags

        assert has_unbalanced_thinking_tags("<think></think>plain answer") is False

    def test_no_think_ok(self):
        from torchspec.data.parse import has_unbalanced_thinking_tags

        assert has_unbalanced_thinking_tags("just an answer") is False

    def test_catches_unfixed_parser_output(self, mock_tokenizer, kimi_template):
        from torchspec.data.parse import KimiK25Parser, has_unbalanced_thinking_tags

        parser = KimiK25Parser(mock_tokenizer, kimi_template)
        conv = [
            {"role": "user", "content": "Q"},
            {"role": "assistant", "content": "reasoning</think>answer"},
        ]
        formatted = parser.format(conv)
        assert has_unbalanced_thinking_tags(formatted) is False


# 输入通过 reasoning_content、thinking、reasoning 传来时，统一生成一个完整 think；正文已经带标签时只保留原一组。
class TestKimiK25ReasoningField:
    def _asst(self, parser, conv):
        return parser.format(conv).split("<|im_assistant|>assistant<|im_middle|>", 1)[1]

    @pytest.mark.parametrize("field", ["reasoning_content", "thinking", "reasoning"])
    def test_reasoning_field_reconstructed(self, mock_tokenizer, kimi_template, field):
        parser = KimiK25Parser(mock_tokenizer, kimi_template)
        conv = [
            {"role": "user", "content": "Q"},
            {"role": "assistant", "content": "the answer", field: "the reasoning"},
        ]
        a = self._asst(parser, conv)
        assert a.startswith("<think>the reasoning</think>the answer")
        assert "<think></think>" not in a
        assert a.count("<think>") == 1 and a.count("</think>") == 1

    def test_inline_think_not_double_wrapped(self, mock_tokenizer, kimi_template):
        parser = KimiK25Parser(mock_tokenizer, kimi_template)
        conv = [
            {"role": "user", "content": "Q"},
            {"role": "assistant", "content": "<think>r</think>a", "reasoning_content": "r"},
        ]
        a = self._asst(parser, conv)
        assert a.count("<think>") == 1
        assert a.startswith("<think>r</think>a")

    def test_plain_answer_no_field_unchanged(self, mock_tokenizer, kimi_template):
        parser = KimiK25Parser(mock_tokenizer, kimi_template)
        conv = [{"role": "user", "content": "Q"}, {"role": "assistant", "content": "answer"}]
        a = self._asst(parser, conv)
        assert a.startswith("<think></think>answer")

    def test_non_last_turn_reasoning_field_stripped(self, mock_tokenizer, kimi_template):
        parser = KimiK25Parser(mock_tokenizer, kimi_template)
        conv = [
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "a1", "reasoning_content": "r1"},
            {"role": "user", "content": "Q2"},
            {"role": "assistant", "content": "a2", "reasoning_content": "r2"},
        ]
        formatted = parser.format(conv)
        first = formatted.split("<|im_assistant|>assistant<|im_middle|>")[1]
        last = formatted.split("<|im_assistant|>assistant<|im_middle|>")[2]
        # 把两轮助手正文切开，比对第一轮只有空 think 与 a1，最后一轮仍携带 r2。对照防止移除历史 reasoning 时丢失历史答案。
        assert "r1" not in first and first.startswith("<think></think>a1")
        assert last.startswith("<think>r2</think>a2")


# 两轮都缺 opener，历史轮应删 r1 并保留 a1，末轮应补齐 r2 的 opening tag，同时保持整串标签平衡。
class TestKimiK25MultiTurnDroppedOpener:
    def test_non_last_dropped_opener_stripped(self, mock_tokenizer, kimi_template):
        parser = KimiK25Parser(mock_tokenizer, kimi_template)
        conv = [
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "r1</think>a1"},
            {"role": "user", "content": "Q2"},
            {"role": "assistant", "content": "r2</think>a2"},
        ]
        formatted = parser.format(conv)
        from torchspec.data.parse import has_unbalanced_thinking_tags

        assert has_unbalanced_thinking_tags(formatted) is False
        first = formatted.split("<|im_assistant|>assistant<|im_middle|>")[1]
        last = formatted.split("<|im_assistant|>assistant<|im_middle|>")[2]
        assert first.startswith("<think></think>a1")
        assert "r1" not in first
        assert last.startswith("<think>r2</think>a2")
