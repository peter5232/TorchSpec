"""Tests for MiniMaxParser and minimax-m2 template."""

from unittest.mock import MagicMock

import pytest
import torch

from torchspec.data.parse import MiniMaxParser
from torchspec.data.template import TEMPLATE_REGISTRY


# 预留 MiniMax 角色、图片和工具标记的离散 ID，其余文本按简化扫描登记，MagicMock 只承载返回的 input_ids。
# 测试实际 parser，不验证真实 BPE、特殊 token 属性或图像编码。
class MockMiniMaxTokenizer:
    """Mock tokenizer that behaves like MiniMax-M2 tokenizer for testing."""

    def __init__(self):
        # pad/unk 与模型风格的控制符 ID 分开，普通词片段后续动态分配；不加载真实 MiniMax tokenizer。
        self.pad_token_id = 200000
        self.unk_token_id = 200021
        self._vocab = {
            "]~!b[": 200034,
            "]~b]": 200019,
            "[e~[": 200020,
            "]!d~[": 200021,
            "]!p~[": 200000,
            "<think>": 200050,
            "</think>": 200051,
            "<minimax:tool_call>": 200052,
            "</minimax:tool_call>": 200053,
            "]<]start of image[>[": 200029,
            "]<]end of image[>[": 200030,
            "]<]vision pad[>[": 200033,
            "\n": 1000,
            "system": 1001,
            "user": 1002,
            "ai": 1003,
            "tool": 1004,
        }
        self._next_id = 2000

    def _get_token_id(self, token: str) -> int:
        # 词表只在第一次见到片段时增加，重复格式化同一文本应得到同一 ID。
        if token in self._vocab:
            return self._vocab[token]
        self._vocab[token] = self._next_id
        self._next_id += 1
        return self._vocab[token]

    def encode(self, text: str, add_special_tokens: bool = True) -> list:
        # 除空白、尖括号外还在方括号处切分以识别 MiniMax 控制串；扫描结果不能用字符数估算真实 token 长度。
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
                while word_end < len(text) and text[word_end] not in " \n<>[]":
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
        # 产生 [1,T] 供 parser 按单样本处理；截断只切列表，未进行真实 tokenizer 的 padding/特殊 token 后处理。
        tokens = self.encode(text, add_special_tokens)
        if truncation and max_length and len(tokens) > max_length:
            tokens = tokens[:max_length]
        result = MagicMock()
        if return_tensors == "pt":
            result.input_ids = torch.tensor([tokens])
        else:
            result.input_ids = [tokens]
        return result

    def decode(self, token_ids) -> str:
        # 通过同实例逆词表恢复片段；用它检查格式文本时，覆盖的是替身编码后的内容保留。
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.tolist()
        id_to_token = {v: k for k, v in self._vocab.items()}
        return "".join(id_to_token.get(tid, f"[{tid}]") for tid in token_ids)

    def convert_tokens_to_ids(self, token: str) -> int:
        # 未知符号返回 unk；这条回退使测试可继续运行，但不能证明远端模型认识该控制符。
        return self._vocab.get(token, self.unk_token_id)


@pytest.fixture
def mock_tokenizer():
    # 每次 fixture 重置可变词表，防止此前 encode 的片段影响后续最长前缀匹配。
    return MockMiniMaxTokenizer()


@pytest.fixture
def minimax_template():
    # 从真实注册表取minimax-m2对象，供MiniMaxParser使用同一默认system与占位配置，不在测试内重造模板。
    return TEMPLATE_REGISTRY.get("minimax-m2")


# 模型注册项定义 ai/user 的换行头、[e~[ 结束标记、图片占位与默认 system 文本。
class TestMiniMaxTemplateRegistration:
    def test_template_registered(self):
        # 公开模板名称必须出现在注册列表，保护配置查找入口；不调用真实模型tokenizer。
        assert "minimax-m2" in TEMPLATE_REGISTRY.get_all_template_names()

    def test_template_attributes(self):
        # 固定ai/user头、结束符、parser类型、图片占位和默认system全文，避免模板与专用解析协议脱节。
        template = TEMPLATE_REGISTRY.get("minimax-m2")
        assert template.assistant_header == "]~b]ai\n"
        assert template.user_header == "]~b]user\n"
        assert template.end_of_turn_token == "[e~["
        assert template.parser_type == "minimax-m2"
        assert template.image_placeholder == "<image>"
        assert (
            template.system_prompt
            == "You are a helpful assistant. Your name is MiniMax-M2.5 and is built by MiniMax."
        )


# 小对话检查输出可解析。显式 system 内容应替换默认自我介绍，未提供时使用模板默认。
class TestMiniMaxParserBasic:
    def test_parser_initialization(self, mock_tokenizer, minimax_template):
        # 构造真实MiniMaxParser，核对BOS+system头和各角色常量，防止后续format使用不匹配的协议字符串。
        parser = MiniMaxParser(mock_tokenizer, minimax_template)
        assert parser.ASSISTANT_HEADER == "]~b]ai\n"
        assert parser.USER_HEADER == "]~b]user\n"
        assert parser.END_TOKEN == "[e~["
        assert parser.SYSTEM_HEADER == "]~!b[]~b]system\n"

    def test_single_turn_conversation(self, mock_tokenizer, minimax_template):
        # 最小问答经parse返回等长ID/mask Tensor且有监督；该烟雾测试不逐位证明只有助手被标记。
        parser = MiniMaxParser(mock_tokenizer, minimax_template)
        conversation = [
            {"role": "user", "content": "Hello!"},
            {"role": "assistant", "content": "Hi there!"},
        ]
        input_ids, loss_mask = parser.parse(conversation, max_length=512)

        assert isinstance(input_ids, torch.Tensor)
        assert isinstance(loss_mask, torch.Tensor)
        assert len(input_ids) == len(loss_mask)
        assert loss_mask.sum() > 0

    def test_multi_turn_conversation(self, mock_tokenizer, minimax_template):
        # 两轮输入检查parse仍产生token Tensor和非零监督，覆盖角色重复后的基本可解析性，不验证每轮精确边界。
        parser = MiniMaxParser(mock_tokenizer, minimax_template)
        conversation = [
            {"role": "user", "content": "Hello!"},
            {"role": "assistant", "content": "Hi!"},
            {"role": "user", "content": "How are you?"},
            {"role": "assistant", "content": "I am fine."},
        ]
        input_ids, loss_mask = parser.parse(conversation, max_length=512)

        assert isinstance(input_ids, torch.Tensor)
        assert loss_mask.sum() > 0

    def test_format_structure(self, mock_tokenizer, minimax_template):
        # 没有显式system时检查BOS系统前缀、user/ai头及三个结束符，锁定默认系统消息也占一个完整轮次。
        parser = MiniMaxParser(mock_tokenizer, minimax_template)
        conversation = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ]
        formatted = parser.format(conversation)

        assert formatted.startswith("]~!b[]~b]system\n")
        assert "]~b]user\n" in formatted
        assert "]~b]ai\n" in formatted
        assert formatted.count("[e~[") == 3  # system + user + assistant


class TestMiniMaxParserSystemMessage:
    def test_explicit_system_message(self, mock_tokenizer, minimax_template):
        # 首条自定义system应覆盖模板介绍；同时要求新正文出现、MiniMax-M2.5消失，防止两个system文本叠加。
        parser = MiniMaxParser(mock_tokenizer, minimax_template)
        conversation = [
            {"role": "system", "content": "You are a custom assistant."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ]
        formatted = parser.format(conversation)

        assert "You are a custom assistant." in formatted
        assert "MiniMax-M2.5" not in formatted

    def test_default_system_prompt(self, mock_tokenizer, minimax_template):
        # 不提供system消息时format应补模板默认身份文本；与显式覆盖用例共同约束回退分支。
        parser = MiniMaxParser(mock_tokenizer, minimax_template)
        conversation = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ]
        formatted = parser.format(conversation)

        assert "MiniMax-M2.5" in formatted

    # 生成提示停在 ai 角色头和已打开的 think 段，给接下来由模型生成的内容留位置。
    def test_generation_prompt(self, mock_tokenizer, minimax_template):
        parser = MiniMaxParser(mock_tokenizer, minimax_template)
        conversation = [
            {"role": "user", "content": "Hello"},
        ]
        formatted = parser.format(conversation, add_generation_prompt=True)

        assert formatted.endswith("]~b]ai\n<think>\n")


# 多轮只保留最新 think，前轮答案仍在上下文。单独的 reasoning_content 会转成带换行的标签区。
class TestMiniMaxParserThinkingBlocks:
    def test_thinking_preserved_single_turn(self, mock_tokenizer, minimax_template):
        # 最后user之后的助手正文带完整think，检查标签、推理与答案都留下；仅验证文本内容，不验证mask或换行逐字相等。
        parser = MiniMaxParser(mock_tokenizer, minimax_template)
        conversation = [
            {"role": "user", "content": "What is 2+2?"},
            {
                "role": "assistant",
                "content": "<think>\nLet me calculate.\n</think>\n\nThe answer is 4.",
            },
        ]
        formatted = parser.format(conversation)

        assert "<think>" in formatted
        assert "Let me calculate." in formatted
        assert "The answer is 4." in formatted

    def test_thinking_stripped_from_earlier_turns(self, mock_tokenizer, minimax_template):
        # 两轮各带t1/t2，要求历史t1消失而A1仍在，末轮t2和A2保留，保护去推理不丢历史上下文。
        parser = MiniMaxParser(mock_tokenizer, minimax_template)
        conversation = [
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "<think>\nt1\n</think>\n\nA1"},
            {"role": "user", "content": "Q2"},
            {"role": "assistant", "content": "<think>\nt2\n</think>\n\nA2"},
        ]
        formatted = parser.format(conversation)

        assert "t1" not in formatted
        assert "A1" in formatted
        assert "<think>" in formatted
        assert "t2" in formatted
        assert "A2" in formatted

    def test_three_turns_only_last_thinking_kept(self, mock_tokenizer, minimax_template):
        # 三轮用独立标记区分，要求删除t1/t2而保留t3及所有答案；覆盖多段历史清理而非仅上一轮。
        parser = MiniMaxParser(mock_tokenizer, minimax_template)
        conversation = [
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "<think>\nt1\n</think>\n\nA1"},
            {"role": "user", "content": "Q2"},
            {"role": "assistant", "content": "<think>\nt2\n</think>\n\nA2"},
            {"role": "user", "content": "Q3"},
            {"role": "assistant", "content": "<think>\nt3\n</think>\n\nA3"},
        ]
        formatted = parser.format(conversation)

        assert "t1" not in formatted
        assert "t2" not in formatted
        assert "t3" in formatted
        assert "A1" in formatted
        assert "A2" in formatted
        assert "A3" in formatted

    def test_reasoning_content_field(self, mock_tokenizer, minimax_template):
        # 推理放独立reasoning_content、答案放content，要求带换行的think重建和答案共存，覆盖非内联输入格式。
        parser = MiniMaxParser(mock_tokenizer, minimax_template)
        conversation = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "The answer.", "reasoning_content": "Let me think."},
        ]
        formatted = parser.format(conversation)

        assert "<think>\nLet me think.\n</think>" in formatted
        assert "The answer." in formatted

    # 现有测试只比较 mask.sum() > 0；未切出 reasoning 的 token 位置，不能把它当作逐位监督检查。
    def test_thinking_in_loss_mask(self, mock_tokenizer, minimax_template):
        # 这里只约束监督总数大于零；答案被监督即可通过，不能单凭本例证明 think 内每个 token 都为 1。
        parser = MiniMaxParser(mock_tokenizer, minimax_template)
        conversation = [
            {"role": "user", "content": "Question"},
            {"role": "assistant", "content": "<think>\nthinking\n</think>\n\nanswer"},
        ]
        input_ids, loss_mask = parser.parse(conversation, max_length=512)

        assert loss_mask.sum() > 0


# 用户正文的 <image> 和结构化 image/image_url 都可转成视觉开始、pad、结束标记。
# 助手正文中的形似占位符的文本不展开，两张图的控制符按图片数配对。
class TestMiniMaxParserImageHandling:
    def test_image_placeholder_replacement(self, mock_tokenizer, minimax_template):
        # 用户正文一个<image>必须被三个视觉控制符替代，原占位消失；只测文本序列化，不生成视觉patch。
        parser = MiniMaxParser(mock_tokenizer, minimax_template)
        conversation = [
            {"role": "user", "content": "<image>\nWhat is this?"},
            {"role": "assistant", "content": "A cat."},
        ]
        formatted = parser.format(conversation)

        assert "<image>" not in formatted
        assert "]<]start of image[>[" in formatted
        assert "]<]vision pad[>[" in formatted
        assert "]<]end of image[>[" in formatted

    def test_multiple_images(self, mock_tokenizer, minimax_template):
        # 用户正文连续两个图片占位，要求视觉开始和结束各两次，防止只替换首项或丢失成对边界。
        parser = MiniMaxParser(mock_tokenizer, minimax_template)
        conversation = [
            {"role": "user", "content": "<image>\n<image>\nCompare these."},
            {"role": "assistant", "content": "They differ."},
        ]
        formatted = parser.format(conversation)

        assert formatted.count("]<]start of image[>[") == 2
        assert formatted.count("]<]end of image[>[") == 2

    def test_image_not_replaced_in_assistant(self, mock_tokenizer, minimax_template):
        # 助手把<image>当普通解释文本时不得生成视觉开始符，保护字符串展开只适用于用户角色。
        parser = MiniMaxParser(mock_tokenizer, minimax_template)
        conversation = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Use <image> tag."},
        ]
        formatted = parser.format(conversation)

        assert "]<]start of image[>[" not in formatted

    def test_multimodal_list_content(self, mock_tokenizer, minimax_template):
        # content列表用image项加text项，format应同时输出媒体头与问题文字，覆盖结构化输入到字符串的拼接。
        parser = MiniMaxParser(mock_tokenizer, minimax_template)
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": "What is this?"},
                ],
            },
            {"role": "assistant", "content": "A dog."},
        ]
        formatted = parser.format(conversation)

        assert "]<]start of image[>[" in formatted
        assert "What is this?" in formatted

    def test_multimodal_image_url_content(self, mock_tokenizer, minimax_template):
        # 换用OpenAI风格image_url并在前面放text，要求媒体头与Describe均保留；链接只是元数据，不下载图像。
        parser = MiniMaxParser(mock_tokenizer, minimax_template)
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Describe:"},
                    {"type": "image_url", "image_url": {"url": "http://example.com/img.jpg"}},
                ],
            },
            {"role": "assistant", "content": "A landscape."},
        ]
        formatted = parser.format(conversation)

        assert "]<]start of image[>[" in formatted
        assert "Describe:" in formatted


# 禁用展开则保留原占位，给下游引擎处理媒体；默认与显式打开相同，无图片文本不受影响。
class TestMiniMaxParserMediaTokenPassthrough:
    """Tests for expand_media_tokens=False (sglang inference passthrough)."""

    def test_string_placeholder_kept(self, mock_tokenizer, minimax_template):
        # 关闭展开后保留<image>且不出现视觉开始/pad，确保引擎还可接手原始占位处理。
        parser = MiniMaxParser(mock_tokenizer, minimax_template)
        conversation = [
            {"role": "user", "content": "<image>\nWhat is this?"},
            {"role": "assistant", "content": "A cat."},
        ]
        formatted = parser.format(conversation, expand_media_tokens=False)

        assert "<image>" in formatted
        assert "]<]start of image[>[" not in formatted
        assert "]<]vision pad[>[" not in formatted

    def test_multiple_placeholders_kept(self, mock_tokenizer, minimax_template):
        # 禁用展开的双图输入必须留下两个占位并无视觉头；原图数量不能因透传模式被合并。
        parser = MiniMaxParser(mock_tokenizer, minimax_template)
        conversation = [
            {"role": "user", "content": "<image>\n<image>\nCompare."},
            {"role": "assistant", "content": "They differ."},
        ]
        formatted = parser.format(conversation, expand_media_tokens=False)

        assert formatted.count("<image>") == 2
        assert "]<]start of image[>[" not in formatted

    def test_list_content_placeholder_kept(self, mock_tokenizer, minimax_template):
        # 结构化image项在透传模式下转为<image>，同列文本仍保留；防止开关只影响字符串输入。
        parser = MiniMaxParser(mock_tokenizer, minimax_template)
        conversation = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": "Describe this."},
                ],
            },
            {"role": "assistant", "content": "A photo."},
        ]
        formatted = parser.format(conversation, expand_media_tokens=False)

        assert "<image>" in formatted
        assert "]<]start of image[>[" not in formatted
        assert "Describe this." in formatted

    def test_default_expands_media_tokens(self, mock_tokenizer, minimax_template):
        # 比较省略开关与显式True的完整渲染结果，并确认有视觉头，锁定默认值与执行分支一致。
        parser = MiniMaxParser(mock_tokenizer, minimax_template)
        conversation = [
            {"role": "user", "content": "<image>\nWhat is this?"},
            {"role": "assistant", "content": "A cat."},
        ]
        formatted_default = parser.format(conversation)
        formatted_explicit = parser.format(conversation, expand_media_tokens=True)

        assert "]<]start of image[>[" in formatted_default
        assert formatted_default == formatted_explicit

    def test_no_images_unaffected(self, mock_tokenizer, minimax_template):
        # 对纯文本问答切换媒体展开，要求完整输出一致，证明开关不会改普通角色或正文结构。
        parser = MiniMaxParser(mock_tokenizer, minimax_template)
        conversation = [
            {"role": "user", "content": "Hello!"},
            {"role": "assistant", "content": "Hi!"},
        ]
        fmt_expand = parser.format(conversation, expand_media_tokens=True)
        fmt_passthrough = parser.format(conversation, expand_media_tokens=False)

        assert fmt_expand == fmt_passthrough


# 用单个函数调用、连续调用及工具结果验证格式序列，将 name 和参数序列化到 invoke/parameter，
# 多条连续工具消息组成一个 tool 角色正文内的多个 response。没有调用任何工具。
class TestMiniMaxParserToolCalls:
    def test_tool_call_formatted(self, mock_tokenizer, minimax_template):
        # 给JSON字符串参数及工具返回，检查invoke函数名、city命名参数和response正文；验证序列化协议，不实际调用天气服务。
        parser = MiniMaxParser(mock_tokenizer, minimax_template)
        conversation = [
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
            {"role": "tool", "content": '{"temp": 72}'},
            {"role": "assistant", "content": "It is 72 degrees."},
        ]
        formatted = parser.format(conversation)

        assert "<minimax:tool_call>" in formatted
        assert "</minimax:tool_call>" in formatted
        assert '<invoke name="get_weather">' in formatted
        assert '<parameter name="city">NYC</parameter>' in formatted
        assert "<response>" in formatted
        assert '{"temp": 72}' in formatted

    def test_multiple_tool_calls(self, mock_tokenizer, minimax_template):
        parser = MiniMaxParser(mock_tokenizer, minimax_template)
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
            {"role": "tool", "content": '{"temp": 72}'},
            {"role": "tool", "content": '{"temp": 85}'},
            {"role": "assistant", "content": "NYC 72, LA 85."},
        ]
        formatted = parser.format(conversation)

        assert formatted.count('<invoke name="get_weather">') == 2
        assert formatted.count("<response>") == 2
        # Consecutive tool messages share one header
        # 两个 response 同处一个工具段，有此断言才能捉住每条工具结果都错误开新角色的情况。
        assert formatted.count("]~b]tool") == 1

    # 参数本来就是字典时也要渲染成命名参数，避免只支持 JSON 字符串的输入。
    def test_tool_call_with_dict_arguments(self, mock_tokenizer, minimax_template):
        parser = MiniMaxParser(mock_tokenizer, minimax_template)
        conversation = [
            {"role": "user", "content": "Do something"},
            {
                "role": "assistant",
                "content": "Ok.",
                "tool_calls": [
                    {
                        "function": {"name": "my_func", "arguments": {"x": 1, "y": "hello"}},
                    }
                ],
            },
            {"role": "tool", "content": "done"},
            {"role": "assistant", "content": "Done."},
        ]
        formatted = parser.format(conversation)

        assert '<parameter name="x">1</parameter>' in formatted
        assert '<parameter name="y">hello</parameter>' in formatted

    # 这里只检查至少有一个监督位置，工具段本身是否全零没有按下标断言。
    def test_tool_no_loss_mask(self, mock_tokenizer, minimax_template):
        # 工具消息之后还有助手输出，非零总量断言不能定位工具消息是否被错误标成监督。
        parser = MiniMaxParser(mock_tokenizer, minimax_template)
        conversation = [
            {"role": "user", "content": "Check"},
            {
                "role": "assistant",
                "content": "Checking.",
                "tool_calls": [
                    {"function": {"name": "check", "arguments": "{}"}},
                ],
            },
            {"role": "tool", "content": "result"},
            {"role": "assistant", "content": "Done."},
        ]
        input_ids, loss_mask = parser.parse(conversation, max_length=512)

        assert loss_mask.sum() > 0

    def test_consecutive_tool_messages_grouped(self, mock_tokenizer, minimax_template):
        # 两条连续tool结果对应一个tool角色头、两个独立response，防止逐条开新角色或将结果正文混成一个返回。
        parser = MiniMaxParser(mock_tokenizer, minimax_template)
        conversation = [
            {"role": "user", "content": "Do stuff"},
            {
                "role": "assistant",
                "content": "Ok.",
                "tool_calls": [
                    {"function": {"name": "a", "arguments": "{}"}},
                    {"function": {"name": "b", "arguments": "{}"}},
                ],
            },
            {"role": "tool", "content": "result_a"},
            {"role": "tool", "content": "result_b"},
            {"role": "assistant", "content": "All done."},
        ]
        formatted = parser.format(conversation)

        # Only one tool header for the group
        tool_header_count = formatted.count("]~b]tool")
        assert tool_header_count == 1
        assert "<response>result_a</response>" in formatted
        assert "<response>result_b</response>" in formatted


# 一轮多轮均应产出监督，last_turn_only 的监督数不得超过全部轮次。计数约束无法单独发现监督错轮或边界偏移。
class TestMiniMaxParserLossMask:
    def test_loss_mask_only_on_assistant(self, mock_tokenizer, minimax_template):
        # 一轮问答只断言mask总量为正，能发现全零监督但不能定位用户/角色头是否被误标；不应扩大本测试结论。
        parser = MiniMaxParser(mock_tokenizer, minimax_template)
        conversation = [
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi"},
        ]
        input_ids, loss_mask = parser.parse(conversation, max_length=512)

        assert loss_mask.sum() > 0

    def test_loss_mask_multi_turn(self, mock_tokenizer, minimax_template):
        # 两轮问答经parse检查至少有监督；无逐位置或逐轮断言，因此不能仅凭通过证明两个助手段都正确。
        parser = MiniMaxParser(mock_tokenizer, minimax_template)
        conversation = [
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "A1"},
            {"role": "user", "content": "Q2"},
            {"role": "assistant", "content": "A2"},
        ]
        input_ids, loss_mask = parser.parse(conversation, max_length=512)

        assert loss_mask.sum() > 0

    def test_last_turn_only(self, mock_tokenizer, minimax_template):
        # last_turn_only 的总和不大于全轮只是必要条件；两者都标错位置也可能满足，不能代替逐位置对照。
        parser = MiniMaxParser(mock_tokenizer, minimax_template)
        conversation = [
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "A1"},
            {"role": "user", "content": "Q2"},
            {"role": "assistant", "content": "A2"},
        ]
        _, mask_all = parser.parse(conversation, max_length=512)
        _, mask_last = parser.parse(conversation, max_length=512, last_turn_only=True)

        assert mask_last.sum() > 0
        assert mask_last.sum() <= mask_all.sum()


# 长对话设最大长度 100，检查 ID 和掩码各自不超上限。
class TestMiniMaxParserTruncation:
    def test_truncation(self, mock_tokenizer, minimax_template):
        # 长串 A/B 在简化 tokenizer 中可能只占很少片段；上界断言不保证真正走过超长截断分支。
        parser = MiniMaxParser(mock_tokenizer, minimax_template)
        conversation = [
            {"role": "user", "content": "A" * 1000},
            {"role": "assistant", "content": "B" * 1000},
        ]
        input_ids, loss_mask = parser.parse(conversation, max_length=100)

        assert len(input_ids) <= 100
        assert len(loss_mask) <= 100


# 直接输入已包含角色控制符的字符串，parse 应返回 token 张量与非空监督。
class TestMiniMaxParserPreformatted:
    def test_preformatted_text(self, mock_tokenizer, minimax_template):
        # 传入已含system/user/ai和结束符的完整串，preformatted=True跳过format；要求token Tensor及非零mask，覆盖直接读预渲染数据。
        parser = MiniMaxParser(mock_tokenizer, minimax_template)
        preformatted = (
            "]~!b[]~b]system\nYou are helpful.[e~[\n]~b]user\nHello[e~[\n]~b]ai\nHi there![e~[\n"
        )
        input_ids, loss_mask = parser.parse(preformatted, max_length=512, preformatted=True)

        assert isinstance(input_ids, torch.Tensor)
        assert loss_mask.sum() > 0


# 只有 tool_calls 的 assistant 可令 content=None，必须能产生调用块且不会把 Python 的 None 字面量渲染进助手正文。
class TestMiniMaxParserNullContent:
    def test_null_content_with_tool_calls(self, mock_tokenizer, minimax_template):
        # content=None 不能字符串化成 'None'；工具参数仍需保留，以区分空正文与空助手消息。
        parser = MiniMaxParser(mock_tokenizer, minimax_template)
        conversation = [
            {"role": "user", "content": "Do something"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"function": {"name": "action", "arguments": "{}"}},
                ],
            },
            {"role": "tool", "content": "done"},
            {"role": "assistant", "content": "Finished."},
        ]
        formatted = parser.format(conversation)

        assert "<minimax:tool_call>" in formatted
        assert "None" not in formatted.split("]~b]ai\n")[1].split("[e~[")[0]
