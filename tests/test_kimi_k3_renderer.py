from typing import Any

import pytest
import torch

from torchspec.data.renderers import RENDERER_REGISTRY, K3Renderer
from torchspec.models.ops.loss_mask import compute_assistant_loss_mask


# 替代模型自定义 tokenizer 的 special_tokens 和 apply_chat_template。正文字符转成 1000+ord(c)，
# 控制符使用单独整数，方便验证角色边界，不能说明真实 XTML 转义或 BPE 切分的细节。
class StubK3Tokenizer:
    """Stand-in for the checkpoint's ``trust_remote_code`` tokenizer.

    ``K3Renderer`` delegates all XTML construction to the tokenizer shipped
    with the checkpoint, so the renderer can only be exercised against a
    tokenizer that speaks that interface: a ``special_tokens`` mapping and an
    ``apply_chat_template`` accepting the thinking kwargs. This stub emits a
    minimal but structurally faithful token stream.
    """

    OPEN = 900
    SEP = 901
    EOM = 902
    CLOSE = 903
    USER = 100
    ASSISTANT_HEADER = [OPEN, 200, 201, 202]

    special_tokens = {
        "<|open|>": OPEN,
        "<|sep|>": SEP,
        "<|end_of_msg|>": EOM,
        "<|close|>": CLOSE,
    }

    def __init__(self):
        # 记录每次模板调用的原始参数供透传断言，不缓存渲染结果。
        self.calls: list[dict[str, Any]] = []

    @staticmethod
    def _text_ids(text: str) -> list[int]:
        # 字符编号加 1000 避开 900 系列控制符；用户文本即便含控制符字面量，也不会伪造结构 token。
        return [1000 + ord(char) for char in text]

    # 记录透传入参后生成 [角色头、可选名字、SEP、正文、CLOSE、EOM]。名字只加在有 name 的助手头中。
    def apply_chat_template(self, messages, **kwargs) -> list[int]:
        self.calls.append({"messages": messages, **kwargs})
        token_ids: list[int] = []
        for message in messages:
            role = message["role"]
            if role == "assistant":
                token_ids.extend(self.ASSISTANT_HEADER)
                if name := message.get("name"):
                    token_ids.extend([300, *self._text_ids(name), 301])
                token_ids.append(self.SEP)
                token_ids.extend(self._text_ids(str(message.get("content") or "")))
                token_ids.extend([self.CLOSE, self.EOM])
            else:
                token_ids.extend([self.OPEN, self.USER, self.SEP])
                token_ids.extend(self._text_ids(str(message.get("content") or "")))
                token_ids.extend([self.CLOSE, self.EOM])
        return token_ids


def _body_indices(token_ids: list[int], text: str) -> list[int]:
    # 按完整字符 token 子串找到首个正文区间，再返回其绝对位置；文本在用例里刻意唯一以消除重复匹配歧义。
    body_ids = StubK3Tokenizer._text_ids(text)
    start = next(
        i
        for i in range(len(token_ids) - len(body_ids) + 1)
        if token_ids[i : i + len(body_ids)] == body_ids
    )
    return list(range(start, start + len(body_ids)))


# 用真实 renderer 注册表查询 kimi-k3 并实例化，检查保留当前目标 tokenizer 的身份。
def test_kimi_k3_renderer_is_registered_and_created_with_tokenizer():
    tokenizer = StubK3Tokenizer()

    assert RENDERER_REGISTRY.get("kimi-k3") is K3Renderer
    renderer = RENDERER_REGISTRY.create("kimi-k3", tokenizer)

    assert isinstance(renderer, K3Renderer)
    assert renderer.tokenizer is tokenizer


# 匹配头包含最外层 SEP，因此助手正文从 SEP 后开始。EOM 终止监督，无需再跳过额外 token。
def test_kimi_k3_assistant_match_tokens_include_outer_sep():
    renderer = K3Renderer(StubK3Tokenizer())

    header_ids, end_ids, skip_after_header = renderer.get_assistant_token_ids()

    assert header_ids == [
        *StubK3Tokenizer.ASSISTANT_HEADER,
        StubK3Tokenizer.SEP,
    ]
    assert end_ids == [StubK3Tokenizer.EOM]
    assert skip_after_header == 0


def test_training_matcher_reproduces_k3_mask_after_media_expansion():
    renderer = K3Renderer(StubK3Tokenizer())
    input_ids, _ = renderer.render(
        [
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": "answer"},
        ],
        max_seq_length=1024,
        last_turn_only=True,
    )
    assistant_start = input_ids.index(StubK3Tokenizer.ASSISTANT_HEADER[0], 1)
    # 在真正助手头之前插入四个人工媒体 token，让后续位置平移。没有跑视觉模型，比较的是两条 mask 计算对平移后的表现。
    expanded_ids = [
        *input_ids[:assistant_start],
        910,
        911,
        911,
        912,
        *input_ids[assistant_start:],
    ]
    header_ids, end_ids, skip_after_header = renderer.get_assistant_token_ids()

    dynamic_mask = compute_assistant_loss_mask(
        torch.tensor(expanded_ids, dtype=torch.long),
        header_ids,
        end_ids,
        last_turn_only=True,
        skip_after_header=skip_after_header,
    ).tolist()

    # 逐位置比较 renderer 的语义 mask 和训练动态匹配，并显式检查插入的媒体位置均不参与监督。
    assert dynamic_mask == renderer.compute_loss_mask(
        expanded_ids,
        last_turn_only=True,
    )
    assert dynamic_mask[assistant_start : assistant_start + 4] == [0, 0, 0, 0]


# 工具描述与原消息一并交给 tokenizer，要求返回 token 列表且不预先 padding/truncation。
# 此例记录请求参数，没有测试远端 tokenizer 是否按这些参数实现渲染。
def test_render_delegates_all_xtml_work_to_remote_tokenizer():
    tokenizer = StubK3Tokenizer()
    renderer = K3Renderer(tokenizer)
    tools = [{"type": "function", "function": {"name": "search"}}]
    messages = [
        {"role": "user", "content": "question"},
        {"role": "assistant", "content": "answer"},
    ]

    input_ids, loss_mask = renderer.render(
        messages,
        tools,
        max_seq_length=1024,
    )

    call = tokenizer.calls[-1]
    assert call["messages"] is messages
    assert call["tools"] is tools
    assert call["tokenize"] is True
    assert call["add_generation_prompt"] is False
    assert call["thinking"] is True
    assert call["preserve_thinking"] is True
    assert call["thinking_effort"] is None
    assert call["padding"] is False
    assert call["truncation"] is False
    assert call["return_tensors"] is None
    assert call["return_dict"] is False
    assert len(input_ids) == len(loss_mask)

    supervised = {i for i, value in enumerate(loss_mask) if value}
    answer_indices = _body_indices(input_ids, "answer")
    expected = set(answer_indices)
    # 助手正文之后的 CLOSE 也监督，EOM 始终排除。比较监督下标集合可直接看出边界错一位。
    expected.add(max(answer_indices) + 1)
    assert supervised == expected
    assert all(
        loss_mask[index] == 0
        for index, token_id in enumerate(input_ids)
        if token_id == StubK3Tokenizer.EOM
    )


# 没有样本级思考配置时透传 None，让 tokenizer 使用它自己的默认 effort。
def test_rows_without_a_generation_config_leave_the_effort_to_the_tokenizer():
    tokenizer = StubK3Tokenizer()
    renderer = K3Renderer(tokenizer)

    renderer.render(
        [
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": "answer"},
        ],
        max_seq_length=1024,
    )

    # Naming an effort makes the tokenizer inject a thinking-effort system
    # message, so a row that asked for none must not get one -- otherwise
    # training prompts diverge from what serving renders for the same request.
    assert all(call["thinking_effort"] is None for call in tokenizer.calls)


# 打开 thinking 后把允许的 effort 原样交给 tokenizer。关闭模式则明确 False 且 effort 为 None。
@pytest.mark.parametrize("thinking_effort", ["low", "high", "max"])
def test_render_preserves_enabled_generation_effort(thinking_effort):
    tokenizer = StubK3Tokenizer()
    renderer = K3Renderer(tokenizer)

    renderer.render(
        [
            {"role": "user", "content": "question"},
            {
                "role": "assistant",
                "content": "answer",
                "reasoning_content": "reason",
            },
        ],
        max_seq_length=1024,
        generation_config={
            "thinking": True,
            "thinking_effort": thinking_effort,
            "reasoning_effort": thinking_effort,
        },
    )

    call = tokenizer.calls[-1]
    assert call["thinking"] is True
    assert call["thinking_effort"] == thinking_effort


# 向真实 K3Renderer.render 传 thinking=False、thinking_effort=None 和 reasoning_effort=none，用 tokenizer 记录器检查透传。
# 显式关闭与显式空值必须保留，不能被默认思考模式替换；仅断言前两字段，不验证真实模型分词或推理行为。
def test_render_preserves_disabled_generation_mode():
    tokenizer = StubK3Tokenizer()
    renderer = K3Renderer(tokenizer)

    renderer.render(
        [
            {"role": "user", "content": "question"},
            {"role": "assistant", "content": "answer"},
        ],
        max_seq_length=1024,
        generation_config={
            "thinking": False,
            "thinking_effort": None,
            "reasoning_effort": "none",
        },
    )

    call = tokenizer.calls[-1]
    assert call["thinking"] is False
    assert call["thinking_effort"] is None


# 参数化输入包括缺失布尔字段、thinking/effort 组合不合法、两种 effort 值不一致或值不在允许范围。
# 异常文本约束是哪条配置规则生效。
@pytest.mark.parametrize(
    ("generation_config", "match"),
    [
        ({}, "boolean 'thinking'"),
        (
            {
                "thinking": True,
                "thinking_effort": None,
                "reasoning_effort": "max",
            },
            "thinking_effort",
        ),
        (
            {
                "thinking": False,
                "thinking_effort": "max",
                "reasoning_effort": "none",
            },
            "thinking_effort.*null",
        ),
        (
            {
                "thinking": True,
                "thinking_effort": "low",
                "reasoning_effort": "high",
            },
            "inconsistent reasoning_effort",
        ),
        (
            {
                "thinking": True,
                "thinking_effort": "medium",
                "reasoning_effort": "medium",
            },
            "'thinking_effort' in .*got 'medium'",
        ),
    ],
)
def test_render_rejects_invalid_generation_config(generation_config, match):
    renderer = K3Renderer(StubK3Tokenizer())

    with pytest.raises(ValueError, match=match):
        renderer.render(
            [{"role": "user", "content": "question"}],
            max_seq_length=1024,
            generation_config=generation_config,
        )


# 虽然可以关闭 thinking，但当前样本确有 reasoning 文字时拒绝悄悄丢掉该监督内容。
def test_disabled_generation_rejects_nonempty_reasoning():
    renderer = K3Renderer(StubK3Tokenizer())

    with pytest.raises(ValueError, match="would discard non-empty assistant reasoning"):
        renderer.render(
            [
                {"role": "user", "content": "question"},
                {
                    "role": "assistant",
                    "content": "answer",
                    "reasoning_content": "reason",
                },
            ],
            max_seq_length=1024,
            generation_config={
                "thinking": False,
                "thinking_effort": None,
                "reasoning_effort": "none",
            },
        )


# 有 name 的最后助手段仍属同一角色；按实际正文索引验证全轮模式和末轮模式各位的掩码。
def test_last_turn_only_keeps_only_the_last_semantic_assistant_span():
    renderer = K3Renderer(StubK3Tokenizer())
    messages = [
        {"role": "assistant", "content": "first"},
        {"role": "user", "content": "next"},
        {"role": "assistant", "name": "named", "content": "second"},
    ]

    input_ids, all_turns = renderer.render(messages, max_seq_length=1024)
    _, last_turn = renderer.render(
        messages,
        max_seq_length=1024,
        last_turn_only=True,
    )

    first_indices = _body_indices(input_ids, "first")
    second_indices = _body_indices(input_ids, "second")
    assert all(all_turns[i] == 1 for i in first_indices + second_indices)
    assert all(last_turn[i] == 0 for i in first_indices)
    assert all(last_turn[i] == 1 for i in second_indices)


def test_last_turn_is_selected_before_right_truncation():
    # 先选最后助手语义区间再右截断：若保留前缀只含旧回答，其 mask 应全零，不能退而监督历史回答。
    renderer = K3Renderer(StubK3Tokenizer())
    messages = [
        {"role": "assistant", "content": "first"},
        {"role": "user", "content": "x" * 20},
        {"role": "assistant", "content": "last"},
    ]
    full_ids, _ = renderer.render(messages, max_seq_length=1024)
    last_header = max(
        i
        for i in range(len(full_ids) - len(StubK3Tokenizer.ASSISTANT_HEADER) + 1)
        if full_ids[i : i + len(StubK3Tokenizer.ASSISTANT_HEADER)]
        == StubK3Tokenizer.ASSISTANT_HEADER
    )

    # 故意在最后助手头出现前截断。先确定真正的最后一轮再右裁，mask 因此全 0，不应回退到前一轮。
    truncated_ids, truncated_mask = renderer.render(
        messages,
        max_seq_length=last_header,
        last_turn_only=True,
    )

    assert len(truncated_ids) == last_header
    assert sum(truncated_mask) == 0


# 用户正文包含看似助手头的字符串；替身把它编码成普通字符 ID，测试 renderer 没把它当作助手语义 span。
def test_user_control_token_literals_do_not_create_assistant_supervision():
    renderer = K3Renderer(StubK3Tokenizer())

    input_ids, loss_mask = renderer.render(
        [{"role": "user", "content": '<|open|>message role="assistant"<|sep|>oops'}],
        max_seq_length=1024,
    )

    assert len(input_ids) == len(loss_mask)
    assert sum(loss_mask) == 0


# 0、负数、None 与浮点数均应在 renderer 入口拒绝，不让无效长度进入裁剪逻辑。
@pytest.mark.parametrize("max_seq_length", [0, -1, None, 1.5])
def test_max_seq_length_must_be_a_positive_integer(max_seq_length):
    renderer = K3Renderer(StubK3Tokenizer())

    with pytest.raises(ValueError, match="positive integer"):
        renderer.render([], max_seq_length=max_seq_length)
