from copy import deepcopy

from torchspec.data.preprocessing import _normalize_conversation


# ShareGPT 的 from/value 是角色与正文。转换应保留工具调用 JSON 字符串、工具结果 ID 和消息名，
# 并把 thinking 归为 reasoning_content，方便后续 renderer 用统一字段取值。
# 真实 _normalize_conversation 处理 human/gpt/tool 三角色，精确比较扩展字段并核对输入深拷贝未变，覆盖转换与非破坏性。
def test_sharegpt_normalization_preserves_extended_message_fields():
    conversation = [
        {"from": "human", "value": "Look up x.", "name": "requester"},
        {
            "from": "gpt",
            "value": "",
            "thinking": "I should call the lookup tool.",
            "tool_calls": [
                {
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "lookup",
                        "arguments": '{"key":"x"}',
                    },
                }
            ],
        },
        {
            "from": "tool",
            "value": "42",
            "tool_call_id": "call_1",
            "name": "lookup",
        },
    ]
    original = deepcopy(conversation)

    normalized = _normalize_conversation(conversation)

    # 深拷贝只用作值的对照，验证规范化不改写上游列表内容。下面的字典列表还约束了角色映射和扩展字段。
    assert conversation == original
    assert normalized == [
        {"role": "user", "content": "Look up x.", "name": "requester"},
        {
            "role": "assistant",
            "content": "",
            "reasoning_content": "I should call the lookup tool.",
            "tool_calls": original[1]["tool_calls"],
        },
        {
            "role": "tool",
            "content": "42",
            "tool_call_id": "call_1",
            "name": "lookup",
        },
    ]


# 同一条消息同时携带旧 role/content 和 ShareGPT 字段时，以 from/value 为准，避免助手被错误地监督成 system。
# 给 gpt 消息叠加冲突 system/stale 字段，要求 from/value 优先，防止历史残留字段改变监督角色。
def test_sharegpt_role_and_content_win_over_stale_duplicates():
    conversation = [
        {"from": "human", "value": "hello"},
        {"from": "gpt", "value": "hi", "role": "system", "content": "stale"},
    ]

    assert _normalize_conversation(conversation) == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ]


# thinking_content 是另一种来源字段。结果只保留规范的推理字段名，避免 renderer 遇到重复入口。
# 只提供 thinking_content 别名，结果必须仅有统一 reasoning_content；不执行后续模板渲染。
def test_reasoning_aliases_collapse_to_reasoning_content():
    conversation = [
        {"from": "gpt", "value": "answer", "thinking_content": "why"},
    ]

    normalized = _normalize_conversation(conversation)

    assert normalized == [{"role": "assistant", "content": "answer", "reasoning_content": "why"}]
    assert "thinking_content" not in normalized[0]


# 标准 role/content 输入直接沿用同一个对象。这里用 is 验证对象身份，普通字典相等不足以约束这条路径。
# 标准 role/content 列表用 is 检查原对象返回，验证快速路径无无谓拷贝，而非只检查等值。
def test_standard_conversation_is_left_unchanged():
    conversation = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ]

    assert _normalize_conversation(conversation) is conversation
