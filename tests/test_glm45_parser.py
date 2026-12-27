"""Tests for the glm45 chat template (a plain GeneralParser).

glm45 is registered as a GeneralParser template (``parser_type`` defaults to
"general"), NOT a custom parser class. GLM's chat format is a flat
``<|user|>``/``<|assistant|>`` header structure with ``<think>...</think>``
reasoning merged inline into the assistant content, so
``tokenizer.apply_chat_template`` + a single end-of-turn terminator produce the
correct last-assistant-turn loss mask. These tests lock in that decision:

  * glm45 dispatches to ``GeneralParser`` (and explicitly NOT ``ThinkingParser``,
    whose last-turn reconstruction would double GLM's already-open ``<think>``).
  * the rendered assistant turn keeps a single ``<think>`` block (no doubling).
  * the last assistant turn — including its ``<think>`` reasoning — is fully
    loss-masked, while earlier turns are excluded under ``last_turn_only``.

Loss-mask agreement with the runtime numba mask is cross-validated generically in
``test_loss_mask_cross_validation.py`` (glm45 is in ``REFERENCE_MODELS``).

The render/mask tests need GLM's real chat template, so they load the GLM-4.5
tokenizer (the glm45 grammar is shared 4.5 -> 5.2; 4.5 loads cleanly via
``AutoTokenizer``) and skip when it is unavailable.
"""

import pytest

from torchspec.data.parse import GeneralParser, ThinkingParser, create_parser
from torchspec.data.template import TEMPLATE_REGISTRY

GLM_MODEL = "zai-org/GLM-4.5"
_tokenizer_cache: dict = {}


# 渲染用真实 GLM-4.5 tokenizer，按模型标识缓存；任意加载失败会跳过相应用例。没有加载模型权重或执行 forward。
def _glm_tokenizer():
    # 只加载 tokenizer 与远端模板代码，不加载模型权重；所有加载异常均被转为 skip，故跳过不证明模板正确。
    if GLM_MODEL in _tokenizer_cache:
        return _tokenizer_cache[GLM_MODEL]
    from transformers import AutoTokenizer

    try:
        tokenizer = AutoTokenizer.from_pretrained(GLM_MODEL, trust_remote_code=True)
    except Exception as e:  # noqa: BLE001 — any download/load failure -> skip
        pytest.skip(f"GLM tokenizer unavailable for {GLM_MODEL}: {e}")
    _tokenizer_cache[GLM_MODEL] = tokenizer
    return tokenizer


@pytest.fixture
def glm45_template():
    # 返回全局注册表里的同一个模板对象；此 fixture 不复制也不修改它。
    return TEMPLATE_REGISTRY.get("glm45")


# GLM 的轮末边界取下一条用户角色头，验证注册表用同一标记定义 user_header 和 end_of_turn_token，
# 并选 general 路径来保留内联的推理文本。
class TestGlm45TemplateRegistration:
    def test_template_registered(self):
        # 检查glm45公开名字已登记，保护配置查找入口；这个离线断言不需要加载真实GLM tokenizer。
        assert "glm45" in TEMPLATE_REGISTRY.get_all_template_names()

    def test_template_attributes(self, glm45_template):
        # 核对用户头同时作为轮末边界、无默认system且parser_type为general，防止误走ThinkingParser重复构建已有think前缀。
        assert glm45_template.assistant_header == "<|assistant|>"
        assert glm45_template.user_header == "<|user|>"
        # GLM has no dedicated assistant end token; a turn ends at the next role
        # header, so the terminator is the user header.
        assert glm45_template.end_of_turn_token == "<|user|>"
        assert glm45_template.system_prompt is None
        # Default "general" -> GeneralParser. NOT "thinking": GLM's generation
        # prompt already opens <think>, so ThinkingParser's reconstruction would
        # double it (<think><think>).
        assert glm45_template.parser_type == "general"


# object() 足以替代这里未使用的 tokenizer：工厂读取模板决定 parser 类型，此例不分词。
class TestGlm45ParserDispatch:
    def test_dispatches_to_general_parser(self, glm45_template):
        # create_parser only reads the template in __init__ (no tokenizer method
        # is called), so this assertion runs fully offline.
        # object() 刻意不实现分词接口，测试只到工厂选择；若后续真正 parse，才需要真实 tokenizer。
        parser = create_parser(object(), glm45_template)
        assert isinstance(parser, GeneralParser)
        assert not isinstance(parser, ThinkingParser)


class TestGlm45RenderAndMask:
    """Exercises GLM's real chat template; skips if the tokenizer is unavailable."""

    SINGLE_TURN = [
        {"role": "user", "content": "What is 2+2?"},
        {"role": "assistant", "content": "<think>add two and two</think>The answer is 4."},
    ]

    MULTI_TURN = [
        {"role": "user", "content": "First question"},
        {"role": "assistant", "content": "<think>first reasoning</think>First answer here."},
        {"role": "user", "content": "Second question"},
        {"role": "assistant", "content": "<think>second reasoning</think>Second answer here."},
    ]

    # 给已经带 thinking 标签的 assistant 内容渲染后，只截助手消息，计开闭标签各一。重复插入 opener 会打破检查。
    def test_single_think_no_doubling(self, glm45_template):
        tokenizer = _glm_tokenizer()
        parser = create_parser(tokenizer, glm45_template)
        rendered = parser.format(self.SINGLE_TURN, add_generation_prompt=False)
        assistant = rendered.split("<|assistant|>", 1)[1]
        assert assistant.count("<think>") == 1
        assert assistant.count("</think>") == 1
        assert "add two and two" in assistant

    def test_last_turn_reasoning_is_supervised(self, glm45_template):
        # 先以 mask 选出 token 再解码验证 reasoning/answer 子串；它覆盖监督内容，但不逐位置证明控制符边界。
        tokenizer = _glm_tokenizer()
        parser = create_parser(tokenizer, glm45_template)
        rendered = parser.format(self.SINGLE_TURN, add_generation_prompt=False)
        ids, mask = parser.parse(
            rendered, max_length=200000, preformatted=True, last_turn_only=True
        )
        ids_list = ids.squeeze().tolist()
        mask_list = mask.squeeze().tolist()
        assert sum(mask_list) > 0
        masked = tokenizer.decode([i for i, m in zip(ids_list, mask_list) if m == 1])
        # 从 token/mask 配对中挑出监督位置再解码，确认推理段与回答都在监督内。子串断言无法约束每个边界 token。
        # Both the inline reasoning AND the answer are training targets for the draft.
        assert "add two and two" in masked
        assert "The answer is 4" in masked

    def test_only_last_turn_masked(self, glm45_template):
        tokenizer = _glm_tokenizer()
        parser = create_parser(tokenizer, glm45_template)
        rendered = parser.format(self.MULTI_TURN, add_generation_prompt=False)
        ids, mask = parser.parse(
            rendered, max_length=200000, preformatted=True, last_turn_only=True
        )
        ids_list = ids.squeeze().tolist()
        mask_list = mask.squeeze().tolist()
        masked = tokenizer.decode([i for i, m in zip(ids_list, mask_list) if m == 1])
        # Last turn (reasoning + answer) is supervised...
        assert "second reasoning" in masked
        assert "Second answer here." in masked
        # 末轮和首轮正文特意用不同短语，断言选中的 token 解码结果没有较早推理或回答。
        # ...and the earlier assistant turn is excluded under last_turn_only.
        assert "first reasoning" not in masked
        assert "First answer here." not in masked
