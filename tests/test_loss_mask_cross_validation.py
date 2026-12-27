"""Cross-validation: compute_assistant_loss_mask must match parser.parse for every template.

CI gate — auto-parametrizes over all registered templates so adding a new
template without verifying loss mask correctness will fail the test.

Requires tokenizer downloads (~10MB each).  Templates whose tokenizer is
unavailable are skipped.
"""

import pytest
import torch

from torchspec.data.parse import create_parser
from torchspec.data.template import TEMPLATE_REGISTRY
from torchspec.models.ops.loss_mask import compute_assistant_loss_mask

_END_TOKEN_BPE_XFAIL: set[str] = set()

MESSAGES_MULTI_TURN = [
    {"role": "user", "content": "What is 2+2?"},
    {"role": "assistant", "content": "The answer is 4."},
    {"role": "user", "content": "And 3+3?"},
    {"role": "assistant", "content": "The answer is 6."},
]

MESSAGES_LEADING_NEWLINES = [
    {"role": "user", "content": "What is 2+2?"},
    {"role": "assistant", "content": "\n\nThe answer is 4."},
]

REFERENCE_MODELS: dict[str, str] = {
    "llama3": "meta-llama/Llama-3.1-8B-Instruct",
    "llama4": "meta-llama/Llama-4-Scout-17B-16E-Instruct",
    "qwen": "Qwen/Qwen2.5-7B-Instruct",
    "qwen2-vl": "Qwen/Qwen2-VL-7B-Instruct",
    "phi3": "microsoft/Phi-3-mini-4k-instruct",
    "phi4": "microsoft/phi-4",
    "phi4-mini": "microsoft/Phi-4-mini-instruct",
    "qwen3-thinking": "Qwen/Qwen3-8B",
    "qwen3-instruct": "Qwen/Qwen3-8B",
    "qwen3-next-thinking": "Qwen/Qwen3-8B",
    "kimi-k2-thinking": "moonshotai/Kimi-K2.5",
    "kimi-k2-instruct": "moonshotai/Kimi-K2.5",
    "kimi-k25-vlm": "moonshotai/Kimi-K2.5",
    "deepseek-v3": "deepseek-ai/DeepSeek-V3",
    "ling-flash-2.0": "inclusionAI/Ling-lite",
    "deepseek-v32": "deepseek-ai/DeepSeek-V3",
    "minimax-m2": "MiniMaxAI/MiniMax-M2.5",
    # GLM grammar is a continuous family (4.5 -> 5.2); GLM-4.5 loads cleanly via
    # AutoTokenizer, while GLM-5.2's tokenizer_config declares the transformers-v5
    # TokenizersBackend class and would skip here. 4.5 is representative for the
    # shared glm45 template.
    "glm45": "zai-org/GLM-4.5",
}

_tokenizer_cache: dict = {}


# 从注册表枚举同时有 header 和 turn 结束标记的模板。缺少参考模型、tokenizer 加载失败或 parser 输出全零时仍会跳过。
# 因此参数化覆盖范围取决于本地缓存、授权与外部模型可用性。
# pytest参数化枚举真实模板注册表，只选择有header和end协议的模板；不保证每个模板都有可下载参考tokenizer。
def _testable_templates():
    """Templates that support dynamic loss mask (need both header and end token)."""
    for name in TEMPLATE_REGISTRY.get_all_template_names():
        template = TEMPLATE_REGISTRY.get(name)
        if template.assistant_header and template.end_of_turn_token:
            yield name


# 按模型名缓存实际 tokenizer 以复用下载与配置。此处不是手写分词替身，可能加载仓库的自定义 tokenizer。
# 从参考模型映射加载真实分词器并按模型缓存；缺模型或下载失败skip，网络/授权会影响实际覆盖。
def _get_tokenizer(template_name):
    model_path = REFERENCE_MODELS.get(template_name)
    if model_path is None:
        pytest.skip(f"No reference model for template '{template_name}'")

    if model_path in _tokenizer_cache:
        return _tokenizer_cache[model_path]

    from transformers import AutoTokenizer

    try:
        tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    except Exception as e:
        pytest.skip(f"Tokenizer unavailable for {model_path}: {e}")

    _tokenizer_cache[model_path] = tokenizer
    return tokenizer


# 完整 header 和去末尾换行的 header 分开编码，把词元数差记为跳过量，模拟生产匹配器。
# 例如匹配剥去换行的 header 后，跳过模板自带的换行再开始给正文计 loss。
# 重新实现生产header去尾换行的准备步骤用于交叉对照；skip来自token数差，不是字符串字符数差。
def _get_header_ids_and_skip(tokenizer, template):
    """Replicate get_assistant_token_ids() logic for the test."""
    full_ids = tokenizer.encode(template.assistant_header, add_special_tokens=False)
    stripped = template.assistant_header.rstrip("\n")
    stripped_ids = tokenizer.encode(stripped, add_special_tokens=False)
    skip_after = len(full_ids) - len(stripped_ids)
    end_ids = tokenizer.encode(template.end_of_turn_token, add_special_tokens=False)
    return stripped_ids, end_ids, skip_after


# 比较归一化parser mask与动态mask，返回首个偏差或公共前缀后的长度边界，只服务失败诊断。
def _first_diff(a, b):
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    if len(a) != len(b):
        return min(len(a), len(b))
    return None


# parser 将模板轮末标记计入原掩码，而动态 token 扫描排除它。统一比较口径后才逐 token 对齐。
# 复制parser mask再清每段结束符token，统一两种实现的监督口径；不修改原mask列表。
def _strip_end_tokens_from_mask(mask_list, ids_list, end_ids):
    """Zero out end-of-turn token positions in a mask.

    The parser regex captures content *including* the end_of_turn_token,
    but compute_assistant_loss_mask marks content *excluding* it.
    This normalizes the parser mask to match the dynamic mask convention.
    """
    result = list(mask_list)
    end_len = len(end_ids)
    i = 0
    while i <= len(ids_list) - end_len:
        if ids_list[i : i + end_len] == end_ids:
            for k in range(end_len):
                result[i + k] = 0
            i += end_len
        else:
            i += 1
    return result


# 真实parser格式化/解析与tokenizer编码先核对ID，再与动态扫描逐位比较；监督非空检查防止全0伪通过。
def _cross_validate(template_name, messages, last_turn_only=False):
    """Core cross-validation: parser ground truth vs dynamic mask."""
    template = TEMPLATE_REGISTRY.get(template_name)
    tokenizer = _get_tokenizer(template_name)
    parser = create_parser(tokenizer, template)
    header_ids, end_ids, skip_after = _get_header_ids_and_skip(tokenizer, template)

    formatted = parser.format(messages, add_generation_prompt=False, expand_media_tokens=False)

    gt_ids, gt_mask = parser.parse(
        formatted, max_length=200000, preformatted=True, last_turn_only=last_turn_only
    )
    gt_ids_list = gt_ids.squeeze().tolist()
    gt_mask_list = gt_mask.squeeze().tolist()

    if sum(gt_mask_list) == 0:
        pytest.skip(
            f"Parser produced all-zero mask for '{template_name}' — "
            f"template header may not match tokenizer's chat template"
        )

    engine_ids = tokenizer.encode(formatted, add_special_tokens=False)

    # 先确认两条路径面对完全相同的 token 序列。仅凭相同 mask 长度无法定位不同的分词边界。
    assert gt_ids_list == engine_ids, (
        f"[{template_name}] Tokenization mismatch: "
        f"parser produced {len(gt_ids_list)} tokens, "
        f"tokenizer.encode produced {len(engine_ids)} tokens"
    )

    # Parser includes end_of_turn_token in mask; dynamic mask does not.
    normalized_gt = _strip_end_tokens_from_mask(gt_mask_list, engine_ids, end_ids)

    # 去掉结束标记后仍须存在监督位置，避免两份空掩码相等带来伪通过。
    assert sum(normalized_gt) > 0, (
        f"[{template_name}] After stripping end tokens, parser mask is all zeros — "
        f"this likely means the parser only matched end tokens as content"
    )

    dyn_mask = compute_assistant_loss_mask(
        torch.tensor(engine_ids),
        header_ids,
        end_ids,
        last_turn_only=last_turn_only,
        skip_after_header=skip_after,
    )

    # 既报第一个偏差索引，也报两边监督数。逐位置相等比只比 1 的总数更能发现边界平移。
    diff_idx = _first_diff(normalized_gt, dyn_mask.tolist())
    assert normalized_gt == dyn_mask.tolist(), (
        f"[{template_name}] Loss mask mismatch "
        f"(last_turn_only={last_turn_only}):\n"
        f"  parser mask 1s (normalized): {sum(normalized_gt)}\n"
        f"  dynamic mask 1s: {dyn_mask.sum().item()}\n"
        f"  first diff at token {diff_idx}"
    )


# ── Parametrized tests ───────────────────────────────────────────────


# 已知BPE合并问题名单中的模板被显式xfail；当前集合为空，不隐式跳过所有难例。
def _maybe_xfail(template_name):
    if template_name in _END_TOKEN_BPE_XFAIL:
        pytest.xfail(
            f"'{template_name}' has a known end-token BPE merge issue — "
            f"use precomputed masks (defer_tokenization=False) for this template"
        )


# 所有可测试模板跑相同两轮问答，经共享交叉校验检查真实token序列和去end后的监督位置。
@pytest.mark.parametrize("template_name", list(_testable_templates()))
def test_multi_turn(template_name):
    """Dynamic mask matches parser on a standard multi-turn conversation."""
    _maybe_xfail(template_name)
    _cross_validate(template_name, MESSAGES_MULTI_TURN)


# 相同两轮输入开启末轮模式，要求parser与动态实现都只保留最后答案，网络缺依赖仍可能skip。
@pytest.mark.parametrize("template_name", list(_testable_templates()))
def test_multi_turn_last_turn_only(template_name):
    """Dynamic mask matches parser with last_turn_only=True."""
    _maybe_xfail(template_name)
    _cross_validate(template_name, MESSAGES_MULTI_TURN, last_turn_only=True)


# 正文开头有换行，可能与 header 尾部换行形成不同 BPE 分词，单独覆盖这条边界。
# 答案以双换行开头，专测header边界的BPE合并；逐token比对比监督总数更能发现一位偏移。
@pytest.mark.parametrize("template_name", list(_testable_templates()))
def test_leading_newlines(template_name):
    """Dynamic mask matches parser when content starts with newlines (BPE merge edge case)."""
    _maybe_xfail(template_name)
    _cross_validate(template_name, MESSAGES_LEADING_NEWLINES)
