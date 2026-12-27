# Copyright (c) 2026 LightSeek Foundation
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in
# all copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# 中文导读：从目标模型配置推导兼容的草稿几何，尤其保持词表和 RoPE 参数一致。
# RoPE 用位置旋转 Q/K；相同权重配不同 rope_theta 会得到不同位置频率，不能用通用默认值随意替换。

import copy
import json
import logging
import warnings
from typing import Optional

import torch
from transformers import AutoConfig, AutoTokenizer

logger = logging.getLogger(__name__)


# 把配置对象转成字典或深拷贝，避免补草稿默认值时反过来修改目标配置。
# generate_draft_model_config和_normalize_rope_scaling用它隔离嵌套配置；普通dict走deepcopy，不只是拷贝最外层引用。
# 有to_dict的对象采用其序列化接口；返回的值仍需下游检查类型，不能保证任意输入都变成dict。
def _copy_config_value(value):
    if hasattr(value, "to_dict"):
        return value.to_dict()
    return copy.deepcopy(value)


# 复制 RoPE scaling 配置，仅为 YaRN 的缺失/None 字段补兼容默认值，保留明确指定的值。
# 草稿配置生成器在复制rope_scaling时调用；只补YaRN所需字段，linear等其他缩放不套用YaRN默认。
# 例如mscale_all_dim=0.0是有效显式值，不能按真假值判成缺失；用is None保留零值。
def _normalize_rope_scaling(rope_scaling):
    if rope_scaling is None:
        return None

    normalized = _copy_config_value(rope_scaling)
    if not isinstance(normalized, dict):
        return normalized

    scaling_type = normalized.get("rope_type", normalized.get("type"))
    if scaling_type == "yarn":
        yarn_defaults = {
            "beta_fast": 32.0,
            "beta_slow": 1.0,
            "mscale": 1.0,
            "mscale_all_dim": 0.0,
        }
        for key, default in yarn_defaults.items():
            if normalized.get(key) is None:
                normalized[key] = default

    return normalized


# 同时检查老式顶层 rope_theta 与新版 rope_parameters；两者矛盾时报错，不猜谁正确。
# 传 default=None 可区分“目标没有声明”和“目标明确要求 10000”，便于多层配置回退。
# 配置生成与草稿构造用这个兼容入口；数值统一float使10000和10000.0视为同一频率基底。
# 它只解析声明，不校验模型权重实际使用哪组频率，也不会重算已有缓存中的RoPE位置表。
def resolve_rope_theta(config, default: Optional[float] = 10000.0) -> Optional[float]:
    """Return the RoPE base a config asks for, wherever it happens to be stored.

    transformers 5.x keeps `rope_theta` inside `rope_parameters` instead of as a
    top-level attribute, so reading the attribute alone silently yields `default`
    for any config loaded from such a checkpoint — a draft then trains against
    frequencies for 10000 while its config declares something else entirely.

    Configs written by this repo (`DFlashConfig` and friends) declare the
    attribute themselves and have no `rope_parameters`, so the attribute is
    preferred and those paths are unaffected. The two disagree only if a stale
    legacy value was left behind next to an updated block, which is ambiguous
    enough to refuse rather than silently resolve.

    Pass `default=None` to distinguish "declared nowhere" from a real value.
    """
    top_level = getattr(config, "rope_theta", None)
    params = getattr(config, "rope_parameters", None)
    nested = params.get("rope_theta") if isinstance(params, dict) else None

    # 例：顶层 10000、嵌套 1000000 不是可互换的默认写法。RoPE 的频率依赖 theta，
    # 形状一致仍会旋转成不同的 Q/K；因此这里比较数值并拒绝冲突，而非自动迁移旧字段。
    if top_level is not None and nested is not None and float(top_level) != float(nested):
        raise ValueError(
            f"Conflicting rope_theta: attribute is {top_level} but rope_parameters "
            f"carries {nested}. Remove the stale top-level value, or set both to the "
            "base the checkpoint was trained with."
        )
    if top_level is not None:
        return float(top_level)
    if nested is not None:
        return float(nested)
    return None if default is None else float(default)


# 读取目标 text_config 和 tokenizer，复制几何/位置参数并构建单层 Llama 风格 EAGLE3 配置。
# 多模态 tokenizer 可能新增特殊 token，因此词表以足够容纳 tokenizer 的大小为准。
# 这里只生成结构字典，不意味着目标模型所有架构都已转换成草稿，也不加载模型训练权重。
# train_entry、HF导出与最大长度搜索用返回字典构造AutoDraftModelConfig，随后才构建参数或读checkpoint。
# 因此模板主要控制草稿专属结构；目标共有几何被覆盖、层数被强制为1，不能把此函数当通用多层模型转换器。
def generate_draft_model_config(
    target_model_path: str, template_config_path: str = None, cache_dir: str = None
):
    """
    Auto-generate draft model config based on target model parameters.

    When template_config_path is provided, uses it as a base and overrides with
    target model params. Otherwise, builds the config entirely from the target model.

    Args:
        target_model_path (str): Path to the target model
        template_config_path (str, optional): Template config file path
        cache_dir (str, optional): Cache directory

    Returns:
        dict: Generated draft model config dictionary
    """
    target_config = AutoConfig.from_pretrained(
        target_model_path, cache_dir=cache_dir, trust_remote_code=True
    )

    text_config = getattr(target_config, "text_config", target_config)

    # VLMs often resize embeddings after init, making config.vocab_size stale.
    tokenizer = AutoTokenizer.from_pretrained(
        target_model_path, cache_dir=cache_dir, trust_remote_code=True
    )
    tokenizer_vocab_size = len(tokenizer)
    # len(tokenizer) 包含新增 token；此处扩大的是配置尺寸，不会扩展或初始化 checkpoint 权重。
    # 后续 embedding/head 加载仍须与实际权重匹配，不能把这个 max 操作当成完整的词表迁移。
    if tokenizer_vocab_size > text_config.vocab_size:
        logger.warning(
            f"Tokenizer vocab size ({tokenizer_vocab_size}) > config vocab_size "
            f"({text_config.vocab_size}). Using tokenizer vocab size."
        )
        text_config.vocab_size = tokenizer_vocab_size

    if template_config_path is not None:
        with open(template_config_path, "r") as f:
            draft_config = json.load(f)
    else:
        warnings.warn(
            "No template config provided for draft model. "
            "Auto-generating config entirely from target model. "
            "Consider providing a template via draft_model_config for full control."
        )
        draft_config = {
            "architectures": ["LlamaForCausalLMEagle3"],
        }

    draft_config["model_type"] = "llama"

    param_mappings = {
        "vocab_size": "vocab_size",
        "hidden_size": "hidden_size",
        "num_attention_heads": "num_attention_heads",
        "num_key_value_heads": "num_key_value_heads",
        "intermediate_size": "intermediate_size",
        "max_position_embeddings": "max_position_embeddings",
        "rope_theta": "rope_theta",
        "rope_scaling": "rope_scaling",
        "rms_norm_eps": "rms_norm_eps",
        "hidden_act": "hidden_act",
        "bos_token_id": "bos_token_id",
        "eos_token_id": "eos_token_id",
        "torch_dtype": "torch_dtype",
    }

    # 模板给架构及未覆盖字段提供底稿，但下列共有字段以目标配置为准；
    # 例如模板 hidden_size=1024、目标 hidden_size=4096，生成结果为 4096。
    # 使用 text_config 优先适配多模态包装；并不复制视觉塔或目标模型的全部层。
    for target_param, draft_param in param_mappings.items():
        if hasattr(text_config, target_param):
            value = getattr(text_config, target_param)
        elif hasattr(target_config, target_param):
            value = getattr(target_config, target_param)
        else:
            continue
        if target_param == "torch_dtype" and isinstance(value, torch.dtype):
            value = str(value).replace("torch.", "")
        else:
            value = _copy_config_value(value)
        if target_param == "rope_scaling":
            value = _normalize_rope_scaling(value)
        draft_config[draft_param] = value

    # The hasattr copy above cannot see a rope_theta that lives only inside the
    # target's rope_parameters, which is where transformers 5.x puts it.
    for source in (text_config, target_config):
        theta = resolve_rope_theta(source, default=None)
        if theta is not None:
            draft_config["rope_theta"] = theta
            break

    draft_config["num_hidden_layers"] = 1
    draft_config["tie_word_embeddings"] = False
    draft_config["use_cache"] = True

    if "draft_vocab_size" not in draft_config:
        draft_config["draft_vocab_size"] = draft_config.get("vocab_size")

    return draft_config
