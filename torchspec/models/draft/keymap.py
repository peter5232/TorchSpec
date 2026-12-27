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

# 训练内部参数名与 HF/vLLM/SGLang 导出键之间的双向转换。
# 这里只改字典键，不改张量；不同模型家族的 norm 键可能重叠，逆映射需要目标模型键集合。
"""
Mapping TorchSpec weight keys to HF / vLLM / SGLang serving names.
"""

from typing import Collection

DRAFT_WEIGHT_KEY_REMAP = [
    ("midlayer.", "layers.0."),
    ("context_proj.", "fc."),
    ("context_norm.", "hidden_norm."),
    ("final_norm.", "norm."),
]


# 依次匹配内部前缀并替换第一个命中项，如 midlayer.→layers.0.；未知键原样保留。
# checkpoint 往返测试用它构造服务命名样本；真正导出还可能需要模型特有转换，尤其 latent experts 的拆分和 DFlash2 配置布局。
def to_export_keys(tensors: dict) -> dict:
    """Rename internal draft keys to HF/SGLang export names (forward direction)."""
    # 新建的是容器，值仍指向同一 tensor；改输出张量会影响原字典中的对应值。
    # 此函数不做 shape 校验、dtype 转换或 clone，也不处理词表列顺序。
    remapped = {}
    for k, v in tensors.items():
        new_key = k
        for internal_prefix, export_prefix in DRAFT_WEIGHT_KEY_REMAP:
            if k.startswith(internal_prefix):
                new_key = export_prefix + k[len(internal_prefix) :]
                break
        # 输入若同时含 final_norm.weight 和 norm.weight，会落到同一导出键，
        # 后遍历的值覆盖前者；调用方应传一个模型家族的内部 state_dict，不能混装命名。
        remapped[new_key] = v
    return remapped


# 先保留目标模型已认识的键，仅对未知键尝试反向前缀，并确认候选确实存在。
# 例如 EAGLE3 自有 norm.weight 不能被误改成 DFlash 的 final_norm.weight。
# training/checkpoint.py 在加载初始草稿权重时调用；未知键保留给后续严格检查，不能在这里直接丢弃而掩盖拼写或模型不匹配。
def to_internal_keys(tensors: dict, model_keys: Collection[str]) -> dict:
    """Rename exported draft keys back to internal names (reverse direction).

    The forward direction is not injective across draft families -- an Eagle3 draft owns a
    top-level ``norm.*``, which is also DFlash's export name for ``final_norm.*`` -- so a key is
    only renamed when *model_keys* does not already contain it. Unknown keys pass through for the
    caller's own strictness check to report.
    """
    # 同一个 norm.weight：EAGLE 模型若已有此键则原样保留；DFlash 模型若只拥有
    # final_norm.weight 则反向映射。因而 model_keys 必须来自真正要加载的模型，
    # 不能使用源 checkpoint 的键集合，否则每个键都被视为已认识而不再转换。
    model_keys = set(model_keys)
    remapped = {}
    for k, v in tensors.items():
        new_key = k
        if k not in model_keys:
            for internal_prefix, export_prefix in DRAFT_WEIGHT_KEY_REMAP:
                if k.startswith(export_prefix):
                    candidate = internal_prefix + k[len(export_prefix) :]
                    if candidate in model_keys:
                        new_key = candidate
                        break
        remapped[new_key] = v
    return remapped
