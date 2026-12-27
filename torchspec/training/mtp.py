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

# MTP 的硬标签目标：用第 t 行隐藏状态预测 x[t+2]，与普通 next-token CE 的一位偏移不同。

"""Hard-label cross entropy for an MTP layer."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn.functional as F


@dataclass(frozen=True)
class MTPObjective:
    loss: torch.Tensor
    num_targets: int
    logits: Optional[torch.Tensor] = None
    targets: Optional[torch.Tensor] = None


# 只保留 loss_mask[:,2:] 有效的目标，以 hidden_states[:,:-2] 对齐，最后两行没有标签。
# 如 token=[a,b,c,d]，前两行监督 c、d；无有效目标时返回与图相连的零 loss，仍可 backward。
# normalizer 可用全局有效目标数，此时先求 CE 总和再除它；keep_logits 只保留 detached 调试输出。
# 这是独立 MTP 目标入口，当前 TrainerActor 的模型分派没有调用它；外部训练循环须负责调用模型
# 得到 hidden_states、执行 backward 及 step。本函数仅返回 MTPObjective，不直接更新任何参数。
def compute_mtp_objective(
    model,
    hidden_states: torch.Tensor,
    *,
    input_ids: torch.Tensor,
    loss_mask: torch.Tensor,
    normalizer: Optional[float] = None,
    keep_logits: bool = False,
) -> MTPObjective:
    """Score MTP row ``t`` (inputs ``h_t`` and ``x[t+1]``) against the hard label ``x[t+2]``.

    Only targets with ``loss_mask`` set count; the last two rows have no target.
    The loss is the mean CE over valid targets, or the summed CE divided by
    ``normalizer`` (e.g. the global batch's valid-target count when
    accumulating gradients over micro-batches).
    """

    # mask 属于目标 token，而非输入行：x=[a,b,c,d,e]、mask=[0,0,1,0,1] 时，
    # 选输出行 0、2，标签是 c、e；行 1 仍可能作为后续 attention 的上下文参与梯度计算。
    # 这不是 attention mask：把 padding/跨样本文本拼进 input_ids 后仅屏蔽 loss，不能隔断上下文。
    valid = loss_mask[:, 2:].bool()
    targets = input_ids[:, 2:][valid]
    if targets.numel() == 0:
        # 不创建新的常数叶子，保留到 MTP 的图；前提是 hidden 有图且值有限（NaN * 0 仍是 NaN）。
        return MTPObjective(loss=hidden_states.sum() * 0.0, num_targets=0)
    # 布尔索引将 [B,S-2,H] 收成 [N,H]，先筛行再过大词表 head，避免计算所有 [B,S,V]。
    # 倒数第二行虽有输入 token，却没有 x[t+2]；最后一行还会遇到移位卷回，两者都不监督。
    # 再加一条同长样本，若 valid 为 [[1,0,1],[0,1,0]]，两次布尔索引都会按
    # (样本0,行0)、(样本0,行2)、(样本1,行1) 的顺序取值，对应原标签列 2、4、3。
    # 先按样本切掉两端再筛选很重要。若先把两条序列展平后整体错开两格，
    # 样本 0 尾部就可能错误地拿到样本 1 开头的标签。
    logits = model.compute_logits(hidden_states[:, :-2][valid])
    if normalizer is None:
        loss = F.cross_entropy(logits.float(), targets)
    else:
        # 例两个 micro-batch 各有 3、2 个有效目标：都除以 5，累计才等于五个 token 的均值。
        # 本函数无跨 rank 通信；分布式梯度之后是否再除 DP 大小，应由训练循环与此分母一起核对。
        # 未检查分母为正；调用方须传入正确的有效 token 数，不能用序列总长替代。
        loss = F.cross_entropy(logits.float(), targets, reduction="sum") / normalizer
    if not keep_logits:
        return MTPObjective(loss=loss, num_targets=targets.numel())
    return MTPObjective(
        loss=loss, num_targets=targets.numel(), logits=logits.detach().float(), targets=targets
    )
