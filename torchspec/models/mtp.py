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

# 批优先训练张量与 Megatron 原生 MTP 的序列优先接口之间的适配。
# 冻结 embedding/head 不等于冻结 MTP：MTP 层仍通过隐藏态学习未来 token 的预测。
"""Batch-first PyTorch wrapper around a native Megatron MTP layer."""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class SequenceFirstEmbedding(nn.Module):
    """Adapt an ``nn.Embedding`` to the keyword, sequence-first call Megatron makes."""

    # 保存已有 embedding 模块引用，避免重新分配或复制词表参数。
    # MegatronMTPModel 包装传入的教师 embedding；子模块注册保留同一权重对象，冻结动作由外层构造器执行。
    def __init__(self, embedding: nn.Embedding):
        super().__init__()
        self.embedding = embedding

    # 查表得 [B,S,H]，转成连续 [S,B,H] 供 Megatron；position_ids 不影响 token embedding。
    # 原生 MultiTokenPredictionLayer 以关键字调用此适配器；返回连续的序列优先张量，Megatron 的 token 移位逻辑不在这里重复实现。
    def forward(self, *, input_ids: torch.Tensor, position_ids=None) -> torch.Tensor:
        return self.embedding(input_ids).transpose(0, 1).contiguous()


class MegatronMTPModel(nn.Module):
    """One Megatron ``MultiTokenPredictionLayer`` with the target's frozen embedding and head.

    Returns MTP hidden states; the caller computes the loss with
    ``compute_logits`` and its own objective.
    """

    # 持有 MTP 层和 RoPE，冻结传入的 embedding/head；loss 的选择留给训练调用方。
    # requires_grad_(False) 原地作用于传入模块；若调用方传教师模块本身，两处引用都被冻结。
    # Qwen 构造器则创建独立容器并加载教师权重，不自动把 embedding.weight 与 head.weight 绑在一起。
    # build_qwen35_mtp_model 把原生层、独立 embedding/head 和 rotary 交到这里；只持有一层 MTP，词表监督目标由调用者选择。
    def __init__(
        self,
        *,
        mtp_layer: nn.Module,
        embedding: nn.Embedding,
        lm_head: nn.Linear,
        rotary_embedding: nn.Module,
    ) -> None:
        super().__init__()
        self.mtp_layer = mtp_layer
        self.embedding = SequenceFirstEmbedding(embedding).requires_grad_(False)
        self.lm_head = lm_head.requires_grad_(False)
        self.rotary_embedding = rotary_embedding

    # 将 MTP 输出直接送冻结 LM head；完整序列得 [B,S,V]，目标函数筛行后则得 [N,V]。
    # 设 logits = z @ W.T，冻结 W 只取消 dW，仍有 dz = dlogits @ W；不可用 no_grad 包住这里。
    # 供 MTP 目标函数从 forward 的隐藏态求分布；不会附加 final norm，因为原生层输出已经过自己的最终归一化。
    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)

    # 校验 token 与 hidden 的 [B,S] 对齐，转 [S,B,H] 后交给原生 MTP，再转回。
    # 原生层把 hidden[t] 与 token[t+1] 的 embedding 结合；最后一行卷回 token 必须由上游 loss mask 排除。
    # 面向未 padding 的完整批序列；调用者拿 [B,S,H] 输出再送 compute_logits，末行卷回的 token 不可作为有效未来监督。
    def forward(
        self,
        *,
        input_ids: torch.Tensor,
        last_hidden_states: torch.Tensor,
        position_ids: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Map unpadded ``[B, S]`` tokens and ``[B, S, H]`` target states to ``[B, S, H]``.

        Row ``t`` of the output combines ``last_hidden_states[:, t]`` with the
        embedding of ``input_ids[:, t + 1]``; the last row sees a wrapped token.
        """

        # h_t 必须取教师 final RMSNorm 之后；本包装器不再做教师 norm，也不自动 detach 教师图。
        # 例 x=[a,b,c,d,e]：输出行 0 使用 h_a 和 embedding(b)，目标函数才把它对齐到 c。
        if input_ids.shape != last_hidden_states.shape[:2]:
            raise ValueError("input_ids and last_hidden_states must share [B, S]")
        if position_ids is None:
            position_ids = torch.arange(input_ids.shape[1], device=input_ids.device).expand_as(
                input_ids
            )
        # transpose 只换轴、不移动 token：真正的一位移位由 Megatron 原生 MTP 完成。
        # 未传 padding/分段 mask，也没有 KV cache 输入；这是完整训练序列接口，不是逐 token 推理循环。
        # 沿用五词例，输出行 0、1、2 分别预测 c、d、e。行 3 能读到真实的 e，却缺少 e 后的标签，
        # 行 4 连下一词输入都已越界。故硬标签训练用输出 [:,:-2] 配 token 和 mask 的 [:,2:]。
        hidden_states, _, _, _ = self.mtp_layer(
            input_ids=input_ids,
            position_ids=position_ids,
            hidden_states=last_hidden_states.transpose(0, 1).contiguous(),
            attention_mask=None,  # Megatron's causal mask
            rotary_pos_emb=self.rotary_embedding(input_ids.shape[1]),
            embedding=self.embedding,
        )
        return hidden_states.transpose(0, 1).contiguous()
