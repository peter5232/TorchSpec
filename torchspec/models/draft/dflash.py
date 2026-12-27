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

# DFlash 参数骨干：教师多层特征融合后，每层以 context+draft 为 K/V、仅 draft 为 Q。
# 冻结 embedding 需显式调用；输出经过 final_norm，loss 包装器再用共享教师 head 投影。
"""DFlash draft model: block-diffusion drafter with dual-source KV injection.

Architecture overview:
  - W_proj projects concatenated multi-layer target hidden states into context features
  - Each decoder layer uses dual-source KV: context KV (from target) + draft KV (from draft)
  - Bidirectional attention within each block; no inter-block attention
  - Shared embedding and LM head from target model (frozen)
"""

import json
import os
from typing import List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import PretrainedConfig, PreTrainedModel

from torchspec.config.utils import resolve_rope_theta


class DFlashConfig(PretrainedConfig):
    """Configuration for DFlash draft model."""

    model_type = "dflash"

    # 保存残差/FFN/头数、教师捕获层数与宽度、MASK token 和 RoPE 参数，供骨干分配参数形状。
    # AutoDraftModelConfig 及 DSpark/DFlash2 子配置进入此处；这些字段决定参数尺寸与捕获层数，本构造器不读取教师权重。
    def __init__(
        self,
        hidden_size: int = 4096,
        intermediate_size: int = 14336,
        num_hidden_layers: int = 1,
        num_attention_heads: int = 32,
        num_key_value_heads: int = 8,
        vocab_size: int = 152064,
        rms_norm_eps: float = 1e-6,
        max_position_embeddings: int = 32768,
        rope_theta: float = 10000.0,
        num_target_layers: int = 5,
        target_hidden_size: int = 4096,
        target_num_hidden_layers: int = 36,
        target_layer_ids: Optional[List[int]] = None,
        fc_norm: bool = False,
        mask_token_id: int = 151669,
        tie_word_embeddings: bool = False,
        **kwargs,
    ):
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.vocab_size = vocab_size
        self.rms_norm_eps = rms_norm_eps
        self.max_position_embeddings = max_position_embeddings
        self.rope_theta = rope_theta
        self.num_target_layers = num_target_layers
        self.target_hidden_size = target_hidden_size
        self.target_num_hidden_layers = target_num_hidden_layers
        self.target_layer_ids = target_layer_ids
        self.fc_norm = bool(fc_norm)
        self.mask_token_id = mask_token_id


class DFlashRMSNorm(nn.Module):
    # 为最后一维建立可训练缩放 gamma，eps 防止均方为零时除零。
    # 用于 DFlash 上下文融合、decoder、QK norm 和 final norm；hidden_size 可以是 head_dim 或 residual 宽度，不能一概理解成模型 H。
    def __init__(self, hidden_size: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    # 在 float32 中求最后一维均方并乘 rsqrt，再回原 dtype 与 gamma 相乘；不减均值。
    # 各调用点仅沿末维归一化；保留前导 [B,S] 或 [B,S,heads] 维，每行输出可继续进入投影或残差子层。
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        hidden_states = hidden_states.to(torch.float32)
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(input_dtype)


class DFlashRotaryEmbedding(nn.Module):
    # 按 base 的幂构建每对通道的逆频率，预建 max_position+20 的 cos/sin 缓冲，避免轻微越界频繁重建。
    # DFlashAttention 构造时建立频率表；buffer 不进入 state_dict，重建来自配置而非 checkpoint 参数。
    def __init__(self, dim: int, max_position_embeddings: int = 32768, base: float = 10000.0):
        super().__init__()
        self.dim = dim
        self.max_position_embeddings = max_position_embeddings
        self.base = base
        inv_freq = 1.0 / (self.base ** (torch.arange(0, self.dim, 2).float() / self.dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        # +20 buffer avoids cache rebuild if sequences slightly exceed the configured limit.
        self._set_cos_sin_cache(max_position_embeddings + 20, self.inv_freq.device, torch.float32)

    # 位置与逆频率外积后复制成两半通道布局，缓存 [1,1,S,D] 的 cos/sin；不写入 state_dict。
    # 由构造器和 forward 越界扩容调用；重注册缓存更新 max_seq_len_cached，返回值为空，后续 forward 从实例 buffer 取切片。
    def _set_cos_sin_cache(self, seq_len: int, device: torch.device, dtype: torch.dtype):
        self.max_seq_len_cached = seq_len
        t = torch.arange(self.max_seq_len_cached, device=device, dtype=self.inv_freq.dtype)
        # D=4 时频率是 [1,base^(-1/2)]，复制后通道排列为 [f0,f1,f0,f1]。
        # 因此 _rotate_half 配对 (0,2)/(1,3)，不是把相邻 (0,1)/(2,3) 当一对。
        freqs = torch.einsum("i,j->ij", t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :].to(dtype), persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :].to(dtype), persistent=False)

    # 请求长度超过缓存时在 x 的设备/dtype 重建，否则仅切片并转换 dtype。
    # DFlashAttention 用 context+draft 的物理总长度申请表，再按各自 position_ids 索引；x 只提供 dtype/device，不参与角度计算。
    def forward(self, x: torch.Tensor, seq_len: int = None) -> Tuple[torch.Tensor, torch.Tensor]:
        if seq_len and seq_len > self.max_seq_len_cached:
            self._set_cos_sin_cache(seq_len=seq_len, device=x.device, dtype=x.dtype)
        return (
            self.cos_cached[:, :, :seq_len, ...].to(dtype=x.dtype),
            self.sin_cached[:, :, :seq_len, ...].to(dtype=x.dtype),
        )


# 对两个通道半区做 [-后半,前半]，与 cos/sin 相乘后实现 NeoX/Llama 风格旋转。
# DFlashAttention 的独立 Q/K 旋转和 _apply_rotary_pos_emb 共用；返回 [-后半,前半]，与 MLA 的相邻通道对旋转布局不同。
def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


# NOTE: Not called in DFlashAttention.forward() (RoPE is applied inline there),
# but kept as a standard utility matching SpecForge's apply_rotary_pos_emb.
# 用 position_ids 查 cos/sin 并广播 head 维，对 Q/K 同位置旋转；DFlash forward 实际分别内联处理两组位置。
# 保留的成对旋转工具要求 Q/K 共用 position_ids；当前 DFlashAttention 因两侧长度不同，在 forward 中分别索引旋转。
def _apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    position_ids: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    cos = cos.squeeze(1).squeeze(0)
    sin = sin.squeeze(1).squeeze(0)
    cos = cos[position_ids].unsqueeze(1)
    sin = sin[position_ids].unsqueeze(1)
    q_embed = (q * cos) + (_rotate_half(q) * sin)
    k_embed = (k * cos) + (_rotate_half(k) * sin)
    return q_embed, k_embed


# 将 [B,Hkv,S,D] 按组扩展到 Hq 个头；n_rep=1 直接返回，供无 mask 的 SDPA fallback 使用。
# DFlashAttention 无 BlockMask 的 SDPA fallback 调用；head 复制关系是每个 KV 头连续重复 n_rep 次，保持 GQA 分组顺序。
def _repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
    if n_rep == 1:
        return hidden_states
    batch, num_kv_heads, slen, head_dim = hidden_states.shape
    # Hkv=2、重复数 2 时对应头序为 [kv0,kv0,kv1,kv1]，并非 [kv0,kv1,kv0,kv1]。
    # expand 本身是广播视图；紧接 reshape 合并头轴可能物化，不能笼统称整段零拷贝。
    hidden_states = hidden_states[:, :, None, :, :].expand(
        batch, num_kv_heads, n_rep, slen, head_dim
    )
    return hidden_states.reshape(batch, num_kv_heads * n_rep, slen, head_dim)


class DFlashAttention(nn.Module):
    """Dual-source KV attention for DFlash.

    K/V come from two sources concatenated along the sequence dimension:
      1. Context KV: projected from target model's context features (via shared W_k/W_v)
      2. Draft KV: projected from draft model's own hidden states (via same W_k/W_v)

    Q comes only from the draft model's hidden states.
    """

    # 构造共享的 K/V 投影、draft 专用 Q 投影和输出投影，以及逐头 Q/K RMSNorm 与 RoPE。
    # DFlashDecoderLayer 通过 attention_class 构建；Q/K 有每头 norm，V 无 norm，输出投影按 heads*head_dim 还原 residual 宽度。
    def __init__(self, config: PretrainedConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = getattr(config, "head_dim", self.hidden_size // self.num_heads)
        self.num_kv_heads = config.num_key_value_heads
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.max_position_embeddings = getattr(config, "max_position_embeddings", 32768)

        # H 是残差宽度，D 是每头宽度；显式 head_dim 可使 Hq*D 不等于 H。
        # q_proj/o_proj 成对跨越这两个宽度，不能按惯例把中间 Q 的最后两维直接 reshape 成 H。
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)

        # Q-norm and K-norm (Qwen3 architecture requirement)
        self.q_norm = DFlashRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = DFlashRMSNorm(self.head_dim, eps=config.rms_norm_eps)

        self.rotary_emb = DFlashRotaryEmbedding(
            self.head_dim,
            max_position_embeddings=self.max_position_embeddings,
            base=resolve_rope_theta(config),
        )

    # Q 只取 draft，K/V 由 context 和 draft 使用同一投影后按序列拼接；K 归一化后再旋转。
    # Q 使用 draft 原始坐标，K 使用 context+draft 坐标；有 BlockMask 时走 Flex GQA，缺失时是无掩码双向 SDPA。
    # decoder 将归一化后的 draft 和已融合 context 传入；只返回 draft 行 [B,N*K,H]，不会把上下文行也更新后返回。
    def forward(
        self,
        draft_hidden: torch.Tensor,
        context_hidden: torch.Tensor,
        draft_position_ids: torch.Tensor,
        context_position_ids: torch.Tensor,
        block_mask=None,
    ) -> torch.Tensor:
        """Forward pass with dual-source KV.

        Args:
            draft_hidden: [B, draft_len, D] — hidden states of draft tokens
            context_hidden: [B, ctx_len, D] — context features from target
            draft_position_ids: [B, draft_len] — position IDs for draft tokens
            context_position_ids: [B, ctx_len] — position IDs for context tokens
            block_mask: FlexAttention BlockMask for block-causal attention
        """
        # 贯穿本函数的例子：B=1、context S=8、draft T=6、H=16、Hq=4、Hkv=2、D=4。
        # 两输入分别是 [1,6,16]/[1,8,16]；最终只返回六个 draft 位置，不返回八个 context 输出。
        bsz, draft_len, _ = draft_hidden.shape
        ctx_len = context_hidden.shape[1]

        # Q only from draft
        # Q 只有 N*K 行，不为完整 context 再计算查询；教师 context 只是被读取的记忆。
        q = self.q_proj(draft_hidden)
        q = q.view(bsz, draft_len, self.num_heads, self.head_dim)
        # 例中线性输出 [1,6,16]，拆头 [1,6,4,4]；norm 只在最后的 D=4 上求均方。
        # gamma 也是 [D]，跨 token 和 head 共享；它不是对四个头一起做归一化。
        q = self.q_norm(q).transpose(1, 2)  # [B, num_heads, draft_len, head_dim]

        # K/V from both context and draft (shared projections)
        # 同一组 k_proj/v_proj 作用于两种来源，训练把教师融合特征与 draft 特征映射到兼容的 KV 空间。
        k_ctx = self.k_proj(context_hidden)
        v_ctx = self.v_proj(context_hidden)
        k_draft = self.k_proj(draft_hidden)
        v_draft = self.v_proj(draft_hidden)

        # Concatenate K and V along sequence dimension BEFORE normalization
        # This matches SpecForge: concat → K-norm → RoPE
        # 例中 K_ctx=[1,8,8]、K_draft=[1,6,8]，拼成 [1,14,8]，随后拆为两个 KV 头。
        # “共享投影”只指当前 attention 内两次调用同一参数；不同 decoder 层仍各有自己的 K/V 权重。
        k = torch.cat([k_ctx, k_draft], dim=1)  # [B, ctx+draft, kv_dim]
        v = torch.cat([v_ctx, v_draft], dim=1)

        total_len = ctx_len + draft_len
        k = k.view(bsz, total_len, self.num_kv_heads, self.head_dim)
        k = self.k_norm(k).transpose(1, 2)  # [B, num_kv_heads, ctx+draft, head_dim]
        # K norm 后是 [1,2,14,4]；V 同形状但不做 K norm，也不参加后面的 RoPE。
        # 这条实现每次 forward 重算 context KV，没有把上一调用的 KV cache 留在模块内。
        v = v.view(bsz, total_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        # RoPE with concatenated position IDs (context + draft)
        # 物理 KV 顺序与语义坐标分别保存：context 后接 draft，后者坐标可重复或回退到较早 anchor。
        full_position_ids = torch.cat([context_position_ids, draft_position_ids], dim=1)
        # 查表长度取 S+T，而非 max(position_ids)+1；调用契约要求所有位置非负且小于该长度。
        # wrapper 的局部文本坐标满足此条件，但任意大的外部 position_ids 不能仅靠缓存预建很长来补救，
        # 因为 rotary_emb 返回的表已切到 total_len。
        cos, sin = self.rotary_emb(q, seq_len=total_len)
        cos = cos.to(q.device)
        sin = sin.to(q.device)

        # Apply RoPE to Q (using draft positions only — last draft_len of full_position_ids)
        cos_q = cos.squeeze(1).squeeze(0)[draft_position_ids].unsqueeze(1)
        sin_q = sin.squeeze(1).squeeze(0)[draft_position_ids].unsqueeze(1)
        # anchors=[2,5]、每块 3 槽时 draft 位置为 [2,3,4,5,6,7]；cos_q 是 [1,1,6,4]。
        # 第二维广播到 4 个 Q 头，同一文本位置使用相同旋转，即使它在 KV 中占据另一物理行。
        q = (q * cos_q) + (_rotate_half(q) * sin_q)

        # Apply RoPE to K (using full concatenated positions)
        # 接上例，KV 第 3 列与第 9 列都查位置 3。前者来自教师，后者来自第一块的 MASK。
        # 第一块有效且无滑窗时，q=1 可以读第 9 列，却不能读第 3 列（3 已越过锚点 2）。
        # 两列旋转角相同，内容和可见性仍然不同，这就是还需传入 block_mask 的原因。
        cos_k = cos.squeeze(1).squeeze(0)[full_position_ids].unsqueeze(1)
        sin_k = sin.squeeze(1).squeeze(0)[full_position_ids].unsqueeze(1)
        k = (k * cos_k) + (_rotate_half(k) * sin_k)

        # 真实块隔离由上层传入的 mask 负责；此参数骨干不会仅凭 position_ids 自动判断块边界。
        if block_mask is not None:
            from torchspec.models.ops.flex_attention import compile_friendly_flex_attention

            # Use enable_gqa=True to let FlexAttention handle GQA internally
            # instead of materializing expanded KV via _repeat_kv
            attn_output = compile_friendly_flex_attention(
                query=q,
                key=k,
                value=v,
                block_mask=block_mask,
                enable_gqa=True,
            )
        else:
            # Fallback: bidirectional attention (no mask) — expand KV for SDPA
            k = _repeat_kv(k, self.num_kv_groups)
            v = _repeat_kv(v, self.num_kv_groups)
            attn_output = F.scaled_dot_product_attention(q, k, v, is_causal=False, dropout_p=0.0)

        # kernel 返回 [B,Hq,N*K,D]；转置连续化后合并 head，再投影回每个 draft token 的残差宽度。
        # 概念上的注意力分数为 [1,4,6,14]，每行沿 14 个 KV 位置归一化；kernel 不必物化整张分数表。
        # 加权 V 后回到 [1,4,6,4]；GQA 节省 KV 头数，并没有把输出的 Q 头数也减半。
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, draft_len, self.num_heads * self.head_dim)
        return self.o_proj(attn_output)


class DFlashMLP(nn.Module):
    # 分配 H→I 的 gate/up 和 I→H 的 down，无偏置，FFN 中间宽度与注意力头宽度独立。
    # DFlashDecoderLayer 构造一次并跨批复用；三层无 bias 投影以 intermediate_size 暂时扩宽，不改变输出 residual 尺寸。
    def __init__(self, config: PretrainedConfig):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.gate_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.up_proj = nn.Linear(self.hidden_size, self.intermediate_size, bias=False)
        self.down_proj = nn.Linear(self.intermediate_size, self.hidden_size, bias=False)

    # 执行 SwiGLU：down(silu(gate(x))*up(x))，逐 token 变换而不混合序列位置。
    # DFlashDecoderLayer 与 DFlash2DecoderLayer 的 MLP 子层调用；返回与输入相同前导维，残差相加在调用方完成。
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DFlashDecoderLayer(nn.Module):
    """Single transformer decoder layer for DFlash draft model."""

    # Subclasses (e.g. K3 MLA) swap the attention implementation only.
    attention_class = DFlashAttention

    # 创建可替换的 attention_class 与 MLP，并在两个残差子层前各配置 RMSNorm。
    # DFlashDraftModel 根据 decoder_layer_class 构造层列表；K3 子类替换 attention_class，继承相同 norm/MLP 残差结构。
    def __init__(self, config: PretrainedConfig):
        super().__init__()
        self.self_attn = self.attention_class(config)
        self.mlp = DFlashMLP(config)
        self.input_layernorm = DFlashRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = DFlashRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    # 对 draft 做 pre-norm attention+残差，再做 pre-norm MLP+残差；context 保持外部融合后的特征。
    # DFlashDraftModel 逐层传入同一 context_feature；context 不经过本层 residual 更新，仅 draft_hidden 传向下一层。
    def forward(
        self,
        draft_hidden: torch.Tensor,
        context_hidden: torch.Tensor,
        draft_position_ids: torch.Tensor,
        context_position_ids: torch.Tensor,
        block_mask=None,
    ) -> torch.Tensor:
        # residual 保存 norm 前的 draft 分支；context 不经过此 input_layernorm，也没有 context 残差更新。
        # 教师输出可被冻结，但 context_proj 属于草稿模型，context 分支的梯度仍可回传到它。
        residual = draft_hidden
        draft_hidden = self.input_layernorm(draft_hidden)

        draft_hidden = self.self_attn(
            draft_hidden=draft_hidden,
            context_hidden=context_hidden,
            draft_position_ids=draft_position_ids,
            context_position_ids=context_position_ids,
            block_mask=block_mask,
        )
        draft_hidden = residual + draft_hidden

        residual = draft_hidden
        draft_hidden = self.post_attention_layernorm(draft_hidden)
        draft_hidden = self.mlp(draft_hidden)
        draft_hidden = residual + draft_hidden

        return draft_hidden


# 在教师第 1 层到倒数第 3 层间等距取样；只取一层时选中层。
# 例如教师 36 层、取 5 路得到 [1,9,17,25,33]；参数 num_target_layers 表示捕获数量而非教师总深度。
# DFlashDraftModel 与 DFlash2Config 在未显式选层时调用；返回的是教师 block 索引，调用方捕获顺序决定 context_proj 的拼接顺序。
def build_target_layer_ids(num_target_layers: int, num_hidden_layers: int) -> List[int]:
    """Compute uniformly spaced layer IDs from the target model.

    Matches SpecForge's build_target_layer_ids() exactly:
      start = 1, end = num_hidden_layers - 3, span = end - start
      For num_target_layers=5 and num_hidden_layers=36:
        start=1, end=33, span=32
        → [1, 9, 17, 25, 33]

    Note: SpecForge convention — num_target_layers here is the number of layers
    to capture (called num_draft_layers in SpecForge). num_hidden_layers is the
    total number of target model decoder layers.
    """
    if num_target_layers == 1:
        return [num_hidden_layers // 2]
    start = 1
    end = num_hidden_layers - 3
    span = end - start
    return [
        int(round(start + (i * span) / (num_target_layers - 1))) for i in range(num_target_layers)
    ]


class DFlashDraftModel(PreTrainedModel):
    """DFlash draft model with dual-source KV injection.

    Trainable parameters:
      - W_proj: Linear(num_target_layers * target_hidden_size, hidden_size)
      - proj_norm: RMSNorm after projection
      - N decoder layers (each with attention + FFN)

    Frozen (from target):
      - embed_tokens: token embedding
      - LM head is external (loaded separately in trainer)
    """

    config_class = DFlashConfig
    decoder_layer_class = DFlashDecoderLayer
    # See Eagle3DraftModel.all_tied_weights_keys.
    all_tied_weights_keys = {}

    # 创建 K*H_target→H 的上下文投影、可选逐路 norm、N 个 decoder 及 final norm。
    # embedding 先分配参数，加载教师权重和冻结是独立步骤，不由构造函数自动完成。
    # DFlashTrainer/AutoEagle3DraftModel 构造参数骨干，wrapper 另管采样和 loss；这里不创建教师 LM head，输出仍是隐藏态。
    def __init__(self, config: PretrainedConfig):
        super().__init__(config)
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_layers = config.num_hidden_layers

        target_hidden_size = getattr(config, "target_hidden_size", config.hidden_size)
        num_target_layers = getattr(config, "num_target_layers", 5)
        self.num_target_layers = num_target_layers
        self.mask_token_id = getattr(config, "mask_token_id", 151669)

        # Target layer IDs for hidden state extraction
        target_num_hidden = getattr(config, "target_num_hidden_layers", 36)
        self.target_layer_ids = getattr(config, "target_layer_ids", None)
        if self.target_layer_ids is None:
            self.target_layer_ids = build_target_layer_ids(num_target_layers, target_num_hidden)

        # Context feature projection: concat(multi-layer hidden) → hidden_size
        # 融合线性层输入宽度是捕获路数×教师宽度，和 draft decoder 层数不是同一个量。
        proj_input_dim = num_target_layers * target_hidden_size
        # 每路单独 norm 可在拼接前调节不同教师层的尺度；context_norm 则在融合投影后作用于 Hdraft。
        if getattr(config, "fc_norm", False):
            self.fc_norm = nn.ModuleList(
                [
                    DFlashRMSNorm(target_hidden_size, eps=config.rms_norm_eps)
                    for _ in range(num_target_layers)
                ]
            )
        else:
            self.fc_norm = None
        self.context_proj = nn.Linear(proj_input_dim, self.hidden_size, bias=False)
        self.context_norm = DFlashRMSNorm(self.hidden_size, eps=config.rms_norm_eps)

        # Token embedding (shared from target, frozen)
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)

        # Decoder layers
        # 使用 decoder_layer_class 扩展点，所以 DFlash2/K3 可以替换层实现，同时复用同一外部训练骨干流程。
        self.layers = nn.ModuleList(
            [self.decoder_layer_class(config) for _ in range(self.num_layers)]
        )

        # Final norm
        self.final_norm = DFlashRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    # 可先分别归一化每一路 [B,S,H_target]，沿最后维拼接、转投影 dtype，再做 context_proj+context_norm。
    # DFlashModel._draft_backbone 在采样前调用；输入列表须已经按 target_layer_ids 选好，本函数并不按这些编号从全层列表再次索引。
    def extract_context_feature(self, all_hidden_states: List[torch.Tensor]) -> torch.Tensor:
        """Extract and project context features from target hidden states.

        Args:
            all_hidden_states: list of [B, seq_len, D] tensors from target layers

        Returns:
            context_feature: [B, seq_len, hidden_size]
        """
        if self.fc_norm is not None:
            all_hidden_states = [
                norm(hidden_states)
                for norm, hidden_states in zip(self.fc_norm, all_hidden_states, strict=True)
            ]
        # 三路 [1,8,16] 得到 [1,8,48]，context_proj 再压到 [1,8,16]；层轴混入特征轴而非序列轴。
        # 列表顺序决定线性权重每 16 列对应哪一教师层；target_layer_ids 只记录配置，不在此重排列表。
        concatenated = torch.cat(all_hidden_states, dim=-1).to(self.context_proj.weight.dtype)
        projected = self.context_proj(concatenated)
        return self.context_norm(projected)

    # 使用外部 noise_embedding 或查表，逐层应用对应 BlockMask，最后返回 final_norm(draft_hidden)。
    # 注意下面历史 docstring 的 pre-norm 描述与实际 return 不同：调用方拿到的是 post-norm 状态。
    # _draft_backbone 传入 noise_embedding 与逐层 mask；继承此流程的 K3/DSpark 只替换组件，最终统一输出 final_norm 后特征。
    def forward(
        self,
        draft_input_ids: Optional[torch.Tensor],
        context_feature: torch.Tensor,
        draft_position_ids: torch.Tensor,
        context_position_ids: torch.Tensor,
        block_mask=None,
        noise_embedding: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Forward pass through draft model.

        Args:
            draft_input_ids: [B, draft_len] — token IDs (anchor + MASK tokens).
                Ignored if noise_embedding is provided.
            context_feature: [B, ctx_len, D] — projected context from target
            draft_position_ids: [B, draft_len]
            context_position_ids: [B, ctx_len]
            block_mask: FlexAttention BlockMask, or a per-layer sequence of
                BlockMasks for mixed attention schedules
            noise_embedding: [B, draft_len, D] — pre-computed embeddings (from training wrapper)

        Returns:
            hidden_states: [B, draft_len, D] — pre-norm hidden states
        """
        # 提供显式噪声 embedding 时不再查 token 表，以便 wrapper 统一构造 anchor/MASK 输入。
        if noise_embedding is not None:
            draft_hidden = noise_embedding.to(context_feature.dtype)
        else:
            draft_hidden = self.embed_tokens(draft_input_ids).to(context_feature.dtype)

        # context_feature 不随 decoder 层更新；每层从同一教师记忆读取，但 draft_hidden 逐层变化。
        # 这里复用的是同一 context tensor；各层独立参数会重新投影它，所以“记忆固定”不等于各层 KV 相同。
        for layer_id, layer in enumerate(self.layers):
            layer_block_mask = block_mask
            # 混合 full/SWA 架构必须逐层取 mask；单对象形式意味着每层同一策略，可避免重复存储。
            if isinstance(block_mask, (list, tuple)):
                layer_block_mask = block_mask[layer_id]
            draft_hidden = layer(
                draft_hidden=draft_hidden,
                context_hidden=context_feature,
                draft_position_ids=draft_position_ids,
                context_position_ids=context_position_ids,
                block_mask=layer_block_mask,
            )

        return self.final_norm(draft_hidden)

    # 关闭共享词嵌入参数梯度；其余上下文融合和 decoder 参数保持可训练。
    # DFlashTrainer 加载教师 embedding 后冻结；权重仍在 state_dict 中，服务导出是否省略由独立导出函数决定。
    def freeze_embedding(self) -> None:
        self.embed_tokens.weight.requires_grad = False

    # 从本地索引分片/单文件读取指定 embedding；远程路径先下载到缓存再递归走本地逻辑。
    # copy_ 保持模型参数身份，便于后续分片包装器和优化器引用同一对象。
    # DFlashTrainer 初始化调用；直接 copy_ 保留 Parameter 对象，多个 index 文件时只取第一项，不能套用 Eagle3 单张量读取器的歧义拒绝规则。
    @torch.no_grad()
    def load_embedding(
        self, model_path: str, embedding_key: str = "model.embed_tokens.weight"
    ) -> None:
        """Load embedding weights from target model checkpoint."""
        if os.path.exists(model_path):
            glob_path = os.path.join(model_path, "*.index.json")
            import glob as glob_mod

            index_json_path = glob_mod.glob(glob_path)

            # 未分片检查点优先 safetensors，找不到才读 PyTorch bin；只要成功 copy 即返回。
            if len(index_json_path) == 0:
                safetensors_path = os.path.join(model_path, "model.safetensors")
                if os.path.exists(safetensors_path):
                    with safe_open(safetensors_path, framework="pt") as f:
                        self.embed_tokens.weight.copy_(f.get_tensor(embedding_key))
                    return
                pytorch_model_path = os.path.join(model_path, "pytorch_model.bin")
                if os.path.exists(pytorch_model_path):
                    state_dict = torch.load(
                        pytorch_model_path, map_location="cpu", weights_only=True
                    )
                    self.embed_tokens.weight.copy_(state_dict[embedding_key])
                    return
                raise FileNotFoundError(
                    f"No index.json, model.safetensors or pytorch_model.bin found in {model_path}"
                )
            index_json_path = index_json_path[0]
            with open(index_json_path, "r") as f:
                index_json = json.load(f)
            # 索引决定 embedding 所在分片，不扫描加载所有模型权重，减少初始化 IO 和内存。
            ckpt_file = index_json["weight_map"][embedding_key]
            if ckpt_file.endswith(".safetensors"):
                with safe_open(os.path.join(model_path, ckpt_file), framework="pt") as f:
                    self.embed_tokens.weight.copy_(f.get_tensor(embedding_key))
            else:
                state_dict = torch.load(
                    os.path.join(model_path, ckpt_file), map_location="cpu", weights_only=True
                )
                self.embed_tokens.weight.copy_(state_dict[embedding_key])
        else:
            # 远程仓库先落本地缓存再复用同一路径解析，tensor 的赋值逻辑不重复实现。
            local_cache_path = snapshot_download(repo_id=model_path)
            self.load_embedding(local_cache_path, embedding_key)
