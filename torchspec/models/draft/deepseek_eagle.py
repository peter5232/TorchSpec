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

# DeepSeek MLA 版 EAGLE3：注意力输入是归一化 embedding 与隐藏态拼接的 2H 特征。
# Q/K 的 nope 与 rope 子维、V 的宽度各自独立；训练展开缓存存已展开 K/V，不是服务端压缩 latent cache。
"""DeepSeek MLA (Multi-head Latent Attention) Eagle3 draft model for training."""

import math
from functools import partial
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import flex_attention
from transformers.models.deepseek_v3.configuration_deepseek_v3 import DeepseekV3Config

from torchspec.models.draft.base import Eagle3DraftModel, build_lm_head

# TODO: Extract shared components into a common module to reduce duplication:
# - LlamaMLP, LlamaRMSNorm, RoPE classes → torchspec/models/draft/modules.py
# - DecoderLayer.forward() is line-for-line identical to LlamaDecoderLayer.forward()
# - embed_input_ids/project_hidden_states/compute_logits/backbone are identical
#   to LlamaForCausalLMEagle3 and could live in Eagle3DraftModel base class
# - Suffix attention loop could be batched (einsum instead of Python loop) for
#   both this file and llama3_eagle.py
from torchspec.models.draft.llama3_eagle import (
    LlamaMLP,
    LlamaRMSNorm,
    build_rotary_embedding,
    rope_config_get,
    yarn_get_mscale,
)
from torchspec.models.ops.flex_attention import (
    compile_friendly_flex_attention,
    eagle3_block_mask,
)
from torchspec.utils.logging import logger, print_with_rank

# ── Interleaved RoPE (DeepSeek convention) ────────────────────────────────
#
# DeepSeek MLA uses interleaved-pair rotation where consecutive dimension
# pairs (0,1), (2,3), ... are rotated together.  This differs from the
# neox-style rotation used in Llama/HF-transformers (first-half vs second-half).
#
# We reuse the existing LlamaRotaryEmbedding classes (which produce neox-layout
# cos/sin caches) and convert neox→interleaved on the fly in the apply function.
# Conversion: neox [θ0,..,θ31, θ0,..,θ31] → interleaved [θ0,θ0, θ1,θ1, ..]
# is just cos[..., :half].repeat_interleave(2, dim=-1).


# 相邻维成对做 (-x1,x0)，例如 [a,b,c,d]→[-b,a,-d,c]，区别于 Llama 两半互换。
# 成对 RoPE helper 和 DSpark 的单张量 helper 共用；偶/奇通道配对后 stack 回原末维，不可替换成 Llama 的前后半拼接旋转。
def _rotate_half_interleaved(x: torch.Tensor) -> torch.Tensor:
    """Interleaved-pair rotation: pairs dims (0,1), (2,3), ..."""
    x1 = x[..., ::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


# 从 NeoX 布局 cos/sin 取前半并 repeat_interleave 成相邻频率对，再按位置旋转 Q/K。
# DeepSeek attention 和 anchored _qkv 调用；共享一组 position_ids 只适用于两侧序列位置一一对应的 Q/K。
@torch.compile(dynamic=True)
def _apply_rotary_pos_emb_interleaved(q, k, cos, sin, position_ids, unsqueeze_dim=1):
    """Apply RoPE with interleaved rotation, accepting neox-layout cos/sin."""
    cos = cos.squeeze(1).squeeze(0)
    sin = sin.squeeze(1).squeeze(0)
    cos = cos[position_ids].unsqueeze(unsqueeze_dim)
    sin = sin[position_ids].unsqueeze(unsqueeze_dim)
    half = cos.shape[-1] // 2
    # 例：角度表 [a,b,a,b] 对应的余弦在此重排为 [cos(a),cos(a),cos(b),cos(b)]。
    # x=[1,2,3,4] 时旋转方向为 [-2,1,-4,3]。若保留原表，第一对的两项会用到不同角度。
    cos = cos[..., :half].repeat_interleave(2, dim=-1)
    sin = sin[..., :half].repeat_interleave(2, dim=-1)
    q_embed = (q * cos) + (_rotate_half_interleaved(q) * sin)
    k_embed = (k * cos) + (_rotate_half_interleaved(k) * sin)
    return q_embed, k_embed


class DeepSeekMLAAttention(nn.Module):
    """MLA attention (SDPA backend) for Eagle3 draft model training.

    Implements the MLA forward path from DeepSeek-V2/V3:
      Q: down_proj -> layernorm -> up_proj (optional LoRA compression)
      KV: down_proj -> split(compressed, k_rope) -> layernorm -> up_proj -> split(k_nope, value)
      RoPE applied only to qk_rope_head_dim dimensions.

    Supports both cached (EAGLE3 suffix pattern) and non-cached attention paths.
    """

    # 构造 2H 输入的低秩 Q/KV 投影，KV 压缩结果拆为 latent 和共享 rope 键。
    # 输出投影输入为 heads*v_head_dim，不是 heads*qk_head_dim；两种宽度不可混用。
    # DeepSeekDecoderLayer 的 sdpa/flex 分支均继承这套参数；输入宽度 2H 对应 embedding 与历史 hidden 的拼接，不是压缩 KV 秩。
    def __init__(self, config: DeepseekV3Config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.q_lora_rank = config.q_lora_rank
        self.kv_lora_rank = config.kv_lora_rank
        self.qk_nope_head_dim = config.qk_nope_head_dim
        self.qk_rope_head_dim = config.qk_rope_head_dim
        self.v_head_dim = config.v_head_dim
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.max_position_embeddings = config.max_position_embeddings

        # Eagle3: attention input is cat(input_emb, hidden_states) = hidden_size * 2
        # EAGLE 把当前真实 token embedding 与预测 hidden 各 H 维拼接，所以 MLA 入口不是教师模型通常的 H。
        input_dim = self.hidden_size * 2

        # Q path
        if self.q_lora_rank is not None:
            self.q_a_proj = nn.Linear(input_dim, self.q_lora_rank, bias=False)
            self.q_a_layernorm = LlamaRMSNorm(self.q_lora_rank, eps=config.rms_norm_eps)
            self.q_b_proj = nn.Linear(
                self.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False
            )
        else:
            self.q_proj = nn.Linear(input_dim, self.num_heads * self.qk_head_dim, bias=False)

        # KV path
        # KV 下投影同时产生压缩 latent 与共享 rope 键，二者在最后维切开后走不同路径。
        self.kv_a_proj_with_mqa = nn.Linear(
            input_dim, self.kv_lora_rank + self.qk_rope_head_dim, bias=False
        )
        self.kv_a_layernorm = LlamaRMSNorm(self.kv_lora_rank, eps=config.rms_norm_eps)
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank,
            self.num_heads * (self.qk_nope_head_dim + self.v_head_dim),
            bias=False,
        )

        # Output projection: v_head_dim per head (NOT qk_head_dim)
        # attention 输出由 V 决定维度，输出投影必须按 heads*Dv 创建，而非 heads*Dqk。
        self.o_proj = nn.Linear(self.num_heads * self.v_head_dim, self.hidden_size, bias=False)

        # RoPE on qk_rope_head_dim only
        self._init_rope()

        # Softmax scale with optional YaRN mscale
        self.softmax_scale = self._compute_softmax_scale()

    # 调用共享 RoPE 构造器，只给 qk_rope_head_dim 分配频率表，nope 维保持未旋转。
    # 自身构造器调用，K3DSparkMLAAttention 也借用该方法；只给 rope 子维建表，nope 和 value 维不旋转。
    def _init_rope(self):
        """Rotate only the rope side dims, so the cache is built at qk_rope_head_dim."""
        self.rotary_emb = build_rotary_embedding(
            self.config, self.qk_rope_head_dim, self.max_position_embeddings
        )

    # 一般为 1/sqrt(qk_head_dim)，YaRN 时还乘 mscale²，使分数缩放与 RoPE 扩展一致。
    # 初始化缓存标量供 SDPA/Flex/anchored 使用；YaRN 的全维 mscale 已体现在 scale 中，不能在调用处额外再乘一次。
    def _compute_softmax_scale(self) -> float:
        """Compute softmax scale, incorporating YaRN mscale if applicable."""
        rope_scaling = self.config.rope_scaling
        if rope_scaling is not None:
            rget = partial(rope_config_get, rope_scaling)
            scaling_type = rget("rope_type", rget("type"))
            if scaling_type == "yarn":
                factor = rget("factor", 1.0)
                mscale_all_dim = rget("mscale_all_dim", 0)
                mscale = yarn_get_mscale(factor, mscale_all_dim)
                return (mscale * mscale) / math.sqrt(self.qk_head_dim)
        return 1.0 / math.sqrt(self.qk_head_dim)

    # 返回 Q[B,H,S,Dqk]、K_nope[B,H,S,Dnope]、共享 K_rope[B,1,S,Drope]、V[B,H,S,Dv]。
    # KV 先低秩归一化再展开到每头，Q 可选择直接投影或低秩两段投影。
    # dense/flex forward 及 anchored 的 query 分支调用；尚未旋转的单头 k_rope 单独返回，避免先跨头复制再做相同旋转。
    def _project_qkv(
        self, hidden_states: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Project hidden_states to Q, K_nope, K_rope_raw, V.

        Returns:
            query: [B, H, S, qk_head_dim]
            k_nope: [B, H, S, qk_nope_head_dim]
            k_rope_raw: [B, 1, S, qk_rope_head_dim]  (single head, before RoPE)
            value: [B, H, S, v_head_dim]
        """
        bsz, q_len, _ = hidden_states.size()

        # Q projection
        # Q 可以低秩化或直接投影，输出形状最终统一为 [B,H,S,Dqk]，便于后端共享 attention 逻辑。
        if self.q_lora_rank is not None:
            q = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
        else:
            q = self.q_proj(hidden_states)
        q = q.view(bsz, q_len, self.num_heads, self.qk_head_dim).transpose(1, 2)

        # KV down projection + split
        # KV 压缩张量最后宽度为 Rkv+Drope，切开后仅 Rkv 进入 layernorm/up projection。
        kv_combined = self.kv_a_proj_with_mqa(hidden_states)
        kv_compressed, k_rope_raw = torch.split(
            kv_combined, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1
        )

        # KV up projection
        # 只看一个 token，设 2 头、压缩宽度 3、位置宽度 2、内容键宽度 2、值宽度 1。
        # 上面 5 个数拆成 3+2，前 3 个投影到 6 个数，先按头排成 [[a,b,c],[d,e,f]]，
        # 再按末维切出内容键 [[a,b],[d,e]] 和值 [[c],[f]]。直接把前 4 个数当键会混入 c。
        kv = self.kv_b_proj(self.kv_a_layernorm(kv_compressed))
        kv = kv.view(bsz, q_len, self.num_heads, self.qk_nope_head_dim + self.v_head_dim)
        k_nope, value = torch.split(kv, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)

        # Reshape: k_nope [B,S,H,D] -> [B,H,S,D], value same
        k_nope = k_nope.transpose(1, 2)
        value = value.transpose(1, 2)

        # k_rope: [B, S, rope_dim] -> [B, 1, S, rope_dim]
        # 共享 rope 键保留 H=1，真正组装完整 K 时再广播到所有 heads，避免此处重复存储。
        k_rope_raw = k_rope_raw.unsqueeze(1)

        return q, k_nope, k_rope_raw, value

    # 仅对 Q/K 的 rope 子维用 position_ids+lck 旋转，再广播共享 rope 键并拼回 nope 部分。
    # lck 表示训练展开深度，不能当作缓存总 token 数。
    # 两个 attention forward 根据各自 cache 布局计算 lck 后调用；返回完整 Q/K，value 沿原投影结果直接传入 attention。
    def _apply_rope_and_assemble(
        self,
        query_states: torch.Tensor,
        k_nope: torch.Tensor,
        k_rope_raw: torch.Tensor,
        position_ids: torch.Tensor,
        lck: int,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply RoPE to rope dims and assemble full Q, K.

        Returns:
            query_states: [B, H, S, qk_head_dim]
            key_states: [B, H, S, qk_head_dim]
        """
        bsz, num_heads, q_len, _ = query_states.shape

        q_nope = query_states[..., : self.qk_nope_head_dim]
        q_rope = query_states[..., self.qk_nope_head_dim :]

        cos, sin = self.rotary_emb(q_rope, seq_len=q_len + lck)
        cos, sin = cos.to(q_rope.device), sin.to(q_rope.device)
        q_rope, k_rope = _apply_rotary_pos_emb_interleaved(
            q_rope, k_rope_raw, cos, sin, position_ids + lck
        )

        # Expand k_rope from [B, 1, S, rope_dim] to [B, H, S, rope_dim]
        k_rope = k_rope.expand(-1, self.num_heads, -1, -1)

        query_states = torch.cat([q_nope, q_rope], dim=-1)
        # 接上例，若旋转后共享位置键为 [u,v]，最终两头 K 分别为 [a,b,u,v]、[d,e,u,v]。
        # 第一头打分前的点积为 q0*a+q1*b+q2*u+q3*v，注意力加权时取的值仍只有 c。
        key_states = torch.cat([k_nope, k_rope], dim=-1)

        return query_states, key_states

    # 无缓存时走普通 SDPA；有缓存时使用 [B,H,depth,S,D] 布局，首块做因果注意力。
    # 后续深度只取与 query 同一序列槽的对角键，共用一个 softmax 后再加权所有 V。
    # DeepSeekDecoderLayer 的 sdpa 路径调用；cached 分支依赖外层传加性 attention_mask，首轮键做因果区域，后续轮只加同槽键。
    def forward(
        self,
        hidden_states: torch.Tensor,
        cache_keys: Optional[torch.Tensor] = None,
        cache_values: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        bsz, q_len, _ = hidden_states.size()

        # 阶段一：MLA 先压缩再展开，返回的 K 已分 nope/rope 两部分，V 宽度可与 Q/K 不同。
        query_states, k_nope, k_rope_raw, value_states = self._project_qkv(hidden_states)

        # 无缓存分支给标准 SDPA 自己处理因果；有显式 attention_mask 时关闭内置因果，避免两种 mask 重叠。
        if not use_cache:
            query_states, key_states = self._apply_rope_and_assemble(
                query_states, k_nope, k_rope_raw, position_ids, lck=0
            )

            attn_output = F.scaled_dot_product_attention(
                query_states,
                key_states,
                value_states,
                attn_mask=attention_mask,
                is_causal=attention_mask is None,
                dropout_p=0.0,
                scale=self.softmax_scale,
            )

        else:
            # Cached path with EAGLE3 suffix attention pattern
            # cache_keys shape: [bsz, num_heads, num_cached, seq_len, qk_head_dim]
            # cache_values shape: [bsz, num_heads, num_cached, seq_len, v_head_dim]
            lck = 0 if cache_keys is None else cache_keys.shape[2]

            query_states, key_states = self._apply_rope_and_assemble(
                query_states, k_nope, k_rope_raw, position_ids, lck=lck
            )

            # Append to 5D tensor cache (K and V have different last dims)
            # 训练缓存分别保留 [B,H,depth,S,Dqk] 与 [B,H,depth,S,Dv]，不能用单一末维去 reshape 两者。
            if cache_keys is None:
                cache_keys = key_states.unsqueeze(2)
                cache_values = value_states.unsqueeze(2)
            else:
                cache_keys = torch.cat([cache_keys, key_states.unsqueeze(2)], dim=2)
                cache_values = torch.cat([cache_values, value_states.unsqueeze(2)], dim=2)

            lck = cache_keys.shape[2]
            k0 = cache_keys[:, :, 0]
            v0 = cache_values[:, :, 0]

            # Causal attention on k0
            attn_weights = torch.matmul(query_states, k0.transpose(2, 3)) * self.softmax_scale
            attn_weights = attn_weights + attention_mask

            # Suffix diagonal attention on k1..kN
            # 与普通 GQA EAGLE 相同，只增加同槽链分数；MLA 变化在投影/旋转/scale，不改变训练链拓扑。
            for i in range(1, lck):
                ki = cache_keys[:, :, i]
                attn_weightsi = (query_states * ki).sum(-1) * self.softmax_scale
                attn_weights = torch.cat((attn_weights, attn_weightsi[..., None]), dim=-1)

            # Upcast to fp32 for softmax
            # 前缀三角与 suffix 键统一 softmax，数值尺度使用 MLA 自身 softmax_scale，含 YaRN 时不等于简单 sqrt(head_dim)。
            attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(
                query_states.dtype
            )
            attn_weights0 = attn_weights[..., :q_len]
            attn_output = torch.matmul(attn_weights0, v0)

            for i in range(1, lck):
                vi = cache_values[:, :, i]
                attn_weightsi = attn_weights[..., q_len + i - 1]
                attn_outputi = attn_weightsi[..., None] * vi
                attn_output = attn_output + attn_outputi

        attn_output = attn_output.transpose(1, 2).contiguous()
        # 输出合并的是 V 通道，因此按 heads*Dv 还原，再由 o_proj 回 hidden_size。
        attn_output = attn_output.reshape(bsz, q_len, self.num_heads * self.v_head_dim)
        attn_output = self.o_proj(attn_output)

        return attn_output, cache_keys, cache_values


class DeepSeekMLAFlexAttention(DeepSeekMLAAttention):
    """MLA attention with flex_attention backend.

    Cache is concatenated along the seq dimension (not 5D):
      cache_keys:   [B, H, total_seq, qk_head_dim]
      cache_values: [B, H, total_seq, v_head_dim]

    EAGLE3 mask pattern is handled by eagle3_block_mask (analytical when shapes
    align to BLOCK_SIZE/Q_LEN, create_block_mask fallback otherwise).
    """

    # 把每深度 S 个键沿序列维追加，以 past_seen_tokens//S 恢复深度。
    # 用 causal+suffix BlockMask 表达同一训练链，短序列使用 eager flex，长序列使用编译包装。
    # DeepSeekDecoderLayer 的 flex 路径调用；返回拼平轮次的 K/V，下一次以缓存 token 数除 q_len 恢复深度，不能混用 SDPA 五维缓存。
    def forward(
        self,
        hidden_states: torch.Tensor,
        cache_keys: Optional[torch.Tensor] = None,
        cache_values: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        bsz, q_len, _ = hidden_states.size()

        query_states, k_nope, k_rope_raw, value_states = self._project_qkv(hidden_states)

        # cache_keys shape: [bsz, num_heads, past_seq_len, qk_head_dim] (concatenated along seq)
        # Flex 把轮维展平到序列维，深度由缓存总长度除当前 q_len 得到；与 SDPA 五维布局只在存储上不同。
        past_seen_tokens = cache_keys.shape[2] if cache_keys is not None else 0
        lck = past_seen_tokens // q_len

        query_states, key_states = self._apply_rope_and_assemble(
            query_states, k_nope, k_rope_raw, position_ids, lck=lck
        )

        # Concatenate along seq dimension
        if cache_keys is not None:
            # 沿用两头的例子，每轮 4 槽，追加第 3 轮后 K=[B,2,12,4]、V=[B,2,12,1]。
            # 这里缓存的是已展开、已旋转的键和对应值，下一轮无需再对旧槽做投影和 RoPE。
            key_cache = torch.cat([cache_keys, key_states], dim=2)
            value_cache = torch.cat([cache_values, value_states], dim=2)
        else:
            key_cache = key_states
            value_cache = value_states

        flex_attention_func = flex_attention if q_len <= 128 else compile_friendly_flex_attention

        # 复用与 GQA 同样的 causal+suffix mask；MLA 不需要额外改变哪些 token 可以互看。
        block_mask = eagle3_block_mask(
            Q_LEN=q_len,
            KV_LEN=key_cache.shape[-2],
            B=bsz,
            H=1,  # Rely on broadcast
            device=query_states.device,
            lck=lck,
        )

        # Q/K 的 rope/nope 已拼好，V 保持自己的宽度；kernel 同时接收显式 MLA scale。
        attn_output = flex_attention_func(
            query=query_states,
            key=key_cache.contiguous(),
            value=value_cache.contiguous(),
            block_mask=block_mask,
            scale=self.softmax_scale,
        )

        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(bsz, q_len, self.num_heads * self.v_head_dim)
        attn_output = self.o_proj(attn_output)

        return attn_output, key_cache, value_cache


class DeepSeekDecoderLayer(nn.Module):
    # 选择 SDPA 或 Flex MLA，建立 embedding/hidden 两路 norm 和残差 MLP；其他后端明确拒绝。
    # Eagle3DeepseekV2ForCausalLM 创建唯一 midlayer；后端只支持 sdpa/flex，配置其他名字在参数执行前即拒绝。
    def __init__(self, config: DeepseekV3Config, attention_backend: str = "sdpa"):
        super().__init__()
        self.hidden_size = config.hidden_size

        if attention_backend == "sdpa":
            self.self_attn = DeepSeekMLAAttention(config=config)
        elif attention_backend == "flex_attention":
            print_with_rank("Using flex attention on MLA draft model training!")
            self.self_attn = DeepSeekMLAFlexAttention(config=config)
        else:
            raise ValueError(
                f"DeepSeekDecoderLayer supports 'sdpa' and 'flex_attention' backends, "
                f"got '{attention_backend}'"
            )

        self.attention_backend = attention_backend
        self.mlp = LlamaMLP(config)
        self.hidden_norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.input_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    # 分别 norm embedding 与 hidden 后拼成 2H 给 MLA，注意力输出加原 hidden，再经 pre-norm MLP 残差。
    # backbone 将 embedding/hidden 传到这里；残差来自未归一化 hidden，两个输入各自 norm 后拼接，最终输出尚未 final norm。
    def forward(
        self,
        input_emb: torch.Tensor,
        hidden_states: torch.Tensor,
        cache_keys: Optional[torch.Tensor] = None,
        cache_values: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        residual = hidden_states

        hidden_states = self.hidden_norm(hidden_states)
        input_emb = self.input_layernorm(input_emb)

        # Eagle3: concatenate input embedding and hidden states
        hidden_states = torch.cat((input_emb, hidden_states), dim=-1)

        # Self Attention
        hidden_states, cache_keys, cache_values = self.self_attn(
            hidden_states=hidden_states,
            cache_keys=cache_keys,
            cache_values=cache_values,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=use_cache,
        )
        hidden_states = residual + hidden_states

        # MLP
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states

        return hidden_states, cache_keys, cache_values


class Eagle3DeepseekV2ForCausalLM(Eagle3DraftModel):
    """Eagle3 draft model using DeepSeek MLA attention."""

    config_class = DeepseekV3Config

    # 建立教师多层特征融合、MLA 单层骨干和 final norm/head；裁剪词表时注册映射缓冲。
    # 输入 embedding 仍使用 target 全词表，即使输出 draft 词表较小。
    # AutoEagle3DraftModel 按 DeepseekV3Config 分派；本类仅创建草稿层，教师特征由独立 target 数据链提供。
    def __init__(self, config: DeepseekV3Config, attention_backend: str = "sdpa") -> None:
        super().__init__(config)

        self.target_vocab_size = config.vocab_size
        self.vocab_size = getattr(config, "draft_vocab_size", None) or config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, config.pad_token_id)
        self.midlayer = DeepSeekDecoderLayer(config, attention_backend=attention_backend)

        # 多层教师融合宽度单独由 target_hidden_size 控制，不能从 MLA 的压缩秩或 head_dim 推断。
        target_hidden_size = getattr(config, "target_hidden_size", config.hidden_size)
        self.fc = nn.Linear(
            target_hidden_size * self.num_aux_hidden_states, config.hidden_size, bias=False
        )
        # 可选逐捕获层归一化在拼接前完成，之后 fc 才融合多层信息。
        use_fc_norm = getattr(config, "fc_norm", None)
        if use_fc_norm:
            self.fc_norm = nn.ModuleList(
                [
                    LlamaRMSNorm(target_hidden_size, eps=config.rms_norm_eps)
                    for _ in range(self.num_aux_hidden_states)
                ]
            )
        else:
            self.fc_norm = None

        self.norm = LlamaRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.norm_output = getattr(config, "norm_output", False)
        self.lm_head = build_lm_head(
            config, config.hidden_size, self.vocab_size, self.target_vocab_size
        )

        # 输出裁剪只改变 head 的行数与目标分布；输入 embedding 仍覆盖教师完整词表。
        if self.vocab_size != self.target_vocab_size:
            self.register_buffer("t2d", torch.ones(self.target_vocab_size, dtype=torch.bool))
            self.register_buffer("d2t", torch.zeros(self.vocab_size, dtype=torch.int64))

        logger.info(
            f"Eagle3DeepseekV2ForCausalLM: hidden_size={config.hidden_size}, "
            f"num_heads={config.num_attention_heads}, "
            f"kv_lora_rank={config.kv_lora_rank}, "
            f"q_lora_rank={config.q_lora_rank}, "
            f"qk_nope={config.qk_nope_head_dim}, qk_rope={config.qk_rope_head_dim}, "
            f"v_head={config.v_head_dim}, "
            f"vocab={self.vocab_size}/{self.target_vocab_size}"
        )

    # 查 target 词表 embedding，返回 [B,T,H] 供每个展开深度融合。
    # dense/anchored wrapper 用 target 词表索引调用；裁剪仅限制输出 head，输入 embedding 仍覆盖完整词表。
    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    # 验证最后维等于融合投影输入宽度，可逐路 RMSNorm，再用 fc 压缩到 draft hidden_size。
    # 训练 wrapper 在初始深度调用；先检查 K*Htarget 宽度，逐层 norm 可选，输出 [B,S,Hdraft] 供反馈链起点。
    def project_hidden_states(self, hidden_states: torch.Tensor) -> torch.Tensor:
        expected_size = self.fc.in_features
        if hidden_states.size(-1) != expected_size:
            raise ValueError(
                f"Target hidden states size mismatch: {hidden_states.size(-1)} != expected: {expected_size}"
            )
        if self.fc_norm is not None:
            chunks = hidden_states.chunk(self.num_aux_hidden_states, dim=-1)
            hidden_states = torch.cat(
                [norm(chunk) for norm, chunk in zip(self.fc_norm, chunks)],
                dim=-1,
            )
        return self.fc(hidden_states)

    # 对层残差输出做 final norm，再执行 dense/low-rank 输出头，返回 draft 词表分数。
    # 公开的非 fused logits 路径；训练 _calculate_loss 用 get_lm_head_params 重现相同 final norm 与输出头。
    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        norm_hidden_states = self.norm(hidden_states)
        return self.lm_head(norm_hidden_states)

    # 将统一训练接口参数原样传给 midlayer，返回隐藏态与后端布局的缓存，避免包装层重复归一化。
    # Eagle3Model 每深度调用或 checkpoint 重算；只委托 midlayer，缓存布局由选择的 attention 后端决定，不在这里转换。
    def backbone(
        self,
        input_embeds: torch.Tensor,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        position_ids: torch.Tensor,
        cache_keys: Optional[torch.Tensor] = None,
        cache_values: Optional[torch.Tensor] = None,
        use_cache: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        return self.midlayer(
            input_emb=input_embeds,
            hidden_states=hidden_states,
            cache_keys=cache_keys,
            cache_values=cache_values,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=use_cache,
        )
