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

# EAGLE3 的训练展开与教师分布表示。输入已由 trainer 对齐，不能把 depth 当成 Transformer 层号。
# 每轮复用同一个 draft backbone、累积带梯度的 KV，并将真实 token 左移，训练未来多步的隐藏状态。
from dataclasses import dataclass
from typing import List, Optional, Tuple, Union

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint

from torchspec.models.ops.loss import (
    compiled_forward_kl_loss,
    compiled_forward_kl_loss_from_hs,
    compiled_lk_alpha_loss,
    compiled_lk_alpha_loss_from_hs,
    compiled_lk_lambda_loss,
    compiled_lk_lambda_loss_from_hs,
    compiled_sum_forward_kl_loss_from_hs,
)
from torchspec.utils.distributed import (
    get_draft_sp_group,
    get_sp_ring_rank,
    get_sp_ulysses_group,
)
from torchspec.utils.tensor import padding


@dataclass
class PrecomputedTarget:
    """Pre-computed target probabilities (used with vocab pruning)."""

    # target_p_padded 是子词表条件分布 p(v | v∈draft)，不是完整词表中的原始概率。
    # position_mask 决定哪些序列行可监督；coverage 则是概率质量，不能拿来替代行 mask。
    target_p_padded: torch.Tensor  # (B, T + length, V_draft), renormalized over the draft vocab
    position_mask: Optional[torch.Tensor] = None  # (B, T)
    # (B, T + length) draft-vocab probability mass under the *true*, full-vocab
    # softmax (S = sum_{v in draft} p(v)). LK losses need the true, un-renormalized
    # target probabilities (target_p_padded * coverage_padded) so that out-of-draft
    # mass contributes 0 rather than being redistributed — see arXiv:2602.23881 §4.4.
    # None when not computed (e.g. hand-built targets in tests); treated as 1.
    coverage_padded: Optional[torch.Tensor] = None


@dataclass
class LazyTarget:
    """Deferred target computation to avoid materializing (B, T, V_full)."""

    # LazyTarget 保留 post-norm 教师隐藏态；右侧 padding 只便于未来深度切片，是否监督某行仍看 mask。
    hidden_states_padded: torch.Tensor  # (B, T + length, D)
    lm_head_weight: torch.Tensor  # (V_full, D)


class Eagle3Model(nn.Module):
    # 记录展开深度、注意力后端与 KL/LK 目标，按 USP 初始化序列并行通信组。
    # 词表是否裁剪由 draft/target 的词表尺寸决定，后面选预计算概率或延迟投影。
    # 由 Eagle3Trainer.init_model 建立训练包装层；draft 参数仍在子模块中注册，length 控制同一参数层展开次数。
    def __init__(
        self,
        draft_model,
        length: int = 7,
        attention_backend="sdpa",
        gradient_checkpointing: bool = False,
        loss_type: str = "forward_kl",
        lk_eta: float = 3.0,
    ):
        super().__init__()
        supported_loss_types = {"forward_kl", "lk_alpha", "lk_lambda"}
        if loss_type not in supported_loss_types:
            raise ValueError(
                f"Unsupported Eagle3 loss_type={loss_type!r}; "
                f"expected one of {sorted(supported_loss_types)}"
            )
        self.draft_model = draft_model
        self.length = length
        self.attention_backend = attention_backend
        self.gradient_checkpointing = gradient_checkpointing
        self.loss_type = loss_type
        self.lk_eta = lk_eta
        self.vocab_pruning = draft_model.vocab_size != draft_model.target_vocab_size
        self._usp_sp_group = get_draft_sp_group() if attention_backend == "usp" else None
        self._usp_ulysses_group = get_sp_ulysses_group() if attention_backend == "usp" else None
        self._usp_ulysses_world_size = (
            dist.get_world_size(self._usp_ulysses_group)
            if self._usp_ulysses_group is not None
            else 1
        )

    # 取当前 depth 对应的教师词表覆盖质量 S，并展平成 [B*T]。
    # 手工构造且未带 coverage 的目标按 S=1 处理；真实裁剪目标必须带 S 才能还原 p。
    # 仅 _calculate_loss 的预计算 LK 分支读取此值；展平顺序必须与 tp_flat/valid_idx 一致，缺省全一只代表未给覆盖信息。
    @staticmethod
    def _coverage_flat(
        target: PrecomputedTarget,
        idx: int,
        seq_length: int,
        tp_flat: torch.Tensor,
    ) -> torch.Tensor:
        """Flattened (B*T,) coverage for this depth's slice of ``target``.

        Falls back to all-ones (no rescaling) when ``coverage_padded`` wasn't
        computed, which is only the case for hand-built targets that don't
        involve vocab pruning.
        """
        if target.coverage_padded is None:
            return tp_flat.new_ones(tp_flat.shape[0])
        coverage_step = target.coverage_padded[:, idx : idx + seq_length]
        return coverage_step.reshape(-1)

    # 先在 no_grad 下测本分片 alpha_sum/count，再对整个 SP 组求和。
    # 用全序列平均接受率决定本深度的 lambda；局部 shard 平均会让各 rank 优化不同目标。
    # _calculate_loss 在非空 USP shard 调此探测；空 shard 走对应零统计规约，两支共同维持每深度一次通信的顺序。
    def _usp_reduced_mean_alpha(
        self,
        alpha_probe_fn,
        probe_args: tuple,
    ) -> torch.Tensor:
        """SP-group-reduced mean acceptance rate for this depth.

        The LK^lambda schedule is defined per depth using alpha aggregated
        across the *full* batch and sequence (arXiv:2602.23881), but under USP
        the sequence is sharded across ranks, so a single rank's local alpha
        only covers its shard. This runs a cheap no-grad probe (reusing the
        LK^alpha loss fn, which already computes alpha_sum/count) and
        all-reduces across the SP group before lambda is formed elsewhere.

        Every rank in the SP group must call this (or the zero-contribution
        path in ``_calculate_loss``'s empty-``valid_idx`` branch) exactly once
        per depth when ``loss_type == "lk_lambda"`` under USP, so the
        collective never hangs waiting for a rank that skipped it.
        """
        with torch.no_grad():
            _, _, probe_count, probe_alpha_sum = alpha_probe_fn(*probe_args)
            stats = torch.stack((probe_alpha_sum.float(), probe_count.float()))
            dist.all_reduce(stats, op=dist.ReduceOp.SUM, group=self._usp_sp_group)
            reduced_alpha_sum, reduced_count = stats.unbind()
            return (reduced_alpha_sum / reduced_count.clamp_min(1.0)).detach()

    # 只 gather mask 非零的行，再做 RMSNorm、输出投影及指定损失，返回可累加的和与计数。
    # 预计算目标沿序列切 idx:idx+T；LazyTarget 在有效行上才生成大词表 logits，节约显存。
    # 空分片仍参与 LK 的 collective，并用参数乘零保持 FSDP 梯度同步，不可直接返回 Python 0。
    # dense forward 和 AnchoredEagle3Model.forward 共用这里；后者先 gather 目标再传 idx=0，所以这里不能自行增加锚点坐标。
    def _calculate_loss(
        self,
        hidden_states: torch.Tensor,
        target: Union[PrecomputedTarget, LazyTarget],
        mask: torch.Tensor,
        idx: int,
        seq_length: int,
        norm_weight: torch.Tensor,
        lm_head_weight: torch.Tensor,
        norm_eps: float,
        lm_head_up: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (loss_sum, correct_sum, count, alpha_sum).

        ``alpha_sum`` (the LK acceptance-rate numerator) is a detached zero for
        ``loss_type="forward_kl"``, which does not compute it.
        """
        needs_usp_lambda_reduce = self.loss_type == "lk_lambda" and self._usp_sp_group is not None
        # mask 先展开 batch/sequence 两维；这里只有非零位置入选，数值大小不作为连续权重。
        # 贯穿样本｜d=idx 从 0 到 6，原 mask 的 28..123 移到 28-d..123-d。左端还没移出，始终有 96 行。
        # 比如 d=1 取 27..122，槽 32 在筛选后排第 5 行（从 0 数）。
        valid_idx = mask.flatten().nonzero().squeeze(-1)
        if valid_idx.numel() == 0:
            if needs_usp_lambda_reduce:
                # This rank has nothing to contribute at this depth, but must
                # still participate in the SP-wide alpha all-reduce (with a
                # zero contribution) so peer ranks with valid tokens at this
                # depth don't hang waiting for it — see
                # ``_usp_reduced_mean_alpha``.
                zero_stats = torch.zeros(2, device=hidden_states.device, dtype=torch.float32)
                dist.all_reduce(zero_stats, op=dist.ReduceOp.SUM, group=self._usp_sp_group)
            # FSDP requires every trainable param to participate in gradient
            # all-reduce/reduce-scatter.
            # 零 loss 必须仍挂在计算图上：否则某些 rank 没有梯度，分布式规约调用顺序可能失配。
            total = sum(p.reshape(-1)[0] for p in self.parameters() if p.requires_grad)
            zero = total * 0.0
            return zero, zero.detach(), zero.detach(), zero.detach()
        # Important as it prevents recompilation.
        # 有效 token 数会随监督内容变化；标记这一维动态，避免每种 mask 非零数量触发重新编译。
        torch._dynamo.maybe_mark_dynamic(valid_idx, 0)
        # 对 B=2,T=3，展平行依次是 (b0,t0..2),(b1,t0..2)；mask=[0,1,0;1,0,1]
        # 得 valid_idx=[1,3,5]。draft 与 teacher 必须用同一行次序，不能各自筛选后假定还能对齐。
        hs_flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        is_lk = self.loss_type in ("lk_alpha", "lk_lambda")

        # 预计算路径已经有 [B,T+depth,Vdraft] 分布，只切当前偏移并展平；不要重新 softmax 破坏 coverage 语义。
        if isinstance(target, PrecomputedTarget):
            # 例如 T=4、idx=1，切片取每条序列的 [1,2,3,补零]。先切再展平能保留样本边界，
            # 若先把未补零的 B*T 行拉平再整体挪一行，第一条样本的末槽会读到第二条样本的首行。
            target_p_step = target.target_p_padded[:, idx : idx + seq_length, :]
            tp_flat = target_p_step.reshape(-1, target_p_step.shape[-1])
            args = (hs_flat, tp_flat, valid_idx, norm_weight, lm_head_weight, lm_head_up, norm_eps)
            # loss 函数参数主体相同，LK 在其后追加 coverage 或外部平均 alpha；包装层负责统一 sum/count 返回结构。
            if self.loss_type == "lk_alpha":
                fn = compiled_lk_alpha_loss
                args = args + (self._coverage_flat(target, idx, seq_length, tp_flat),)
            elif self.loss_type == "lk_lambda":
                coverage_flat = self._coverage_flat(target, idx, seq_length, tp_flat)
                probe_args = (
                    hs_flat,
                    tp_flat,
                    valid_idx,
                    norm_weight,
                    lm_head_weight,
                    lm_head_up,
                    norm_eps,
                    coverage_flat,
                )
                external_mean_alpha = (
                    self._usp_reduced_mean_alpha(compiled_lk_alpha_loss, probe_args)
                    if needs_usp_lambda_reduce
                    else None
                )
                fn = compiled_lk_lambda_loss
                args = args + (coverage_flat, external_mean_alpha, self.lk_eta)
            else:
                fn = compiled_forward_kl_loss
            # checkpoint 保存较少中间激活，在 backward 重算投影与 loss，以算力换显存；只在训练态开启。
            if self.gradient_checkpointing and self.training:
                result = torch_checkpoint(fn, *args, use_reentrant=False)
            else:
                result = fn(*args)
        else:
            # LazyTarget 先保留隐藏宽度 Htarget；实际 [N,V] 分布只在编译 loss 的有效 gather 后形成。
            # 贯穿样本｜从 [1,135,4096] 切 128 行再展平。窗口内第 32 行读已左移的第 32+d 行，
            # 对应原教师 h[33+d]。草稿取本轮槽 32，不能再给草稿的行号加 d。
            ths_flat = target.hidden_states_padded[:, idx : idx + seq_length, :].reshape(
                -1, target.lm_head_weight.shape[-1]
            )
            args = (
                hs_flat,
                ths_flat,
                valid_idx,
                norm_weight,
                lm_head_weight,
                lm_head_up,
                target.lm_head_weight,
                norm_eps,
            )
            use_sum_lazy_loss = self.attention_backend == "usp"
            if self.loss_type == "lk_alpha":
                fn = compiled_lk_alpha_loss_from_hs
            elif self.loss_type == "lk_lambda":
                external_mean_alpha = (
                    self._usp_reduced_mean_alpha(compiled_lk_alpha_loss_from_hs, args)
                    if needs_usp_lambda_reduce
                    else None
                )
                args = args + (external_mean_alpha, self.lk_eta)
                fn = compiled_lk_lambda_loss_from_hs
            else:
                fn = (
                    compiled_sum_forward_kl_loss_from_hs
                    if use_sum_lazy_loss
                    else compiled_forward_kl_loss_from_hs
                )
            if self.gradient_checkpointing and self.training:
                result = torch_checkpoint(fn, *args, use_reentrant=False)
            else:
                result = fn(*args)

        # LK 直接返回第四项 alpha_sum；forward_kl 没计算接受率，因此补一个同设备标量零，勿把它解释成测得的拒绝率。
        if is_lk:
            return result
        loss_sum, correct_sum, count = result
        return loss_sum, correct_sum, count, count.new_zeros(())

    # 把 [B,T,K*H_target] 投影为 draft 隐藏态，重复 length 次同一层的预测与反馈。
    # 第 idx 轮监督 target[:,idx:idx+T]；每轮结束左移 token 和 mask，但隐藏态保持各链的行号。
    # USP 只计算主分片，额外尾部供后续 shift 使用；返回每深度 loss/准确率/count/alpha 列表。
    # Eagle3Trainer._forward 已将 token/末层教师状态左移一格；本层接收的辅助 hidden 未左移，不能再次统一移动全部输入。
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        target: Union[PrecomputedTarget, LazyTarget],
        loss_mask: torch.Tensor,
        hidden_states: torch.Tensor,
        past_key_values: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        position_ids: Optional[torch.Tensor] = None,
    ) -> Tuple[
        List[torch.Tensor],
        List[torch.Tensor],
        List[torch.Tensor],
        List[torch.Tensor],
        List[torch.Tensor],
    ]:
        # 贯穿样本｜hf_qwen3_8b，micro_batch_size=1。local_000000 从 124 补到 128，
        # 三层辅助特征 [1,128,12288] 保留原坐标。下文 x[t]、h[t] 指原 token、教师末层向量，均从 0 数。
        batch_size, seq_length, _ = hidden_states.shape
        seq_length_with_past = seq_length
        past_key_values_length = 0

        # 阶段一：抽取 norm/head 参数给 fused loss，并仅在初始深度融合教师多层特征。
        # 低秩头还需 lm_head_up；漏传第二段会把 rank 维误当词表维。
        norm_weight, lm_head_weight, norm_eps = self.draft_model.get_lm_head_params()
        lm_head_up = self.draft_model.get_lm_head_up_weight()
        # 例如教师取三层、每层宽 8，则 [1,6,24] -> [1,6,Hdraft]；融合只做一次。
        # 后续轮输入已经是 draft 宽度，若再投影不仅维度不符，也会重新注入教师特征。
        hidden_states = self.draft_model.project_hidden_states(hidden_states)

        if past_key_values is not None:
            past_key_values_length = past_key_values[0][0].shape[2]
            seq_length_with_past = seq_length_with_past + past_key_values_length
        # USP 输入包含额外 length 个尾 token：本轮仅计算 chunk 主体，未来几轮左移仍有真值可读。
        if self.attention_backend == "usp":
            usp_chunk_size = seq_length - self.length
            if usp_chunk_size <= 0:
                raise ValueError(
                    f"USP local seq_length ({seq_length}) must be larger than ttt_length ({self.length})"
                )
            if position_ids is None:
                device = hidden_states.device
                ring_chunk_size = usp_chunk_size * self._usp_ulysses_world_size
                # Ulysses 在组内拼接序列、拆头，所以 RoPE 覆盖整个 ring_chunk；ring rank 再提供全局起点。
                position_start = get_sp_ring_rank() * ring_chunk_size + past_key_values_length
                position_ids = torch.arange(
                    position_start,
                    position_start + ring_chunk_size,
                    dtype=torch.long,
                    device=device,
                ).unsqueeze(0)
        elif position_ids is None:
            device = hidden_states.device
            position_ids = torch.arange(
                past_key_values_length,
                seq_length + past_key_values_length,
                dtype=torch.long,
                device=device,
            )
            position_ids = position_ids.unsqueeze(0).view(-1, seq_length)
        else:
            position_ids = position_ids.view(-1, seq_length).long()

        # SDPA 读加性四维 mask，其他后端自行表达 causal+suffix，因此不能无条件把所有后端都转成相同 mask 张量。
        if self.attention_backend == "sdpa":
            attention_mask = self.draft_model.prepare_decoder_attention_mask(
                attention_mask=attention_mask,
                hidden_states=hidden_states,
                batch_size=batch_size,
                seq_length=seq_length,
                past_key_values_length=past_key_values_length,
            )

        # 裁剪路径的 position_mask 已融合原 loss_mask 与教师 argmax 是否落入子词表；优先用它决定训练行。
        if isinstance(target, PrecomputedTarget) and target.position_mask is not None:
            mask = target.position_mask
        else:
            mask = loss_mask

        plosses = []
        vlosses = []
        acces = []
        acc_counts = []
        alphas = []
        cache_keys = None
        cache_values = None

        input_ids = input_ids.clamp(min=0, max=self.draft_model.target_vocab_size - 1)

        # 阶段二：同一 backbone 参数反复用于多个预测深度。cache_keys/values 跨轮保留，而不是每轮重新初始化。
        # 按 Eagle3Trainer._forward 的左移约定，原 x0..x5 的槽 t=1：
        # idx=0 读辅助特征 f1 + token x2，拟合 head(h2) 对 x3 的分布；
        # idx=1 读上一轮预测 hidden + token x3，拟合 head(h3) 对 x4 的分布。
        # position_ids 此处不逐轮加一：attention 内部按缓存轮数 lck 加偏移，避免加两次。
        for idx in range(self.length):
            is_last = idx == self.length - 1

            step_input_ids = input_ids
            step_hidden_states = hidden_states
            step_attention_mask = attention_mask
            step_position_ids = position_ids
            step_mask = mask
            step_seq_length = seq_length

            # 每轮只取 USP 主分片；尾部 token 是为未来 shift 留出的 lookahead，不在本轮重复计算损失。
            if self.attention_backend == "usp":
                step_seq_length = usp_chunk_size
                step_input_ids = input_ids[:, :step_seq_length]
                step_hidden_states = hidden_states[:, :step_seq_length, :]
                step_mask = mask[:, :step_seq_length]
                if attention_mask is not None:
                    step_attention_mask = attention_mask[:, :step_seq_length]
                if position_ids is not None:
                    step_position_ids = position_ids[
                        :, : step_seq_length * self._usp_ulysses_world_size
                    ]

            # 阶段三：输入 token 已随深度对齐，embedding dtype 转为当前隐藏态 dtype，避免混合拼接隐式提升精度。
            # 贯穿样本｜槽 32 起点为 Great(21396)。d=0 输入 x[33]=question(3405)，
            # 对齐教师读完 question 后对下一词的分布，文本中下一词是 about(911)。
            # d=1 喂入真实 about，配上槽 32 上轮输出，拟合 h[34] 给出的分布，文本下一词是 algorithms(25185)。
            inputs_embeds = self.draft_model.embed_input_ids(step_input_ids)
            inputs_embeds = inputs_embeds.to(step_hidden_states.dtype)

            if self.gradient_checkpointing and self.training:
                hidden_states_out, cache_keys, cache_values = torch_checkpoint(
                    self.draft_model.backbone,
                    inputs_embeds,
                    step_hidden_states,
                    step_attention_mask,
                    step_position_ids,
                    cache_keys,
                    cache_values,
                    True,
                    use_reentrant=False,
                )
            else:
                hidden_states_out, cache_keys, cache_values = self.draft_model.backbone(
                    input_embeds=inputs_embeds,
                    hidden_states=step_hidden_states,
                    attention_mask=step_attention_mask,
                    position_ids=step_position_ids,
                    cache_keys=cache_keys,
                    cache_values=cache_values,
                    use_cache=True,
                )

            # 输出仍有 T 个槽，每个槽是一条不同起点的预测链；不是只留下最后一个 token。
            # Flex 后端第二轮的 KV 长度为 2*T，槽 t 读首轮 0..t 和本轮 t；
            # KV 没有 detach，因此后续轮 loss 可经缓存回传到早先轮的同一组参数。
            hidden_states = hidden_states_out

            # 阶段四：loss 用本轮输出与偏移 idx 的教师目标比较；hidden 反馈 norm 在这之后，不能先改输出再重复 norm。
            local_sum_loss, local_correct, local_count, local_alpha_sum = self._calculate_loss(
                hidden_states=hidden_states,
                target=target,
                mask=step_mask,
                idx=idx,
                seq_length=step_seq_length,
                norm_weight=norm_weight,
                lm_head_weight=lm_head_weight,
                norm_eps=norm_eps,
                lm_head_up=lm_head_up,
            )

            # 此处反馈的是预测隐藏态，而不是重新从教师取该深度的 hidden。
            # 这使训练看到自己的多步特征误差；token 输入仍来自训练真值，尚未进行在线采样。
            hidden_states = self.draft_model.next_depth_hidden(hidden_states)

            if self.attention_backend == "usp":
                # A shard can have no local loss tokens while its Ulysses peers do.
                # Keep the zero-loss path connected to this layer's activations so
                # autograd still executes the same sequence-parallel collectives.
                local_sum_loss = local_sum_loss + hidden_states.sum() * 0.0

            # 贯穿样本｜本 rank 每轮求 96 行的均值。七个均值保留计算图，训练器再乘 0.8**idx 后求和反传。
            loss = local_sum_loss / local_count.clamp_min(1.0)
            metric_loss = loss.detach()
            metric_acc = (local_correct / local_count.clamp_min(1.0)).detach()
            metric_alpha = (local_alpha_sum / local_count.clamp_min(1.0)).detach()

            if self._usp_sp_group is not None:
                # 日志数据先 detach，再一起规约 loss_sum/correct/count/alpha，减少 collective 次数并不把统计链挂入反向。
                reduced_stats = torch.stack(
                    (
                        local_sum_loss.detach().clone().float(),
                        local_correct.detach().clone().float(),
                        local_count.detach().clone().float(),
                        local_alpha_sum.detach().clone().float(),
                    )
                )
                dist.all_reduce(reduced_stats, op=dist.ReduceOp.SUM, group=self._usp_sp_group)
                reduced_sum_loss, reduced_correct, reduced_count, reduced_alpha_sum = (
                    reduced_stats.unbind()
                )
                denom = reduced_count.clamp_min(1.0)
                # 反向只持有本 rank 的 loss 分子，除以全 SP count；指标才使用全组已规约的分子。
                # 不能把 reduced_sum_loss 这个 detach 统计量拿来 backward。
                # 例：两 shard 的 (sum,count)=(6,2),(3,1)，全局指标是 9/3=3；
                # 各自图上保留 6/3 与 3/3。不能平均局部均值，尤其 count 不相等时。
                loss = (local_sum_loss / denom).to(loss.dtype)
                metric_loss = (reduced_sum_loss / denom).detach()
                metric_acc = (reduced_correct / denom).to(device=loss.device, dtype=torch.float32)
                metric_alpha = (reduced_alpha_sum / denom).to(
                    device=loss.device, dtype=torch.float32
                )
                metric_count = reduced_count.to(device=loss.device, dtype=torch.float32)
            else:
                metric_count = local_count.detach().float().to(device=loss.device)

            # 返回可反传 plosses 与 detach 的日志列表；训练端随后按深度权重汇总，模型层不决定 optimizer 累积策略。
            plosses.append(loss)
            vlosses.append(metric_loss)
            acces.append(metric_acc)
            acc_counts.append(metric_count)
            alphas.append(metric_alpha)

            if not is_last:
                # 例如当前 token 行 [a,b,c,d]，左移成 [b,c,d,0]，同一隐藏态槽下一轮改为更远一步预测。
                # target 切片也前移 idx，mask 同步移动。本轮新增的右端槽会关掉，原有的监督随之左移。
                # 推理样本｜回看上篇槽 32。d=2 给 algorithms 后，训练比较整行分布，
                # 即使草稿首选 what(1128)，d=3 也从文本拿 2219。推理提出五个候选时还没有
                # 教师的纠正，第四个候选 you 是接在 what 后算的。一旦第三个被拒，you 即失去依据。
                # 训练保留的 128×多轮缓存用来并行模拟许多起点，服务端只延长当前请求已确认的前缀。
                input_ids = padding(input_ids, left=False)
                # 第 d 轮槽 t 读初始 mask[t+d]，越过初始 mask 右端才保证为零。
                # 训练器在进模型前已左移 token 和教师末层状态，却未同步左移 loss_mask。
                # 所以初始末槽是否有效取决于传入的 mask，这里的移位不会消除已有的尾部监督。
                # 贯穿样本｜d=6 最后两个入选槽为 116、117。前者取 h[123]，虽无后续文本仍有教师预测；
                # 后者取补齐的 h[124]=0。它沿用原 mask[123]=1，仍计入均值。
                mask = padding(mask, left=False)
        return plosses, vlosses, acces, acc_counts, alphas


# t2d 在这里是全词表布尔选择器；先只对有效行分块求全词表 argmax 与覆盖质量。
# 最终目标在 draft 子词表内 softmax 归一化，另保存 coverage=exp(logZ_subset-logZ_full)。
# 若教师最大概率 token 不在 draft 词表则 position_mask=0；右侧补 length 个零用于多深度切片。
# 由 Eagle3Trainer._forward 的裁剪分支构造，再交 _calculate_loss 或锚点 _gather_target；head 行次序与 draft.t2d 的布尔选择顺序一致。
@torch.no_grad()
def compute_target_p_padded(
    target_hidden_states: torch.Tensor,
    target_lm_head_weight: torch.Tensor,
    t2d: torch.Tensor,
    loss_mask: torch.Tensor,
    length: int,
    chunk_size: int = 4096,
) -> PrecomputedTarget:
    target_lm_head_weight = target_lm_head_weight.detach()
    # 若全词表有 5 行且 t2d=[F,T,F,T,F]，得到 head 的第 1、3 行；
    # 之后概率最后一维的下标 0/1 表示教师 token 1/3，并非教师 token 0/1。
    pruned_weight = target_lm_head_weight[t2d]

    bsz, seq_len, hidden_size = target_hidden_states.shape
    loss_mask_bool = loss_mask.bool()

    # 只为监督行计算全词表 argmax/coverage；未监督行的 position_mask 与 coverage 保持零。
    valid_flat_idx = loss_mask_bool.reshape(-1).nonzero(as_tuple=True)[0]
    valid_hs = target_hidden_states.reshape(-1, hidden_size)[valid_flat_idx]

    position_mask_flat = torch.zeros(
        bsz * seq_len,
        device=target_hidden_states.device,
        dtype=torch.float,
    )
    # Draft-vocab probability mass under the *true* full-vocab softmax at each
    # valid position (S = sum_{v in draft} p(v)); lets LK losses undo the
    # renormalization below and recover true, un-renormalized target
    # probabilities. See ``PrecomputedTarget.coverage_padded``.
    coverage_flat = torch.zeros(
        bsz * seq_len,
        device=target_hidden_states.device,
        dtype=torch.float,
    )
    # 完整词表临时 logits 按 chunk 物化，峰值约为 chunk_size*V，而不是 B*S*V。
    # 子词表权重在循环外已选一次，避免循环内 bool gather 的非零计数触发 GPU→CPU 同步。
    for i in range(0, valid_hs.shape[0], chunk_size):
        chunk_hs = valid_hs[i : i + chunk_size]
        chunk_full_logits = F.linear(chunk_hs, target_lm_head_weight)
        chunk_argmax = chunk_full_logits.argmax(-1)
        # t2d 是布尔 membership 表：用全词表 argmax 查它得到可训练性，不能把返回值当 draft token id。
        in_draft = t2d[chunk_argmax]
        position_mask_flat[valid_flat_idx[i : i + chunk_size]] = in_draft.float()

        # Reuse the already-materialized dense `pruned_weight` (boolean-indexed
        # once, above) instead of boolean-masking `chunk_full_logits` by `t2d`
        # here — masking a CUDA tensor by a bool index forces a device-to-host
        # sync to read back the True-count, and that would otherwise happen
        # once per chunk instead of once per call.
        chunk_pruned_logits = F.linear(chunk_hs, pruned_weight)
        # 例：全分布 [0.1,0.5,0.1,0.2,0.1]，保留 token 1/3 的质量是 0.7；
        # 下方单独 softmax 的结果为 [5/7,2/7]。LK 用它乘 0.7 才还原 [0.5,0.2]。
        full_logsumexp = torch.logsumexp(chunk_full_logits.float(), dim=-1)
        pruned_logsumexp = torch.logsumexp(chunk_pruned_logits.float(), dim=-1)
        # 用两个 log-normalizer 的差求子词表质量，避免对低概率词直接求和时损失精度。
        coverage_flat[valid_flat_idx[i : i + chunk_size]] = torch.exp(
            pruned_logsumexp - full_logsumexp
        )
    position_mask = position_mask_flat.reshape(bsz, seq_len)
    coverage_padded = F.pad(coverage_flat.reshape(bsz, seq_len), (0, length), value=0.0)

    # 最后一次构造较小的全序列子词表分布；这些 softmax 行总和为1，真实质量另存 coverage。
    target_logits_pruned = F.linear(target_hidden_states, pruned_weight)
    target_p = F.softmax(target_logits_pruned.float(), dim=-1)
    target_p_padded = F.pad(target_p, (0, 0, 0, length), value=0.0)

    return PrecomputedTarget(target_p_padded, position_mask, coverage_padded)


# 保留 [B,T+length,H] 教师隐藏态和 detach 后的输出权重，不提前分配 [B,T,V]。
# 这里只 detach 权重，调用方仍须保证教师隐藏态来自冻结/no_grad 的生成过程。
# 由 Eagle3Trainer._forward 的全词表分支调用；返回容器交给 fused loss，补零只提供安全切片，真实监督范围仍由 mask 决定。
def compute_lazy_target_padded(
    target_hidden_states: torch.Tensor,
    target_lm_head_weight: torch.Tensor,
    length: int,
) -> LazyTarget:
    # 贯穿样本｜已左移的 [1,128,4096] 再补 7 行成 [1,135,4096]，供七个窗口切片。
    # 此前原 h[124] 就已是零，追加的 7 行与上述末槽监督是两件事。
    return LazyTarget(
        hidden_states_padded=F.pad(target_hidden_states, (0, 0, 0, length), value=0.0),
        lm_head_weight=target_lm_head_weight.detach(),
    )
