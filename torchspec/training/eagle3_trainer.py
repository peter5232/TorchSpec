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

# Eagle 训练适配层：把 teacher 特征变成多步训练目标，连接 draft、FSDP 和公共训练循环。
# 这里的展开深度是训练监督位置；simulated_acc_len 是统计近似，不执行线上接受/拒绝采样。

from argparse import Namespace
from typing import List, Optional, Tuple

import torch
import torch.distributed as dist

from torchspec import AutoDraftModelConfig, AutoEagle3DraftModel, Eagle3Model
from torchspec.models.anchored_eagle3 import AnchoredEagle3Model
from torchspec.models.draft.eagle4_moe import Eagle4Router
from torchspec.models.eagle3 import compute_lazy_target_padded, compute_target_p_padded
from torchspec.training import checkpoint
from torchspec.training.fsdp import apply_fsdp2, fsdp2_load_full_state_dict
from torchspec.training.optimizer import BF16Optimizer
from torchspec.training.trainer import DeferredTrainMetrics, Trainer
from torchspec.utils.distributed import get_gloo_group
from torchspec.utils.logging import logger
from torchspec.utils.tensor import padding
from torchspec.utils.train_dump import dump_eagle3_batch


# 返回长度为 n 的深度权重；显式列表必须精确匹配，否则默认第 i 步为 0.8**i。
# 构造时固定训练权重，_aggregate_eval_metrics 按输出深度再取评估权重；这里只核对长度，不要求权重为正或总和非零。
def _position_decay_weights(n: int, weights: Optional[list[float]] = None) -> list[float]:
    """Per-position TTT loss weights.

    If ``weights`` is supplied, it is used as-is (after coercion to ``list[float]``).
    Otherwise defaults to ``[0.8**i for i in range(n)]``.
    """
    if weights is not None:
        if len(weights) != n:
            raise ValueError(f"ploss_weights length {len(weights)} does not match ttt_length {n}")
        return [float(w) for w in weights]
    return [0.8**i for i in range(n)]


class Eagle3Trainer(Trainer):
    """Eagle3-specific trainer.

    Extends ``Trainer`` with Eagle3 model initialisation, forward/backward,
    and metric aggregation.
    """

    # 在公共训练状态上缓存各深度损失权重及其总和，并预留双缓冲 CPU 指标存储。
    # TrainerActor 在非 DFlash 配置下选择本类；_metric_buffers 初始为空，到首次 CUDA 指标汇总才分配 pinned 存储。
    def __init__(self, args: Namespace):
        super().__init__(args)
        self.target_lm_head: Optional[torch.nn.Module] = None
        self._ploss_weights = tuple(
            _position_decay_weights(args.ttt_length, getattr(args, "ploss_weights", None))
        )
        self._ploss_weight_sum = sum(self._ploss_weights)
        self._metric_buffers: list[torch.Tensor] = []

    # rank 0 加载初始 draft/teacher embedding，其他 rank 用 meta 构造；冻结 embedding 后统一广播。
    # 将训练 wrapper 按 grad_sync_mesh 包装，建立 FP32 master 优化器并恢复检查点，最后载入冻结 teacher head。
    # warm start 的全词表 head 可先用 teacher 补齐旧裁剪词表缺失行；embedding 最后加载以保证 teacher 权重优先。
    # TrainerActor.init 在所有 rank 建好进程组后调用；返回 0 表示初始化完成，恢复步数存于 global_step。
    def init_model(
        self,
        draft_model_config: AutoDraftModelConfig,
        target_model_path: str,
        mooncake_config=None,
    ) -> int:
        if mooncake_config is not None:
            from torchspec.transfer.mooncake.utils import (
                check_mooncake_master_available,
            )

            check_mooncake_master_available(
                mooncake_config.master_server_address, mooncake_config.metadata_server
            )

        init_context = self._get_init_weight_context_manager()

        # 初始化分两层：先建 draft 网络，再建负责展开和 loss 的 Eagle3Model。
        # 非主 rank 的 meta 参数只有 shape/dtype；不能在真实权重广播前进行有效前向或导出。
        with init_context():
            draft_model = AutoEagle3DraftModel.from_config(
                draft_model_config,
                attention_backend=self.args.attention_backend,
                torch_dtype=torch.bfloat16,
            )

        initial_draft_model_path = getattr(self.args, "initial_draft_model_path", None)
        freeze_lm_head = getattr(self.args, "freeze_lm_head", False)
        # A fresh frozen head is seeded from the target, and so is a full-vocab dense head before
        # a warm start, so the rows a pruned EAGLE3 checkpoint lacks start from the target; the
        # checkpoint then overwrites what it has. The resume path is resolved rather than merely
        # present: load() skips a load_path that resolves to nothing.
        # 判定的是实际可解析的续训目录；仅填写了不存在的 load_path 不应阻止 teacher 初始化。
        seed_lm_head_from_target = not checkpoint.resolve_resume_model_dir(self.args) and (
            (freeze_lm_head and not initial_draft_model_path)
            or bool(initial_draft_model_path)
            and not hasattr(draft_model, "t2d")
            and not draft_model.is_lm_head_factorized
        )
        if dist.get_rank() == 0:
            if seed_lm_head_from_target:
                draft_model.load_lm_head(
                    target_model_path,
                    lm_head_key=getattr(self.args, "lm_head_key", "lm_head.weight"),
                )
                logger.info(f"[Rank 0] Seeded draft lm_head from {target_model_path}")

            if initial_draft_model_path:
                loaded_from = checkpoint.load_initial_draft_weights(
                    draft_model, initial_draft_model_path
                )
                logger.info(f"[Rank 0] Loaded initial draft weights from {loaded_from}")

            # Must stay after the initial checkpoint, so the target's embedding wins.
            draft_model.load_embedding(
                target_model_path,
                embedding_key=getattr(self.args, "embedding_key", "model.embed_tokens"),
            )

        # teacher embedding 是输入语义空间的固定坐标；把它冻结后不占优化器 master/moment。
        # 可选冻结 lm_head 与冻结 embedding 是两个不同决策；前者会改变 checkpoint 中可训练参数集合。
        draft_model.freeze_embedding()
        frozen_parts = ["embedding"]
        if freeze_lm_head:
            draft_model.freeze_lm_head()
            frozen_parts.append("lm_head")

        dist.barrier(group=get_gloo_group())

        frozen_count = sum(p.numel() for p in draft_model.parameters() if not p.requires_grad)
        trainable_count = sum(p.numel() for p in draft_model.parameters() if p.requires_grad)
        logger.info(
            f"[Rank {self.dp_rank}] Draft model: {trainable_count:,} trainable, "
            f"{frozen_count:,} frozen ({', '.join(frozen_parts)}) parameters"
        )

        num_anchors = getattr(self.args, "eagle3_num_anchors", 0)
        anchor_max_gap = getattr(self.args, "eagle3_anchor_max_gap", None)
        model_kwargs = dict(
            draft_model=draft_model,
            length=self.args.ttt_length,
            attention_backend=self.args.attention_backend,
            gradient_checkpointing=getattr(self.args, "gradient_checkpointing", True),
            loss_type=getattr(self.args, "loss_type", "forward_kl"),
            lk_eta=getattr(self.args, "lk_eta", 3.0),
        )
        # 训练展开可选 anchor 采样 wrapper，但仍把同一个 draft_model 放进统一的训练接口。
        # anchor 控制选哪些位置展开，并不是在线生成时创建多少条独立请求。
        if num_anchors:
            eagle3_model = AnchoredEagle3Model(
                num_anchors=num_anchors, anchor_max_gap=anchor_max_gap, **model_kwargs
            )
            logger.info(
                f"[Rank {self.dp_rank}] Anchored Eagle3: {num_anchors} anchors per sample "
                f"(max gap {anchor_max_gap})"
            )
        else:
            eagle3_model = Eagle3Model(**model_kwargs)

        # 先记录 rank 0 构造的完整状态，再对模型应用分布式包装。
        # 随后 set_model_state_dict 负责把完整值放进包装后的布局；顺序反过来可能拿到分片而非原始完整权重。
        full_state = eagle3_model.state_dict() if dist.get_rank() == 0 else {}

        midlayer_modules = [
            m
            for name, m in eagle3_model.named_modules()
            if isinstance(m, torch.nn.Linear) and "midlayer" in name
        ]
        eagle3_model = apply_fsdp2(
            eagle3_model,
            mesh=self.grad_sync_mesh,
            cpu_offload=self.fsdp_cpu_offload,
            args=self.args,
            modules_to_shard=midlayer_modules,
        )

        eagle3_model = fsdp2_load_full_state_dict(
            eagle3_model,
            full_state,
            self.grad_sync_mesh,
            cpu_offload=True if self.fsdp_cpu_offload else None,
        )

        self.model = eagle3_model
        self.eagle3 = self.model.module if hasattr(self.model, "module") else self.model
        self.draft_model = self.eagle3.draft_model
        self.t2d = self.draft_model.t2d if self.eagle3.vocab_pruning else None

        decay_style = getattr(self.args, "lr_decay_style", "cosine")
        wsd_decay_steps = None
        wsd_decay_style = None
        if decay_style == "WSD":
            wsd_ratio = getattr(self.args, "lr_wsd_decay_ratio", 0.2)
            wsd_decay_steps = int(wsd_ratio * self.args.lr_total_steps)
            wsd_decay_style = getattr(self.args, "lr_wsd_decay_style", "cosine")
        # optimizer 必须在分布式模型布局确定之后创建，master/grad buffer 才与实际参数布局一致。
        # 调度器以 optimizer step 为单位；TTT 深度更多并不会自动多推进几次学习率。
        self.optimizer = BF16Optimizer(
            self.draft_model,
            lr=self.args.learning_rate,
            weight_decay=getattr(self.args, "weight_decay", 0.0),
            max_grad_norm=self.args.max_grad_norm,
            warmup_ratio=getattr(self.args, "warmup_ratio", 0.1),
            total_steps=self.args.lr_total_steps,
            decay_style=decay_style,
            min_lr=getattr(self.args, "min_lr", 0.0),
            wsd_decay_steps=wsd_decay_steps,
            wsd_decay_style=wsd_decay_style,
        )
        self.lr_scheduler = self.optimizer.lr_scheduler

        checkpoint_payload = checkpoint.load(self)
        # load 读模型与优化器，finalize_load 才处理 RNG、global_step 和 continual-training master。
        # 两步共同完成恢复；只执行 load 并不等价于整个训练状态已经准备好。
        checkpoint.finalize_load(self, checkpoint_payload)

        self._last_hs_prenorm = getattr(self.args, "last_hidden_states_prenorm", False)

        if getattr(self.args, "compute_logits_in_trainer", True):
            self._init_target_lm_head(target_model_path)

        if self.target_lm_head is None:
            raise ValueError(
                "target_lm_head is required but was None. "
                "Set compute_logits_in_trainer=True or provide a TargetLMHead."
            )
        self.target_lm_head_weight = self.target_lm_head.lm_head.weight
        self.verifier_norm = self.target_lm_head.norm

        # 可选注意力内核预热在正式 profiler 启动之前执行。
        # 这把首次编译/特化成本与稳态训练分开；它不是又执行一次带梯度的训练样本。
        if getattr(self.args, "attention_backend", None) == "fa4":
            from torchspec.models.draft.llama3_eagle import (
                _has_cute_dsl,
                warmup_flash_attention_masked,
            )

            if _has_cute_dsl:
                cfg = self.draft_model.config
                head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)
                warmup_flash_attention_masked(
                    q_len=self.args.max_seq_length,
                    num_heads=cfg.num_attention_heads,
                    num_kv_heads=cfg.num_key_value_heads,
                    head_dim=head_dim,
                    dtype=torch.bfloat16,
                    device=torch.cuda.current_device(),
                )

        self.prof.on_init_end()

        logger.info(f"[Rank {self.dp_rank}] Eagle3 model initialized with FSDP2")

        return 0

    # ------------------------------------------------------------------
    # Eagle3-specific helpers
    # ------------------------------------------------------------------

    # 从 teacher 同步加载冻结 lm_head；只有输入最后层特征为 pre-norm 时才额外加载 norm。
    # 由 init_model 调用后再读取 weight/norm 引用供 _forward 使用；各 rank 必须共同参与同步加载。
    def _init_target_lm_head(self, target_model_path: str) -> None:
        """Initialize TargetLMHead for computing logits from last_hidden_states.

        Only rank 0 loads the weights, then broadcasts to other ranks.
        The lm_head is kept frozen and not wrapped with FSDP.
        """
        from torchspec.models.target.target_utils import load_synced_target_lm_head

        self.target_lm_head = load_synced_target_lm_head(
            target_model_path,
            load_norm=self._last_hs_prenorm,
            lm_head_key=getattr(self.args, "lm_head_key", "lm_head.weight"),
            norm_key=getattr(self.args, "norm_key", "model.norm.weight"),
            trust_remote_code=getattr(self.args, "trust_remote_code", True),
        )

    # ------------------------------------------------------------------
    # Forward / backward
    # ------------------------------------------------------------------

    # 把 [B,S] token 和 [B,S,H] teacher 末层特征向左移一位并尾部补零，与下一 token 监督对齐。
    # pre-norm 特征先经冻结 norm；裁剪词表路径计算压缩概率，全词表路径传递惰性目标避免常驻 [B,S,V]。
    # 辅助层特征不做同样的左移；位置、attention mask、loss mask 一起传给训练 wrapper。
    # _train_step 与 eval_forward 共用输入对齐及监督构造；梯度开关由调用方决定，本方法本身未包整段 no_grad。
    def _forward(
        self, batch: dict
    ) -> Tuple[
        List[torch.Tensor],
        List[torch.Tensor],
        List[torch.Tensor],
        List[torch.Tensor],
        List[torch.Tensor],
    ]:
        # 先在纸上把原序列写成 A B C D，记 h_B 为教师看完 A B 后的末层输出。
        # 因果语言模型用 head(h_B) 预测 C。训练第 0 行要模拟“已经知道 B，再猜 C”，
        # 所以同时取原第 1 行的 B 和 h_B，草稿的上下文起点仍是原第 0 行 A 的辅助特征。
        # 这两个 padding 都从同一份原始 batch 取值，移位一次。若把辅助特征也左移，
        # 草稿提前拿到的就会是读过 B 的教师特征，和从 A 开始自行推进的推理过程错位。
        # 贯穿样本｜固定看 local_000000 的槽 32。进来时三个字段都指向 Great，
        # 出去时辅助特征仍来自 Great，ids[0,32]=3405 是下一词 question，目标取 h[33]。
        # 教师读完 question 才预测 about，因此用 head(h[32]) 会把已给出的 question 再教一遍。
        # [1,128] 和 [1,128,4096] 都只换内容不换形状，单看 shape 无法发现这种错位。
        # 另看槽 123，原 mask 仍开着，但已移入第 124 行的零。后续的 LazyTarget 会保留这行。
        # 特征回流｜若 local_000000 真的写全 135 行，单样本补到 256 行后，self.model
        # 收到的辅助特征 [1,256,12288] 保持原位。看第 0 轮槽 131，取 Great 的 f131，
        # 配左移来的 question（3405）和 h132，教师用 h132 预测 about（911）。
        # 若 "127,8" 的八个标志保留，槽 134 也开着，但左移取到的是补零的第 135 行，
        # 最后生成的 2219 没有输入特征。八个标志里只有前七个有真实的下一行。
        input_ids = padding(batch["input_ids"], left=False).cuda()
        target_hidden_states = padding(batch["last_hidden_states"], left=False).cuda()

        # 推理后端截取的 h 可能位于 final norm 之前。以单位权重 RMSNorm、忽略 eps 为例，
        # [3,4] 会除以 sqrt(12.5)。即使 head 取单位矩阵、最大项仍是第二项，softmax 的
        # 概率也已改变。蒸馏要匹配整行分布，必须按捕获点决定是否补这一次归一化。
        if self.verifier_norm is not None:
            with torch.no_grad():
                target_hidden_states = self.verifier_norm(target_hidden_states)

        # loss_mask 保留原位置布局，具体各展开深度的可监督位置由 Eagle wrapper 处理。
        # 这里仅移除兼容输入的末尾单例维，不能像 input_ids 一样无条件再左移一次。
        # 接上例，若原 mask=[0,1,1,0]，第 0 行即使有 h_B 也不计入该轮损失。
        # 反过来，若原末槽为 1，左移后该槽的教师向量已补零，不能靠 padding 自动把监督关掉。
        # 检查数据对齐时先对照三列原始行号，再看模型是否用词表覆盖条件进一步筛掉位置。
        loss_mask = batch["loss_mask"]
        if loss_mask.dim() == 3:
            loss_mask = loss_mask.squeeze(-1)
        loss_mask = loss_mask.cuda()

        # t2d 标识目标词表中保留的 token；裁剪后的监督概率与 draft head 的输出维必须一致。
        # 看显存时追踪最后一维。设 H=4096、完整词表 V=128000，每个位置的完整 logits
        # 元素数是 hidden 的 31.25 倍。全词表路径把投影推迟到 loss 选出有效行之后。
        # 裁剪路径还要判断教师最优词能否被草稿表示，因此先分块看全词表，再保留窄分布。
        # 两路都沿时间轴留尾部空间，供后续深度取窗口，词表轴并不随深度增长。
        if self.t2d is not None:
            target = compute_target_p_padded(
                target_hidden_states=target_hidden_states,
                target_lm_head_weight=self.target_lm_head_weight,
                t2d=self.t2d,
                loss_mask=loss_mask,
                length=self.eagle3.length,
            )
        else:
            target = compute_lazy_target_padded(
                target_hidden_states,
                self.target_lm_head_weight,
                self.eagle3.length,
            )
        # 显式释放本地引用，避免不再需要的中间量延长驻留。
        # 但惰性目标若仍引用其底层 tensor，实际存储仍会存活到目标计算完成；del 不是强制释放 CUDA 内存。
        del target_hidden_states

        # 模型输入同时包括 student 的辅助特征和 teacher 监督目标，两条用途不同。
        # 返回 plosses 用于 backward，vlosses 用于日志；统计 count 必须保留，才能跨不同 mask 密度正确池化。
        plosses, vlosses, acces, acc_counts, alphas = self.model(
            input_ids=input_ids,
            attention_mask=batch["attention_mask"].cuda(),
            target=target,
            loss_mask=loss_mask,
            hidden_states=batch["hidden_states"].cuda(),
            position_ids=batch.get("position_ids").cuda()
            if batch.get("position_ids") is not None
            else None,
        )
        return plosses, vlosses, acces, acc_counts, alphas

    # 将各展开深度 loss 乘权重后求和，再除 microbatch 累积次数并 backward。
    # 注意这里不除权重总和；日志 avg_loss 除权重和，因而日志尺度与实际反向标量不同。
    # _train_step 传入模型各深度训练 loss；返回缩放后的图上标量，调用方 detach 后仅用于 dump/统计。
    def _backward(self, plosses: List[torch.Tensor], accumulation_steps: int = 1) -> torch.Tensor:
        # K=2、两深度 loss=[2,3]、权重=[1,.8]：这次 backward 的标量为 2.2。
        # 展示加权均值则是 4.4/1.8，不能以日志标量是否等于 2.2 判断累积缩放对错。
        ploss = (
            sum(self._ploss_weights[i] * plosses[i] for i in range(len(plosses)))
            / accumulation_steps
        )
        # 贯穿样本｜K=1 时七轮权重和 3.951424。若每轮均值都是 ln 2，反传标量约 2.739，
        # 展示的加权均值仍是 ln 2。以槽 32 第 1 轮的两词例为例，第一项 logit 从该行收到
        # -0.25×0.8/96≈-0.002083。沿投影回传还要乘权重矩阵，再叠加后续轮经隐藏态传回的梯度。
        # DDP 平均的是共享参数的梯度，不会拿另一个样本的槽 32 来平均这里的 logit。
        ploss.backward()
        return ploss

    # ------------------------------------------------------------------
    # Eval (no-grad forward on CPU-cached data)
    # ------------------------------------------------------------------

    # no_grad 前向返回逐深度 loss、accuracy、有效计数和 alpha 的 detached 向量，不更新优化器。
    # eval_from_cache 逐 chunk 调用；列表堆成长度为 TTT 深度的一维统计向量，保留计数用于 token 加权。
    def eval_forward(self, batch: dict) -> dict:
        """Single forward pass without backward — returns per-position metrics."""
        # no_grad 只关闭 autograd，不能替代 eval()；直接调用本入口时模式仍由调用者负责。
        with torch.no_grad():
            _plosses, vlosses, acces, acc_counts, alphas = self._forward(batch)
        return {
            "vlosses": torch.stack(vlosses).detach(),
            "acces": torch.stack(acces).detach(),
            "acc_counts": torch.stack(acc_counts).detach(),
            "alphas": torch.stack(alphas).detach(),
        }

    # 把 CPU 缓存按评估 batch 大小重新 collate，转 GPU 后收集指标；结束后恢复 train 模式。
    # TrainerActor 经 RayTrainGroup.run_eval 调用；恢复 train() 不在 finally 中，前向异常时模型可能仍处于 eval 模式。
    def eval_from_cache(self) -> dict:
        """Run forward-only eval over all CPU-cached eval samples.

        Samples are stored individually (no padding). We re-collate them into
        batches of ``eval_micro_batch_size`` (or ``micro_batch_size``) so the
        eval forward batch size is independent of cache generation throughput.
        """
        if not getattr(self, "_eval_cache", None):
            return {}

        eval_mbs = getattr(self.args, "eval_micro_batch_size", None) or self.args.micro_batch_size

        self.model.eval()
        all_metrics: list[dict] = []
        for i in range(0, len(self._eval_cache), eval_mbs):
            chunk = self._eval_cache[i : i + eval_mbs]
            batch = self._eval_collator(chunk)
            gpu_batch = {
                k: v.cuda() if isinstance(v, torch.Tensor) else v for k, v in batch.items()
            }
            all_metrics.append(self.eval_forward(gpu_batch))

        # Switch back to training mode
        self.model.train()

        return self._aggregate_eval_metrics(all_metrics)

    # accuracy 和 alpha 先乘有效 token 数、跨 chunk/rank 累加，再统一相除。
    # 例如 1 个 token 全对与 9 个 token 全错应得 0.1，不能把两个 batch accuracy 平均成 0.5。
    # vloss 则保持 chunk 均值再跨 rank AVG；连续准确率乘积之和只用于估计接受长度。
    # eval_from_cache 的末尾调用；本地无缓存直接返回，因此分布式调用前必须保证所有 rank 均有可评估数据。
    def _aggregate_eval_metrics(self, all_step_metrics: list[dict]) -> dict:
        if not all_step_metrics:
            return {}

        # 设两次 eval_forward 各产出三个深度的标量。stack 得 [2,3]，第 0 轴是批次，
        # 第 1 轴是往未来推了几步。沿 dim=0 聚合后仍可比较第 1 步和第 3 步的退化。
        # 这里不会把同一个请求生成的三个 token 当成三次独立的模型调用计时。
        avg_vlosses = torch.stack([m["vlosses"] for m in all_step_metrics]).mean(dim=0)
        # Weight by acc_counts (valid-token count per eval-cache chunk) rather than
        # averaging per-chunk accuracies directly — chunks can have very different
        # numbers of loss positions, so a naive mean-of-means over- or under-weights
        # small chunks relative to a true token-weighted mean.
        acc_counts = torch.stack([m["acc_counts"] for m in all_step_metrics]).sum(dim=0)
        acc_correct = torch.stack([m["acces"] * m["acc_counts"] for m in all_step_metrics]).sum(
            dim=0
        )
        alpha_weighted = torch.stack([m["alphas"] * m["acc_counts"] for m in all_step_metrics]).sum(
            dim=0
        )

        # 所有 rank 都参与归约，不能只让 rank 0 执行此函数。
        # 损失按当前实现先求本地 chunk 均值，再 AVG；准确率/alpha 是总分子/总有效数。
        # 两种统计口径并不相同，特别是最后一个评估 batch 较小时。
        dist.all_reduce(avg_vlosses, op=dist.ReduceOp.AVG)
        dist.all_reduce(acc_counts, op=dist.ReduceOp.SUM)
        dist.all_reduce(acc_correct, op=dist.ReduceOp.SUM)
        dist.all_reduce(alpha_weighted, op=dist.ReduceOp.SUM)

        denom = acc_counts.clamp_min(1.0)
        avg_acces = acc_correct / denom
        avg_alphas = alpha_weighted / denom

        avg_acc_scalar = avg_acces.mean().item()
        avg_alpha_scalar = avg_alphas.mean().item()

        # 此指标假设用各深度 accuracy 的乘积近似连续正确的概率。
        # 例如 a=[0.8,0.5,0.25]，结果为 0.8+0.4+0.1=1.3；
        # 真实接受率还受路径相关性、采样分布等影响，不能把 1.3 当成现场解码测量。
        cumulative = 1.0
        simulated_acc_len = 0.0
        for i in range(avg_acces.shape[0]):
            cumulative *= avg_acces[i].item()
            simulated_acc_len += cumulative

        ploss_weights = torch.tensor(
            _position_decay_weights(
                avg_vlosses.shape[0], getattr(self.args, "ploss_weights", None)
            ),
            device=avg_vlosses.device,
        )
        weighted_avg_loss = (avg_vlosses * ploss_weights).sum().item() / ploss_weights.sum().item()

        metrics: dict = {
            "eval/avg_loss": weighted_avg_loss,
            "eval/avg_acc": avg_acc_scalar,
            "eval/avg_alpha": avg_alpha_scalar,
            "eval/simulated_acc_len": simulated_acc_len,
        }
        for i in range(avg_vlosses.shape[0]):
            metrics[f"eval/ploss_{i}"] = avg_vlosses[i].item()
            metrics[f"eval/acc_{i}"] = avg_acces[i].item()
            metrics[f"eval/alpha_{i}"] = avg_alphas[i].item()

        if dist.get_rank() == 0:
            logger.info(
                f"eval: loss={weighted_avg_loss:.4f}, acc={avg_acc_scalar:.4f}, "
                f"sim_acc_len={simulated_acc_len:.2f}"
            )

        return metrics

    # ------------------------------------------------------------------
    # Subclass contract implementations
    # ------------------------------------------------------------------

    # 调用前向和按累积次数缩放的反向；返回 detached 指标避免汇总列表持有整张计算图。
    # Trainer._train_core_from_queue 管理窗口边界；这里的 step/batch_idx/num_batches 不决定更新次数，
    # accumulation_steps 才传入损失缩放，其余定位信息由公共循环和 dump 路径使用。
    def _train_step(
        self,
        batch: dict,
        accumulation_steps: int,
        step: int,
        batch_idx: int,
        num_batches: int,
    ) -> dict:
        plosses, vlosses, acces, acc_counts, alphas = self._forward(batch)
        # 一个微批只有一次 backward。各深度会复用同一套草稿参数，后续深度还可能依赖前轮状态。
        # 先把图上的各项加权合成标量，再把日志副本 detach。若提前把 plosses 转为 Python 数，
        # 反向图就断了。下方 stack 供跨批聚合，raw 列表保留调试文件逐项读取的接口。
        total_loss = self._backward(plosses, accumulation_steps=accumulation_steps)

        return {
            "plosses": torch.stack(plosses).detach(),
            "vlosses": torch.stack(vlosses).detach(),
            "acces": torch.stack(acces).detach(),
            "acc_counts": torch.stack(acc_counts).detach(),
            "alphas": torch.stack(alphas).detach(),
            "plosses_raw": [p.detach() for p in plosses],
            "acces_raw": [a.detach() for a in acces],
            "total_loss": total_loss.detach(),
        }

    # 把 Eagle 每深度 loss/accuracy 与公共循环抓取的梯度、权重写入统一 debug dump。
    # Trainer._maybe_dump 已提取 CPU 梯度/权重，再调用此 hook；plosses_raw/acces_raw 来自本次 _train_step。
    def _save_dump_data(
        self,
        *,
        batch: dict,
        step_metrics: dict,
        gradients: dict,
        model_weights: dict,
        step: int,
        batch_idx: int,
    ) -> None:
        dump_eagle3_batch(
            self.args,
            step=step,
            batch_idx=batch_idx,
            batch=batch,
            plosses=step_metrics.get("plosses_raw"),
            acces=step_metrics.get("acces_raw"),
            gradients=gradients,
            total_loss=step_metrics.get("total_loss"),
            model_weights=model_weights,
        )

    # 每优化器步更新 MoE router bias；对准确率/alpha 累加分子分母，对 vloss 取均值。
    # 把所有指标打包成一个 float32 张量，用两个 pinned CPU buffer 轮换非阻塞复制，交给下一步兑现。
    # 公共循环在 optimizer.step 后进入；router.update_bias 是优化器外的状态更新，指标归约不只是纯读取。
    def _aggregate_metrics(
        self, all_step_metrics: list[dict], step: int, *, grad_norm: torch.Tensor = None
    ) -> dict | DeferredTrainMetrics:
        if not all_step_metrics:
            return {}

        # Runs once per optimizer step, on every rank.
        for router in (m for m in self.draft_model.modules() if isinstance(m, Eagle4Router)):
            imbalance = router.update_bias()
            if step % 50 == 0:
                logger.info(f"step {step}: MoE max/mean expert load {imbalance:.2f}")

        avg_vlosses = torch.stack([m["vlosses"] for m in all_step_metrics]).mean(dim=0)
        # Weight by acc_counts instead of averaging per-accumulation-step accuracies
        # directly: microbatches can carry very different numbers of loss positions,
        # so a mean-of-means over/under-weights small microbatches relative to a true
        # token-weighted mean across both gradient-accumulation steps and DP ranks.
        # 例如同一深度两批 accuracy=[.5,1]、count=[10,2]：correct=5+2=7，count=12，
        # 该深度 accuracy=7/12，而非 .75；alpha 同理先乘 count 恢复加权总量。
        acc_counts_sum = torch.stack([m["acc_counts"] for m in all_step_metrics]).sum(dim=0)
        acc_correct_sum = torch.stack([m["acces"] * m["acc_counts"] for m in all_step_metrics]).sum(
            dim=0
        )
        alpha_weighted_sum = torch.stack(
            [m["alphas"] * m["acc_counts"] for m in all_step_metrics]
        ).sum(dim=0)

        num_depths = avg_vlosses.shape[0]
        # 把三个长度为 depth 的向量拼成一次归约，减少小标量 collective 的次数。
        # 打包顺序也是 _build_train_metrics 的解包协议；修改两端任一端都要保持一致。
        weighted_counts = torch.cat((acc_correct_sum, acc_counts_sum, alpha_weighted_sum))
        dist.all_reduce(avg_vlosses, op=dist.ReduceOp.AVG)
        dist.all_reduce(weighted_counts, op=dist.ReduceOp.SUM)

        grad_norm_value = (
            grad_norm.to(device=avg_vlosses.device, dtype=avg_vlosses.dtype)
            if grad_norm is not None
            else avg_vlosses.new_zeros(())
        )
        packed_metrics = (
            torch.cat(
                (
                    avg_vlosses,
                    weighted_counts,
                    grad_norm_value.reshape(1),
                )
            )
            .detach()
            .float()
        )
        metric_step = self.global_step
        # optimizer.step 内已 scheduler.step；日志快照是为下次更新准备的 lr，非刚执行 AdamW 的 lr。
        learning_rate = self.optimizer.get_learning_rate()

        # 闭包固定本次 global_step、学习率和深度数，延迟读取时仍生成本步而非下步的指标。
        # CPU 指标直接调用此闭包，CUDA 路径把它交给 DeferredTrainMetrics.finalize 延后一轮调用。
        def finalize_values(metric_values: list[float]) -> dict:
            return self._build_train_metrics(
                metric_values,
                num_depths=num_depths,
                metric_step=metric_step,
                learning_rate=learning_rate,
            )

        if packed_metrics.device.type != "cuda":
            return finalize_values(packed_metrics.tolist())

        # 每个 CPU buffer 大小为 4*depth+1：loss、correct、count、alpha_sum 和范数。
        # 首次分配后反复使用，假定本次训练的深度固定；pin_memory 是非阻塞 D2H 的关键前提。
        if not self._metric_buffers:
            self._metric_buffers = [
                torch.empty(
                    packed_metrics.numel(),
                    dtype=torch.float32,
                    device="cpu",
                    pin_memory=True,
                )
                for _ in range(2)
            ]
        # 两个 buffer 对应交替步号：本步复制不覆盖仍待兑现的上一步 CPU 数值。
        # 如步 1/2 分别写 buffer 1/0，提交步 2 后才读取步 1；到步 3 复用 buffer 1 时，
        # 步 1 已兑现。安全性依赖基类逐步提交/兑现的节奏，不支持任意堆积多个未读指标。
        cpu_values = self._metric_buffers[metric_step % len(self._metric_buffers)]
        cpu_values.copy_(packed_metrics, non_blocking=True)
        ready_event = torch.cuda.Event()
        # 事件记录在 copy_ 之后，所以等待事件意味着 CPU 数组可读取。
        # DeferredTrainMetrics 同时持有 packed_metrics 的强引用，防止源存储在异步复制完成前被回收复用。
        ready_event.record()
        return DeferredTrainMetrics(
            cpu_values=cpu_values,
            source_values=packed_metrics,
            ready_event=ready_event,
            metric_step=metric_step,
            finalize_values=finalize_values,
        )

    # 解包 [loss, correct, count, alpha_sum, grad_norm]，用 max(count,1) 避免空监督除零。
    # 连续接受长度近似为 a0+a0*a1+…；如准确率 [0.8,0.5] 得 1.2，并非实测解码吞吐。
    # 只由 finalize_values 解包已搬到主机的统计；输入布局必须是 4*num_depths+1，函数不额外验证长度。
    def _build_train_metrics(
        self,
        metric_values: list[float],
        *,
        num_depths: int,
        metric_step: int,
        learning_rate: float,
    ) -> dict:
        # 用两个深度手工解包 [2,3, 6,1, 8,2, 5,0.8, 0.4]。前两项来自 avg_vlosses，
        # 后面三对依次是正确数、有效数、alpha 加权和，最后是梯度范数。得到 acc=[.75,.5]，
        # alpha=[.625,.4]。拼包按指标分段，若 reshape 为每深度一行直接读，会把相邻深度混在一起。
        ploss_values = metric_values[:num_depths]
        acc_correct_values = metric_values[num_depths : 2 * num_depths]
        acc_counts_values = metric_values[2 * num_depths : 3 * num_depths]
        alpha_weighted_values = metric_values[3 * num_depths : 4 * num_depths]
        grad_norm_scalar = metric_values[-1]

        acc_values = [
            correct / max(count, 1.0)
            for correct, count in zip(acc_correct_values, acc_counts_values)
        ]
        alpha_values = [
            alpha / max(count, 1.0)
            for alpha, count in zip(alpha_weighted_values, acc_counts_values)
        ]

        # 现在已经是 Python float 列表，求均值/构造字典不会再触发每个 CUDA 标量一次同步。
        # 此处 loss 除权重和用于稳定展示尺度，但 _backward 的加权和未除权重和。
        weighted_avg_loss_value = (
            sum(loss * weight for loss, weight in zip(ploss_values, self._ploss_weights))
            / self._ploss_weight_sum
        )
        # 两层计数不要合并：每个深度内部按 token 数池化，跨深度却是等权平均。
        # 例如 correct=[90,1]、count=[100,2]，avg_acc=(.9+.5)/2=.7，而非 91/102。
        # 若某深度完全无监督，其 accuracy=0，仍占据这个深度均值的一个位置。
        avg_acc_scalar = sum(acc_values) / num_depths
        avg_alpha_scalar = sum(alpha_values) / num_depths
        cumulative = 1.0
        simulated_acc_len_value = 0.0
        for acc in acc_values:
            cumulative *= acc
            simulated_acc_len_value += cumulative

        # metric_step 和 learning_rate 来自创建延迟对象时的快照。
        # 若此时重新读取 optimizer 当前 lr/global_step，日志会被错误地标到已经开始的下一步。
        metrics = {
            "train/avg_loss": weighted_avg_loss_value,
            "train/avg_acc": avg_acc_scalar,
            "train/avg_alpha": avg_alpha_scalar,
            "train/simulated_acc_len": simulated_acc_len_value,
            "train/grad_norm": grad_norm_scalar,
            "train/global_step": metric_step,
            "train/lr": learning_rate,
            "train/step": metric_step,
        }

        for i in range(num_depths):
            metrics[f"train/ploss_{i}"] = ploss_values[i]
            metrics[f"train/acc_{i}"] = acc_values[i]
            metrics[f"train/alpha_{i}"] = alpha_values[i]

        if dist.get_rank() == 0:
            logger.debug(f"step {metric_step}: {metrics}")

        return metrics
