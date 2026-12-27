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

# DSpark 在 DFlash 管线上接入 Markov/confidence head 和 L1 蒸馏；不另写一套梯度累积循环。

"""
DSpark trainer — DFlash trainer + Markov/confidence heads and L1 distillation.

Reuses the entire DFlash training pipeline (FSDP init, optimizer, checkpoint,
forward, train step, and metric aggregation) via subclass hooks.
"""

from argparse import Namespace

from torchspec.models.draft.dspark import (
    DSparkConfig,
    DSparkDraftModel,
    K3DSparkConfig,
    K3DSparkModel,
)
from torchspec.models.dspark import DSparkModel
from torchspec.training.dflash_trainer import DFlashTrainer


class DSparkTrainer(DFlashTrainer):
    """DSpark-specific trainer (DFlash backbone + EAGLE-style heads)."""

    _draft_config_class = DSparkConfig
    _extra_loss_component_keys = ["ce_loss", "l1_loss", "confidence_loss"]

    # 在父类状态上覆盖 DSpark 的 anchor、目标层和损失权重；预测从槽 0 开始，不跳过首槽。
    # 由 TrainerActor 的 DSparkConfig 分支构造；这些覆盖值在父类 init_model 调用 build hooks 时才被消费。
    def __init__(self, args: Namespace):
        super().__init__(args)
        # DSpark uses its own knobs; override the dflash_* defaults read by the
        # parent so the shared init_model / wrapper builders pick them up.
        # DSpark 也读 dflash_block_size，不存在此处单独读取的 dspark_block_size；
        # N 个采样块乘 K 个槽是一次前向的训练并行度，不是部署时一次必然接受 N*K 个 token。
        self.block_size = getattr(args, "dflash_block_size", 7)
        self.num_anchors = getattr(args, "dspark_num_anchors", 512)
        self.num_target_layers = getattr(args, "dspark_num_target_layers", 5)
        self.loss_decay_gamma = getattr(args, "dspark_loss_decay_gamma", 4.0)
        self.ce_loss_alpha = getattr(args, "dspark_ce_loss_alpha", 0.1)
        self.l1_loss_alpha = getattr(args, "dspark_l1_loss_alpha", 0.9)
        self.confidence_head_alpha = getattr(args, "dspark_confidence_head_alpha", 1.0)
        # 只改变父类汇总逐槽指标时的切片起点；实际 +1 标签位移由 DSparkModel.forward 完成。
        self._anchor_slot_offset = 0

    # ------------------------------------------------------------------
    # Build hooks (override DFlashTrainer's defaults)
    # ------------------------------------------------------------------

    # K3DSparkConfig 使用专门 K3 网络，其余配置构造普通 DSparkDraftModel。
    # 继承的 init_model 统一加载 embedding/初始权重；这个 hook 只选网络结构，返回值尚未进行 FSDP 包装。
    def _build_draft_model(self, config):
        if isinstance(config, K3DSparkConfig):
            return K3DSparkModel(config)
        return DSparkDraftModel(config)

    # 把 draft 封装为 DSparkModel，传入 CE/L1/confidence 系数供其构造训练目标。
    # 返回的 loss 是本地分子/分母；父类 train_step 实际对分子反向，并在累积窗口末统一归一化。
    # 例如两个 microbatch 的 (num,den)=(2,1),(9,3)，优化目标为 11/4，不是两份均值的平均 2.5。
    # Markov/confidence 是 draft 子模块，随父类 optimizer/FSDP 一起管理；只有 token embedding 被冻结。
    # DFlashTrainer.init_model 将返回 wrapper 纳入统一分布式包装；_extra_loss_component_keys
    # 决定父类日志汇总的字段，不改变模型自身输出的训练标量。
    def _build_training_wrapper(self, draft_model):
        return DSparkModel(
            draft_model=draft_model,
            block_size=self.block_size,
            num_anchors=self.num_anchors,
            loss_decay_gamma=self.loss_decay_gamma,
            ce_loss_alpha=self.ce_loss_alpha,
            l1_loss_alpha=self.l1_loss_alpha,
            confidence_head_alpha=self.confidence_head_alpha,
        )
