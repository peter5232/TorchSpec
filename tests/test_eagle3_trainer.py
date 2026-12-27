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

"""Tests for Eagle3Trainer metric aggregation and model initialisation.

Verifies that per-depth accuracy and LK acceptance-rate (alpha) metrics are
weighted by valid-token counts across gradient-accumulation steps (and, in
_aggregate_eval_metrics, eval-cache chunks) rather than averaged naively —
chunks/microbatches can carry very different numbers of loss positions, so a
mean-of-means over/under-weights small ones relative to a true token-weighted
mean.

TestInitModelInitialDraft covers ``model.initial_draft_model_path``, the
staged-training entry point.
"""

import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest import mock

import torch
from safetensors.torch import save_file

from torchspec.models.draft.auto import AutoDraftModelConfig, AutoEagle3DraftModel
from torchspec.models.draft.keymap import to_export_keys
from torchspec.training import eagle3_trainer as eagle3_trainer_module
from torchspec.training.eagle3_trainer import Eagle3Trainer


class _DummyOptimizer:
    # 训练指标构造只需固定 lr=1e-3；此替身不提供 step，因此用例不覆盖优化器更新。
    def get_learning_rate(self):
        return 1e-3


class _DummyArgs:
    ploss_weights = None


# 两个累积步各有三个草稿展开深度。第一步 depth 0 有 10 个有效 token，第二步只有 2 个，
# 而第二步 depth 1、2 都无有效 token。准确率和接受率需要以有效数作为各深度分母。
# 为训练/评估聚合复用两份 CPU 向量，第一深度有效数 10 与 2 不等，用来区分 token 加权和批均值。
def _step_metrics() -> list[dict]:
    return [
        {
            "vlosses": torch.tensor([1.0, 2.0, 4.0]),
            "acces": torch.tensor([0.5, 0.25, 0.5]),
            "acc_counts": torch.tensor([10.0, 8.0, 2.0]),
            "alphas": torch.tensor([0.6, 0.3, 0.5]),
        },
        {
            "vlosses": torch.tensor([1.0, 2.0, 4.0]),
            "acces": torch.tensor([1.0, 0.0, 0.0]),
            "acc_counts": torch.tensor([2.0, 0.0, 0.0]),
            "alphas": torch.tensor([1.0, 0.0, 0.0]),
        },
    ]


# 绕过 trainer 构造，原意是只测单 rank 的累积指标；dist.get_rank 固定为 0，all_reduce 原样返回。
# 当前 fixture 未设置 draft_model，而生产 _aggregate_metrics 先访问 draft_model.modules()；
# 静态对照可见两条非空 train 聚合用例会在数学断言前触发 AttributeError。保留原行为，不视为通过证据。
class TestEagle3TrainerAggregation(unittest.TestCase):
    # 绕开分布式构造并设置统计缓冲；尚缺 draft_model 字段，生产 router 遍历会先失败，不能据本 fixture 宣称数学断言已运行。
    @staticmethod
    def _make_trainer():
        trainer = object.__new__(Eagle3Trainer)
        trainer.global_step = 7
        trainer.optimizer = _DummyOptimizer()
        trainer.args = _DummyArgs()
        trainer._ploss_weights = (1.0, 1.0, 1.0)
        trainer._ploss_weight_sum = sum(trainer._ploss_weights)
        trainer._metric_buffers = []
        return trainer

    # 意图用真实聚合求 7/12 和 8/12，collective 仅 no-op；当前 fixture 缺字段是执行前置限制，保留原测试行为。
    @mock.patch("torchspec.training.eagle3_trainer.dist.get_rank", return_value=0)
    @mock.patch(
        "torchspec.training.eagle3_trainer.dist.all_reduce",
        side_effect=lambda tensor, op=None: None,
    )
    def test_aggregate_metrics_weights_by_token_counts(self, _mock_all_reduce, _mock_get_rank):
        trainer = self._make_trainer()
        metrics = trainer._aggregate_metrics(_step_metrics(), step=11, grad_norm=torch.tensor(3.0))

        # depth0: correct = 0.5*10 + 1.0*2 = 7, counts = 12 -> acc = 7/12
        # depth1: correct = 0.25*8 + 0.0*0 = 2, counts = 8  -> acc = 0.25
        # depth2: correct = 0.5*2  + 0.0*0 = 1, counts = 2  -> acc = 0.5
        # 先由比值还原正确数 5+2，再除以 10+2。深度间平均发生在各深度最终比值计算之后。
        self.assertAlmostEqual(metrics["train/acc_0"], 7.0 / 12.0, places=6)
        self.assertAlmostEqual(metrics["train/acc_1"], 0.25, places=6)
        self.assertAlmostEqual(metrics["train/acc_2"], 0.5, places=6)
        self.assertAlmostEqual(metrics["train/avg_acc"], (7.0 / 12.0 + 0.25 + 0.5) / 3, places=6)

        # alpha follows the same acc_counts weighting.
        # depth0: 0.6*10 + 1.0*2 = 8, /12 = 2/3
        # depth1: 0.3*8  + 0.0*0 = 2.4, /8 = 0.3
        # depth2: 0.5*2  + 0.0*0 = 1, /2 = 0.5
        self.assertAlmostEqual(metrics["train/alpha_0"], 8.0 / 12.0, places=6)
        self.assertAlmostEqual(metrics["train/alpha_1"], 0.3, places=6)
        self.assertAlmostEqual(metrics["train/alpha_2"], 0.5, places=6)
        self.assertAlmostEqual(metrics["train/avg_alpha"], (8.0 / 12.0 + 0.3 + 0.5) / 3, places=6)

        # vloss (already correctly count-weighted inside Eagle3Model.forward)
        # is unaffected: plain mean across accumulation steps, then AVG across ranks.
        # vloss 测试输入两步相同，检查传回的损失与各深度汇总。该输入不能区分按步和按 token 加权 vloss。
        self.assertAlmostEqual(metrics["train/ploss_0"], 1.0, places=6)
        self.assertAlmostEqual(metrics["train/ploss_1"], 2.0, places=6)
        self.assertAlmostEqual(metrics["train/ploss_2"], 4.0, places=6)
        self.assertAlmostEqual(metrics["train/avg_loss"], 7.0 / 3.0, places=6)
        self.assertAlmostEqual(metrics["train/grad_norm"], 3.0, places=6)

    # 0.75 是错误均值的明确反例，期望生产输出不同；本用例同样受 _make_trainer 缺 draft_model 限制。
    @mock.patch("torchspec.training.eagle3_trainer.dist.get_rank", return_value=0)
    @mock.patch(
        "torchspec.training.eagle3_trainer.dist.all_reduce",
        side_effect=lambda tensor, op=None: None,
    )
    def test_naive_mean_of_means_would_disagree(self, _mock_all_reduce, _mock_get_rank):
        """Sanity check that the fix actually changes the reported value.

        Without count weighting, depth0's acc would be a plain mean of the two
        per-step accuracies (0.5 and 1.0) = 0.75, which over-weights the
        2-token step relative to the 10-token step.
        """
        trainer = self._make_trainer()
        metrics = trainer._aggregate_metrics(_step_metrics(), step=11, grad_norm=torch.tensor(3.0))
        naive_mean = (0.5 + 1.0) / 2
        self.assertNotAlmostEqual(metrics["train/acc_0"], naive_mean, places=3)


# 沿用同一组数，把两个训练累积步解释为两个 eval cache chunk，监督数不等时得到同一组加权指标。
# 同样以 no-op 替代集体归约，无真实 eval forward。
class TestEagle3TrainerEvalAggregation(unittest.TestCase):
    # 评估聚合只需 args 的损失权重选择，故最小实例无需模型或 GPU；前向过程未参与这组验证。
    @staticmethod
    def _make_trainer():
        trainer = object.__new__(Eagle3Trainer)
        trainer.args = _DummyArgs()
        return trainer

    # 两缓存 chunk 共享 _step_metrics，不等 token 数要求准确率与 alpha 池化；no-op all_reduce 只验证单 rank 数学。
    @mock.patch("torchspec.training.eagle3_trainer.dist.get_rank", return_value=0)
    @mock.patch(
        "torchspec.training.eagle3_trainer.dist.all_reduce",
        side_effect=lambda tensor, op=None: None,
    )
    def test_aggregate_eval_metrics_weights_by_token_counts(self, _mock_all_reduce, _mock_get_rank):
        trainer = self._make_trainer()
        metrics = trainer._aggregate_eval_metrics(_step_metrics())

        self.assertAlmostEqual(metrics["eval/acc_0"], 7.0 / 12.0, places=6)
        self.assertAlmostEqual(metrics["eval/acc_1"], 0.25, places=6)
        self.assertAlmostEqual(metrics["eval/acc_2"], 0.5, places=6)
        self.assertAlmostEqual(metrics["eval/alpha_0"], 8.0 / 12.0, places=6)
        self.assertAlmostEqual(metrics["eval/alpha_1"], 0.3, places=6)
        self.assertAlmostEqual(metrics["eval/alpha_2"], 0.5, places=6)
        self.assertAlmostEqual(metrics["eval/avg_acc"], (7.0 / 12.0 + 0.25 + 0.5) / 3, places=6)
        self.assertAlmostEqual(metrics["eval/avg_alpha"], (8.0 / 12.0 + 0.3 + 0.5) / 3, places=6)


_DRAFT_CONFIG = {
    "architectures": ["LlamaForCausalLMEagle3"],
    "model_type": "llama",
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 1,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "vocab_size": 128,
    "draft_vocab_size": 64,
    "max_position_embeddings": 256,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
    "pad_token_id": 0,
    "tie_word_embeddings": False,
}


# 单层、宽 64 的真实 BF16 草稿在临时目录生成发布格式的 safetensors，再走 trainer 初始化入口验证来源优先级。
class TestInitModelInitialDraft(unittest.TestCase):
    """``init_model`` with ``initial_draft_model_path`` set, FSDP2 and the optimizer stubbed out."""

    # 每用例独立临时目录并注册 cleanup，真实 safetensors 文件可用于检验路径与权重来源而不污染仓库。
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    # 固定 seed 构造宽64的真实 BF16 Eagle3，用不同种子区分发布权重与新初始化值。
    @staticmethod
    def _build_draft(seed):
        torch.manual_seed(seed)
        config = AutoDraftModelConfig.from_dict(dict(_DRAFT_CONFIG))
        return AutoEagle3DraftModel.from_config(config, torch_dtype=torch.bfloat16)

    # 用 to_export_keys 生成发布格式，而非直接保存训练内部键；后续 init_model 必须正确反向映射读取。
    def _publish_draft(self):
        model = self._build_draft(seed=0)
        directory = self.root / "published"
        directory.mkdir()
        save_file(to_export_keys(model.state_dict()), str(directory / "model.safetensors"))
        return model, directory

    # 目标模型文件只写 embedding 权重 [128, 64]，随机种子与发布草稿不同，便于观察哪份权重被选中。
    # 仅写真实 teacher embedding 文件，seed=99 与发布 seed=0 分离，确保来源优先级断言有辨识力。
    def _write_target(self):
        directory = self.root / "target"
        directory.mkdir()
        torch.manual_seed(99)
        embedding = torch.randn(128, 64, dtype=torch.bfloat16)
        save_file({"model.embed_tokens.weight": embedding}, str(directory / "model.safetensors"))
        return embedding, directory

    # 替换 rank、barrier、FSDP 包装与下发、BF16 优化器和训练 checkpoint 恢复。
    # 测试仍执行生产模型构造与 safetensors 读取，但不涉及分片参数、GPU 训练或恢复旧的 optimizer state。
    # 调用真实 Eagle3Trainer.init_model，GPU分布式与 optimizer/checkpoint 以替身隔离；返回模型供逐参数检查。
    def _run_init_model(self, initial_draft_model_path, target_dir):
        trainer = object.__new__(Eagle3Trainer)
        trainer.args = Namespace(
            attention_backend="sdpa",
            ttt_length=3,
            gradient_checkpointing=False,
            initial_draft_model_path=initial_draft_model_path,
            embedding_key="model.embed_tokens.weight",
            learning_rate=1e-3,
            max_grad_norm=1.0,
            lr_total_steps=4,
            compute_logits_in_trainer=False,
            max_seq_length=16,
        )
        trainer.dp_rank = 0
        trainer.grad_sync_mesh = None
        trainer.fsdp_cpu_offload = False
        trainer.target_lm_head = mock.MagicMock()
        trainer.prof = mock.MagicMock()

        module = eagle3_trainer_module
        with (
            mock.patch.object(module.dist, "get_rank", return_value=0),
            mock.patch.object(module.dist, "barrier"),
            mock.patch.object(module, "get_gloo_group", return_value=None),
            mock.patch.object(module, "apply_fsdp2", side_effect=lambda m, **kw: m),
            mock.patch.object(
                module, "fsdp2_load_full_state_dict", side_effect=lambda m, *a, **kw: m
            ),
            mock.patch.object(module, "BF16Optimizer"),
            mock.patch.object(module.checkpoint, "load", return_value=None),
            mock.patch.object(module.checkpoint, "finalize_load"),
        ):
            trainer.init_model(AutoDraftModelConfig.from_dict(dict(_DRAFT_CONFIG)), str(target_dir))
        return trainer

    # 逐张量检查非 embedding 权重沿用发布草稿，另查 embedding 来自目标文件且被冻结。
    # 非 embedding 逐张量等于发布稿，而 embedding 等于 teacher 且冻结，保护初始化覆盖顺序。
    def test_published_draft_is_loaded_and_target_embedding_wins(self):
        published, published_dir = self._publish_draft()
        target_embedding, target_dir = self._write_target()

        trainer = self._run_init_model(str(published_dir), target_dir)

        expected = published.state_dict()
        for key, value in trainer.draft_model.state_dict().items():
            if key == "embed_tokens.weight":
                continue
            self.assertTrue(torch.equal(value, expected[key]), msg=f"{key} was not restored")

        self.assertTrue(torch.equal(trainer.draft_model.embed_tokens.weight, target_embedding))
        self.assertFalse(trainer.draft_model.embed_tokens.weight.requires_grad)

    # 同样提供目标 embedding，但不指定发布草稿作为初始权重。只抽查 head 和已发布 head 不同，属于未误加载的对照。
    # 不指定 warm start 时仅检查新 head 不等于发布值；这是未误加载对照，不证明随机初始化分布。
    def test_unset_path_leaves_the_draft_freshly_initialized(self):
        published, _ = self._publish_draft()
        _, target_dir = self._write_target()

        trainer = self._run_init_model(None, target_dir)

        expected = published.state_dict()
        self.assertFalse(
            torch.equal(trainer.draft_model.lm_head.weight, expected["lm_head.weight"])
        )

    # 明确指定不存在的发布目录是输入错误，不允许悄悄回退成随机初始化。
    # 给不存在目录，要求真实加载路径抛 ValueError；不能静默使用随机 draft 继续昂贵训练。
    def test_bad_path_fails_before_training_starts(self):
        _, target_dir = self._write_target()

        with self.assertRaises(ValueError):
            self._run_init_model(str(self.root / "does-not-exist"), target_dir)


if __name__ == "__main__":
    unittest.main()
