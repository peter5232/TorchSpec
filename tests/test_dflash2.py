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

import json
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from types import ModuleType
from unittest import mock

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from tools.convert_to_hf import (
    _convert_fsdp_to_hf,
    _fixup_export_config,
)
from torchspec.config import load_config
from torchspec.models.dflash import _create_dflash_mask_mod
from torchspec.models.dflash2 import DFlash2Model
from torchspec.models.draft.auto import AutoDraftModelConfig
from torchspec.models.draft.dflash import DFlashConfig
from torchspec.models.draft.dflash2 import (
    CandidateSelector,
    DFlash2Config,
    DFlash2DraftModel,
    DFlashGroupedConv,
)
from torchspec.training.trainer_actor import _trainer_class_for_config

ROOT = Path(__file__).resolve().parents[1]


# 只替换 Mooncake 导入时需要的类，随后还原 sys.modules；不启动对象存储。导出测试再用 __new__ 跳过真实 trainer 初始化。
# 导出测试只需要 trainer 的保存方法，因此用最小 Mooncake 导入替身避开本地没有的存储依赖。
# finally 恢复原模块条目，不模拟真实网络、进程组或 FSDP 参数聚合。
def _load_dflash2_trainer():
    mooncake = ModuleType("mooncake")
    mooncake.__path__ = []
    mooncake_store = ModuleType("mooncake.store")
    mooncake_store.MooncakeDistributedStore = type("MooncakeDistributedStore", (), {})
    mooncake_store.ReplicateConfig = type("ReplicateConfig", (), {})
    missing = object()
    previous = {name: sys.modules.get(name, missing) for name in ("mooncake", "mooncake.store")}
    sys.modules.update({"mooncake": mooncake, "mooncake.store": mooncake_store})
    try:
        from torchspec.training.dflash2_trainer import DFlash2Trainer

        return DFlash2Trainer
    finally:
        for name, module in previous.items():
            if module is missing:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = module


# 用 H=4、V=8、块长 2 的字典覆盖配置边界；绝大多数组合不需要权重或 GPU。
# 配置验证用例在此最小合法字典上每次覆盖少量字段，以便把失败归因到指定选项。
# update 返回的是新字典，某个测试修改它不会污染下一次调用。
def _tiny_config_kwargs(**overrides):
    config = {
        "hidden_size": 4,
        "intermediate_size": 8,
        "num_hidden_layers": 1,
        "num_attention_heads": 1,
        "num_key_value_heads": 1,
        "vocab_size": 8,
        "num_target_layers": 4,
        "block_size": 2,
        "conv_group_size": 2,
        "selector_rank": 2,
        "selector_top_k": 2,
        "mask_token_id": 7,
    }
    config.update(overrides)
    return config


# 训练用小模型 H=16、V=32，教师有 12 层但只取 [1,9]。K=4，卷积宽 2，selector 用 rank 4 与 top-k 4。
# 前向、导出和 mask 测试共用真实 DFlash2Config；显式 target_layer_ids 将教师深度和采集数量分开。
# 参数 num_target_layers 只适合此 helper 的两项列表范围，不能当作任意采集层数的通用工厂。
def _make_config(
    hidden_size=16,
    vocab_size=32,
    num_target_layers=2,
    block_size=4,
    selector_rank=4,
    selector_top_k=None,
):
    num_attention_heads = min(4, hidden_size)
    return DFlash2Config(
        architectures=["DFlash2DraftModel"],
        hidden_size=hidden_size,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=max(1, num_attention_heads // 2),
        vocab_size=vocab_size,
        rms_norm_eps=1e-6,
        max_position_embeddings=128,
        rope_theta=10000.0,
        num_target_layers=num_target_layers,
        target_hidden_size=hidden_size,
        target_num_hidden_layers=12,
        target_layer_ids=[1, 9][:num_target_layers],
        mask_token_id=vocab_size - 1,
        block_size=block_size,
        conv_kernel_size=2,
        conv_group_size=min(4, hidden_size),
        selector_rank=selector_rank,
        selector_top_k=selector_top_k if selector_top_k is not None else min(4, vocab_size),
    )


# 在 _make_config 上建立真实 FP32 draft 并冻结 embedding，再包装 selector 辅助目标。
# 默认两个 anchor，每块四槽，selector_loss_alpha 传入生产构造器以测试正值校验。
def _make_model(selector_loss_alpha=0.4):
    config = _make_config()
    draft = DFlash2DraftModel(config).to(dtype=torch.float32)
    draft.freeze_embedding()
    return DFlash2Model(
        draft_model=draft,
        block_size=config.block_size,
        num_anchors=2,
        loss_decay_gamma=4.0,
        selector_loss_alpha=selector_loss_alpha,
    )


# CPU 合成 B=2、S=12、两路 [2,12,16] 教师上下文。token 采样排除最后一个保留的 mask token；默认跳过前两位置的监督。
# 用独立 Generator 固定输入数据，不重置全局模型初始化/anchor 抽样 RNG；让数据可复现且不干扰其他随机状态。
# all_masked=True 只把监督置零，仍保留正常长度与特征，区分“无有效目标”和“空张量”。
def _batch(seed=0, all_masked=False):
    generator = torch.Generator().manual_seed(seed)
    batch_size, sequence_length, hidden_size, vocab_size = 2, 12, 16, 32
    loss_mask = torch.zeros(batch_size, sequence_length)
    if not all_masked:
        loss_mask[:, 2:] = 1
    return {
        "input_ids": torch.randint(
            0, vocab_size - 1, (batch_size, sequence_length), generator=generator
        ),
        "hidden_states_list": [
            torch.randn(batch_size, sequence_length, hidden_size, generator=generator)
            for _ in range(2)
        ],
        "loss_mask": loss_mask,
        "lm_head_weight": torch.randn(vocab_size, hidden_size, generator=generator),
    }


class TestDFlash2Config(unittest.TestCase):
    # 三个 decoder 层都应选择 K3 MLA，配置的两层滑窗加一层 full 留给逐层 mask，而非决定投影类型。
    # 调用真实草稿构造器检查每层 self_attn 的实现类型，防止 MLA 模式被默认 GQA 构建覆盖。
    # 只检查组装，不执行 MLA forward，也不验证服务端 KV 压缩数值。
    def test_mla_mode_builds_k3_mla_attention(self):
        from torchspec.models.draft.dspark import K3DSparkMLAAttention

        config = DFlash2Config(
            **_tiny_config_kwargs(
                num_hidden_layers=3,
                attention_mode="mla",
                layer_types=["sliding_attention", "sliding_attention", "full_attention"],
                sliding_window=2048,
                is_causal=False,
                q_lora_rank=4,
                kv_lora_rank=4,
                qk_nope_head_dim=2,
                qk_rope_head_dim=2,
                v_head_dim=2,
                rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
            )
        )

        model = DFlash2DraftModel(config)

        self.assertEqual(config.attention_mode, "mla")
        self.assertTrue(
            all(isinstance(layer.self_attn, K3DSparkMLAAttention) for layer in model.layers)
        )

    # is_causal=False 显式覆盖类型默认值；前两层窗口为 2048，最后一层无限窗，三层都双向读允许的块内键。
    # 直接读取训练包装器每层 mask 选项，证明投影架构和可见窗口是独立配置维度。
    # 只核对选项字典，实际 token 可见性由后面的 truth table 用例检查。
    def test_mixed_layer_types_build_per_layer_mask_policies(self):
        config = DFlash2Config(
            **_tiny_config_kwargs(
                num_hidden_layers=3,
                layer_types=["sliding_attention", "sliding_attention", "full_attention"],
                sliding_window=2048,
                is_causal=False,
            )
        )
        model = DFlash2Model(
            DFlash2DraftModel(config),
            block_size=config.block_size,
            num_anchors=1,
        )

        self.assertEqual(
            [model._block_mask_options_for_layer(i) for i in range(3)],
            [
                {"is_causal": False, "sliding_window": 2048},
                {"is_causal": False, "sliding_window": 2048},
                {"is_causal": False, "sliding_window": None},
            ],
        )

    # 读仓库真实 JSON；用空 trainer 类验证分派解析，未创建 ray、vLLM 或 SGLang 会话。
    # 从仓库 JSON 经 AutoDraftModelConfig 得到具体类型，再调用生产 trainer 分派函数确认选择 DFlash2。
    # 替换的是 trainer 导入模块，未构造训练器；检验配置路由，不是训练初始化 smoke。
    def test_repository_config_dispatches_to_dflash2(self):
        config_path = ROOT / "torchspec" / "config" / "dflash2_draft_config.json"
        self.assertTrue(config_path.is_file())

        config = AutoDraftModelConfig.from_file(str(config_path))

        self.assertIsInstance(config, DFlash2Config)
        self.assertEqual(config.architectures, ["DFlash2DraftModel"])
        self.assertGreater(config.block_size, 1)
        trainer_module = ModuleType("torchspec.training.dflash2_trainer")
        trainer_class = type("DFlash2Trainer", (), {})
        trainer_module.DFlash2Trainer = trainer_class
        with mock.patch.dict("sys.modules", {"torchspec.training.dflash2_trainer": trainer_module}):
            self.assertIs(_trainer_class_for_config(config), trainer_class)

    # 对比 smoke YAML 的捕获层列表、block size 和教师层数量，保证张量拼接形状相符；不运行该部署。
    # 读取真实 CI YAML 和所指向的草稿 JSON，逐项交叉比较采集层、块长与层数，避免两份文件分别合法却相互不兼容。
    # 没有启动 CI 命令或推理引擎，配置通过不代表机器资源和后端依赖满足。
    def test_ci_config_dispatches_to_dflash2_with_matching_capture_layers(self):
        config_path = ROOT / "configs" / "ci" / "vllm_qwen3_8_27b_dflash2_2gpu_smoke.yaml"
        config = load_config(str(config_path))
        draft_config = AutoDraftModelConfig.from_file(config.model.draft_model_config)

        self.assertIsInstance(draft_config, DFlash2Config)
        self.assertEqual(draft_config.architectures, ["DFlash2DraftModel"])
        self.assertEqual(
            list(config.inference.aux_hidden_states_layers),
            draft_config.target_layer_ids,
        )
        self.assertEqual(config.training.dflash_block_size, draft_config.block_size)
        self.assertEqual(config.training.dflash_num_anchors, 512)
        self.assertEqual(config.dataset.min_loss_tokens, 32)
        self.assertEqual(
            config.training.dflash_num_target_layers,
            draft_config.num_target_layers,
        )
        self.assertEqual(draft_config.num_hidden_layers, 5)
        self.assertEqual(draft_config.target_num_hidden_layers, 64)
        self.assertEqual(draft_config.selector_rank, 256)
        self.assertEqual(draft_config.selector_top_k, 16)

    # 旧 architecture 必须仍落到精确的 DFlashConfig，不能因继承关系走 DFlash2 trainer。
    # 用旧 architecture 构造配置并断言精确类型，随后验证仍选旧 trainer。
    # DFlash2 继承 DFlashConfig，若仅用宽泛 isinstance 分派可能误路由，此用例守住两类边界。
    def test_legacy_dflash_dispatch_is_unchanged(self):
        config = AutoDraftModelConfig.from_dict(
            {
                "architectures": ["DFlashDraftModel"],
                "hidden_size": 16,
                "intermediate_size": 32,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "vocab_size": 32,
                "num_target_layers": 2,
                "target_hidden_size": 16,
                "target_num_hidden_layers": 12,
            }
        )

        self.assertIs(type(config), DFlashConfig)
        trainer_module = ModuleType("torchspec.training.dflash_trainer")
        trainer_class = type("DFlashTrainer", (), {})
        trainer_module.DFlashTrainer = trainer_class
        with mock.patch.dict("sys.modules", {"torchspec.training.dflash_trainer": trainer_module}):
            self.assertIs(_trainer_class_for_config(config), trainer_class)

    # 发布格式顶层 num_target_layers=12 指教师总深度，嵌套 target_layer_ids=[1,9] 决定实际拼接 2 路。
    # 显式 layer_types 选择滑窗，即使 use_sliding_window=False，且保持 is_causal=False。
    # 特意让顶层教师深度 12 与嵌套采集列表长度 2 不同，防止同名 num_target_layers 在两种 schema 中混淆。
    # 同时核对 RoPE、卷积、selector 与滑窗字段经配置归一化后仍能传给模型 mask 策略。
    def test_official_nested_config_semantics(self):
        config = AutoDraftModelConfig.from_dict(
            _tiny_config_kwargs(
                architectures=["DFlash2DraftModel"],
                model_type="qwen3",
                hidden_size=16,
                intermediate_size=32,
                num_attention_heads=4,
                num_key_value_heads=2,
                vocab_size=32,
                rope_parameters={"rope_theta": 12345.0},
                num_target_layers=12,
                use_sliding_window=False,
                sliding_window=2048,
                is_causal=False,
                layer_types=["sliding_attention"],
                dflash_config={
                    "block_size": 4,
                    "target_layer_ids": [1, 9],
                    "mask_token_id": 31,
                    "conv_kernel_size": 2,
                    "conv_group_size": 4,
                    "selector_rank": 4,
                    "selector_top_k": 8,
                },
            )
        )

        self.assertIsInstance(config, DFlash2Config)
        self.assertEqual(config.model_type, "qwen3_dflash2")
        self.assertEqual(config.num_target_layers, 2)
        self.assertEqual(config.target_num_hidden_layers, 12)
        self.assertEqual(config.target_layer_ids, [1, 9])
        self.assertEqual(config.rope_theta, 12345.0)
        self.assertEqual(config.block_size, 4)
        self.assertEqual(config.conv_kernel_size, 2)
        self.assertEqual(config.conv_group_size, 4)
        self.assertEqual(config.selector_rank, 4)
        self.assertEqual(config.selector_top_k, 8)
        self.assertEqual(config.sliding_window, 2048)
        self.assertFalse(config.is_causal)
        self.assertEqual(config.target_hidden_size, config.hidden_size)

        model = DFlash2Model(
            DFlash2DraftModel(config),
            block_size=config.block_size,
            num_anchors=1,
        )
        self.assertEqual(
            model._block_mask_options(),
            {"is_causal": False, "sliding_window": 2048},
        )

    # 目标深度 12、草稿深度 2 推导 [1,9]，H=16 时 context_proj 接 32 维；还检验没有 block_size 时默认 16。
    # 覆盖缺省采集层、相等深度、缺省块长与 model_type 别名，再用 context_proj 输入宽验证层数影响张量拼接。
    # 这是多个配置边界的集合，未对这些配置分别跑完整训练。
    def test_missing_target_layer_ids_are_derived_from_target_depth(self):
        config = DFlash2Config(
            **_tiny_config_kwargs(
                hidden_size=16,
                intermediate_size=32,
                num_hidden_layers=2,
                num_attention_heads=4,
                num_key_value_heads=2,
                vocab_size=32,
                num_target_layers=12,
                block_size=4,
                conv_group_size=4,
                selector_rank=4,
                selector_top_k=4,
            )
        )

        self.assertEqual(config.target_num_hidden_layers, 12)
        self.assertEqual(config.num_target_layers, 2)
        self.assertEqual(config.target_layer_ids, [1, 9])
        self.assertEqual(DFlash2DraftModel(config).context_proj.in_features, 32)

        sliding = DFlash2Config(
            **_tiny_config_kwargs(
                num_hidden_layers=2,
                use_sliding_window=True,
                sliding_window=4096,
                max_window_layers=0,
            )
        )
        self.assertEqual(sliding.layer_types, ["sliding_attention", "sliding_attention"])
        self.assertEqual(sliding.sliding_window, 4096)

        equal_depth = DFlash2Config(
            **_tiny_config_kwargs(
                num_hidden_layers=2,
                num_target_layers=2,
                dflash_config={"target_layer_ids": [0, 1]},
            )
        )
        self.assertEqual(equal_depth.target_num_hidden_layers, 2)
        self.assertEqual(
            DFlash2DraftModel(equal_depth).config_for_serving()["num_target_layers"],
            2,
        )

        omitted_block_size = _tiny_config_kwargs()
        omitted_block_size.pop("block_size")
        self.assertEqual(DFlash2Config(**omitted_block_size).block_size, 16)

        for model_type in ("qwen3", "qwen3_dflash2"):
            with self.subTest(model_type=model_type):
                self.assertEqual(
                    DFlash2Config(**_tiny_config_kwargs(model_type=model_type)).model_type,
                    "qwen3_dflash2",
                )

    # 逐类造不受支持的激活、分组/核、词表、RoPE、层类型、窗口及非法浮点参数。
    # 0 的 logit softcap 是“关闭”的特例；负数与 NaN 不是合法关闭值。
    # 每个子例仅调整少量选项并匹配错误字段，区分显式拒绝与静默忽略不支持的 Qwen 行为。
    # 尤其测试 NaN/Inf，普通 >0 检查不足以完整保护数值参数；softcap=0 则作为关闭语义归一化为 None。
    def test_invalid_config_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "conv_kernel_size"):
            DFlash2Config(**_tiny_config_kwargs(conv_kernel_size=3))

        for target_layer_ids in ([1, 12], [-1, 9], []):
            with self.subTest(target_layer_ids=target_layer_ids):
                with self.assertRaisesRegex(ValueError, "target_layer_ids"):
                    DFlash2Config(
                        **_tiny_config_kwargs(
                            num_hidden_layers=2,
                            num_target_layers=12,
                            target_layer_ids=target_layer_ids,
                        )
                    )

        unsupported_qwen_options = (
            ({"hidden_act": "relu"}, "hidden_act"),
            ({"attention_bias": True}, "attention_bias"),
            ({"attention_dropout": 0.1}, "attention_dropout"),
            ({"fc_norm": True}, "fc_norm"),
            ({"draft_vocab_size": 4}, "draft_vocab_size"),
            ({"target_hidden_size": 8}, "target_hidden_size"),
            ({"input_embedding_scale": -1.0}, "input_embedding_scale"),
            ({"input_embedding_scale": 0.0}, "input_embedding_scale"),
            ({"input_embedding_scale": float("nan")}, "input_embedding_scale"),
            ({"input_embedding_scale": float("inf")}, "input_embedding_scale"),
            ({"mask_token_id": -1}, "mask_token_id"),
            ({"mask_token_id": 8}, "mask_token_id"),
            ({"model_type": "llama"}, "model_type"),
            ({"output_multiplier": 0.0}, "output_multiplier"),
            ({"output_multiplier": float("nan")}, "output_multiplier"),
            ({"final_logit_softcapping": -1.0}, "final_logit_softcapping"),
            ({"final_logit_softcapping": float("nan")}, "final_logit_softcapping"),
            ({"rope_scaling": {"factor": 2.0}}, "rope_scaling"),
            ({"rope_parameters": {"rope_type": "linear"}}, "rope_parameters"),
        )
        for options, error in unsupported_qwen_options:
            with self.subTest(options=options):
                with self.assertRaisesRegex(ValueError, error):
                    DFlash2Config(**_tiny_config_kwargs(**options))

        invalid_layer_types = (
            (["full_attention", "full_attention"], 1, "one entry"),
            (["linear_attention"], 1, "Unsupported"),
        )
        for layer_types, num_hidden_layers, error in invalid_layer_types:
            with self.subTest(layer_types=layer_types):
                with self.assertRaisesRegex(ValueError, error):
                    DFlash2Config(
                        **_tiny_config_kwargs(
                            num_hidden_layers=num_hidden_layers,
                            layer_types=layer_types,
                            sliding_window=2048,
                        )
                    )

        for sliding_window in (None, 0):
            with self.subTest(sliding_window=sliding_window):
                with self.assertRaisesRegex(ValueError, "sliding_window"):
                    DFlash2Config(
                        **_tiny_config_kwargs(
                            layer_types=["sliding_attention"],
                            sliding_window=sliding_window,
                        )
                    )

        self.assertIsNone(
            DFlash2Config(
                **_tiny_config_kwargs(final_logit_softcapping=0.0)
            ).final_logit_softcapping
        )

    # 同为两层但拿 [1,8] 代替 [1,9] 应拒绝，避免形状正确而教师特征语义错；匹配后可继续，USP 仍显式不支持。
    # 调用真实 train_entry 校验器：先用同数量但不同 ID 制造语义错配，再改为正确列表通过。
    # 最后单独打开 USP 要求明确拒绝，证明采集形状正确也不意味着所有并行后端组合受支持。
    def test_explicit_capture_layers_must_match_dflash2_config(self):
        from torchspec.train_entry import _validate_and_configure_dflash

        config = _make_config()
        args = Namespace(
            inference_engine_type="sgl",
            defer_tokenization=False,
            dflash_block_size=4,
            dflash_num_target_layers=2,
            min_loss_tokens=8,
            aux_hidden_states_layers=[1, 8],
        )

        with self.assertRaisesRegex(ValueError, "aux_hidden_states_layers"):
            _validate_and_configure_dflash(args, config)

        args.aux_hidden_states_layers = config.target_layer_ids
        args.draft_accumulation_steps = 2
        _validate_and_configure_dflash(args, config)

        args.attention_backend = "usp"
        with self.assertRaisesRegex(ValueError, "attention_backend=usp"):
            _validate_and_configure_dflash(args, config)


# 两个连续长 3 的块，H=4 且每组两通道，核长 2，只能读当前槽和同块上一槽。
class TestDFlashGroupedConv(unittest.TestCase):
    # 把动态投影清零并设可手算的基础核，令后续测试能区分前/后卷积和当前/前一槽的贡献。
    # 每个测试新建 conv，避免修改 kernel_projection 的用例相互影响。
    def setUp(self):
        self.conv = DFlashGroupedConv(
            hidden_size=4,
            kernel_size=2,
            group_size=2,
            block_size=3,
        )
        with torch.no_grad():
            self.conv.kernel_projection.weight.zero_()
            self.conv.base_kernel.zero_()
            self.conv.base_kernel[0, 1].fill_(1)
            self.conv.base_kernel[1, 0].fill_(2)
            self.conv.base_kernel[1, 1].fill_(3)

    # base_kernel [2,2,4] 索引前后/延迟/通道；线性产生前后×延迟×组共 8 个系数。
    # 动态项仅取当前槽的第 0 通道。prepare 对当前和移位值分别乘 0.1x 与 1+0.2x，块首的移位为 0。
    # 真实 prepare/finish 与显式切片构造的参考逐元素对照，重点是第二块首槽不能读取第一块末槽。
    # finish 使用 prepare 返回的动态核，验证两阶段契约而非重新按处理后的 hidden 生成系数。
    def test_parameter_schema_and_block_boundary(self):
        self.assertEqual(self.conv.base_kernel.shape, (2, 2, 4))
        self.assertEqual(self.conv.kernel_projection.weight.shape, (8, 4))
        hidden = torch.arange(24, dtype=torch.float32).view(1, 6, 4)
        with torch.no_grad():
            self.conv.kernel_projection.weight[:, 0] = torch.tensor(
                [0.1, 0.1, 0.2, 0.2, 0.3, 0.4, 0.5, 0.6]
            )

        prepared, finish_kernel = self.conv.prepare(hidden)

        shifted = torch.zeros_like(hidden)
        shifted[:, 1:3] = hidden[:, 0:2]
        shifted[:, 4:6] = hidden[:, 3:5]
        position_scale = hidden[..., :1]
        expected = 0.1 * position_scale * hidden + (1 + 0.2 * position_scale) * shifted
        torch.testing.assert_close(prepared, expected)
        self.assertEqual(finish_kernel.shape, (1, 6, 2, 2))
        torch.testing.assert_close(finish_kernel[..., 0, 0], 0.3 * position_scale[..., 0])
        torch.testing.assert_close(finish_kernel[..., 0, 1], 0.4 * position_scale[..., 0])
        torch.testing.assert_close(finish_kernel[..., 1, 0], 0.5 * position_scale[..., 0])
        torch.testing.assert_close(finish_kernel[..., 1, 1], 0.6 * position_scale[..., 0])

        # 后卷积仍接 prepare 保存的动态核，输入换成 prepared。前后两组各自共享增量系数，而基础核值为 2、3。
        finished = self.conv.finish(prepared, finish_kernel)
        shifted = torch.zeros_like(prepared)
        shifted[:, 1:3] = prepared[:, 0:2]
        shifted[:, 4:6] = prepared[:, 3:5]
        expected = torch.empty_like(finished)
        expected[..., :2] = (2 + 0.3 * position_scale) * prepared[..., :2] + (
            3 + 0.5 * position_scale
        ) * shifted[..., :2]
        expected[..., 2:] = (2 + 0.4 * position_scale) * prepared[..., 2:] + (
            3 + 0.6 * position_scale
        ) * shifted[..., 2:]
        torch.testing.assert_close(finished, expected)

    # 只改第一块最后一行，prepare 的本行应变，前两行和第二块必须精确不变。
    # 仅扰动位置 2，断言它影响自身但不影响更早位置或下一块，用干预实验检查因果性和块隔离。
    # 只调用 prepare；finish 的数值契约由另一个用例覆盖。
    def test_output_is_causal_within_each_block(self):
        with torch.no_grad():
            self.conv.kernel_projection.weight.copy_(
                torch.arange(32, dtype=torch.float32).view(8, 4) / 100
            )
        hidden = torch.arange(24, dtype=torch.float32).view(1, 6, 4)
        changed = hidden.clone()
        changed[:, 2] = -1000

        baseline, _ = self.conv.prepare(hidden)
        modified, _ = self.conv.prepare(changed)

        self.assertTrue(torch.equal(modified[:, :2], baseline[:, :2]))
        self.assertFalse(torch.equal(modified[:, 2], baseline[:, 2]))
        self.assertTrue(torch.equal(modified[:, 3:], baseline[:, 3:]))


class TestCandidateSelector(unittest.TestCase):
    # 两个位置、每位置 2 个候选。用 rank=2 定值码本显式造 [1,2,2,2] 格子，每行对应可达前驱。
    # 从 anchor ID=1 开始按上一位置选出的候选索引取一行，再用 argmax 决定下个前驱，比较生产单前驱打分。此处没有运行服务。
    # 先手建所有前驱×后继的候选格，再沿实际选择路径取行，与生产 score_candidates 的单前驱打分比较。
    # 它验证低秩二元修正和 unary logits 的组合，不是运行实际推理服务或测最终接受率。
    def test_scores_match_public_inference_lattice_rows(self):
        selector = CandidateSelector(hidden_size=2, vocab_size=4, rank=2, top_k=2)
        with torch.no_grad():
            selector.predecessor_codebook.copy_(
                torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0], [7.0, 8.0]])
            )
            selector.successor_codebook.copy_(
                torch.tensor([[0.5, 1.0], [1.5, 2.0], [2.5, 3.0], [3.5, 4.0]])
            )
            selector.hidden_projection.weight.copy_(torch.eye(2))

        hidden = torch.tensor([[[2.0, 3.0], [5.0, 7.0]]])
        logits = torch.tensor([[[0.1, 0.7, 0.2, 0.4], [0.6, 0.3, 0.9, 0.2]]])
        anchor_ids = torch.tensor([1])

        unary, public_candidate_ids = torch.topk(logits, 2, dim=-1, sorted=False)
        public_predecessor_ids = torch.cat(
            (
                anchor_ids[:, None, None].expand(-1, 1, 2),
                public_candidate_ids[:, :-1],
            ),
            dim=1,
        )
        public_lattice = unary[:, :, None] + torch.einsum(
            "blpr,blcr->blpc",
            selector.predecessor_codebook[public_predecessor_ids] * hidden[:, :, None],
            selector.successor_codebook[public_candidate_ids],
        )

        # 首槽用前驱 1、hidden=[2,3]，对 ID 1/3 得 33.7/69.4，故下槽以 ID 3 为前驱。
        previous_indices = torch.zeros(1, dtype=torch.long)
        selected_tokens = []
        realized_rows = []
        for position in range(hidden.shape[1]):
            row = public_lattice[:, position].gather(
                1,
                previous_indices[:, None, None].expand(-1, 1, selector.top_k),
            )[:, 0]
            previous_indices = row.argmax(dim=-1)
            selected_tokens.append(
                public_candidate_ids[:, position].gather(-1, previous_indices[:, None])[:, 0]
            )
            realized_rows.append(row)
        selected_tokens = torch.stack(selected_tokens, dim=1)
        predecessor_ids = torch.cat((anchor_ids[:, None], selected_tokens[:, :-1]), dim=1)

        scores, candidate_ids = selector.score_candidates(hidden, logits, predecessor_ids)

        self.assertTrue(torch.equal(candidate_ids, public_candidate_ids))
        self.assertTrue(torch.allclose(scores, torch.stack(realized_rows, dim=1), atol=1e-6))

    # logits 的前二是 ID 1 与 2，gold 0 未入选，须替换分数较低的 2，保留集合 {0,1}；gold 已入选时不重复插入。
    # 构造 gold 不在 top-k 和已经在 top-k 两种情况，分别检查替换最弱项与保持唯一候选集合。
    # sorted=False 不承诺候选顺序，因此按集合与 unique 数量断言，不把数组槽位误当固定排序。
    def test_training_candidates_replace_the_weakest_candidate_with_gold(self):
        selector = CandidateSelector(hidden_size=2, vocab_size=4, rank=2, top_k=2)
        hidden = torch.ones(1, 1, 2)
        logits = torch.tensor([[[0.1, 0.9, 0.8, 0.2]]])

        _, candidate_ids = selector.score_candidates(
            hidden,
            logits,
            predecessor_ids=torch.tensor([[3]]),
            training_successor_ids=torch.tensor([[0]]),
        )

        self.assertEqual(set(candidate_ids[0, 0].tolist()), {0, 1})

        present_selector = CandidateSelector(hidden_size=2, vocab_size=4, rank=2, top_k=3)
        top_k = torch.topk(logits, 3, dim=-1, sorted=False)
        weakest_index = top_k.values.argmin(dim=-1).item()
        gold_index = 1 if weakest_index != 1 else 2
        gold_id = top_k.indices[..., gold_index]
        _, present_candidate_ids = present_selector.score_candidates(
            hidden,
            logits,
            predecessor_ids=torch.tensor([[3]]),
            training_successor_ids=gold_id,
        )
        self.assertEqual(
            set(present_candidate_ids[0, 0].tolist()),
            set(top_k.indices[0, 0].tolist()),
        )
        self.assertEqual(present_candidate_ids[0, 0].unique().numel(), 3)


class TestDFlash2Forward(unittest.TestCase):
    # 每个测试固定全局种子后建立真实小模型，让默认权重和后续锚点采样可重复。
    # 需要精确数学参照的用例仍会局部覆写 selector 权重，避免依赖随机数猜期望。
    def setUp(self):
        torch.manual_seed(7)
        self.model = _make_model()

    # 一块 4 槽，槽 0 仅提供真实前驱，后槽以真实前一标签计算秩 1 修正。前两有效槽候选分数分别为 [4.5,1] 与 [7,6]，gold 均为后者。
    # 按权重 1 和 0.5 加和，selector 日志分母为 1.5；辅助分子再乘 0.4。
    # 固定 logits、码本和 targets 后直接调用辅助损失，分离 selector 数学与注意力骨干。
    # 第一项缺 gold 时会补入候选，监督中断后的槽即使权重重新非零也被前缀规则排除；日志分子不含 alpha，训练分子含 alpha。
    def test_selector_loss_uses_teacher_forced_transitions_and_prefix_mask(self):
        config = _make_config(
            hidden_size=4,
            vocab_size=4,
            num_target_layers=1,
            selector_rank=1,
            selector_top_k=2,
        )
        model = DFlash2Model(
            DFlash2DraftModel(config),
            block_size=4,
            num_anchors=1,
            selector_loss_alpha=0.4,
        )
        selector = model.draft_model.candidate_selector
        with torch.no_grad():
            selector.hidden_projection.weight.copy_(torch.tensor([[1.0, 0.0, 0.0, 0.0]]))
            selector.predecessor_codebook.copy_(torch.tensor([[1.0], [2.0], [3.0], [4.0]]))
            selector.successor_codebook.copy_(torch.tensor([[0.5], [1.0], [1.5], [2.0]]))

        hidden = torch.tensor(
            [
                [
                    [0.0, 0.0, 0.0, 0.0],
                    [1.0, 0.0, 0.0, 0.0],
                    [2.0, 0.0, 0.0, 0.0],
                    [3.0, 0.0, 0.0, 0.0],
                ]
            ]
        )
        logits = torch.tensor(
            [
                [
                    [0.0, 0.0, 0.0, 0.0],
                    [0.1, 0.0, 3.0, 2.0],
                    [0.1, 3.0, 0.0, 2.0],
                    [3.0, 2.0, 1.0, 0.0],
                ]
            ]
        )
        targets = torch.tensor([[[0, 1, 2, 3]]])
        weights = torch.tensor([[[0.0, 1.0, 0.5, 0.0]]])

        extra_numerator, components = model._extra_training_loss(hidden, logits, targets, weights)

        first_ce = torch.logsumexp(torch.tensor([4.5, 1.0]), dim=0) - 1.0
        second_ce = torch.logsumexp(torch.tensor([7.0, 6.0]), dim=0) - 6.0
        expected_numerator = first_ce + 0.5 * second_ce
        self.assertTrue(torch.allclose(extra_numerator, 0.4 * expected_numerator, atol=1e-6))
        component_numerator, component_denominator = components["selector_loss"]
        self.assertTrue(torch.allclose(component_numerator, expected_numerator, atol=1e-6))
        self.assertEqual(component_denominator.item(), 1.5)

        # 换成 [0,1,0,1] 后连续前缀规则屏蔽最后一槽，损失只剩第一项。
        gap_weights = torch.tensor([[[0.0, 1.0, 0.0, 1.0]]])
        gap_numerator, _ = model._extra_training_loss(hidden, logits, targets, gap_weights)
        self.assertTrue(torch.allclose(gap_numerator, 0.4 * first_ce, atol=1e-6))

    # 实跑小模型 CPU 前后向（无 BlockMask 的 SDPA fallback）。除了 attention/MLP 卷积整体，专查后核侧 base[1] 与投影后半行有梯度，selector 三组权重也要接通。
    # 真实 forward/backward 检查新增卷积和 selector 不只是存在于模型中，而且参与损失图。
    # 冻结 embedding 应无 grad；这些非零断言证明通路接通，不是有限差分梯度正确性验证。
    def test_gradients_reach_convolutions_and_selector(self):
        torch.manual_seed(13)
        result = self.model(**_batch(seed=2))
        self.assertEqual(len(result), 7)
        loss = result[0]
        loss_numerator, loss_denominator = result[-1]
        self.assertTrue(torch.allclose(loss, loss_numerator / loss_denominator.clamp(min=1e-6)))
        loss.backward()

        draft = self.model.draft_model

        # 局部 helper 对一组参数取 any：至少一个有非零梯度即通过，不要求集合中所有参数都非零。
        # 因此外层对后卷积核、投影后半区和每张 selector 码本另作专门断言，缩小漏检范围。
        def has_gradient(parameters):
            return any(
                parameter.grad is not None and parameter.grad.abs().sum() > 0
                for parameter in parameters
            )

        self.assertTrue(has_gradient(draft.layers[0].attention_conv.parameters()))
        self.assertTrue(has_gradient(draft.layers[0].mlp_conv.parameters()))
        self.assertGreater(draft.layers[0].attention_conv.base_kernel.grad[1].abs().sum(), 0)
        self.assertGreater(draft.layers[0].mlp_conv.base_kernel.grad[1].abs().sum(), 0)
        attention_projection_grad = draft.layers[0].attention_conv.kernel_projection.weight.grad
        mlp_projection_grad = draft.layers[0].mlp_conv.kernel_projection.weight.grad
        projection_half = attention_projection_grad.shape[0] // 2
        self.assertGreater(attention_projection_grad[projection_half:].abs().sum(), 0)
        self.assertGreater(mlp_projection_grad[projection_half:].abs().sum(), 0)
        self.assertTrue(has_gradient([draft.candidate_selector.predecessor_codebook]))
        self.assertTrue(has_gradient([draft.candidate_selector.successor_codebook]))
        self.assertTrue(has_gradient(draft.candidate_selector.hidden_projection.parameters()))
        self.assertTrue(has_gradient(draft.context_proj.parameters()))
        self.assertIsNone(draft.embed_tokens.weight.grad)

    # 全屏蔽时总损失、全局合并用分子分母以及 selector 日志的二元组都为零。
    # 保留正常输入尺寸但把监督全部关闭，检查总 loss 与供跨批合并的分子/分母都为零。
    # 分母不伪造为有效 token 数，最终除零保护由模型计算 loss 时处理。
    def test_all_masked_batch_has_zero_losses(self):
        loss, _, _, _, _, components, loss_terms = self.model(**_batch(all_masked=True))

        self.assertEqual(loss.item(), 0.0)
        self.assertEqual(loss_terms[0].item(), 0.0)
        self.assertEqual(loss_terms[1].item(), 0.0)
        selector_numerator, selector_denominator = components["selector_loss"]
        self.assertEqual(selector_numerator.item(), 0.0)
        self.assertEqual(selector_denominator.item(), 0.0)

    # [1,1,16] 输入投到 32 列，先乘倍率 2，再以 0.5*tanh(x/0.5) 压到上限附近；顺序会影响输出。
    # 直接比较 _compute_logits 与显式 F.linear→倍率→tanh 公式，防止两个变换顺序互换。
    # 选大 logits 让 softcap 明显生效；不是只检查最终值落在某个区间。
    def test_logit_scale_and_softcap_are_applied(self):
        self.model.draft_model.config.output_multiplier = 2.0
        self.model.draft_model.config.final_logit_softcapping = 0.5
        hidden = torch.tensor([[[1.0] * 16]])
        lm_head = torch.arange(32 * 16, dtype=torch.float32).reshape(32, 16) / 100

        logits = self.model._compute_logits(hidden, lm_head)

        linear = F.linear(hidden, lm_head) * 2.0
        self.assertTrue(torch.allclose(logits, torch.tanh(linear / 0.5) * 0.5))

    # selector 系数必须是正有限数，0、NaN 和正负无穷均拒绝。
    # 把 0 和非有限 alpha 送进真实构造器要求失败，固定 DFlash2 必须训练 selector 的契约。
    # 未通过令 alpha=0 旁路其辅助头，避免导出一个未训练却在服务中使用的 selector。
    def test_selector_loss_cannot_be_disabled(self):
        for alpha in (0.0, float("nan"), float("inf"), float("-inf")):
            with self.subTest(alpha=alpha):
                with self.assertRaisesRegex(ValueError, "must be positive"):
                    _make_model(selector_loss_alpha=alpha)

    # S=8、anchor=5、窗口 3。slot 0 见 context key 4，slot 2 的位置已走到 7，key 4 落出窗口。
    # 追加列从 8 起编码块槽，slot 2 可见 8、10，因果屏蔽未来槽 11。
    # 直接调用 mask 闭包检查具体 q/kv 对，区分物理 KV 列号和 anchor+offset 的逻辑位置。
    # 同一个 context key 对较早槽可见、较晚槽不可见，体现窗口跟查询位置移动而非只跟 anchor 固定。
    def test_causal_sliding_mask_truth_table(self):
        mask = _create_dflash_mask_mod(
            anchor_positions=torch.tensor([[5]]),
            block_keep_mask=torch.tensor([[True]]),
            ctx_len=8,
            block_size=4,
            is_causal=True,
            sliding_window=3,
        )

        self.assertTrue(mask(0, 0, 0, 4))
        self.assertFalse(mask(0, 0, 2, 4))
        self.assertTrue(mask(0, 0, 2, 8))
        self.assertTrue(mask(0, 0, 2, 10))
        self.assertFalse(mask(0, 0, 2, 11))


class TestDFlash2Export(unittest.TestCase):
    # 真实写本地 config.json 和 pytorch_model.bin，核对 model_type=qwen3、教师深度 12、嵌套捕获层号以及 context_proj→fc 的权重。
    # 同时比较纯配置转换、模型 config_for_serving 与真实落盘 JSON，避免三条导出接口给出不同 schema。
    # 再核对 fc.weight 数值来自 context_proj；本地写读不证明外部推理库已成功加载模型。
    def test_config_exports_official_dflash2_schema(self):
        config = _make_config()
        model = DFlash2DraftModel(config)

        exported = _fixup_export_config(config.to_dict())

        self.assertEqual(exported["model_type"], "qwen3")
        self.assertEqual(exported["architectures"], ["DFlash2DraftModel"])
        self.assertEqual(exported["num_target_layers"], 12)
        self.assertEqual(exported["dflash_config"]["target_layer_ids"], [1, 9])
        self.assertEqual(exported["dflash_config"]["block_size"], 4)
        self.assertEqual(exported["dflash_config"]["conv_kernel_size"], 2)
        self.assertEqual(exported["dflash_config"]["selector_top_k"], 4)
        self.assertEqual(model.config_for_serving(), exported)

        trainer_class = _load_dflash2_trainer()
        trainer = trainer_class.__new__(trainer_class)
        with tempfile.TemporaryDirectory() as output_dir:
            trainer._write_serving_artifacts(model, model.state_dict(), output_dir)
            saved_config = json.loads(Path(output_dir, "config.json").read_text())
            saved_state = torch.load(
                Path(output_dir, "pytorch_model.bin"),
                weights_only=True,
            )
        self.assertEqual(saved_config, exported)
        self.assertTrue(torch.equal(saved_state["fc.weight"], model.context_proj.weight))

        raw_without_draft_depth = config.to_dict()
        target_depth = raw_without_draft_depth["target_num_hidden_layers"]
        raw_without_draft_depth.pop("num_target_layers")
        self.assertEqual(
            _fixup_export_config(raw_without_draft_depth)["num_target_layers"],
            target_depth,
        )

    # 输入 embedding 倍率 2 的服务配置只允许显式 vLLM 导出，否则拒绝；检查产物字段传递。
    # 把非单位倍率写入顶层和嵌套配置，检查默认导出明确拒绝，显式 vLLM 导出保留倍率。
    # 仅验证配置契约，不执行服务端 embedding scaling 数值。
    def test_nonunit_embedding_scale_requires_vllm_export(self):
        config = _make_config()
        config.input_embedding_scale = 2.0
        config.dflash_config["input_embedding_scale"] = 2.0

        with self.assertRaisesRegex(ValueError, "input_embedding_scale"):
            _fixup_export_config(config.to_dict())

        exported = _fixup_export_config(config.to_dict(), export_for_vllm=True)
        self.assertEqual(exported["dflash_config"]["input_embedding_scale"], 2.0)

    # 分别模拟负责写盘的 DP rank 0 和跟随 rank 1；假造 all_gather_object 收到 disk full。
    # rank 0 保留 OSError，rank 1 得 RuntimeError；替身只验证错误传播控制流，不运行真实 Gloo。
    # 分别模拟 writer 与 follower，确保本地磁盘失败不会被其他 rank 当作导出成功。
    # collective 被替换成同步填列表，不覆盖真实网络延迟、rank 掉线或 FSDP 全量参数收集。
    def test_serving_write_errors_reach_every_rank(self):
        trainer_class = _load_dflash2_trainer()
        model = DFlash2DraftModel(_make_config())

        for dp_rank, error_type in (
            (0, OSError),
            (1, RuntimeError),
        ):
            with self.subTest(dp_rank=dp_rank):
                trainer = trainer_class.__new__(trainer_class)
                trainer.args = Namespace(fsdp_strategy="FULL_SHARD")
                trainer.dp_rank = dp_rank
                trainer.draft_model = model
                writer = mock.Mock(side_effect=OSError("disk full") if dp_rank == 0 else None)

                # 把预设的 rank 0 错误写入调用者列表，模拟 all_gather_object 原地填满各 rank 状态。
                # 忽略 local_error/group 的实际通信含义，只为触发生产方法后续的错误传播分支。
                def gather_errors(errors, local_error, group=None):
                    errors[:] = ["OSError: disk full", None]

                method_globals = trainer.save_draft_model_for_serving.__func__.__globals__
                all_gather = mock.Mock(side_effect=gather_errors)
                with (
                    tempfile.TemporaryDirectory() as output_dir,
                    mock.patch.dict(
                        method_globals,
                        {
                            "get_model_state_dict": mock.Mock(return_value=model.state_dict()),
                            "get_gloo_group": mock.Mock(return_value=object()),
                        },
                    ),
                    mock.patch.object(method_globals["dist"], "is_initialized", return_value=True),
                    mock.patch.object(method_globals["dist"], "get_world_size", return_value=2),
                    mock.patch.object(method_globals["dist"], "all_gather_object", all_gather),
                    mock.patch.object(trainer, "_write_serving_artifacts", writer),
                ):
                    with self.assertRaisesRegex(error_type, "disk full"):
                        trainer.save_draft_model_for_serving(output_dir)

                all_gather.assert_called_once()
                self.assertEqual(writer.call_count, 1 if dp_rank == 0 else 0)

    # 只替换 DCP 读取，余下配置、前缀移除、键重命名和 safetensors 写读都走生产代码。
    # 排除教师 embedding，并逐键逐值对照所有其它权重。
    # DCP 来源以带训练前缀的完整 state_dict 替代，真实转换器完成严格加载、命名变换与 safetensors 落盘。
    # 参考独立构建期望键集并逐张量对照，能发现漏键/错重命名，未验证真实分片读取。
    def test_fsdp_conversion_writes_official_serving_artifact(self):
        model = DFlash2DraftModel(_make_config())
        source_state = model.state_dict()
        checkpoint = {
            f"model_state.model.draft_model.{key}": value for key, value in source_state.items()
        }

        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir, "config.json")
            output_dir = Path(temp_dir, "output")
            config_path.write_text(json.dumps(model.config.to_dict()))
            with mock.patch(
                "tools.convert_to_hf._load_fsdp_state_dict",
                return_value=checkpoint,
            ):
                _convert_fsdp_to_hf(str(config_path), "checkpoint", str(output_dir))
            saved_state = load_file(str(output_dir / "model.safetensors"))

        remapped = {}
        for source_key, tensor in source_state.items():
            if source_key == "embed_tokens.weight":
                continue
            target_key = source_key
            for source_prefix, target_prefix in (
                ("context_proj.", "fc."),
                ("context_norm.", "hidden_norm."),
                ("final_norm.", "norm."),
            ):
                if source_key.startswith(source_prefix):
                    target_key = target_prefix + source_key[len(source_prefix) :]
                    break
            remapped[target_key] = tensor

        self.assertEqual(set(saved_state), set(remapped))
        for key, expected_tensor in remapped.items():
            with self.subTest(key=key):
                torch.testing.assert_close(saved_state[key], expected_tensor)

    # 给模拟 DCP 分别删键/加未知键，须在创建输出目录前拒绝。
    # 一个子例删必要键、另一个加未知键，要求严格加载在创建输出目录前失败。
    # 这避免产生外观看似可用却缺卷积/selector 权重的服务产物。
    def test_fsdp_conversion_rejects_incomplete_dflash2_state(self):
        model = DFlash2DraftModel(_make_config())
        state = model.state_dict()
        missing = dict(state)
        missing.pop(next(iter(missing)))
        unexpected = dict(state)
        unexpected["unexpected.weight"] = torch.zeros(1)

        for label, invalid_state in (("missing", missing), ("unexpected", unexpected)):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as temp_dir:
                config_path = Path(temp_dir, "config.json")
                output_dir = Path(temp_dir, "output")
                config_path.write_text(json.dumps(model.config.to_dict()))
                checkpoint = {
                    f"model_state.model.draft_model.{key}": value
                    for key, value in invalid_state.items()
                }
                with mock.patch(
                    "tools.convert_to_hf._load_fsdp_state_dict",
                    return_value=checkpoint,
                ):
                    with self.assertRaises(RuntimeError):
                        _convert_fsdp_to_hf(str(config_path), "checkpoint", str(output_dir))
                self.assertFalse(output_dir.exists())

    # 源缺 embedding 时提供目标模型路径，断言调用正确加载键；替身没有读取教师 embedding 数值。
    # 只删 embedding，并明确传 teacher 路径，使转换器允许通过独立加载补齐这一项。
    # load_embedding 被替换，所以断言是调用参数和分支可达性，不证明加载到了正确权重数值。
    def test_fsdp_conversion_allows_explicit_embedding_override(self):
        model = DFlash2DraftModel(_make_config())
        state = model.state_dict()
        state.pop("embed_tokens.weight")
        checkpoint = {f"model_state.model.draft_model.{key}": value for key, value in state.items()}

        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir, "config.json")
            output_dir = Path(temp_dir, "output")
            config_path.write_text(json.dumps(model.config.to_dict()))
            with (
                mock.patch(
                    "tools.convert_to_hf._load_fsdp_state_dict",
                    return_value=checkpoint,
                ),
                mock.patch.object(DFlash2DraftModel, "load_embedding") as load_embedding,
            ):
                _convert_fsdp_to_hf(
                    str(config_path),
                    "checkpoint",
                    str(output_dir),
                    target_model_path="target-model",
                )

        load_embedding.assert_called_once_with(
            "target-model", embedding_key="model.embed_tokens.weight"
        )

    # 要求裁剪词表时在 DCP 读取前就失败，避免片面的转换产物。
    # 对不支持的裁剪请求要求在读取 checkpoint 前抛错，loader.assert_not_called 限定失败发生的阶段。
    # 这里检查功能边界与避免无用 I/O，不包含词表裁剪算法验证。
    def test_fsdp_conversion_rejects_dflash2_vocab_pruning_before_load(self):
        model = DFlash2DraftModel(_make_config())

        with tempfile.TemporaryDirectory() as temp_dir:
            config_path = Path(temp_dir, "config.json")
            config_path.write_text(json.dumps(model.config.to_dict()))
            loader = mock.Mock()
            with mock.patch("tools.convert_to_hf._load_fsdp_state_dict", loader):
                with self.assertRaisesRegex(ValueError, "DFlash2 vocabulary pruning"):
                    _convert_fsdp_to_hf(
                        str(config_path),
                        "checkpoint",
                        str(Path(temp_dir, "output")),
                        prune_vocab=True,
                    )
            loader.assert_not_called()


if __name__ == "__main__":
    unittest.main()
