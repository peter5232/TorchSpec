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

"""Tests that a draft's rotary base is the one its config declares.

transformers 5.x moved `rope_theta` from a top-level config attribute into
`rope_parameters`, which silently reduced every affected draft to the library
default of 10000 while its config advertised something else. The sweep over
`configs/draft_models/` is the part that fails if a future release moves the
field again.
"""

import glob
import json
import os
import unittest

from transformers import LlamaConfig
from transformers.models.deepseek_v3.configuration_deepseek_v3 import DeepseekV3Config

from torchspec.config.utils import resolve_rope_theta
from torchspec.models.draft.auto import AutoDraftModelConfig
from torchspec.models.draft.deepseek_eagle import DeepSeekMLAAttention
from torchspec.models.draft.dflash import DFlashAttention, DFlashConfig
from torchspec.models.draft.llama3_eagle import LlamaAttention

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DRAFT_CONFIG_DIR = os.path.join(REPO_ROOT, "configs", "draft_models")

YARN = {
    "rope_type": "yarn",
    "factor": 32.0,
    "original_max_position_embeddings": 64,
    "beta_fast": 32,
    "beta_slow": 1,
    "mscale": 1.0,
    "mscale_all_dim": 1.0,
}


# 从 JSON 原文提取声明供比对，防止让配置对象自身决定期望值，进而掩盖字段迁移时丢失 theta 的问题。
def _declared_theta(raw):
    """The base a config file asks for, from wherever the file happens to put it."""
    block = raw.get("rope_parameters") or raw.get("rope_scaling") or {}
    nested = block.get("rope_theta")
    return nested if nested is not None else raw.get("rope_theta")


# DFlash 的独立 config 仍用顶层值，Transformers 5 的 LlamaConfig 把值移进 rope_parameters。
# 分别检查 50000、1000000，以及无声明时默认 10000 或显式请求 None。
class TestResolveRopeTheta(unittest.TestCase):
    # DFlashConfig 仍保留顶层50000，调用 resolve_rope_theta 应取它；这是旧字段布局的兼容路径。
    def test_prefers_top_level_attribute(self):
        cfg = DFlashConfig(rope_theta=50000.0)
        self.assertEqual(resolve_rope_theta(cfg), 50000.0)

    # LlamaConfig 把1000000迁入嵌套字段后，先确认顶层缺失，再检查解析器仍得到该值，防止退回10000。
    def test_falls_back_to_rope_parameters(self):
        # transformers 5.x absorbs a top-level rope_theta into rope_parameters,
        # leaving no attribute for the naive read to find.
        cfg = LlamaConfig(rope_theta=1000000.0)
        self.assertIsNone(getattr(cfg, "rope_theta", None))
        self.assertEqual(resolve_rope_theta(cfg), 1000000.0)

    # 删除 DFlash 顶层 theta 造出无声明配置；分别检查默认10000和调用者显式 default=None 都得到保留。
    def test_default_when_declared_nowhere(self):
        cfg = DFlashConfig()
        del cfg.rope_theta
        self.assertEqual(resolve_rope_theta(cfg), 10000.0)
        self.assertIsNone(resolve_rope_theta(cfg, default=None))

    # 手工制造顶层 10000 与内层 1000000 的冲突。相同 shape 仍会生成不同位置频率，因此要求报错。
    def test_conflicting_values_are_refused(self):
        cfg = LlamaConfig(rope_theta=1000000.0)
        cfg.rope_theta = 10000.0  # stale legacy value left beside the block
        with self.assertRaisesRegex(ValueError, "Conflicting rope_theta"):
            resolve_rope_theta(cfg)


# 遍历仓库真实草稿 JSON，经生产 AutoDraftModelConfig 读回后核对原始声明；无声明的子测试走 skip。
class TestShippedDraftConfigs(unittest.TestCase):
    """Every config in configs/draft_models/ must resolve to the base it declares."""

    # 用真实 JSON 原文作预期，经过 AutoDraftModelConfig 再解析；避免只测手造对象而漏掉 Transformers 配置转换造成的字段丢失。
    def test_declared_theta_is_what_resolves(self):
        paths = sorted(glob.glob(os.path.join(DRAFT_CONFIG_DIR, "*.json")))
        self.assertGreater(len(paths), 0, "no draft configs found")
        for path in paths:
            with self.subTest(config=os.path.basename(path)):
                declared = _declared_theta(json.load(open(path)))
                if declared is None:
                    self.skipTest("config declares no rope_theta")
                cfg = AutoDraftModelConfig.from_file(path)
                self.assertEqual(resolve_rope_theta(cfg), float(declared))


# 直接构造三种 attention，确保解析出的值真正交给 rotary_emb。
# Llama YaRN、DeepSeek MLA YaRN、DFlash 分别需使用 1000000、50000、1000000；不执行 attention forward。
class TestAttentionUsesResolvedTheta(unittest.TestCase):
    """Each rotary construction path must reach the resolved base, not the default."""

    # 以64宽小 Llama 和完整 YaRN 参数构造真实 attention；检查 rotary.base 接到1000000，验证配置解析与构造器的连接。
    def test_llama_yarn_path(self):
        cfg = LlamaConfig(
            hidden_size=64,
            num_attention_heads=4,
            num_key_value_heads=4,
            max_position_embeddings=2048,
            rope_theta=1000000.0,
            rope_parameters=dict(YARN),
        )
        cfg.target_hidden_size = 64
        self.assertEqual(LlamaAttention(cfg).rotary_emb.base, 1000000.0)

    # MLA 用独立 rope/nope 维与50000底数；断言共享 rotary 构造器没有因为低秩注意力路径而忽略 theta。
    def test_deepseek_mla_yarn_path(self):
        cfg = DeepseekV3Config(
            hidden_size=64,
            num_attention_heads=4,
            q_lora_rank=32,
            kv_lora_rank=16,
            qk_nope_head_dim=16,
            qk_rope_head_dim=8,
            v_head_dim=16,
            max_position_embeddings=2048,
            rope_theta=50000.0,
            rope_parameters=dict(YARN),
        )
        self.assertEqual(DeepSeekMLAAttention(cfg).rotary_emb.base, 50000.0)

    # DFlash 两个 KV 头配四个 Q 头、theta=1000000；检查其独立 rotary 类同样采用生产解析值。
    def test_dflash_path(self):
        cfg = DFlashConfig(
            hidden_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            max_position_embeddings=512,
            rope_theta=1000000.0,
        )
        self.assertEqual(DFlashAttention(cfg).rotary_emb.base, 1000000.0)


if __name__ == "__main__":
    unittest.main()
