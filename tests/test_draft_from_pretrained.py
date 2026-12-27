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

"""``save_pretrained`` / ``from_pretrained`` round trip for every draft family.

No draft calls ``post_init()``, where Transformers 5.x populates
``all_tied_weights_keys``, so without the base classes declaring it empty every
one of these loads dies with an ``AttributeError``.
"""

import tempfile
import unittest

import torch

from torchspec.models.draft.auto import AutoDraftModelConfig, AutoEagle3DraftModel
from torchspec.models.draft.base import Eagle3DraftModel
from torchspec.models.draft.dflash import DFlashDraftModel

_LLAMA_EAGLE3 = {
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

_DEEPSEEK_EAGLE3 = {
    "architectures": ["Eagle3DeepseekV2ForCausalLM"],
    "model_type": "deepseek_v3",
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 1,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "vocab_size": 128,
    "draft_vocab_size": 64,
    "q_lora_rank": 48,
    "kv_lora_rank": 32,
    "qk_nope_head_dim": 16,
    "qk_rope_head_dim": 8,
    "v_head_dim": 16,
    "max_position_embeddings": 256,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
    "pad_token_id": 0,
    "tie_word_embeddings": False,
    "n_routed_experts": 1,
    "n_shared_experts": 0,
    "first_k_dense_replace": 0,
    "num_experts_per_tok": 1,
}

_DFLASH = {
    "architectures": ["DFlashDraftModel"],
    "model_type": "dflash",
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 1,
    "num_attention_heads": 4,
    "num_key_value_heads": 2,
    "vocab_size": 128,
    "max_position_embeddings": 256,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
    "num_target_layers": 2,
    "target_hidden_size": 64,
    "target_num_hidden_layers": 12,
    "mask_token_id": 127,
}

_DSPARK = {
    **_DFLASH,
    "architectures": ["Qwen3DSparkModel"],
    "model_type": "qwen3_dspark",
    "markov_rank": 16,
    "markov_head_type": "vanilla",
    "enable_confidence_head": True,
    "confidence_head_with_markov": True,
}

DRAFT_FAMILIES = {
    "llama_eagle3": _LLAMA_EAGLE3,
    "deepseek_eagle3": _DEEPSEEK_EAGLE3,
    "dflash": _DFLASH,
    "dspark": _DSPARK,
}


# 四套缩小配置经真实 Auto 分发到相应模型，统一 FP32；EAGLE 两套输入词表 128、输出词表 64，方便区分 embedding/head。
def _build(config_dict):
    config = AutoDraftModelConfig.from_dict(config_dict)
    return AutoEagle3DraftModel.from_config(config, torch_dtype=torch.float32)


# Transformers 5 在 post_init 中通常填绑定表，草稿自己构造模块，因此显式空表是这里依赖的加载约定。
class TestTiedWeightsKeysDeclared(unittest.TestCase):
    # 直接检查两个基类的 HF 兼容声明；这是结构约定测试，真正加载行为由下方四家族 save/from_pretrained 往返测试覆盖。
    def test_base_classes_declare_an_empty_mapping(self):
        self.assertEqual(Eagle3DraftModel.all_tied_weights_keys, {})
        self.assertEqual(DFlashDraftModel.all_tied_weights_keys, {})

    # 用 Auto 工厂创建四个真实草稿，确认各自继承空绑定映射；此断言不等价于权重已经成功恢复。
    def test_every_family_exposes_the_mapping(self):
        for name, config_dict in DRAFT_FAMILIES.items():
            with self.subTest(family=name):
                model = _build(config_dict)
                self.assertEqual(model.all_tied_weights_keys, {})


class TestFromPretrainedRoundTrip(unittest.TestCase):
    # 每个家族都实际写入并重读临时目录；用原 config 分派并逐键逐元素精确比较，确保参数与 buffer 都能恢复。
    # 这是本地 HF 保存接口的往返，与训练 DCP 及推理发布格式的验证分开。
    def test_round_trip_preserves_every_parameter(self):
        for name, config_dict in DRAFT_FAMILIES.items():
            with self.subTest(family=name):
                model = _build(config_dict)
                with tempfile.TemporaryDirectory() as tmpdir:
                    model.save_pretrained(tmpdir)
                    reloaded = AutoEagle3DraftModel.from_pretrained(
                        tmpdir, config=model.config, torch_dtype=torch.float32
                    )

                original = model.state_dict()
                restored = reloaded.state_dict()
                self.assertEqual(sorted(original), sorted(restored))
                for key, value in original.items():
                    self.assertTrue(
                        torch.equal(value, restored[key]),
                        msg=f"{name}: {key} changed across the round trip",
                    )

    # Llama 小模型的 embedding 是 [128,64]、head 是 [64,64]。对象不同且几何不同，空绑定表与该实例一致。
    def test_embeddings_are_not_tied_to_the_lm_head(self):
        # Empty is only the correct mapping while this holds.
        model = _build(_LLAMA_EAGLE3)
        self.assertIsNot(model.embed_tokens.weight, model.lm_head.weight)
        self.assertNotEqual(model.embed_tokens.weight.shape, model.lm_head.weight.shape)


if __name__ == "__main__":
    unittest.main()
