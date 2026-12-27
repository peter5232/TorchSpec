from types import SimpleNamespace

from torchspec.config.utils import generate_draft_model_config


# 用替身 AutoConfig 与 tokenizer 隔离 Hugging Face I/O，走真实配置生成函数。
# 目标文本配置的最大长度 262144、theta 5000000 和已完整的 YaRN 参数都应原样进入草稿配置。
def test_generate_draft_model_config_preserves_rope_fields(monkeypatch):
    rope_scaling = {
        "type": "yarn",
        "factor": 64.0,
        "original_max_position_embeddings": 4096,
        "beta_fast": 32.0,
        "beta_slow": 1.0,
        "mscale": 1.0,
        "mscale_all_dim": 1.0,
    }
    text_config = SimpleNamespace(
        vocab_size=32000,
        hidden_size=4096,
        num_attention_heads=32,
        num_key_value_heads=8,
        intermediate_size=14336,
        max_position_embeddings=262144,
        rope_theta=5000000,
        rope_scaling=rope_scaling,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        bos_token_id=1,
        eos_token_id=2,
        torch_dtype="bfloat16",
    )
    target_config = SimpleNamespace(text_config=text_config)

    class DummyTokenizer:
        # 模拟 tokenizer 的32000词长度以满足配置生成入口；只替代外部 tokenizer I/O，RoPE 字段处理仍运行生产逻辑。
        def __len__(self):
            return 32000

    monkeypatch.setattr(
        "torchspec.config.utils.AutoConfig.from_pretrained",
        lambda *args, **kwargs: target_config,
    )
    monkeypatch.setattr(
        "torchspec.config.utils.AutoTokenizer.from_pretrained",
        lambda *args, **kwargs: DummyTokenizer(),
    )

    draft_config = generate_draft_model_config("dummy-model")

    assert draft_config["max_position_embeddings"] == 262144
    assert draft_config["rope_theta"] == 5000000
    assert draft_config["rope_scaling"] == rope_scaling


# 生成后把源字典 factor 改成 999。草稿仍应保留 8，避免后续改目标配置时连带改变草稿的频率。
def test_generate_draft_model_config_copies_rope_scaling(monkeypatch):
    rope_scaling = {"type": "yarn", "factor": 8.0, "original_max_position_embeddings": 8192}
    text_config = SimpleNamespace(
        vocab_size=32000,
        hidden_size=2048,
        num_attention_heads=16,
        num_key_value_heads=4,
        intermediate_size=8192,
        max_position_embeddings=65536,
        rope_theta=1000000,
        rope_scaling=rope_scaling,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        bos_token_id=1,
        eos_token_id=2,
        torch_dtype="bfloat16",
    )
    target_config = SimpleNamespace(text_config=text_config)

    class DummyTokenizer:
        # 返回与目标配置相同词表大小，排除扩词表差异；此测试的唯一扰动是生成后修改原 rope 字典。
        def __len__(self):
            return 32000

    monkeypatch.setattr(
        "torchspec.config.utils.AutoConfig.from_pretrained",
        lambda *args, **kwargs: target_config,
    )
    monkeypatch.setattr(
        "torchspec.config.utils.AutoTokenizer.from_pretrained",
        lambda *args, **kwargs: DummyTokenizer(),
    )

    draft_config = generate_draft_model_config("dummy-model")
    rope_scaling["factor"] = 999.0

    assert draft_config["rope_scaling"]["factor"] == 8.0


# 仍用 8192 × 8 的目标扩展例子，这次验证缺省补齐项：beta_fast=32、beta_slow=1、mscale=1、mscale_all_dim=0。
# 只检查字典归一化的输出，未构造旋转表或比较长上下文效果。
def test_generate_draft_model_config_fills_yarn_defaults(monkeypatch):
    rope_scaling = {"type": "yarn", "factor": 8.0, "original_max_position_embeddings": 8192}
    text_config = SimpleNamespace(
        vocab_size=32000,
        hidden_size=2048,
        num_attention_heads=16,
        num_key_value_heads=4,
        intermediate_size=8192,
        max_position_embeddings=65536,
        rope_theta=1000000,
        rope_scaling=rope_scaling,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        bos_token_id=1,
        eos_token_id=2,
        torch_dtype="bfloat16",
    )
    target_config = SimpleNamespace(text_config=text_config)

    class DummyTokenizer:
        # 给生成器稳定词表长度，使断言聚焦缺省 YaRN 参数补齐；不执行真实分词。
        def __len__(self):
            return 32000

    monkeypatch.setattr(
        "torchspec.config.utils.AutoConfig.from_pretrained",
        lambda *args, **kwargs: target_config,
    )
    monkeypatch.setattr(
        "torchspec.config.utils.AutoTokenizer.from_pretrained",
        lambda *args, **kwargs: DummyTokenizer(),
    )

    draft_config = generate_draft_model_config("dummy-model")

    assert draft_config["rope_scaling"]["beta_fast"] == 32.0
    assert draft_config["rope_scaling"]["beta_slow"] == 1.0
    assert draft_config["rope_scaling"]["mscale"] == 1.0
    assert draft_config["rope_scaling"]["mscale_all_dim"] == 0.0
