"""Published DFlash backbone initialization for DFlash2 finetuning."""

import pytest
import torch
from safetensors.torch import save_file

from torchspec.models.draft.dflash2 import DFlash2Config, DFlash2DraftModel
from torchspec.models.draft.keymap import to_export_keys
from torchspec.training.checkpoint import load_initial_dflash_weights


# 构造 H=16、V=32 的单层 DFlash2，供临时 safetensors 回读；两个教师特征层是 [1,3]，block=16。
def model():
    return DFlash2DraftModel(
        DFlash2Config(
            hidden_size=16,
            intermediate_size=32,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=1,
            vocab_size=32,
            max_position_embeddings=64,
            num_target_layers=4,
            target_layer_ids=[1, 3],
            block_size=16,
            conv_group_size=4,
            selector_rank=4,
            selector_top_k=4,
            mask_token_id=31,
        )
    )


# 用本地模型生成模拟发布权重：移除 embedding、卷积和 selector，共享参数加 0.125，让加载后的变化可逐元素核对。
def plain_weights(draft):
    return to_export_keys(
        {
            k: v.clone() + 0.125
            for k, v in draft.state_dict().items()
            if k != "embed_tokens.weight"
            and ".attention_conv." not in k
            and ".mlp_conv." not in k
            and not k.startswith("candidate_selector.")
        }
    )


# 共享 backbone 应精确变为旧值+0.125；教师单独初始化的 embedding 及缺失的新增模块保留接收端初值。
def test_shared_weights_loaded_new_modules_retained(tmp_path):
    draft = model()
    before = {k: v.clone() for k, v in draft.state_dict().items()}
    weights = plain_weights(draft)
    path = tmp_path / "model.safetensors"
    save_file(weights, path)
    load_initial_dflash_weights(draft, str(path))
    after = draft.state_dict()
    for key in before:
        if (
            key == "embed_tokens.weight"
            or ".attention_conv." in key
            or ".mlp_conv." in key
            or key.startswith("candidate_selector.")
        ):
            assert torch.equal(after[key], before[key])
        else:
            assert torch.equal(after[key], before[key] + 0.125)
    # 新卷积的基础核只保留 offset=0 的单位系数，动态核初始化为零，因此前后卷积各自是恒等映射。用 [1,16,16] 的一整个块分别调用 prepare 和 finish，两侧均应精确等于 x。
    conv = draft.layers[0].attention_conv
    x = torch.randn(1, 16, 16)
    prepared, kernel = conv.prepare(x)
    assert torch.equal(prepared, x)
    assert torch.equal(conv.finish(x, kernel), x)


@pytest.mark.parametrize(
    "fault", ["missing_backbone", "bad_shape", "unexpected", "partial_dflash2"]
)
# 四类拒绝分别是缺 backbone 键、fc 首维缩为 1、未知键，以及只提供 selector 的一个子权重。
# 新增模块只能整组存在或整组省略，这里的异常类型是该入口的 ValueError。
def test_reject_incomplete_or_incompatible_weights(tmp_path, fault):
    draft = model()
    weights = plain_weights(draft)
    if fault == "missing_backbone":
        del weights["fc.weight"]
    elif fault == "bad_shape":
        weights["fc.weight"] = weights["fc.weight"][:1]
    elif fault == "unexpected":
        weights["unknown.weight"] = torch.ones(1)
    else:
        weights["candidate_selector.hidden_projection.weight"] = (
            draft.candidate_selector.hidden_projection.weight.detach().clone()
        )
    path = tmp_path / "model.safetensors"
    save_file(weights, path)
    with pytest.raises(ValueError):
        load_initial_dflash_weights(draft, str(path))


# 保存包含全部新增参数的 checkpoint（embedding 仍可缺），验证 selector 的 predecessor codebook 从发布端恢复；这里只逐值核对这一项。
def test_complete_dflash2_checkpoint_loads_selector(tmp_path):
    draft = model()
    weights = to_export_keys(
        {k: v.clone() for k, v in draft.state_dict().items() if k != "embed_tokens.weight"}
    )
    path = tmp_path / "model.safetensors"
    save_file(weights, path)
    other = model()
    load_initial_dflash_weights(other, str(path))
    assert torch.equal(
        other.candidate_selector.predecessor_codebook, draft.candidate_selector.predecessor_codebook
    )
