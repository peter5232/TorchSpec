from unittest.mock import patch

import torch

import torchspec.models.draft.llama3_eagle as llama3_eagle
from torchspec.models.draft.llama3_eagle import _EagleMaskedFlashAttnFunc


def test_flash_attn_fwd_tolerates_trailing_returns():
    """Regression for #170.

    The CUTE ``_flash_attn_fwd`` returns more than ``(out, lse)``, which broke
    the rigid ``out, lse = _flash_attn_fwd(...)`` unpack. The fix unpacks with
    ``out, lse, *_rest`` so trailing returns are tolerated.
    """
    # 四维输入按 [B,S,H,D]=[1,8,2,8] 排列；替身的 LSE 是 [B,H,S]=[1,2,8]。
    q = torch.randn(1, 8, 2, 8)
    k = torch.randn(1, 8, 2, 8)
    v = torch.randn(1, 8, 2, 8)

    # 替代缺少 GPU/CuTe 环境的底层 forward，故意多返回字符串项；只验证包装器能容忍新增返回值，不模拟注意力数学。
    def fake_fwd(*args, **kwargs):
        # Mimic CUTE returning a trailing value beyond (out, lse).
        return torch.randn_like(q), torch.randn(1, 2, 8), "extra_return"

    # 绕过 CUTE kernel 和稀疏表构造，只运行自定义 autograd 的 Python forward 包装。
    # 第三个返回值故意使用字符串，能检查解包容忍尾部返回；shape 断言没有检验真实注意力数值或反传。
    with (
        patch.object(llama3_eagle, "_flash_attn_fwd", fake_fwd),
        patch.object(llama3_eagle, "_get_block_sparse", return_value=None),
    ):
        out = _EagleMaskedFlashAttnFunc.apply(
            q,
            k,
            v,
            mask_mod_cute=None,
            mask_mod_flex=None,
            softmax_scale=1.0,
            max_seq_len=8,
            aux_tensors=None,
        )

    assert isinstance(out, torch.Tensor)
    assert out.shape == q.shape
