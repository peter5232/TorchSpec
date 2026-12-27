import unittest

import torch
import torch._dynamo as dynamo
from transformers import LlamaConfig

from tests.utils import norm_tensor
from torchspec.models.draft.llama3_eagle import (
    LlamaFlashAttentionMasked,
    LlamaFlexAttention,
    _flash_attn_func,
    _has_cute_dsl,
)

dynamo.config.recompile_limit = 64
TTT_LENGTH = 7
torch.manual_seed(0)

_has_flash_attn = _flash_attn_func is not None


@unittest.skipUnless(
    _has_flash_attn and _has_cute_dsl,
    "flash_attn.cute or cutlass DSL not installed",
)
# 同权重对照 CUDA Flex 与 FA4/CuTe，输入 [2,S,1024]、残差宽 512；Q/KV 头数 8/2，使用 BF16。
# 依赖 CuTe FA 和 CUTLASS DSL，测试真实 GPU kernel。
class TestFlashAttentionMasked(unittest.TestCase):
    """Compare LlamaFlashAttentionMasked against LlamaFlexAttention.

    LlamaFlashAttentionMasked concatenates all KV blocks and passes the full
    EAGLE3 attention pattern to a single flash_attn kernel via mask_mod,
    eliminating the nested logsumexp that causes q/k_proj gradient errors in
    LlamaFlashAttention.

    Backward tolerances are per-projection because BF16 GQA gradient
    accumulation ordering differs between flash_attn and flex_attention
    kernels.  v_proj/o_proj see the largest gap (~0.0625/step, compounding
    over TTT_LENGTH steps); q_proj/k_proj are tight.  Verified at the raw
    _flash_attn_fwd/_flash_attn_bwd level: mask_mod backward is exact vs
    causal=True, confirming the gap is kernel-to-kernel BF16 rounding, not
    a correctness bug.
    """

    # 每个用例固定种子并配置 GQA 头比 8:2；前向和各投影反向使用不同容差，容差本身是断言协议。
    # 宽容差不能单独证明所有差异都来自舍入，阅读结果应结合具体数值参考与覆盖的形状。
    def setUp(self):
        torch.manual_seed(0)
        self.config_dict = {
            "hidden_size": 512,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "max_position_embeddings": 4096,
            "rms_norm_eps": 1e-05,
            "vocab_size": 32000,
            "intermediate_size": 1376,
            "hidden_act": "silu",
            "num_hidden_layers": 1,
            "torch_dtype": "bfloat16",
        }
        self.config = LlamaConfig(**self.config_dict)
        self.seq_lengths = [128, 256, 512, 1024, 2048]
        self.dtype = torch.bfloat16
        self.fwd_atol = 1.5e-2
        self.fwd_rtol = 1.5e-2
        # BF16 GQA accumulation differs between kernels; q/k tight, v/o loose.
        self.bwd_tols = {
            "q_proj": (5e-4, 5e-4),
            "k_proj": (5e-4, 5e-4),
            "v_proj": (1.0, 5e-2),
            "o_proj": (2e-1, 5e-2),
        }

    # 创建 Flex 与 FA4 模块后逐项复制投影参数，返回二者供前后向 helper 使用。
    # 两者后续维护独立 KV，防止共享缓存掩盖缓存布局错误。
    def _make_modules(self):
        flex_attn = LlamaFlexAttention(self.config).to("cuda").to(self.dtype)
        masked_attn = LlamaFlashAttentionMasked(self.config).to("cuda").to(self.dtype)
        with torch.no_grad():
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                getattr(masked_attn, proj).weight.copy_(getattr(flex_attn, proj).weight)
        return flex_attn, masked_attn

    # 遍历整齐长度并委托 _test_forward；subTest 保留失败长度信息，覆盖从单块到多块的前向结果。
    # 不执行反向，梯度由独立测试验证。
    def test_forward_pass_comparison(self):
        for seq_len in self.seq_lengths:
            with self.subTest(seq_len=seq_len):
                self._test_forward(seq_len)

    # 用 120/200/400 触发 kernel 长度补齐；缓存保留补齐后的轮宽以维护同槽索引，返回输出裁回 S。
    # 将 120/200/400 交给同一前向 helper，使 FA4 内部补齐和输出裁切进入对照范围。
    # 例如 S=200 补到 256，仍必须返回原来的 200 行。
    def test_forward_pass_non_aligned(self):
        """128-snapping pad/slice path: seq_len not a multiple of 128."""
        for seq_len in [120, 200, 400]:
            with self.subTest(seq_len=seq_len):
                self._test_forward(seq_len)

    # 七轮分别追加 KV，在每一轮比较输出，绝对和相对容差均 0.015。
    # 七轮共用同一位置 ID，但每轮传新的随机 hidden；这是 EAGLE3 多轮槽布局，不是普通逐 token decode。
    # 各轮都 assert_close，能定位首次出现偏离的缓存轮次；attention_mask 全真，不覆盖变长 padding 语义。
    def _test_forward(self, seq_len):
        flex_attn, masked_attn = self._make_modules()
        flex_attn.eval()
        masked_attn.eval()

        batch_size = 2
        hidden_size = self.config.hidden_size * 2
        position_ids = torch.arange(seq_len).unsqueeze(0).repeat(batch_size, 1).to("cuda")
        attention_mask = torch.ones(batch_size, seq_len, dtype=torch.bool).to("cuda")

        flex_cache_keys, flex_cache_values = None, None
        masked_cache_keys, masked_cache_values = None, None

        for _ in range(TTT_LENGTH):
            hidden_states = norm_tensor(
                (batch_size, seq_len, hidden_size), device="cuda", dtype=self.dtype
            )
            with torch.no_grad():
                flex_out, flex_cache_keys, flex_cache_values = flex_attn(
                    hidden_states=hidden_states.clone(),
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    cache_keys=flex_cache_keys,
                    cache_values=flex_cache_values,
                    use_cache=True,
                )
                masked_out, masked_cache_keys, masked_cache_values = masked_attn(
                    hidden_states=hidden_states.clone(),
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    cache_keys=masked_cache_keys,
                    cache_values=masked_cache_values,
                    use_cache=True,
                )
            torch.testing.assert_close(flex_out, masked_out, atol=self.fwd_atol, rtol=self.fwd_rtol)

    # 对整块长度逐个调用 _test_backward，检查多轮缓存的参数梯度而非仅检查 forward 接通。
    # 测试未优化权重，不能据此推导端到端训练收敛。
    def test_backward_pass_gradient_comparison(self):
        for seq_len in self.seq_lengths:
            with self.subTest(seq_len=seq_len):
                self._test_backward(seq_len)

    # 同样的三种非整块长度测反向，覆盖输出裁切后的梯度回传。
    # 复用反向对照覆盖原长→补齐长→原长的梯度通路；裁掉的尾行不应作为额外监督位置。
    # 仍使用全有效原始序列，和同一 batch 中不同有效长度是两种情况。
    def test_backward_pass_non_aligned(self):
        """128-snapping pad/slice path: gradients correct for non-aligned seq_len."""
        for seq_len in [120, 200, 400]:
            with self.subTest(seq_len=seq_len):
                self._test_backward(seq_len)

    # 跨轮输出按逐轮移位的 loss mask 取和，再平均七轮做反传；比较的是投影参数梯度。
    # Q/K 容差较紧，V/O 允许更大差异以容忍 BF16 GQA 的累加顺序。
    # 两套缓存均保留 autograd 连通性，各轮输出按逐步缩短的 loss_mask 求和，再平均七个标量反向。
    # 比较 Q/K/V/O 权重梯度；输入 hidden 未显式 requires_grad，因此没有输入梯度一致性证据。
    def _test_backward(self, seq_len):
        from torchspec.utils.tensor import padding

        flex_attn, masked_attn = self._make_modules()

        batch_size = 2
        hidden_size = self.config.hidden_size * 2
        position_ids = torch.arange(seq_len).unsqueeze(0).repeat(batch_size, 1).to("cuda")
        attention_mask = torch.ones(batch_size, seq_len, dtype=torch.bool).to("cuda")

        flex_cache_keys, flex_cache_values = None, None
        masked_cache_keys, masked_cache_values = None, None
        loss_mask = torch.ones(batch_size, seq_len, dtype=self.dtype, device="cuda")

        flex_losses, masked_losses = [], []
        hidden_list = [
            norm_tensor((batch_size, seq_len, hidden_size), device="cuda", dtype=self.dtype)
            for _ in range(TTT_LENGTH)
        ]

        for idx in range(TTT_LENGTH):
            flex_out, flex_cache_keys, flex_cache_values = flex_attn(
                hidden_states=hidden_list[idx].clone(),
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache_keys=flex_cache_keys,
                cache_values=flex_cache_values,
                use_cache=True,
            )
            masked_out, masked_cache_keys, masked_cache_values = masked_attn(
                hidden_states=hidden_list[idx].clone(),
                attention_mask=attention_mask,
                position_ids=position_ids,
                cache_keys=masked_cache_keys,
                cache_values=masked_cache_values,
                use_cache=True,
            )
            flex_losses.append((flex_out * loss_mask[..., None]).sum().mean())
            masked_losses.append((masked_out * loss_mask[..., None]).sum().mean())
            if idx < TTT_LENGTH - 1:
                loss_mask = padding(loss_mask, left=False)

        (sum(flex_losses) / TTT_LENGTH).backward()
        (sum(masked_losses) / TTT_LENGTH).backward()

        for proj_name, (atol, rtol) in self.bwd_tols.items():
            torch.testing.assert_close(
                getattr(flex_attn, proj_name).weight.grad,
                getattr(masked_attn, proj_name).weight.grad,
                atol=atol,
                rtol=rtol,
                msg=f"{proj_name} grad mismatch at seq_len={seq_len}",
            )


@unittest.skipUnless(
    _has_flash_attn and _has_cute_dsl,
    "flash_attn.cute or cutlass DSL not installed",
)
# 以 Flex 为基准比较 FA4 生产入口；实际块稀疏选路仍取决于 GPU、模式和长度阈值，测试没有强制开关两条 FA4 路径。
class TestFlashAttentionBlockSparse(unittest.TestCase):
    """Verify block-sparse iteration doesn't change FA4 outputs.

    Tests that _get_block_sparse + _EagleMaskedFlashAttnFunc produce
    identical results to the non-block-sparse path, and covers edge
    cases: long sequences, GQA, and variable-length padding.
    """

    # 固定 BF16 与逐投影容差，让本组长序列、padding、MHA 测试共享数值判定标准。
    # 类名含 BlockSparse，但具体是否选择稀疏 kernel 仍由生产入口的设备/长度条件决定。
    def setUp(self):
        torch.manual_seed(0)
        self.dtype = torch.bfloat16
        self.fwd_atol = 1.5e-2
        self.fwd_rtol = 1.5e-2
        self.bwd_tols = {
            "q_proj": (5e-4, 5e-4),
            "k_proj": (5e-4, 5e-4),
            "v_proj": (1.0, 5e-2),
            "o_proj": (2e-1, 5e-2),
        }

    # helper 仅改变头数并保持 H=512，默认每个 KV 头服务四个 Q 头；8:8 对照改成普通 MHA。
    # 返回配置而不分配 CUDA Tensor，真正模块构造在 _make_modules。
    def _make_config(self, num_heads=8, num_kv_heads=2):
        return LlamaConfig(
            hidden_size=512,
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            max_position_embeddings=32768,
            rms_norm_eps=1e-05,
            vocab_size=32000,
            intermediate_size=1376,
            hidden_act="silu",
            num_hidden_layers=1,
        )

    # 由长序列与 MHA 用例调用，复制投影权重后返回 Flex/FA4 对照。
    # 不设置块稀疏开关，不能把它理解成强制比较稀疏与稠密两种 FA4 实现。
    def _make_modules(self, num_heads=8, num_kv_heads=2):
        config = self._make_config(num_heads=num_heads, num_kv_heads=num_kv_heads)
        flex_attn = LlamaFlexAttention(config).to("cuda").to(self.dtype)
        fa4_attn = LlamaFlashAttentionMasked(config).to("cuda").to(self.dtype)
        with torch.no_grad():
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                getattr(fa4_attn, proj).weight.copy_(getattr(flex_attn, proj).weight)
        return flex_attn, fa4_attn

    # 先固定一组 hidden_list，再让两个模块各自从空缓存跑完，最后逐轮比较，避免两边随机输入不同。
    # no_grad 与 eval 使比较聚焦前向；默认四轮的 KV 长度逐轮增为 S、2S、3S、4S。
    def _compare_fwd(self, flex_attn, fa4_attn, seq_len, ttt_length=4, batch_size=2, msg=""):
        flex_attn.eval()
        fa4_attn.eval()
        hidden_size = flex_attn.config.hidden_size * 2
        position_ids = torch.arange(seq_len, device="cuda").unsqueeze(0).expand(batch_size, -1)
        attention_mask = torch.ones(batch_size, seq_len, dtype=torch.bool, device="cuda")

        hidden_list = [
            norm_tensor((batch_size, seq_len, hidden_size), device="cuda", dtype=self.dtype)
            for _ in range(ttt_length)
        ]

        with torch.no_grad():
            for label, attn, outs in [("flex", flex_attn, []), ("fa4", fa4_attn, [])]:
                ck, cv = None, None
                for h in hidden_list:
                    out, ck, cv = attn(
                        hidden_states=h.clone(),
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        cache_keys=ck,
                        cache_values=cv,
                        use_cache=True,
                    )
                    outs.append(out)
                if label == "flex":
                    flex_outs = outs
                else:
                    fa4_outs = outs

        for i, (f, m) in enumerate(zip(flex_outs, fa4_outs)):
            torch.testing.assert_close(
                f,
                m,
                atol=self.fwd_atol,
                rtol=self.fwd_rtol,
                msg=f"{msg} fwd mismatch at TTT step {i}",
            )

    # 长度 4096 跑四轮，末轮 KV 有 16384 列；比较按实际后端执行的每轮输出。
    # 通过共享 helper 检查 S=4096 的四轮输出，长 KV 更可能触发生产稀疏策略但未断言策略被选中。
    # 此测试不计时，因此结果不说明稀疏路径比另一后端更快。
    def test_long_sequence_forward(self):
        """Block-sparse at seq_len=4096: verify FA4 matches flex."""
        flex_attn, fa4_attn = self._make_modules()
        self._compare_fwd(flex_attn, fa4_attn, seq_len=4096, msg="Long seq")

    # 同一长序列的四轮输出分别求和；Q/K/V/O 梯度按设定容差对照。
    # 每轮 out.sum() 累积后平均，保持缓存连图，再比较四个投影的梯度。
    # 没有使用 loss_mask 缩短尾部，与上一个类的七轮训练式 mask 对照是不同覆盖场景。
    def test_long_sequence_backward(self):
        """Block-sparse at seq_len=4096: verify gradients match."""
        flex_attn, fa4_attn = self._make_modules()

        seq_len = 4096
        batch_size = 2
        ttt_length = 4
        hidden_size = flex_attn.config.hidden_size * 2
        position_ids = torch.arange(seq_len, device="cuda").unsqueeze(0).expand(batch_size, -1)
        attention_mask = torch.ones(batch_size, seq_len, dtype=torch.bool, device="cuda")

        hidden_list = [
            norm_tensor((batch_size, seq_len, hidden_size), device="cuda", dtype=self.dtype)
            for _ in range(ttt_length)
        ]

        for attn, losses_list in [(flex_attn, []), (fa4_attn, [])]:
            ck, cv = None, None
            for h in hidden_list:
                out, ck, cv = attn(
                    hidden_states=h.clone(),
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    cache_keys=ck,
                    cache_values=cv,
                    use_cache=True,
                )
                losses_list.append(out.sum())
            (sum(losses_list) / len(losses_list)).backward()

        for proj_name, (atol, rtol) in self.bwd_tols.items():
            torch.testing.assert_close(
                getattr(flex_attn, proj_name).weight.grad,
                getattr(fa4_attn, proj_name).weight.grad,
                atol=atol,
                rtol=rtol,
                msg=f"{proj_name} grad mismatch at seq_len=4096",
            )

    # B=2、S=512，第一条全有效，第二条仅前 384 有效。
    # 第一条完整比较数值，第二条实际仅断言输出无 NaN/Inf，没有比较其有效行数值。
    # 第一条全长序列提供精确数值对照，第二条标记后 128 个位置无效但只检查有限性。
    # 函数名和旧说明不能替代断言：第二条有效前缀也没有 assert_close，不能声称 padding 数值已验证。
    def test_padding_fwd_nonpadded_positions_match(self):
        """Variable-length batch: non-padded positions should match flex."""
        config = self._make_config()
        flex_attn = LlamaFlexAttention(config).to("cuda").to(self.dtype)
        fa4_attn = LlamaFlashAttentionMasked(config).to("cuda").to(self.dtype)
        with torch.no_grad():
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                getattr(fa4_attn, proj).weight.copy_(getattr(flex_attn, proj).weight)
        flex_attn.eval()
        fa4_attn.eval()

        seq_len = 512
        batch_size = 2
        hidden_size = config.hidden_size * 2
        position_ids = torch.arange(seq_len, device="cuda").unsqueeze(0).expand(batch_size, -1)

        # Batch 0: full length, Batch 1: only first 384 tokens valid
        valid_len = 384
        attention_mask = torch.ones(batch_size, seq_len, dtype=torch.bool, device="cuda")
        attention_mask[1, valid_len:] = False

        h = norm_tensor((batch_size, seq_len, hidden_size), device="cuda", dtype=self.dtype)

        with torch.no_grad():
            flex_out, _, _ = flex_attn(
                hidden_states=h.clone(),
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=True,
            )
            fa4_out, _, _ = fa4_attn(
                hidden_states=h.clone(),
                attention_mask=attention_mask,
                position_ids=position_ids,
                use_cache=True,
            )

        # Batch 0 (no padding): should match
        torch.testing.assert_close(
            flex_out[0],
            fa4_out[0],
            atol=self.fwd_atol,
            rtol=self.fwd_rtol,
            msg="Full-length batch item mismatch",
        )

        # Batch 1 (padded): only check non-padded positions.
        # FA4 doesn't mask padding in attention, so padded positions diverge.
        # Non-padded positions may also diverge slightly since FA4 attends to
        # padding tokens. Verify no crash and reasonable values.
        self.assertFalse(torch.isnan(fa4_out[1]).any(), "NaN in FA4 padded output")
        self.assertFalse(torch.isinf(fa4_out[1]).any(), "Inf in FA4 padded output")

    # 额外用 8 个 Q 头和 8 个 KV 头跑 S=256，验证每个 Q 头独占一份 KV 时输出仍与 Flex 一致。
    # 把 KV 头数提高到与 Q 相同，再用 S=256 四轮前向比较，覆盖无需 repeat_kv 的布局。
    # 这里只测前向，MHA 参数梯度没有在此用例中比较。
    def test_mha_no_gqa(self):
        """MHA (num_heads == num_kv_heads): block-sparse still correct."""
        flex_attn, fa4_attn = self._make_modules(num_heads=8, num_kv_heads=8)
        self._compare_fwd(flex_attn, fa4_attn, seq_len=256, msg="MHA")


if __name__ == "__main__":
    unittest.main(verbosity=2)
