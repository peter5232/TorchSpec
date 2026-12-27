import unittest

import torch
import torch._dynamo as dynamo
from torch.nn.attention.flex_attention import create_block_mask
from transformers import LlamaConfig

import torchspec.models.draft.llama3_eagle as llama_mod
from tests.utils import norm_tensor
from torchspec.models.draft.base import prepare_decoder_attention_mask
from torchspec.models.draft.llama3_eagle import (
    LlamaAttention,
    LlamaFlashAttention,
    LlamaFlexAttention,
)
from torchspec.models.ops.flex_attention import (
    compile_friendly_create_block_mask,
    compile_friendly_flex_attention,
    generate_eagle3_mask,
)
from torchspec.utils.tensor import padding

dynamo.config.recompile_limit = 64
TTT_LENGTH = 7
torch.manual_seed(0)

try:
    from flash_attn import flash_attn_func as standard_flash_attn_func
except ImportError:
    standard_flash_attn_func = None


# 真实 CUDA FP32；B=2、H=128、8 个 Q 头和 2 个 KV 头，输入 [2,S,256] 投影为 [2,S,128] 输出。
# S 覆盖 128 到 2048 含非整块长度。两后端复制同一组 Q/K/V/O 参数，缓存各自逐轮构建。
class TestFlexAttention(unittest.TestCase):
    # unittest 每个测试重新设置种子和小模型配置，固定权重抽样以减少后端比较噪声；长度列表同时覆盖 128 整块与尾块。
    # 这里只定义配置，实际 CUDA 模型在 helper 内创建，不是加载真实语言模型权重。
    def setUp(self):
        torch.manual_seed(0)
        self.config_dict = {
            "hidden_size": 128,
            "num_attention_heads": 8,
            "num_key_value_heads": 2,
            "max_position_embeddings": 4096,
            "rms_norm_eps": 1e-05,
            "vocab_size": 32000,
            "intermediate_size": 688,
            "hidden_act": "silu",
            "num_hidden_layers": 1,
            "torch_dtype": "float32",
        }
        self.config = LlamaConfig(**self.config_dict)

        self.seq_lengths = [128, 200, 256, 300, 512, 800, 1024, 2048]
        self.dtype = torch.float32

    # 对每个长度调用同一个前向对照 helper，subTest 让失败报告指出具体 S。
    # 比较的是两种注意力实现的输出，不包含 lm_head、采样或投机接受判定。
    def test_forward_pass_comparison(self):
        """Test forward pass comparison between LlamaAttention and LlamaFlexAttention."""
        for seq_len in self.seq_lengths:
            with self.subTest(seq_len=seq_len):
                self._test_forward_pass_comparison_for_seq_len(seq_len)

    # 七轮分别输入标准化随机张量，位置 ID 初值一致。Flex 通过因果加同槽掩码从平坦 KV 中读各轮对应键。
    # 复制 Q/K/V/O 权重保证唯一主要变量是后端；每轮输入互相克隆，缓存则分别递增。
    # no_grad 隔离前向检查，输出形状与有限性断言可区分布局错误和数值异常；不验证输入梯度。
    def _test_forward_pass_comparison_for_seq_len(self, seq_len):
        """Helper method to test forward pass comparison for a specific sequence length."""
        attention = LlamaAttention(self.config).to("cuda").to(self.dtype)
        flex_attention = LlamaFlexAttention(self.config).to("cuda").to(self.dtype)

        # Ensure same weights
        with torch.no_grad():
            flex_attention.q_proj.weight.copy_(attention.q_proj.weight)
            flex_attention.k_proj.weight.copy_(attention.k_proj.weight)
            flex_attention.v_proj.weight.copy_(attention.v_proj.weight)
            flex_attention.o_proj.weight.copy_(attention.o_proj.weight)

        attention.eval()
        flex_attention.eval()
        batch_size = 2
        hidden_size = self.config.hidden_size * 2

        ############### Attention Inputs ##############

        position_ids = torch.arange(seq_len).unsqueeze(0).repeat(batch_size, 1).to("cuda")
        cache_keys = None
        cache_values = None
        attention_mask = torch.ones(batch_size, seq_len, dtype=self.dtype).to("cuda")
        # Simulate one item in the batch is masked and not taking a full block.
        # 第二个样本右端置无效。当前 Flex 实现接收但不读取 attention_mask；此处容差比较不能作为任意 padding 掩码支持的证据。
        padding_start_index = seq_len - min(200, seq_len // 3)  # Adjust padding based on seq_len
        attention_mask[1, padding_start_index:] = False
        input_embeds = norm_tensor(
            (batch_size, seq_len, self.config.hidden_size),
            device="cuda",
            dtype=self.dtype,
        )
        decoder_attention_mask = prepare_decoder_attention_mask(
            attention_mask=attention_mask,
            input_shape=(batch_size, seq_len),
            inputs_embeds=input_embeds,
            past_key_values_length=0,
        )
        hidden_states_list = []
        flex_hidden_states_list = []
        for idx in range(TTT_LENGTH):
            hidden_states = norm_tensor(
                (batch_size, seq_len, hidden_size), device="cuda", dtype=self.dtype
            )
            flex_hidden_states = hidden_states.clone().detach()
            hidden_states_list.append(hidden_states)
            flex_hidden_states_list.append(flex_hidden_states)

        ############### Flex Attention Inputs ##############
        flex_position_ids = position_ids.clone()
        flex_cache_keys = None
        flex_cache_values = None
        for idx in range(TTT_LENGTH):
            with torch.no_grad():
                attn_out, cache_keys, cache_values = attention(
                    hidden_states=hidden_states_list[idx],
                    attention_mask=decoder_attention_mask,
                    position_ids=position_ids,
                    cache_keys=cache_keys,
                    cache_values=cache_values,
                    use_cache=True,
                )
            with torch.no_grad():
                flex_out, flex_cache_keys, flex_cache_values = flex_attention(
                    hidden_states=flex_hidden_states_list[idx],
                    attention_mask=attention_mask,
                    position_ids=flex_position_ids,
                    cache_keys=flex_cache_keys,
                    cache_values=flex_cache_values,
                    use_cache=True,
                )
            torch.testing.assert_close(attn_out, flex_out, atol=1e-2, rtol=1e-2)

            # Check output shape
            expected_output_shape = (batch_size, seq_len, self.config.hidden_size)
            self.assertEqual(flex_out.shape, expected_output_shape)
            # Check output is not NaN or Inf
            self.assertFalse(torch.isnan(flex_out).any())
            self.assertFalse(torch.isinf(flex_out).any())

    # 把全部长度交给反向 helper，检查缓存跨轮参与计算时两种后端是否得到相近投影梯度。
    # 它不执行 optimizer.step，因此不是训练收敛或更新后权重一致性测试。
    def test_backward_pass_gradient_comparison(self):
        """Test backward pass comparing gradients between LlamaAttention and LlamaFlexAttention."""
        for seq_len in self.seq_lengths:
            with self.subTest(seq_len=seq_len):
                self._test_backward_pass_gradient_comparison_for_seq_len(seq_len)

    # 反传组实际 attention mask 全有效；目标 mask 随轮左移并在右端补零，背后的缓存仍跨轮连图。
    # 各轮 loss 先 sum 成标量，紧随的 mean 不再除 token 数；最后才平均展开轮数。
    # loss_mask 左移排除没有后继标签的尾槽，缓存不 detach，使早轮 K/V 能收到后轮损失的梯度。
    def _test_backward_pass_gradient_comparison_for_seq_len(self, seq_len):
        """Helper method to test backward pass gradient comparison for a specific sequence length."""
        attention = LlamaAttention(self.config).to("cuda").to(self.dtype)
        flex_attention = LlamaFlexAttention(self.config).to("cuda").to(self.dtype)

        # Ensure same weights
        with torch.no_grad():
            flex_attention.q_proj.weight.copy_(attention.q_proj.weight)
            flex_attention.k_proj.weight.copy_(attention.k_proj.weight)
            flex_attention.v_proj.weight.copy_(attention.v_proj.weight)
            flex_attention.o_proj.weight.copy_(attention.o_proj.weight)

        batch_size = 2
        hidden_size = self.config.hidden_size * 2

        ############### Attention Inputs ##############
        position_ids = torch.arange(seq_len).unsqueeze(0).repeat(batch_size, 1).to("cuda")
        cache_keys = None
        cache_values = None
        attention_mask = torch.ones(batch_size, seq_len, dtype=torch.bool).to("cuda")
        # Simulate one item in the batch is masked and not taking a full block.
        # padding_start_index = seq_len - 50
        # attention_mask[1, padding_start_index:] = False
        input_embeds = norm_tensor(
            (batch_size, seq_len, self.config.hidden_size),
            device="cuda",
            dtype=self.dtype,
        )
        decoder_attention_mask = prepare_decoder_attention_mask(
            attention_mask=attention_mask,
            input_shape=(batch_size, seq_len),
            inputs_embeds=input_embeds,
            past_key_values_length=0,
        )

        ############### Flex Attention Inputs ##############
        flex_position_ids = position_ids.clone()
        flex_cache_keys = None
        flex_cache_values = None
        loss_mask = torch.ones(batch_size, seq_len, dtype=self.dtype, requires_grad=False).to(
            "cuda"
        )

        # Create input tensors that require gradients
        loss_list = []
        loss_flex_list = []
        hidden_states_list = []
        flex_hidden_states_list = []
        for idx in range(TTT_LENGTH):
            hidden_states = norm_tensor(
                (batch_size, seq_len, hidden_size), device="cuda", dtype=self.dtype
            )
            flex_hidden_states = hidden_states.clone().detach()
            hidden_states_list.append(hidden_states)
            flex_hidden_states_list.append(flex_hidden_states)

        for idx in range(TTT_LENGTH):
            is_last = idx == TTT_LENGTH - 1
            attn_out, cache_keys, cache_values = attention(
                hidden_states=hidden_states_list[idx],
                attention_mask=decoder_attention_mask,
                position_ids=position_ids,
                cache_keys=cache_keys,
                cache_values=cache_values,
                use_cache=True,
            )
            flex_out, flex_cache_keys, flex_cache_values = flex_attention(
                hidden_states=flex_hidden_states_list[idx],
                attention_mask=attention_mask,
                position_ids=flex_position_ids,
                cache_keys=flex_cache_keys,
                cache_values=flex_cache_values,
                use_cache=True,
            )
            # Apply loss mask on calculation over batch
            loss = (attn_out * loss_mask[..., None]).sum().mean()
            loss_flex = (flex_out * loss_mask[..., None]).sum().mean()
            torch.testing.assert_close(loss, loss_flex, atol=1e-2, rtol=1e-2)
            loss_list.append(loss)
            loss_flex_list.append(loss_flex)
            # Compare gradients

            if not is_last:
                # Step 5.7: we need to update the loss mask
                loss_mask = padding(loss_mask, left=False)
        # 每轮对输出加权后求和，再平均七轮标量；比较 Q/K/V/O 权重梯度，当前组没有输入梯度断言。
        mean_loss = sum(loss_list) / len(loss_list)
        mean_loss_flex = sum(loss_flex_list) / len(loss_flex_list)
        mean_loss.backward()
        mean_loss_flex.backward()
        projections = ["q_proj", "k_proj", "v_proj", "o_proj"]
        for proj_name in projections:
            torch.testing.assert_close(
                getattr(attention, proj_name).weight.grad,
                getattr(flex_attention, proj_name).weight.grad,
                atol=1e-2,
                rtol=1e-2,
            )


# Q=1024、KV=3072，每块 128，to_dense 展开的是 [1,1,8,24] 的块访问表，包含部分块和整块。
# 例如块行 1 可查首轮块 0、1，加第二/三轮同块槽 9、17；此矩阵不直接证明块内每个 token 的可见性。
class TestEagle3FlexMask(unittest.TestCase):
    # 直接调用生产 mask builder 并逐块比较固定真值，随后执行一次 FlexAttention 确认该表可被消费。
    # 没有比较 attention 数值参考；to_dense 的 1 表示某块含可见元素，块内仍靠谓词细分。
    def test_eagle3_flex_mask(self):
        B = 1
        H = 1
        S = 128 * 8
        D = 128
        Q_LEN = S
        KV_LEN = S * 3
        lck = 128 * 2
        data_type = torch.bfloat16
        query = norm_tensor((B, H, S, D), device="cuda", dtype=data_type)
        key_cache = norm_tensor((B, H, KV_LEN, D), device="cuda", dtype=data_type)
        value_cache = norm_tensor((B, H, KV_LEN, D), device="cuda", dtype=data_type)
        block_mask = compile_friendly_create_block_mask(
            mask_mod=generate_eagle3_mask(Q_LEN=Q_LEN, KV_LEN=KV_LEN, lck=lck),
            B=1,
            H=1,
            Q_LEN=Q_LEN,
            KV_LEN=KV_LEN,
            device=query.device,
        )
        # PR #91 simplified generate_eagle3_mask to drop seq_lengths-aware shrinking;
        # the mask is now the full causal+suffix pattern at every q row.
        # fmt: off
        expected_mask = torch.tensor([[[
            [1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0],
            [1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0],
            [1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0],
            [1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0],
            [1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0],
            [1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0],
            [1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0],
            [1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 1],
        ]]], dtype=torch.int32).to(query.device)
        # fmt: on
        dense_mask = block_mask.to_dense()
        assert torch.allclose(dense_mask, expected_mask)
        compile_friendly_flex_attention(query, key_cache, value_cache, block_mask=block_mask)


# CUDA BF16，双样本长度 128，第二条有效前缀 96；跑两轮并比较 Q/K/V/O 参数梯度。
@unittest.skipUnless(standard_flash_attn_func is not None, "flash_attn not installed")
class TestFlashAttentionCachedPath(unittest.TestCase):
    # 两轮共享权重但独立缓存，第二轮覆盖有历史 K/V 的路径；输出仅进入加权 loss，再比较四组参数梯度。
    # finally 恢复模块级替身避免污染后续测试；有效前缀与逐轮缩短的监督范围不能等同任意 padding 支持。
    def test_cached_path_gradients_match_flex_attention(self):
        cfg = LlamaConfig(
            hidden_size=128,
            num_attention_heads=8,
            num_key_value_heads=2,
            max_position_embeddings=4096,
            rms_norm_eps=1e-05,
            vocab_size=32000,
            intermediate_size=688,
            hidden_act="silu",
            num_hidden_layers=1,
            torch_dtype="bfloat16",
        )
        dtype = torch.bfloat16
        seq_len = 128
        batch_size = 2
        hidden_size = cfg.hidden_size * 2
        position_ids = torch.arange(seq_len, device="cuda").unsqueeze(0).repeat(batch_size, 1)
        attention_mask = torch.ones(batch_size, seq_len, dtype=torch.bool, device="cuda")
        attention_mask[1, 96:] = False

        old_std_fwd = llama_mod._std_flash_attn_forward
        old_std_bwd = llama_mod._std_flash_attn_backward
        old_std_mod = llama_mod._std_flash_attn_mod
        llama_mod._std_flash_attn_mod = None

        # 这两个测试替身只替换定长 FA 入口。当前 _FlashCachedMergeFunc 走 varlen 前后向，因此对照仍依赖真实 varlen kernel。
        # 为旧定长入口适配关键字和返回元组：要求标准 FA 返回 LSE，再补两个占位值满足内部接口。
        # 它不是 varlen 的替身，当前 cached merge 若走变长入口不会使用这里的实现。
        def _standard_flash_attn_forward_wrapper(*args, **kwargs):
            kwargs.pop("window_size_left", None)
            kwargs.pop("window_size_right", None)
            kwargs.pop("return_softmax", None)
            out, lse, _ = standard_flash_attn_func(
                *args,
                return_attn_probs=True,
                **kwargs,
            )
            return out, lse, None, None

        # 数学参考在 FP32 重建 P=exp(score−LSE)，用 dS=P*(dP−sum(dO*O)) 求 Q/K/V 梯度，再写入调用者缓冲。
        # 共享 KV 头需要把多个 Q 头的贡献求和；忽略 dropout/窗口等参数，故只适用于本测试传入的受限配置。
        def _standard_flash_attn_backward_wrapper(
            dout,
            q,
            k,
            v,
            out,
            softmax_lse,
            dq,
            dk,
            dv,
            dropout_p,
            softmax_scale,
            causal,
            window_size_left,
            window_size_right,
            softcap,
            alibi_slopes,
            deterministic,
            rng_state,
        ):
            del dropout_p, window_size_left, window_size_right
            del softcap, alibi_slopes, deterministic, rng_state
            qh = q.permute(0, 2, 1, 3).float()
            kh = k.permute(0, 2, 1, 3).float()
            vh = v.permute(0, 2, 1, 3).float()
            if kh.shape[1] != qh.shape[1]:
                repeat = qh.shape[1] // kh.shape[1]
                kh = kh.repeat_interleave(repeat, dim=1)
                vh = vh.repeat_interleave(repeat, dim=1)
            do = dout.permute(0, 2, 1, 3).float()
            oh = out.permute(0, 2, 1, 3).float()
            lse = softmax_lse.float()

            scores = torch.matmul(qh, kh.transpose(-1, -2)) * softmax_scale
            if causal:
                q_len = scores.shape[-2]
                k_len = scores.shape[-1]
                mask = torch.triu(
                    torch.ones(q_len, k_len, device=scores.device, dtype=torch.bool),
                    diagonal=1,
                )
                scores = scores.masked_fill(mask, float("-inf"))

            # 这个定长反向替身按 score−LSE 得概率，GQA 中四个 Q 头共享一组 KV，需沿共享组汇总 dK/dV。
            probs = torch.exp(scores - lse.unsqueeze(-1))
            d_v = torch.matmul(probs.transpose(-1, -2), do)
            d_p = torch.matmul(do, vh.transpose(-1, -2))
            row_dot = (do * oh).sum(dim=-1, keepdim=True)
            d_s = probs * (d_p - row_dot)
            d_q = torch.matmul(d_s, kh) * softmax_scale
            d_k = torch.matmul(d_s.transpose(-1, -2), qh) * softmax_scale
            if dk.shape[2] != d_k.shape[1]:
                kv_heads = dk.shape[2]
                repeat = d_k.shape[1] // kv_heads
                d_k = d_k.view(d_k.shape[0], kv_heads, repeat, d_k.shape[2], d_k.shape[3]).sum(
                    dim=2
                )
                d_v = d_v.view(d_v.shape[0], kv_heads, repeat, d_v.shape[2], d_v.shape[3]).sum(
                    dim=2
                )

            dq.copy_(d_q.permute(0, 2, 1, 3).to(dq.dtype))
            dk.copy_(d_k.permute(0, 2, 1, 3).to(dk.dtype))
            dv.copy_(d_v.permute(0, 2, 1, 3).to(dv.dtype))

        llama_mod._std_flash_attn_forward = _standard_flash_attn_forward_wrapper
        llama_mod._std_flash_attn_backward = _standard_flash_attn_backward_wrapper

        try:
            flex_attention = LlamaFlexAttention(cfg).to("cuda").to(dtype)
            flash_attention = LlamaFlashAttention(cfg).to("cuda").to(dtype)
            with torch.no_grad():
                for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                    getattr(flash_attention, proj_name).weight.copy_(
                        getattr(flex_attention, proj_name).weight
                    )

            loss_mask = attention_mask.to(dtype)
            flex_cache_keys = flex_cache_values = None
            flash_cache_keys = flash_cache_values = None
            hidden_states_list = [
                norm_tensor((batch_size, seq_len, hidden_size), device="cuda", dtype=dtype)
                for _ in range(2)
            ]
            flex_losses = []
            flash_losses = []

            for idx in range(2):
                hidden_states = hidden_states_list[idx]
                flex_out, flex_cache_keys, flex_cache_values = flex_attention(
                    hidden_states=hidden_states.clone(),
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    cache_keys=flex_cache_keys,
                    cache_values=flex_cache_values,
                    use_cache=True,
                )
                flash_out, flash_cache_keys, flash_cache_values = flash_attention(
                    hidden_states=hidden_states.clone(),
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    cache_keys=flash_cache_keys,
                    cache_values=flash_cache_values,
                    use_cache=True,
                )
                flex_losses.append((flex_out * loss_mask[..., None]).sum().mean())
                flash_losses.append((flash_out * loss_mask[..., None]).sum().mean())
                if idx == 0:
                    loss_mask = torch.nn.functional.pad(loss_mask[:, 1:], (0, 1))

            (sum(flex_losses) / 2).backward()
            (sum(flash_losses) / 2).backward()

            for proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
                torch.testing.assert_close(
                    getattr(flash_attention, proj_name).weight.grad,
                    getattr(flex_attention, proj_name).weight.grad,
                    atol=5e-2,
                    rtol=1e-2,
                    msg=f"{proj_name} grad mismatch on cached path",
                )
        finally:
            llama_mod._std_flash_attn_forward = old_std_fwd
            llama_mod._std_flash_attn_backward = old_std_bwd
            llama_mod._std_flash_attn_mod = old_std_mod


# 1024×2048 比较编译与 eager 的块级输出；64×128 整体只在一个块内，检查小形状回退仍能构造同样的表。
class TestCompiledBlockMask(unittest.TestCase):
    """The builder is compiled for speed; it must not change the mask it produces.

    DFlash rebuilds its BlockMask every step and the eager build dominates the attention
    it saves, so compile_friendly_create_block_mask compiles create_block_mask. Inductor
    cannot codegen it when the whole mask is a single block, which is why shapes at or
    under one block stay eager.
    """

    # 同一 EAGLE3 谓词、相同尺寸分别走包装入口与 eager create_block_mask，比较块访问表防止编译改变掩码布局。
    # 本断言不测编译速度、缓存命中率或 attention 输出。
    @unittest.skipUnless(torch.cuda.is_available(), "create_block_mask needs CUDA")
    def test_compiled_build_matches_eager(self):
        q_len, kv_len = 1024, 2048
        mask_mod = generate_eagle3_mask(Q_LEN=q_len, KV_LEN=kv_len)

        compiled = compile_friendly_create_block_mask(mask_mod, 1, None, q_len, kv_len, "cuda")
        eager = create_block_mask(mask_mod, 1, None, q_len, kv_len, "cuda")

        torch.testing.assert_close(compiled.to_dense(), eager.to_dense())

    # Q=64、KV=128 整体落入一个块，生产包装器应可通过 eager 回退构造同样的表。
    # 测试只观察结果与不报错，没有拦截编译调用来证明内部必然走了哪条分支。
    @unittest.skipUnless(torch.cuda.is_available(), "create_block_mask needs CUDA")
    def test_single_block_shape_still_builds(self):
        """Q_LEN and KV_LEN both within one block: the eager fallback must be taken."""
        q_len, kv_len = 64, 128
        mask_mod = generate_eagle3_mask(Q_LEN=q_len, KV_LEN=kv_len)

        built = compile_friendly_create_block_mask(mask_mod, 1, None, q_len, kv_len, "cuda")
        eager = create_block_mask(mask_mod, 1, None, q_len, kv_len, "cuda")

        torch.testing.assert_close(built.to_dense(), eager.to_dense())


if __name__ == "__main__":
    unittest.main(verbosity=2)
