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

"""Anchored Eagle3: the gathered-query mask, and the model plumbing around it."""

import unittest
import unittest.mock

import torch

from torchspec.models.anchored_eagle3 import AnchoredEagle3Model, anchored_bool_mask
from torchspec.models.draft.auto import AutoDraftModelConfig, AutoEagle3DraftModel
from torchspec.models.draft.base import _make_causal_mask
from torchspec.models.draft.deepseek_eagle import Eagle3DeepseekV2ForCausalLM
from torchspec.models.eagle3 import Eagle3Model, LazyTarget, PrecomputedTarget
from torchspec.models.ops.anchors import sample_anchor_positions
from torchspec.models.ops.flex_attention import generate_eagle3_mask

S, N, T = 12, 4, 4
ANCHORS = torch.tensor([[2, 5, 8, 10]])
KEEP = torch.tensor([[True, True, True, True]])

_EAGLE3 = {
    "architectures": ["LlamaForCausalLMEagle3"],
    "model_type": "llama",
    "hidden_size": 64,
    "intermediate_size": 128,
    "num_hidden_layers": 1,
    "num_attention_heads": 4,
    "num_key_value_heads": 4,
    "vocab_size": 128,
    "max_position_embeddings": 256,
    "rms_norm_eps": 1e-6,
    "rope_theta": 10000.0,
    "pad_token_id": 0,
    "tie_word_embeddings": False,
}

# One EAGLE-4 structural switch each, on top of _EAGLE3.
_EAGLE4_SWITCHES = {
    "sliding_window": {"architectures": ["LlamaForCausalLMEagle4"], "sliding_window": 8},
    "attn_norm": {"attn_norm": True},
    "post_mlp_norm": {"enable_post_mlp_norm": True},
    "nope": {"use_rope": False},
}


# 小型 CUDA FP32 MLA 草稿，H=64、4 头。K 由 32 维压缩支路和 8 维共享 RoPE 支路构造，与 Llama 直接投影有别。
def _mla_draft():
    """A DeepSeek-style draft: keys come from the compressed kv_a/kv_b pair."""
    from transformers.models.deepseek_v3.configuration_deepseek_v3 import DeepseekV3Config

    config = DeepseekV3Config(
        hidden_size=64,
        num_attention_heads=4,
        num_key_value_heads=4,
        intermediate_size=256,
        max_position_embeddings=1024,
        vocab_size=128,
        hidden_act="silu",
        rms_norm_eps=1e-6,
        pad_token_id=0,
        q_lora_rank=48,
        kv_lora_rank=32,
        qk_nope_head_dim=16,
        qk_rope_head_dim=8,
        v_head_dim=16,
        num_hidden_layers=1,
        n_routed_experts=1,
        n_shared_experts=0,
        first_k_dense_replace=0,
        num_experts_per_tok=1,
    )
    config.draft_vocab_size = 128
    config.target_hidden_size = 64
    return Eagle3DeepseekV2ForCausalLM(config, attention_backend="sdpa").cuda().float()


# 固定上下文S=12、槽N=4，调用生产 anchored_bool_mask 后去掉 batch/head 单例维；便于下游逐行检查文本位置与链槽。
def _mask(anchors, keep, kv_len):
    """[N, KV] view of the anchored mask for one batch element."""
    return anchored_bool_mask(anchors, keep, S, N, kv_len)[0, 0]


# CPU 布尔真值表，S=12、N=4、锚点位置 [2,5,8,10]。槽号只决定后缀链，锚点原位置决定首轮因果边界。
class TestAnchoredMask(unittest.TestCase):
    # 比如槽 1 的锚点位置是 5，首轮只见列 0…5，与 dense 的第 5 行前 12 列逐值相等。
    def test_context_rows_match_the_dense_eagle3_mask(self):
        """Anchor a must see exactly what dense position a sees in the context block."""
        q = torch.arange(S).view(-1, 1).expand(S, 2 * S)
        kv = torch.arange(2 * S).view(1, -1).expand(S, 2 * S)
        dense = generate_eagle3_mask(Q_LEN=S, KV_LEN=2 * S, lck=1)(
            torch.tensor(0), torch.tensor(0), q, kv
        )
        anchored = _mask(ANCHORS, KEEP, S + N)

        for slot, position in enumerate(ANCHORS[0].tolist()):
            torch.testing.assert_close(anchored[slot, :S], dense[position, :S])

    # 两轮后缀各 4 列，故两个切片都应等于 4×4 单位矩阵。槽 1 只能读列 13、17。
    def test_each_anchor_sees_only_its_own_chain_slot(self):
        depth = 2
        anchored = _mask(ANCHORS, KEEP, S + depth * N)

        chain = anchored[:, S:]
        for block in range(depth):
            torch.testing.assert_close(
                chain[:, block * N : (block + 1) * N], torch.eye(N, dtype=torch.bool)
            )

    # W=3 时位置 5 的上下文键是 3、4、5，位置 0 只有 0。逐行手算后再和 anchored 拷出的前缀比较。
    def test_window_keeps_the_last_w_context_keys(self):
        """Query q sees context keys q - W + 1 .. q, and an anchor sees what its position sees."""
        W = 3
        dense = _make_causal_mask((1, S), torch.float32, "cpu", window=W)[0, 0] == 0
        for q in range(S):
            self.assertEqual(
                dense[q].nonzero().flatten().tolist(), list(range(max(0, q - W + 1), q + 1))
            )
        anchored = anchored_bool_mask(ANCHORS, KEEP, S, N, S + N, W)[0, 0]
        for slot, position in enumerate(ANCHORS[0].tolist()):
            torch.testing.assert_close(anchored[slot, :S], dense[position])

    # keep[1]=False 把该查询行的上下文及链都屏蔽，保留槽 0 作为掩码非空的对照。
    def test_keep_mask_blanks_a_padded_anchor(self):
        keep = torch.tensor([[True, False, True, True]])
        anchored = _mask(ANCHORS, keep, S + N)

        self.assertFalse(anchored[1].any())
        self.assertTrue(anchored[0].any())


# 端到端测试使用真实小草稿和合成教师数据，不加载教师权重；除了 MRoPE 构造拒绝用例，其余依赖 CUDA；anchored wrapper 实际用布尔 mask + SDPA。
class TestAnchoredModel(unittest.TestCase):
    # 默认教师特征 [1,64,192] 是三层各 64 维拼接，目标分布 [1,68,128] 为序列加四个深度的缓冲。
    def _batch(self, bsz=1, seq=64, hidden=64):
        return dict(
            input_ids=torch.randint(0, 128, (bsz, seq), device="cuda"),
            attention_mask=None,
            target=PrecomputedTarget(
                target_p_padded=torch.softmax(torch.randn(bsz, seq + T, 128, device="cuda"), dim=-1)
            ),
            loss_mask=torch.ones(bsz, seq, device="cuda"),
            hidden_states=torch.randn(bsz, seq, hidden * 3, device="cuda"),
        )

    # seed0 与64宽真实 Auto 草稿隔离参数差异；length=4固定展开深度，kwargs 只调整锚点预算等 wrapper 选项。
    def _model(self, **kwargs):
        torch.manual_seed(0)
        config = AutoDraftModelConfig.from_dict(dict(_EAGLE3))
        draft = AutoEagle3DraftModel.from_config(config, torch_dtype=torch.float32)
        return AnchoredEagle3Model(
            draft_model=draft, length=T, attention_backend="flex_attention", **kwargs
        )

    # 给真实 MRoPE 配置构建草稿，再检查 anchored 构造拒绝；多维坐标不能被只支持文本位置的 gather 路径静默忽略。
    def test_rejects_mrope_drafts(self):
        """MRoPE rotates through apply_multimodal_rotary_pos_emb, which this path does not."""
        torch.manual_seed(0)
        config = AutoDraftModelConfig.from_dict(
            dict(_EAGLE3, rope_scaling={"rope_type": "mrope", "mrope_section": [16, 24, 24]})
        )
        draft = AutoEagle3DraftModel.from_config(config, torch_dtype=torch.float32)

        with self.assertRaisesRegex(ValueError, "MRoPE"):
            AnchoredEagle3Model(draft_model=draft, length=T, attention_backend="flex_attention")

    # 4 条查询链收集自长度 64 的序列，RoPE 必须覆盖原位置及深度偏移；只按 N=4 建表会越界。
    # 该测试实际选择 SDPA，CUDA 断言只核对四个 loss 有限。
    @unittest.skipUnless(torch.cuda.is_available(), "FlexAttention path needs CUDA")
    def test_mla_draft_with_far_fewer_anchors_than_positions(self):
        """The rotary table must span the sequence, not the anchor count.

        MLA's own _apply_rope_and_assemble sizes cos/sin from its query length. Here that
        is num_anchors (4) while anchors reach position 63, so reusing it indexed off the
        end of the table -- a device-side assert in training and invisible whenever a test
        gives num_anchors and seq_len the same size.
        """
        model = AnchoredEagle3Model(
            draft_model=_mla_draft(), length=T, attention_backend="sdpa", num_anchors=N
        ).cuda()

        plosses, *_ = model(**self._batch(seq=64))

        self.assertEqual(len(plosses), T)
        for loss in plosses:
            self.assertTrue(torch.isfinite(loss))

    # 延迟教师保留 [1,68,64] 隐藏和 [128,64] 输出头，只投影采样目标行。这里只验证四轮结果有限。
    @unittest.skipUnless(torch.cuda.is_available(), "FlexAttention path needs CUDA")
    def test_lazy_target_path(self):
        """Full-vocab configs use LazyTarget; PrecomputedTarget only appears with pruning."""
        model = self._model(num_anchors=N).cuda()
        bsz, seq, hidden = 1, 64, 64
        ids = torch.randint(0, 128, (bsz, seq), device="cuda")
        aux = torch.randn(bsz, seq, hidden * model.draft_model.num_aux_hidden_states, device="cuda")
        target = LazyTarget(
            hidden_states_padded=torch.randn(bsz, seq + T, hidden, device="cuda"),
            lm_head_weight=torch.randn(128, hidden, device="cuda"),
        )

        plosses, *_ = model(
            input_ids=ids,
            attention_mask=None,
            target=target,
            loss_mask=torch.ones(bsz, seq, device="cuda"),
            hidden_states=aux,
        )

        self.assertEqual(len(plosses), T)
        for loss in plosses:
            self.assertTrue(torch.isfinite(loss))

    # 冻结 embedding 后把四轮 loss 相加反传，检查其余应训练参数都有非零、有限梯度。
    @unittest.skipUnless(torch.cuda.is_available(), "FlexAttention path needs CUDA")
    def test_every_trainable_parameter_receives_a_gradient(self):
        """A disconnected component would train silently; assert the whole graph is live."""
        model = self._model(num_anchors=N).cuda()
        model.draft_model.freeze_embedding()

        sum(model(**self._batch())[0]).backward()

        missing, nonfinite = [], []
        for name, param in model.named_parameters():
            if not param.requires_grad:
                continue
            if param.grad is None or not param.grad.any():
                missing.append(name)
            elif not torch.isfinite(param.grad).all():
                nonfinite.append(name)
        self.assertEqual(missing, [], f"no gradient reached: {missing}")
        self.assertEqual(nonfinite, [], f"non-finite gradient: {nonfinite}")

    # 每轮重建模型，只反传指定深度的损失并检查 q_proj。避免总体 loss 有梯度却掩盖某轮断图。
    @unittest.skipUnless(torch.cuda.is_available(), "FlexAttention path needs CUDA")
    def test_each_depth_contributes_gradient(self):
        """Every TTT depth must be differentiable on its own, not just the sum."""
        for depth in range(T):
            model = self._model(num_anchors=N).cuda()
            model.draft_model.freeze_embedding()

            model(**self._batch())[0][depth].backward()

            grad = model.draft_model.midlayer.self_attn.q_proj.weight.grad
            self.assertIsNotNone(grad, f"depth {depth} produced no gradient")
            self.assertTrue(torch.isfinite(grad).all() and grad.any(), f"depth {depth}")


# 匹配组使用真实 CUDA SDPA，小 Llama 和 DeepSeek MLA 同时覆盖三种损失；结构开关按同一方法单独比较。
class TestMatchesDense(unittest.TestCase):
    """Anchored must be a faithful reimplementation of the dense TTT unroll.

    With every supervised position selected as an anchor, the two paths supervise the
    same positions at every depth >= 1 and must agree numerically. Depth 0 is excluded
    only because dense also supervises the one trailing position that cannot be an
    anchor (an anchor needs ``loss_mask[a] & loss_mask[a + 1]``).
    """

    # 按共享EAGLE配置生成CUDA FP32参数模型，overrides 每次只改变被测结构选项；与同一模型上的 dense/anchored 比较配套。
    def _llama_draft(self, **overrides):
        config = AutoDraftModelConfig.from_dict(dict(_EAGLE3, **overrides))
        return AutoEagle3DraftModel.from_config(config, torch_dtype=torch.float32).cuda()

    # 两种 QKV 架构交叉三种损失调用共享比较器；完整锚点预算消除抽样误差，断言关注各深度目标的一致性。
    def test_per_depth_losses_match_dense(self):
        for name, make_draft in (("llama", self._llama_draft), ("mla", _mla_draft)):
            for loss_type in ("forward_kl", "lk_alpha", "lk_lambda"):
                with self.subTest(draft=name, loss_type=loss_type):
                    self._assert_matches_dense(make_draft, loss_type)

    # 逐一启用滑窗、attn_norm、post-MLP norm、无RoPE，复用相同覆盖策略；检查 gathered-query 实现没有漏掉某个结构开关。
    def test_eagle4_switches_match_dense(self):
        for name, overrides in _EAGLE4_SWITCHES.items():
            with self.subTest(switch=name):
                self._assert_matches_dense(lambda: self._llama_draft(**overrides))

    # 同种子对照 EAGLE3 的 window=8 被忽略、EAGLE4 的 window 改变 loss。后续拒绝测试验证未支持该窗口的四个后端。
    def test_sliding_window_is_eagle4_only_and_changes_attention(self):
        plain = self._assert_matches_dense(self._llama_draft)
        # An EAGLE3 config's sliding_window is ignored, as in Qwen-derived drafts.
        ignored = self._assert_matches_dense(lambda: self._llama_draft(sliding_window=8))
        windowed = self._assert_matches_dense(
            lambda: self._llama_draft(**_EAGLE4_SWITCHES["sliding_window"])
        )
        for depth in range(T):
            torch.testing.assert_close(ignored[depth], plain[depth], rtol=0, atol=0)
            self.assertFalse(torch.allclose(windowed[depth], plain[depth]), f"depth {depth}")

    # 显式EAGLE4窗口搭配四个未实现相应窗口掩码的后端；要求构造即失败，不允许运行成无窗口语义。
    def test_sliding_window_refuses_unmasked_backends(self):
        config = AutoDraftModelConfig.from_dict(dict(_EAGLE3, **_EAGLE4_SWITCHES["sliding_window"]))
        for backend in ("flex_attention", "fa4", "fa", "usp"):
            with (
                self.subTest(backend=backend),
                self.assertRaisesRegex(ValueError, "Sliding-window"),
            ):
                AutoEagle3DraftModel.from_config(config, attention_backend=backend)

    # 不使用 RoPE 时余弦全为 1、正弦全为 0，全位置旋转对 Q/K 恒等。
    def test_nope_rotates_by_identity(self):
        rope = self._llama_draft(use_rope=False).midlayer.self_attn.rotary_emb
        cos, sin = rope(torch.zeros(1, 1, 8, 16, device="cuda"), seq_len=8)
        self.assertTrue(bool((cos == 1).all()) and bool((sin == 0).all()))

    # 64 位置中前 40 监督，且预算 64 大过 39 个候选；所有可用锚点都入选，从而消除抽样差异。
    # 只比较第 1…3 轮，因为第 0 轮 dense 还包括不具备监督后继的最后一个位置。人为 coverage 在 LK 路径一同收集。
    def _assert_matches_dense(self, make_draft, loss_type="forward_kl"):
        torch.manual_seed(0)
        seq, hidden, supervised = 64, 64, 40

        draft = make_draft()

        # Supervise a prefix so that the anchor set is exactly {0 .. supervised - 2}:
        # num_anchors exceeds the candidate count, so sampling is deterministic.
        loss_mask = torch.zeros(1, seq, device="cuda")
        loss_mask[:, :supervised] = 1.0
        batch = dict(
            input_ids=torch.randint(0, 128, (1, seq), device="cuda"),
            attention_mask=torch.ones(1, seq, dtype=torch.long, device="cuda"),
            target=PrecomputedTarget(
                target_p_padded=torch.softmax(torch.randn(1, seq + T, 128, device="cuda"), dim=-1),
                coverage_padded=torch.rand(1, seq + T, device="cuda").clamp_min(0.1),
            ),
            loss_mask=loss_mask,
            hidden_states=torch.randn(1, seq, hidden * 3, device="cuda"),
        )

        # "sdpa" so the dense path builds the additive decoder mask its eager attention
        # needs; the anchored path builds its own mask either way.
        shared = dict(draft_model=draft, length=T, attention_backend="sdpa", loss_type=loss_type)
        dense = Eagle3Model(**shared)
        anchored = AnchoredEagle3Model(num_anchors=seq, **shared)

        _, dense_losses, dense_acc, _, _ = dense(**batch)
        _, anch_losses, anch_acc, _, _ = anchored(**batch)

        for depth in range(1, T):
            self.assertTrue(
                torch.allclose(dense_losses[depth], anch_losses[depth], atol=1e-4),
                f"depth {depth}: dense {dense_losses[depth].item():.6f} "
                f"vs anchored {anch_losses[depth].item():.6f}",
            )
            self.assertTrue(
                torch.allclose(dense_acc[depth], anch_acc[depth], atol=1e-4),
                f"depth {depth} accuracy",
            )
        return dense_losses


# 以目标位置为键集合记录见过的深度。分母只含至少覆盖一次的 token，指标不是整批监督覆盖率。
def _depth_coverage(anchors, keep, loss_mask, seq, ttt):
    """(fraction of supervised tokens seen at every depth, mean depths per token)."""
    from collections import defaultdict

    seen = defaultdict(set)
    for a in anchors[0][keep[0]].tolist():
        for depth in range(ttt):
            target = min(a + depth, seq - 1)
            if loss_mask[0, target] > 0.5:
                seen[target].add(depth)
    if not seen:
        return 0.0, 0.0
    counts = [len(v) for v in seen.values()]
    return sum(c == ttt for c in counts) / len(counts), sum(counts) / len(counts)


# 这些 CPU 测试按有效候选序号抽样；窗口回绕时槽顺序可乱，比较间距前先排序并舍弃最大间隙。
class TestAnchorGap(unittest.TestCase):
    """``max_gap`` caps how many supervised positions sit between neighbouring anchors.

    Anchor ``a`` supervises token ``a + d`` at depth ``d``, so a token is seen at depth
    ``d`` only if the anchor ``d`` positions behind it was also picked. A gap of ``g``
    leaves each token ``ttt_length / (g + 1)`` of its depths; once ``g`` reaches
    ``ttt_length`` every token is pinned to a single depth. ``None`` means ``block_size``,
    which is what DFlash and the dense-vocabulary paths take.
    """

    TTT = 4

    # 生成单条前缀监督mask，候选a必须同时满足a与a+1监督；因此 supervised=200 时只有199个有效锚点。
    def _mask(self, seq, supervised):
        m = torch.zeros(1, seq)
        m[:, :supervised] = 1.0
        return m

    # 调用真实采样器后仅保留keep=True的槽并排序；排序用于分析空间间距，不假定生产返回顺序有序。
    def _kept(self, seq, supervised, n, ttt=None, **kw):
        mask = self._mask(seq, supervised)
        anchors, keep = sample_anchor_positions(seq, mask, n, ttt or self.TTT, "cpu", **kw)
        return mask, sorted(anchors[0][keep[0]].tolist())

    # 排序相邻距离并去掉最大一项，排除环形采样窗口在原序列坐标中的接缝；返回其余间距集合供步长断言。
    def _spacings(self, kept):
        """Gaps between neighbours, dropping the single seam where the window wraps."""
        diffs = sorted(b - a for a, b in zip(kept, kept[1:]))
        return set(diffs[:-1]) or set(diffs)

    # 预算少于有效候选，max_gap=0 和 2 分别得到候选步长 1 和 3。
    def test_gap_sets_the_spacing_between_anchors(self):
        for gap in (0, 2):
            _, kept = self._kept(4096, 3000, 128, max_gap=gap)
            self.assertEqual(self._spacings(kept), {gap + 1}, f"max_gap={gap}")

    # 默认 cap=block_size+1：样本较短时用 floor(1499/512)=2，样本很长时步长从约 124 截到 17。
    def test_default_gap_spreads_anchors_but_never_past_block_size(self):
        # valid // num_anchors == 2, well under the cap, so anchors span the whole sample
        _, spread = self._kept(2048, 1500, 512, ttt=16)
        self.assertEqual(self._spacings(spread), {2})

        # here the even stride would be 124, so the block_size cap binds instead
        _, capped = self._kept(8192, 8000, 64, ttt=16)
        self.assertEqual(self._spacings(capped), {17})

    # 四轮中步长 5 基本使每个已见 token 只命中一轮；步长 1 的重叠窗口使超过 90% 的已见 token 四轮都命中。
    def test_gap_zero_restores_depth_coverage(self):
        seq, supervised, n = 2048, 1500, 128
        mask = self._mask(seq, supervised)

        pinned = sample_anchor_positions(seq, mask, n, self.TTT, "cpu")  # None -> ttt_length
        adjacent = sample_anchor_positions(seq, mask, n, self.TTT, "cpu", max_gap=0)

        full_pinned, mean_pinned = _depth_coverage(*pinned, mask, seq, self.TTT)
        full_adjacent, mean_adjacent = _depth_coverage(*adjacent, mask, seq, self.TTT)

        self.assertEqual(full_pinned, 0.0, "the default gap pins every token to one depth")
        self.assertAlmostEqual(mean_pinned, 1.0, delta=0.05)
        self.assertGreater(full_adjacent, 0.9, f"max_gap=0 covers nearly all, got {full_adjacent}")
        self.assertGreater(mean_adjacent, mean_pinned)

    # 监督前缀长 200，最后一个没有监督后继，故预算充分时应恰选 0…198。
    def test_every_valid_position_is_used_when_the_budget_allows(self):
        for gap in (None, 0, 4):
            _, kept = self._kept(512, 200, 512, max_gap=gap)
            self.assertEqual(kept, list(range(199)), f"max_gap={gap}")

    # 只替换随机相位为 0.99，其余生产采样真实执行。512 个槽从候选尾部回绕，必须同时命中 699 和 0；不做频率统计。
    def test_window_wraps_so_every_candidate_stays_reachable(self):
        """The phase is drawn over every candidate and the window wraps past the end.

        Clamping the phase to the leftover slack instead would make the window a fixed
        interval whose centre is picked almost always and whose ends almost never: with
        700 candidates and 512 anchors the middle came out at 100% and the edges at 0.5%,
        against a flat 512/700 for uniform sampling. Wrapping restores the flat marginal.
        """
        seq, supervised, n = 1024, 701, 512
        mask = torch.zeros(1, seq)
        mask[:, :supervised] = 1.0
        valid = supervised - 1  # 700 candidates, stride 1, so the window spans 512 of them

        # Force the phase to the far end of the candidate list.
        with unittest.mock.patch("torch.rand", lambda *shape, **kw: torch.full(shape, 0.99)):
            anchors, keep = sample_anchor_positions(seq, mask, n, 16, "cpu")

        kept = sorted(anchors[0][keep[0]].tolist())
        self.assertEqual(len(kept), n)
        self.assertEqual(kept[-1], valid - 1, "the last candidate must be reachable")
        self.assertEqual(kept[0], 0, "and the window must wrap round to the first")

    # 两个监督片段之间有 500 位置空洞，任意所测 gap 下都必须保证 a 与 a+1 同时监督。
    def test_never_selects_unsupervised_positions(self):
        # two supervised spans with a hole, as in a multi-turn conversation
        mask = torch.zeros(1, 2048)
        mask[:, 100:700] = 1.0
        mask[:, 1200:1800] = 1.0

        for gap in (None, 0, 1, 4):
            anchors, keep = sample_anchor_positions(2048, mask, 128, self.TTT, "cpu", max_gap=gap)
            for a in anchors[0][keep[0]].tolist():
                self.assertTrue(
                    mask[0, a] > 0.5 and mask[0, a + 1] > 0.5, f"gap={gap}: anchor {a} invalid"
                )


if __name__ == "__main__":
    unittest.main()
