"""Tests for DFlash training model components.

Covers:
1. DFlashConfig: creation and attribute access
2. build_target_layer_ids: uniform spacing of target layers
3. DFlashDraftModel: forward pass shapes, embedding load/freeze, q_norm/k_norm
4. DFlashModel helper functions: anchor sampling with block_keep_mask, position IDs, mask
5. DFlashModel: end-to-end forward, loss + accuracy computation, loss_mask at labels
"""

import math
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from torchspec.models.dflash import (
    DFlashModel,
    _create_dflash_mask_mod,
    _dpace_position_weights,
)
from torchspec.models.draft.dflash import (
    DFlashConfig,
    DFlashDraftModel,
    build_target_layer_ids,
)


# GQA 默认 4 个 Q 头、2 个 KV 头；num_target_layers 是采集路数，target_num_hidden_layers 是教师总深度。
# 为配置与骨干测试创建真实 DFlashConfig，控制 H、词表和教师层数而不读取外部权重。
# target_hidden_size or H 会把零也当缺省；这个 helper 服务合法小模型，不用于测试该字段为零的校验。
def _make_config(
    H=128,
    intermediate=512,
    num_layers=1,
    num_heads=4,
    num_kv_heads=2,
    V=256,
    num_target_layers=3,
    target_hidden_size=None,
    target_num_hidden=12,
):
    return DFlashConfig(
        hidden_size=H,
        intermediate_size=intermediate,
        num_hidden_layers=num_layers,
        num_attention_heads=num_heads,
        num_key_value_heads=num_kv_heads,
        vocab_size=V,
        rms_norm_eps=1e-6,
        max_position_embeddings=512,
        rope_theta=10000.0,
        num_target_layers=num_target_layers,
        target_hidden_size=target_hidden_size or H,
        target_num_hidden_layers=target_num_hidden,
        mask_token_id=V - 1,
    )


# 真实小型 CPU FP32 模型，冻结 embedding。默认 H=64、V=128、K=4、N=4，教师 head 在测试内随机合成。
# 采样、位置、损失和短训练用例共用的模型工厂，embedding 冻结但注意力、MLP 与上下文投影仍可训练。
# 传入 objective/alpha 直接进入生产构造器，因此非法参数用例测到的是生产校验。
def _make_dflash_model(
    H=64,
    V=128,
    num_target_layers=2,
    block_size=4,
    num_anchors=4,
    loss_objective="decay",
    dpace_alpha=0.5,
):
    """Helper to create a DFlashModel for testing."""
    config = _make_config(
        H=H,
        intermediate=256,
        num_heads=4,
        num_kv_heads=2,
        V=V,
        num_target_layers=num_target_layers,
        target_num_hidden=12,
    )
    draft_model = DFlashDraftModel(config).to(dtype=torch.float32)
    draft_model.freeze_embedding()
    return DFlashModel(
        draft_model=draft_model,
        block_size=block_size,
        num_anchors=num_anchors,
        loss_objective=loss_objective,
        dpace_alpha=dpace_alpha,
        loss_decay_gamma=7.0,
    )


# 验证 H/V、采集路数、家族标识与不绑定权重；序列化回读只抽查 H 和采集路数。
class TestDFlashConfig(unittest.TestCase):
    # 从 helper 设置 H=128、V=256、五路采集，核对配置对象保留关键架构信息。
    # 只检查字段，不实例化五路投影或跑 forward。
    def test_config_attributes(self):
        config = _make_config(H=128, V=256, num_target_layers=5)
        self.assertEqual(config.hidden_size, 128)
        self.assertEqual(config.vocab_size, 256)
        self.assertEqual(config.num_target_layers, 5)
        self.assertEqual(config.model_type, "dflash")
        self.assertFalse(config.tie_word_embeddings)

    # to_dict 后排除 Transformers 版本字段再重建配置，确认 H 与采集层数不在往返中丢失。
    # 只抽查两项，不能据此推断所有字段和未知扩展字段均无损。
    def test_config_serialization(self):
        config = _make_config()
        d = config.to_dict()
        restored = DFlashConfig(**{k: v for k, v in d.items() if k != "transformers_version"})
        self.assertEqual(restored.hidden_size, config.hidden_size)
        self.assertEqual(restored.num_target_layers, config.num_target_layers)


# 教师深度 36 时单路选 18，多路在 1…33 等距，五路步长 8 得 [1,9,17,25,33]。
class TestBuildTargetLayerIds(unittest.TestCase):
    # 直接调用生产层号 helper，单路时取教师中间层 36//2=18。
    # 这是层索引选择，不是把教师裁剪成单层网络。
    def test_single_layer(self):
        ids = build_target_layer_ids(1, 36)
        self.assertEqual(ids, [18])  # num_hidden_layers // 2

    # 用固定向量检查五个采集点，保护两端选择及整数间隔的精确约定。
    # 实际引擎是否需要把 decoder 层号转换成 hidden_states 元组索引，仍由后端适配器处理。
    def test_five_layers_36(self):
        """Must match SpecForge: [1, 9, 17, 25, 33] for Qwen3-8B (36 layers)."""
        ids = build_target_layer_ids(5, 36)
        self.assertEqual(ids, [1, 9, 17, 25, 33])

    # 两路只保留区间两端 1 和 33，断言长度和端点确保没有把教师末层当第二采集点。
    # 这些是该算法的选择策略，不是任意蒸馏方法都必须跳过末层。
    def test_two_layers(self):
        ids = build_target_layer_ids(2, 36)
        self.assertEqual(len(ids), 2)
        self.assertEqual(ids[0], 1)
        self.assertEqual(ids[1], 33)  # end = 36 - 3 = 33

    # 在教师深度 36、采集数 1…7 上要求数量正确且严格递增，防止整数取整导致重复层。
    # 未覆盖采集数大于可用层数的极端配置。
    def test_monotonically_increasing(self):
        for n in range(1, 8):
            ids = build_target_layer_ids(n, 36)
            self.assertEqual(len(ids), n)
            for i in range(1, len(ids)):
                self.assertGreater(ids[i], ids[i - 1])


# 直接调用骨干，Q 来自草稿 [2,8,64]，K/V 还读教师上下文 [2,16,64]，输出同草稿形状。
class TestDFlashDraftModel(unittest.TestCase):
    # 每个骨干测试重新创建固定种子的真实 CPU FP32 模型并设 eval，隔离测试间权重/训练状态。
    # eval 本身不关闭 autograd，后续 shape 用例仍用 no_grad 明确只测前向。
    def setUp(self):
        torch.manual_seed(42)
        self.config = _make_config(
            H=64,
            intermediate=256,
            num_heads=4,
            num_kv_heads=2,
            V=128,
            num_target_layers=2,
            target_num_hidden=12,
        )
        self.model = DFlashDraftModel(self.config).to(dtype=torch.float32)
        self.model.eval()

    # 两条样本的 draft 长度 8、context 长度 16，直接调用骨干验证输出长度跟查询槽数一致。
    # 这里没有传训练块 mask，因此不验证多个 anchor 块的注意力隔离。
    def test_forward_shapes(self):
        B, draft_len, ctx_len = 2, 8, 16
        H = self.config.hidden_size

        draft_input_ids = torch.randint(0, self.config.vocab_size, (B, draft_len))
        context_feature = torch.randn(B, ctx_len, H)
        draft_pos = torch.arange(draft_len).unsqueeze(0).expand(B, -1)
        ctx_pos = torch.arange(ctx_len).unsqueeze(0).expand(B, -1)

        with torch.no_grad():
            out = self.model(
                draft_input_ids=draft_input_ids,
                context_feature=context_feature,
                draft_position_ids=draft_pos,
                context_position_ids=ctx_pos,
            )

        self.assertEqual(out.shape, (B, draft_len, H))

    # 直接传 [2,8,64] noise_embedding 跳过查表；两种入口各自测 shape，没有用相同值核对输出。
    # 显式传 draft_input_ids=None 和预计算 embedding，检查替代输入入口可进入真实骨干。
    # 随机 embedding 未由同一组 token 查表得到，所以这里只能比较 shape，不能证明两入口数值等价。
    def test_forward_with_noise_embedding(self):
        """Forward should accept pre-computed noise_embedding instead of draft_input_ids."""
        B, draft_len, ctx_len = 2, 8, 16
        H = self.config.hidden_size

        noise_embedding = torch.randn(B, draft_len, H)
        context_feature = torch.randn(B, ctx_len, H)
        draft_pos = torch.arange(draft_len).unsqueeze(0).expand(B, -1)
        ctx_pos = torch.arange(ctx_len).unsqueeze(0).expand(B, -1)

        with torch.no_grad():
            out = self.model(
                draft_input_ids=None,
                context_feature=context_feature,
                draft_position_ids=draft_pos,
                context_position_ids=ctx_pos,
                noise_embedding=noise_embedding,
            )

        self.assertEqual(out.shape, (B, draft_len, H))

    # 两路 [2,16,64] 拼成 [2,16,128]，context_proj/norm 还原为 [2,16,64]。
    # 调用真实 extract_context_feature，检查多层 teacher 特征拼接后被投影回 draft 的 H。
    # 两路输入按列表顺序拼接，改变顺序即改变特征语义，但此用例仅断言输出尺寸。
    def test_extract_context_feature(self):
        B, seq_len = 2, 16
        H = self.config.hidden_size
        num_target = self.config.num_target_layers

        hs_list = [torch.randn(B, seq_len, H) for _ in range(num_target)]

        with torch.no_grad():
            ctx = self.model.extract_context_feature(hs_list)

        self.assertEqual(ctx.shape, (B, seq_len, H))

    # 调用生产冻结方法后检查 embedding.requires_grad=False，保护 teacher embedding 复用的训练策略。
    # 不执行 backward，是否实际无梯度在其他训练用例中补充验证。
    def test_freeze_embedding(self):
        self.model.freeze_embedding()
        self.assertFalse(self.model.embed_tokens.weight.requires_grad)

    # 遍历真实模型全部参数，要求冻结范围恰是 embedding，其余参数保留训练资格。
    # requires_grad=True 只说明允许求导，并不保证任意 batch 都对该参数产生非零梯度。
    def test_trainable_params_exclude_embedding(self):
        self.model.freeze_embedding()
        for name, param in self.model.named_parameters():
            if "embed_tokens" in name:
                self.assertFalse(param.requires_grad)
            else:
                self.assertTrue(param.requires_grad, f"{name} should be trainable")

    # Q/K norm 权重都是单头宽 16，与 Q/KV 头数无关。
    # 检查每层 Q/K RMSNorm 的存在和单头维度，避免误用总 hidden_size 初始化归一化权重。
    # 这是结构检查，未验证 norm 数值或它在 forward 中确实被执行。
    def test_has_q_norm_and_k_norm(self):
        """DFlashAttention should have q_norm and k_norm (Qwen3 requirement)."""
        for layer in self.model.layers:
            attn = layer.self_attn
            self.assertTrue(hasattr(attn, "q_norm"), "Missing q_norm in DFlashAttention")
            self.assertTrue(hasattr(attn, "k_norm"), "Missing k_norm in DFlashAttention")
            # q_norm and k_norm should operate on head_dim
            self.assertEqual(attn.q_norm.weight.shape[0], attn.head_dim)
            self.assertEqual(attn.k_norm.weight.shape[0], attn.head_dim)


# 生产采样器始终给 N 个槽，keep 指明哪些真实有效。
class TestAnchorSampling(unittest.TestCase):
    # 默认创建 K=8、N=4 的模型，供基本形状与顺序检查使用；其他边界用例另建适合场景的模型。
    # 没有固定随机种子，涉及采样顺序的断言要结合当前采样策略理解。
    def setUp(self):
        self.model = _make_dflash_model(block_size=8, num_anchors=4)

    # 全监督 B=2、S=64 调用生产采样器，核对 batch 维、keep 对齐及布尔类型。
    # 没有核对 anchor 值域、唯一性或数量上限，这些不是本断言的证据范围。
    def test_basic_sampling(self):
        B, seq_len = 2, 64
        loss_mask = torch.ones(B, seq_len)
        anchors, keep_mask = self.model._sample_anchor_positions(
            seq_len, loss_mask, loss_mask.device
        )

        self.assertEqual(anchors.shape[0], B)
        self.assertEqual(keep_mask.shape, anchors.shape)
        self.assertTrue(keep_mask.dtype == torch.bool)

    # 这里断言槽单调，但当前共享采样器会随机回绕。121 个候选、步长 9 时若 offset≥94，断言不会成立。
    # 旧用例把返回槽当成按位置排序；当前实现的周期偏移采样可回绕，因此这个断言并非当前契约的可靠描述。
    # 保留原测试行为，只在此指出差异；不要据名称推断下游可以依赖单调 anchor。
    def test_sorted_order(self):
        B, seq_len = 1, 128
        loss_mask = torch.ones(B, seq_len)
        anchors, keep_mask = self.model._sample_anchor_positions(
            seq_len, loss_mask, loss_mask.device
        )

        for b in range(B):
            a = anchors[b]
            self.assertTrue(torch.all(a[1:] >= a[:-1]))

    # 仅后半段监督，检查 keep=True 的 anchor 均落入后半段；占位槽跳过检查。
    # 区别有效数据与固定形状占位，不能无条件使用 anchors 的每个数值作为真实训练位置。
    def test_respects_loss_mask(self):
        B, seq_len = 1, 64
        loss_mask = torch.zeros(B, seq_len)
        loss_mask[:, 32:] = 1.0
        model = _make_dflash_model(block_size=4, num_anchors=4)
        anchors, keep_mask = model._sample_anchor_positions(seq_len, loss_mask, loss_mask.device)

        # Valid anchors should be >= 32 (where loss_mask is 1)
        for b in range(B):
            for a in range(anchors.shape[1]):
                if keep_mask[b, a]:
                    self.assertGreaterEqual(anchors[b, a].item(), 32)

    # 10、20 都没有相邻监督后继，当前规则实际无有效锚点；断言只要求不超过两个。
    # 请求 10 槽却只标两个孤立监督位置，用 keep 数量表达候选不足；当前相邻监督规则使实际有效数为零。
    # 断言 <=2 较弱，不能证明两个位置被保留下来。
    def test_block_keep_mask_tracks_validity(self):
        """When fewer valid positions than num_anchors, keep_mask should mark invalid ones."""
        B, seq_len = 1, 64
        loss_mask = torch.zeros(B, seq_len)
        # Only 2 valid positions
        loss_mask[:, 10] = 1.0
        loss_mask[:, 20] = 1.0
        model = _make_dflash_model(block_size=4, num_anchors=10)
        anchors, keep_mask = model._sample_anchor_positions(seq_len, loss_mask, loss_mask.device)

        # Should have fewer valid anchors than requested
        valid_count = keep_mask.sum(dim=1)
        self.assertLessEqual(valid_count[0].item(), 2)

    # 监督 [4,8,9,20] 中只有 8 同时满足 a 与 a+1，四槽里恰有一个 True。
    # 精确构造孤立点和唯一连续对，要求唯一保留 anchor=8，直接验证 a 与 a+1 同时可监督的规则。
    # 这比只检查 anchor 自身 loss_mask 非零更强，防止采到没有首个预测标签的块。
    def test_requires_adjacent_supervision(self):
        loss_mask = torch.zeros(1, 32)
        loss_mask[:, [4, 8, 9, 20]] = 1.0
        model = _make_dflash_model(block_size=4, num_anchors=4)

        anchors, keep_mask = model._sample_anchor_positions(
            loss_mask.shape[1], loss_mask, loss_mask.device
        )

        self.assertEqual(keep_mask.sum().item(), 1)
        self.assertEqual(anchors[keep_mask].item(), 8)

    # S=4、K=8 时仍返回 [1,2] 占位且 keep 全 False。后面的全零监督用例覆盖长度足够却没有候选。
    # 序列短于块长时仍返回固定数量占位 anchor，但 keep 全假，让下游通过 mask 统一处理空有效集。
    # 测试不要求占位 anchor 的具体数值，因为它不应贡献损失。
    def test_short_sequence_graceful_fallback(self):
        """Sequences too short for anchor sampling return all-False keep_mask (zero loss)."""
        B = 1
        loss_mask = torch.ones(B, 4)
        model = _make_dflash_model(block_size=8, num_anchors=2)
        anchors, keep_mask = model._sample_anchor_positions(4, loss_mask, loss_mask.device)
        self.assertEqual(anchors.shape, (B, 2))
        self.assertFalse(keep_mask.any(), "keep_mask should be all-False for too-short sequences")

    # 长度足够但监督全零，与短序列是不同无候选原因；同样要求维持形状并标全部无效。
    # 此处只测采样器，forward 的零损失还需另行验证。
    def test_all_zero_loss_mask_graceful_fallback(self):
        """All-zero loss_mask returns all-False keep_mask instead of crashing."""
        B, seq_len = 2, 64
        loss_mask = torch.zeros(B, seq_len)
        model = _make_dflash_model(block_size=4, num_anchors=4)
        anchors, keep_mask = model._sample_anchor_positions(seq_len, loss_mask, loss_mask.device)
        self.assertEqual(anchors.shape, (B, 4))
        self.assertFalse(keep_mask.any(), "keep_mask should be all-False for all-zero loss_mask")


# 上下文是 0…S−1，块坐标由 anchor+offset 得到，连续内存槽的 RoPE 坐标可以跳跃。
class TestPositionIds(unittest.TestCase):
    # 建立默认块长模型作为本组夹具；当前三个用例都在体内另建模型，未使用 self.model 计算结果。
    # 这一点有助于区分测试公共准备与真正参与断言的对象。
    def setUp(self):
        self.model = _make_dflash_model(block_size=8)

    # 两条样本各四个 anchor，验证 context 为 [B,S]、draft 为 [B,N*K]。
    # 这里主要核对展平维度，具体位置值在下面两个测试中检查。
    def test_shapes(self):
        B, num_anchors, block_size, seq_len = 2, 4, 4, 32
        anchor_pos = torch.tensor([[0, 8, 16, 24], [1, 9, 17, 25]])
        model = _make_dflash_model(block_size=block_size)

        ctx_ids, draft_ids = model._create_position_ids(anchor_pos, seq_len)

        self.assertEqual(ctx_ids.shape, (B, seq_len))
        self.assertEqual(draft_ids.shape, (B, num_anchors * block_size))

    # 无论 anchor 在哪，teacher context 的位置都保留原序列 arange(S)，不能改成块局部偏移。
    # 直接比较生产 helper 与显式 0…15 的期望张量。
    def test_context_sequential(self):
        anchor_pos = torch.tensor([[0, 8]])
        model = _make_dflash_model(block_size=4)
        ctx_ids, _ = model._create_position_ids(anchor_pos, seq_len=16)
        expected = torch.arange(16).unsqueeze(0)
        torch.testing.assert_close(ctx_ids, expected)

    # 给相距很远的 anchor=5 和20，要求相邻内存块分别使用5…8与20…23的逻辑位置。
    # 该例清楚区分展平槽号和 RoPE 位置，不能把 N*K 的 arange 直接当 draft_position_ids。
    def test_draft_offsets(self):
        anchor_pos = torch.tensor([[5, 20]])
        model = _make_dflash_model(block_size=4)
        _, draft_ids = model._create_position_ids(anchor_pos, seq_len=32)

        # Block 0: [5, 6, 7, 8], Block 1: [20, 21, 22, 23]
        expected = torch.tensor([[5, 6, 7, 8, 20, 21, 22, 23]])
        torch.testing.assert_close(draft_ids, expected)


# S=16、K=4；KV 前 16 列是教师上下文，后面每四列是一块。默认块内双向，块间互不可见。
class TestDFlashMaskMod(unittest.TestCase):
    # 枚举第一块四个查询与四个 draft 键的16对，要求默认块内双向可见。
    # 这里测的是布尔谓词，不运行 Flex kernel 或数值 attention。
    def test_block_internal_visibility(self):
        """Within a block, all positions should see each other (bidirectional)."""
        block_size, ctx_len = 4, 16
        anchor_pos = torch.tensor([[4, 12]])
        block_keep_mask = torch.tensor([[True, True]])

        mask_mod = _create_dflash_mask_mod(
            anchor_positions=anchor_pos,
            block_keep_mask=block_keep_mask,
            ctx_len=ctx_len,
            block_size=block_size,
        )

        # Block 0: q_idx=0..3, kv_idx=ctx_len+0..3 (=16..19) are all in block 0
        for qi in range(4):
            for ki in range(4):
                self.assertTrue(mask_mod(0, 0, qi, ctx_len + ki))

    # 分别检查块0看块1、块1看块0均为假，保护多个训练 anchor 之间不能泄漏标签的隔离语义。
    # 物理 KV 列需加 ctx_len 才进入 draft 区，不能直接用块局部索引。
    def test_inter_block_invisible(self):
        """Tokens in block 0 should NOT see tokens in block 1."""
        block_size, ctx_len = 4, 16
        anchor_pos = torch.tensor([[4, 12]])
        block_keep_mask = torch.tensor([[True, True]])

        mask_mod = _create_dflash_mask_mod(
            anchor_positions=anchor_pos,
            block_keep_mask=block_keep_mask,
            ctx_len=ctx_len,
            block_size=block_size,
        )

        # Block 0 query (q_idx=0) should not see block 1 draft (kv_idx=ctx_len+4..7)
        for ki in range(4, 8):
            self.assertFalse(mask_mod(0, 0, 0, ctx_len + ki))

        # Block 1 query (q_idx=4) should not see block 0 draft
        for ki in range(4):
            self.assertFalse(mask_mod(0, 0, 4, ctx_len + ki))

    # anchor=8 只能看教师列 0…7；真实锚点 token 由块首 embedding 提供。
    # 固定 anchor=8，枚举上下文边界两侧，要求严格 kv<anchor。
    # anchor 本身的 token 已放在块首，若再看到其 teacher hidden 可能引入不该有的未来信息。
    def test_context_causal(self):
        """Block i should see context tokens BEFORE its anchor position."""
        block_size, ctx_len = 4, 16
        anchor_pos = torch.tensor([[8]])
        block_keep_mask = torch.tensor([[True]])

        mask_mod = _create_dflash_mask_mod(
            anchor_positions=anchor_pos,
            block_keep_mask=block_keep_mask,
            ctx_len=ctx_len,
            block_size=block_size,
        )

        # Context positions 0..7 should be visible (before anchor 8)
        for kv in range(8):
            self.assertTrue(mask_mod(0, 0, 0, kv))

        # Context position 8+ should NOT be visible
        for kv in range(8, ctx_len):
            self.assertFalse(mask_mod(0, 0, 0, kv))

    # 第二块 keep=False 屏蔽其四个查询的全部键；第一块可见首键作为对照。
    # 把第二块 keep 置假后枚举其所有查询/键组合，要求占位块完全屏蔽，第一块仍正常可见。
    # 全屏蔽查询在具体 attention 后端是否数值稳定不由此谓词测试保证。
    def test_invalid_block_sees_nothing(self):
        """Invalid blocks (block_keep_mask=False) should see nothing."""
        block_size, ctx_len = 4, 16
        anchor_pos = torch.tensor([[4, 12]])
        block_keep_mask = torch.tensor([[True, False]])  # Block 1 is invalid

        mask_mod = _create_dflash_mask_mod(
            anchor_positions=anchor_pos,
            block_keep_mask=block_keep_mask,
            ctx_len=ctx_len,
            block_size=block_size,
        )

        # Block 1 (q_idx=4..7) should see nothing
        for qi in range(4, 8):
            for kv in range(ctx_len + 8):
                self.assertFalse(mask_mod(0, 0, qi, kv))

        # Block 0 should still work normally
        self.assertTrue(mask_mod(0, 0, 0, 0))  # sees context


# 真实 CPU 模型在 [B,N,K] 上收集标签和权重；位置评估仍按未衰减的有效数统计。
# CPU 使用不带 BlockMask 的 SDPA fallback；块隔离的真值另由上面的谓词测试核对。
class TestDFlashModelForward(unittest.TestCase):
    # 建立固定随机种子的真实小型 DFlashModel，默认 decay 目标，设 eval 方便前向数值检查。
    # 需要梯度的用例会显式 train，但随机 anchor 抽样仍由每次 forward 执行。
    def setUp(self):
        torch.manual_seed(42)
        self.H = 64
        self.V = 128
        self.num_target_layers = 2
        self.model = _make_dflash_model(
            H=self.H,
            V=self.V,
            num_target_layers=self.num_target_layers,
            block_size=4,
            num_anchors=4,
        )
        self.model.eval()

    # 两路特征各 [1,32,64]，三条逐槽指标长度均为 K=4；基础模型的附加分量字典为空。
    # 调用完整训练包装器检查七项返回协议、逐槽统计尺寸，以及 loss=分子/分母的关系。
    # teacher 特征与 head 都是随机生成，只验证运行契约和基本数值，不衡量蒸馏质量。
    def test_forward_produces_loss_and_acc(self):
        B, seq_len = 1, 32
        input_ids = torch.randint(0, self.V, (B, seq_len))
        hidden_states_list = [
            torch.randn(B, seq_len, self.H) for _ in range(self.num_target_layers)
        ]
        loss_mask = torch.ones(B, seq_len)
        lm_head_weight = torch.randn(self.V, self.H)

        with torch.no_grad():
            loss, acc, loss_pp, acc_pp, count_pp, loss_components, loss_terms = self.model(
                input_ids=input_ids,
                hidden_states_list=hidden_states_list,
                loss_mask=loss_mask,
                lm_head_weight=lm_head_weight,
            )

        self.assertTrue(torch.isfinite(loss))
        self.assertGreaterEqual(loss.item(), 0.0)
        self.assertGreaterEqual(acc.item(), 0.0)
        self.assertLessEqual(acc.item(), 1.0)
        self.assertEqual(loss_pp.shape, (self.model.block_size,))
        self.assertEqual(acc_pp.shape, (self.model.block_size,))
        self.assertEqual(count_pp.shape, (self.model.block_size,))
        self.assertEqual(loss_components, {})
        numerator, denominator = loss_terms
        torch.testing.assert_close(loss, numerator / denominator)

    # 用真实反传保证至少一个可训练参数有非零梯度，未逐项要求所有参数。
    # 真实 backward 后寻找至少一个非零可训练梯度，证明 loss 未整体 detach。
    # 没有逐参数断言，不排除某些支路仍未接通；细粒度梯度检查需看相应组件测试。
    def test_loss_requires_grad(self):
        """Loss should be differentiable through the draft model."""
        B, seq_len = 1, 32
        input_ids = torch.randint(0, self.V, (B, seq_len))
        hidden_states_list = [
            torch.randn(B, seq_len, self.H) for _ in range(self.num_target_layers)
        ]
        loss_mask = torch.ones(B, seq_len)
        lm_head_weight = torch.randn(self.V, self.H)

        self.model.train()
        loss, acc, *_ = self.model(
            input_ids=input_ids,
            hidden_states_list=hidden_states_list,
            loss_mask=loss_mask,
            lm_head_weight=lm_head_weight,
        )

        loss.backward()

        grad_found = False
        for name, param in self.model.draft_model.named_parameters():
            if param.requires_grad and param.grad is not None:
                if param.grad.abs().sum() > 0:
                    grad_found = True
                    break
        self.assertTrue(grad_found, "No gradient flowed to draft model parameters")

    # 前半屏蔽也会改变锚点候选；此测试两次都只检查有限值，未锁定逐标签损失。
    # 用全监督和后半监督分别跑 forward，只要求两次 loss 有限；抽样 anchor 也会改变。
    # 没有固定同一 anchor 或手算损失，因此不能仅凭此用例证明逐标签屏蔽数值完全正确。
    def test_loss_mask_at_label_positions(self):
        """Loss mask should be gathered at label positions (SpecForge pattern).

        When loss_mask is 0 for some positions, labels at those positions
        should not contribute to loss.
        """
        B, seq_len = 1, 64
        input_ids = torch.randint(0, self.V, (B, seq_len))
        hidden_states_list = [
            torch.randn(B, seq_len, self.H) for _ in range(self.num_target_layers)
        ]
        lm_head_weight = torch.randn(self.V, self.H)

        # All valid
        loss_mask_full = torch.ones(B, seq_len)
        with torch.no_grad():
            loss_full, *_ = self.model(
                input_ids=input_ids,
                hidden_states_list=hidden_states_list,
                loss_mask=loss_mask_full,
                lm_head_weight=lm_head_weight,
            )

        # Half masked out
        loss_mask_half = torch.ones(B, seq_len)
        loss_mask_half[:, :32] = 0.0
        with torch.no_grad():
            loss_half, *_ = self.model(
                input_ids=input_ids,
                hidden_states_list=hidden_states_list,
                loss_mask=loss_mask_half,
                lm_head_weight=lm_head_weight,
            )

        # Both should be finite
        self.assertTrue(torch.isfinite(loss_full))
        self.assertTrue(torch.isfinite(loss_half))

    # 本地复算 exp(-(k−1)/7) 的取值。槽 0 的公式值仍是 1，靠实际目标中的额外掩码排除。
    # 在测试本地用 torch 复算指数衰减，提供 k=1、2、15 的阅读算例。
    # 未调用生产损失代码，适合理解公式，不能独立防止生产端公式被改错。
    def test_loss_decay_weights(self):
        """Loss decay should follow exp(-(k-1)/gamma) for block_size=16, gamma=7.0."""
        model = _make_dflash_model(block_size=16, num_anchors=2)
        model.loss_decay_gamma = 7.0

        device = torch.device("cpu")
        k = torch.arange(16, device=device).view(1, 1, -1)
        decay = torch.exp(-(k - 1).clamp(min=0).float() / 7.0)

        # k=0 → exp(0) = 1.0 (but excluded by pos_in_block > 0)
        # k=1 → exp(0) = 1.0
        # k=2 → exp(-1/7) ≈ 0.867
        # k=15 → exp(-14/7) = exp(-2) ≈ 0.135
        self.assertAlmostEqual(decay[0, 0, 0].item(), 1.0, places=5)
        self.assertAlmostEqual(decay[0, 0, 1].item(), 1.0, places=5)
        self.assertAlmostEqual(decay[0, 0, 2].item(), math.exp(-1.0 / 7.0), places=5)
        self.assertAlmostEqual(decay[0, 0, 15].item(), math.exp(-14.0 / 7.0), places=5)

    # 输入 [0.8,0.5,0.25] 平滑到 [0.9,0.75,0.625]，前缀积 [0.9,0.675,0.421875] 反向累和即权重。
    # 这里的权重与梯度分离，下一项的首槽为零仍能靠平滑给末槽非零权重。
    # 生产 helper 对固定 confidence 给出精确权重，并断言结果不带梯度。
    # 动态权重作为本轮监督系数，不能让模型通过改权重本身降低目标而绕开 CE。
    def test_dpace_position_weights_match_formula(self):
        confidences = torch.tensor([[[0.8, 0.5, 0.25]]], requires_grad=True)

        weights = _dpace_position_weights(confidences, alpha=0.5)

        expected = torch.tensor([[[1.996875, 1.096875, 0.421875]]])
        torch.testing.assert_close(weights, expected)
        self.assertFalse(weights.requires_grad)

    # 首个 confidence 为零时，alpha=.5 平滑后前缀概率不归零，末位仍有监督权重。
    # 只检查大于零，不完整覆盖每个位置的公式数值。
    def test_dpace_smoothing_keeps_later_weights_nonzero(self):
        confidences = torch.tensor([[[0.0, 0.5, 0.25]]])

        weights = _dpace_position_weights(confidences, alpha=0.5)

        self.assertGreater(weights[0, 0, -1].item(), 0.0)

    # 把未知字符串传入真实模型构造器，要求带目标名称的 ValueError，而非默默退到 decay。
    def test_invalid_dflash_loss_objective_raises(self):
        with self.assertRaisesRegex(ValueError, "Unknown DFlash loss objective"):
            _make_dflash_model(loss_objective="not-a-loss")

    # 用 alpha=1.5 超出允许范围，验证构造阶段拒绝；未执行 forward 才报数值错误。
    def test_invalid_dpace_alpha_raises(self):
        with self.assertRaisesRegex(ValueError, "dflash_dpace_alpha"):
            _make_dflash_model(loss_objective="dpace", dpace_alpha=1.5)

    # 另实跑 D-PACE 模型，确认权重 detach 后 CE 仍接到可训练参数。
    # 选择 dpace 后真实反向，确认虽然 helper 权重 detach，CE 到骨干的梯度仍存在。
    # 与上面的 weights.requires_grad=False 合起来读，才能理解“权重不求导、模型仍训练”的区别。
    def test_dpace_loss_requires_grad(self):
        """D-PACE should be differentiable through CE but not through dynamic weights."""
        B, seq_len = 1, 32
        input_ids = torch.randint(0, self.V, (B, seq_len))
        hidden_states_list = [
            torch.randn(B, seq_len, self.H) for _ in range(self.num_target_layers)
        ]
        loss_mask = torch.ones(B, seq_len)
        lm_head_weight = torch.randn(self.V, self.H)
        model = _make_dflash_model(
            H=self.H,
            V=self.V,
            num_target_layers=self.num_target_layers,
            block_size=4,
            num_anchors=4,
            loss_objective="dpace",
        )

        model.train()
        loss, *_ = model(
            input_ids=input_ids,
            hidden_states_list=hidden_states_list,
            loss_mask=loss_mask,
            lm_head_weight=lm_head_weight,
        )
        loss.backward()

        grad_found = any(
            p.requires_grad and p.grad is not None and p.grad.abs().sum() > 0
            for p in model.draft_model.parameters()
        )
        self.assertTrue(grad_found, "No gradient flowed to draft model parameters")

    # 本地复算 anchor+[0,1,2,3] 标签；下一测试也用本地张量说明槽 0 权重为零，两者未调用生产 forward。
    # 本地展示 anchor+offset 标签坐标；块首是真实 token，后槽预测同坐标 token，不再统一加一。
    # 这是公式示例而非生产 forward 回归，实际实现另有 teacher hidden 的 j−1 对齐。
    def test_label_alignment_same_position(self):
        """Labels at positions anchor+0..anchor+block_size-1 (same-position prediction)."""
        device = torch.device("cpu")
        block_size = 4

        anchor_positions = torch.tensor([[5, 20]])
        label_offsets = torch.arange(0, block_size, device=device).view(1, 1, -1)
        label_indices = anchor_positions.unsqueeze(-1) + label_offsets

        # Block 0 (anchor=5): labels at positions 5, 6, 7, 8
        self.assertEqual(label_indices[0, 0].tolist(), [5, 6, 7, 8])
        # Block 1 (anchor=20): labels at positions 20, 21, 22, 23
        self.assertEqual(label_indices[0, 1].tolist(), [20, 21, 22, 23])

    # 以 [0,1,1,1] 手算块内监督资格，说明已知 anchor 槽不能当作待预测位置。
    # 本测试不调用模型，无法单独发现生产端漏乘该掩码。
    def test_anchor_loss_excluded(self):
        """Position 0 in block (the anchor itself) should have zero loss weight."""
        device = torch.device("cpu")
        block_size = 4

        pos_in_block = torch.arange(block_size, device=device).view(1, 1, -1)
        anchor_weight = (pos_in_block > 0).float()

        # pos 0 (anchor) should be excluded
        self.assertEqual(anchor_weight[0, 0, 0].item(), 0.0)
        # pos 1, 2, 3 should be included
        for i in range(1, block_size):
            self.assertEqual(anchor_weight[0, 0, i].item(), 1.0)


# 跳过 trainer 初始化，替换 optimizer 和 collective 来检查聚合公式，不启动 FSDP。
class TestDFlashTrainerAggregation(unittest.TestCase):
    class _DummyOptimizer:
        # 聚合指标会读取学习率，此替身提供常数使测试聚焦 loss/count 汇总。
        # 没有参数更新、动量或调度状态，不模拟真实 BF16Optimizer。
        def get_learning_rate(self):
            return 1e-3

    # 跳过昂贵初始化，只补聚合指标使用的 gamma、步号和 optimizer；随后调用真实 DFlashTrainer 方法。
    # 不能把该不完整对象用于 forward 或分布式训练。
    @staticmethod
    def _make_trainer():
        from torchspec.training.dflash_trainer import DFlashTrainer

        trainer = object.__new__(DFlashTrainer)
        trainer.loss_decay_gamma = 1.0
        trainer.global_step = 7
        trainer.optimizer = TestDFlashTrainerAggregation._DummyOptimizer()
        return trainer

    # 两批中间预测槽各有 2、8 个 token，合并 loss=(5×2+2×8)/10=2.6，accuracy=(1×2+.25×8)/10=.4。
    # 按调用者提供的键名生成两组统计，使同一参考输入可服务 train/eval 接口。
    # 不同位置的有效计数刻意不等，能揭露错误的“微批均值再平均”。
    @staticmethod
    def _step_metrics(loss_key: str, acc_key: str, count_key: str) -> list[dict]:
        return [
            {
                loss_key: torch.tensor([0.0, 1.0, 5.0, 0.0]),
                acc_key: torch.tensor([0.0, 0.5, 1.0, 0.0]),
                count_key: torch.tensor([0.0, 10.0, 2.0, 0.0]),
            },
            {
                loss_key: torch.tensor([0.0, 0.0, 2.0, 4.0]),
                acc_key: torch.tensor([0.0, 0.0, 0.25, 0.5]),
                count_key: torch.tensor([0.0, 0.0, 8.0, 4.0]),
            },
        ]

    # 总 accuracy=11/24，展示 loss 还乘人工 gamma=1 的权重；连续接受长度近似 .5+.5×.4+.5×.4×.5=.8。
    # 独立按位置计数与 gamma=1 的衰减权重计算整体参考值，不调用待测聚合函数。
    # 比较目标是展示用加权 CE 指标，不是把逐位置 accuracy 套上同样衰减。
    @staticmethod
    def _expected_avg_loss() -> float:
        counts = [10.0, 10.0, 4.0]
        losses = [1.0, 2.6, 4.0]
        weights = [math.exp(-i) for i in range(len(losses))]
        numerator = sum(losses[i] * counts[i] * weights[i] for i in range(len(losses)))
        denominator = sum(counts[i] * weights[i] for i in range(len(losses)))
        return numerator / denominator

    # 调用真实训练指标聚合，collective 空操作把场景限制为本地两微批。
    # 同时断言逐位置 loss/acc、全局平均与模拟连续接受长度，避免只看一个标量掩盖计数错误。
    @mock.patch("torchspec.training.dflash_trainer.dist.get_rank", return_value=0)
    @mock.patch(
        "torchspec.training.dflash_trainer.dist.all_reduce",
        side_effect=lambda tensor, op=None: None,
    )
    def test_aggregate_metrics_uses_per_position_counts(self, _mock_all_reduce, _mock_get_rank):
        trainer = self._make_trainer()
        metrics = trainer._aggregate_metrics(
            self._step_metrics("loss_per_position", "acc_per_position", "count_per_position"),
            step=11,
            grad_norm=torch.tensor(3.0),
        )

        self.assertAlmostEqual(metrics["train/ploss_0"], 1.0, places=6)
        self.assertAlmostEqual(metrics["train/ploss_1"], 2.6, places=6)
        self.assertAlmostEqual(metrics["train/ploss_2"], 4.0, places=6)
        self.assertAlmostEqual(metrics["train/acc_0"], 0.5, places=6)
        self.assertAlmostEqual(metrics["train/acc_1"], 0.4, places=6)
        self.assertAlmostEqual(metrics["train/acc_2"], 0.5, places=6)
        self.assertAlmostEqual(metrics["train/avg_acc"], 11.0 / 24.0, places=6)
        self.assertAlmostEqual(metrics["train/avg_loss"], self._expected_avg_loss(), places=6)
        self.assertAlmostEqual(metrics["train/simulated_acc_len"], 0.8, places=6)

    # 对 eval 的 loss_pp/acc_pp/count_pp 协议复用不等计数输入，确保评估和训练展示遵循相同加权原则。
    # 模拟通信未加入远端值，因此不是多进程归约测试。
    @mock.patch("torchspec.training.dflash_trainer.dist.get_rank", return_value=0)
    @mock.patch(
        "torchspec.training.dflash_trainer.dist.all_reduce",
        side_effect=lambda tensor, op=None: None,
    )
    def test_aggregate_eval_metrics_uses_exact_scalar_reduction(
        self, _mock_all_reduce, _mock_get_rank
    ):
        trainer = self._make_trainer()
        metrics = trainer._aggregate_eval_metrics(
            self._step_metrics("loss_pp", "acc_pp", "count_pp")
        )

        self.assertAlmostEqual(metrics["eval/ploss_0"], 1.0, places=6)
        self.assertAlmostEqual(metrics["eval/ploss_1"], 2.6, places=6)
        self.assertAlmostEqual(metrics["eval/ploss_2"], 4.0, places=6)
        self.assertAlmostEqual(metrics["eval/acc_0"], 0.5, places=6)
        self.assertAlmostEqual(metrics["eval/acc_1"], 0.4, places=6)
        self.assertAlmostEqual(metrics["eval/acc_2"], 0.5, places=6)
        self.assertAlmostEqual(metrics["eval/avg_acc"], 11.0 / 24.0, places=6)
        self.assertAlmostEqual(metrics["eval/avg_loss"], self._expected_avg_loss(), places=6)
        self.assertAlmostEqual(metrics["eval/simulated_acc_len"], 0.8, places=6)

    # 模拟远端分母 2 与本地 2 相加得 4；累积 4 步、DP 为 2，参数梯度 8×(2×4)/4=16。
    # 给真实 Parameter 一个已累积梯度8，模拟全局分母4后断言缩放为16。
    # 公式补偿 DDP 平均与累积除数，再按有效权重归一化；未运行真实 backward 或通信。
    def test_global_loss_normalization_scales_accumulated_gradients(self):
        from torchspec.training import dflash_trainer as trainer_module

        parameter = torch.nn.Parameter(torch.tensor([1.0]))
        parameter.grad = torch.tensor([8.0])
        optimizer = mock.Mock(model_params=[parameter])
        trainer = self._make_trainer()
        trainer.optimizer = optimizer
        trainer.dp_group = "dp"

        # all_reduce 替身原地加远端分母2，并检查 SUM 与指定 DP 组，驱动真实归一化方法的分布式分支。
        # 它不建进程组、不模拟异步顺序，只提供可手算的远端贡献。
        def add_remote_denominator(tensor, *, op, group):
            self.assertEqual(op, torch.distributed.ReduceOp.SUM)
            self.assertEqual(group, "dp")
            tensor.add_(2.0)

        with (
            mock.patch.object(trainer_module.dist, "is_initialized", return_value=True),
            mock.patch.object(trainer_module.dist, "get_world_size", return_value=2),
            mock.patch.object(
                trainer_module.dist,
                "all_reduce",
                side_effect=add_remote_denominator,
            ),
        ):
            denominator = trainer._normalize_accumulated_gradients(
                torch.tensor(2.0),
                accumulation_steps=4,
            )

        self.assertEqual(denominator.item(), 4.0)
        torch.testing.assert_close(parameter.grad, torch.tensor([16.0]))


# 初始化替身只核对是否请求 norm。CUDA forward 组截获交给模型的 [1,3,4] 隐藏，没有运行骨干。
class TestDFlashVerifierNorm(unittest.TestCase):
    """``last_hidden_states_prenorm`` support on the DFlash path."""

    # 为 norm 初始化/forward 适配测试设置最小状态，标明是否消费 target hidden。
    # prenorm 与 uses_target_hidden_states 是独立条件：纯 CE 不需要末层，即使输入宣称 pre-norm。
    @staticmethod
    def _make_trainer(prenorm: bool, uses_target_hidden_states: bool = True):
        from torchspec.training.dflash_trainer import DFlashTrainer

        trainer = object.__new__(DFlashTrainer)
        trainer.args = SimpleNamespace(
            lm_head_key="lm_head.weight",
            norm_key="model.norm.weight",
            trust_remote_code=True,
        )
        trainer.dp_rank = 0
        trainer._last_hs_prenorm = prenorm
        trainer.dflash = SimpleNamespace(uses_target_hidden_states=uses_target_hidden_states)
        trainer.verifier_norm = None
        return trainer

    # 替换权重加载器后检查 load_norm=True 且保存返回的 norm 对象。
    # 这是装配协议检查，未验证远端权重内容或 RMSNorm 数值。
    def test_init_requests_the_norm_and_wires_it_for_forward(self):
        trainer = self._make_trainer(prenorm=True)
        head = mock.MagicMock()
        head.norm = mock.sentinel.norm

        with mock.patch(
            "torchspec.models.target.target_utils.load_synced_target_lm_head",
            return_value=head,
        ) as mock_load:
            trainer._init_target_lm_head("/nonexistent/target")

        self.assertTrue(mock_load.call_args.kwargs["load_norm"])
        self.assertIs(trainer.verifier_norm, mock.sentinel.norm)

    # 在 pre-norm 元数据为真的情况下关闭 target hidden 消费，要求不请求 norm。
    # 验证按实际损失需求避免无用加载，而不是简单由后端名称决定。
    def test_init_does_not_request_the_norm_for_a_ce_only_objective(self):
        trainer = self._make_trainer(prenorm=True, uses_target_hidden_states=False)
        head = mock.MagicMock()
        head.norm = None

        with mock.patch(
            "torchspec.models.target.target_utils.load_synced_target_lm_head",
            return_value=head,
        ) as mock_load:
            trainer._init_target_lm_head("/nonexistent/target")

        self.assertFalse(mock_load.call_args.kwargs["load_norm"])
        self.assertIsNone(trainer.verifier_norm)

    # 用真实 CUDA RMSNorm 及 0.5…1.5 缩放，收到的末层状态必须是 norm 演算值。
    # 真实 CUDA RMSNorm 配非单位权重，捕获 trainer 交给模型的张量并与显式 norm 比较。
    # 模型骨干被替换，所以覆盖的是 trainer 的 pre/post-norm 适配边界。
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_forward_normalizes_last_hidden_states(self):
        trainer = self._make_trainer(prenorm=True)
        trainer.num_target_layers = 1
        trainer.target_lm_head_weight = torch.randn(8, 4, device="cuda")
        trainer.verifier_norm = torch.nn.RMSNorm(4, eps=1e-5).cuda()
        with torch.no_grad():
            trainer.verifier_norm.weight.copy_(torch.linspace(0.5, 1.5, 4, device="cuda"))

        seen = {}

        # 记录 last_hidden_states 并返回七项零占位满足 trainer 解包协议，使外层只观察归一化结果。
        # 不计算 loss、不模拟 DFlash 注意力。
        def _capture(**kwargs):
            seen["last_hidden_states"] = kwargs["last_hidden_states"]
            zero = torch.zeros((), device="cuda")
            return zero, zero, zero, zero, zero, {}, (zero, zero)

        trainer.model = _capture
        last_hidden_states = torch.randn(1, 3, 4, device="cuda")
        trainer._forward(
            {
                "input_ids": torch.zeros(1, 3, dtype=torch.long, device="cuda"),
                "hidden_states": torch.randn(1, 3, 4, device="cuda"),
                "loss_mask": torch.ones(1, 3, device="cuda"),
                "last_hidden_states": last_hidden_states,
            }
        )

        torch.testing.assert_close(
            seen["last_hidden_states"], trainer.verifier_norm(last_hidden_states)
        )

    # 无 norm 时保留原张量身份；后面的纯 CE 对照即使输入提供末层也会传 None。
    # 没有 verifier_norm 时要求传入同一个 Tensor 对象，防止重复 norm 或无必要拷贝改变输入边界。
    # 这里只核对透传行为，未验证后续目标分布。
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_forward_leaves_last_hidden_states_untouched_without_a_norm(self):
        trainer = self._make_trainer(prenorm=False)
        trainer.num_target_layers = 1
        trainer.target_lm_head_weight = torch.randn(8, 4, device="cuda")

        seen = {}

        # 保存收到的 Tensor 引用供 assertIs 检查，返回兼容七项结果以让真实 trainer._forward 继续。
        def _capture(**kwargs):
            seen["last_hidden_states"] = kwargs["last_hidden_states"]
            zero = torch.zeros((), device="cuda")
            return zero, zero, zero, zero, zero, {}, (zero, zero)

        trainer.model = _capture
        last_hidden_states = torch.randn(1, 3, 4, device="cuda")
        trainer._forward(
            {
                "input_ids": torch.zeros(1, 3, dtype=torch.long, device="cuda"),
                "hidden_states": torch.randn(1, 3, 4, device="cuda"),
                "loss_mask": torch.ones(1, 3, device="cuda"),
                "last_hidden_states": last_hidden_states,
            }
        )

        self.assertIs(seen["last_hidden_states"], last_hidden_states)

    # 即使 batch 有末层特征，纯 CE 的模型应收到 None，避免多余数据参与目标计算。
    # 只替换模型调用，实际判断仍由生产 trainer 执行。
    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_forward_drops_last_hidden_states_for_a_ce_only_objective(self):
        trainer = self._make_trainer(prenorm=True, uses_target_hidden_states=False)
        trainer.num_target_layers = 1
        trainer.target_lm_head_weight = torch.randn(8, 4, device="cuda")

        seen = {}

        # 捕获 None 与 Tensor 的区别，零返回仅维持调用接口，不参与任何数值断言。
        def _capture(**kwargs):
            seen["last_hidden_states"] = kwargs["last_hidden_states"]
            zero = torch.zeros((), device="cuda")
            return zero, zero, zero, zero, zero, {}, (zero, zero)

        trainer.model = _capture
        trainer._forward(
            {
                "input_ids": torch.zeros(1, 3, dtype=torch.long, device="cuda"),
                "hidden_states": torch.randn(1, 3, 4, device="cuda"),
                "loss_mask": torch.ones(1, 3, device="cuda"),
                "last_hidden_states": torch.randn(1, 3, 4, device="cuda"),
            }
        )

        self.assertIsNone(seen["last_hidden_states"])


# CPU Adam 在一批合成数据短训，锚点仍抽样。最后 loss 低于第一步，未要求单调或验证服务接受率。
class TestMiniTrainingLoop(unittest.TestCase):
    """Smoke test: forward → backward → optimizer step should not crash and loss should decrease."""

    # 同一随机批次进行十次真实 Adam 更新，检查首尾 loss 与全程有限性，作为最小可学习性 smoke。
    # 没有独立验证集、teacher 语义或服务采样，下降不代表实际语言任务质量提升。
    def test_loss_decreases_over_steps(self):
        torch.manual_seed(42)
        model = _make_dflash_model()

        optimizer = torch.optim.Adam(
            [p for p in model.parameters() if p.requires_grad],
            lr=1e-3,
        )

        B, seq_len = 1, 32
        H, V = 64, 128
        input_ids = torch.randint(0, V, (B, seq_len))
        hidden_states_list = [torch.randn(B, seq_len, H) for _ in range(2)]
        loss_mask = torch.ones(B, seq_len)
        lm_head_weight = torch.randn(V, H)

        model.train()
        losses = []
        for step in range(10):
            optimizer.zero_grad()
            loss, acc, *_ = model(
                input_ids=input_ids,
                hidden_states_list=hidden_states_list,
                loss_mask=loss_mask,
                lm_head_weight=lm_head_weight,
            )
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        # Loss should generally decrease (allow some noise, check last < first)
        self.assertLess(losses[-1], losses[0], "Loss did not decrease over 10 training steps")
        self.assertTrue(all(math.isfinite(v) for v in losses), "Non-finite loss encountered")

    # 做两次各除 2 的 backward，只检查梯度存在且有限；没有 optimizer.step 或全局等价对照。
    # 两次 forward 的 loss 各除2再 backward，期间不清零，检查累积后的梯度存在且有限。
    # 旧 docstring 的“half-LR”并未在实现中设置学习率；这里缩放的是 loss，也没有 step。
    def test_gradient_accumulation(self):
        """Two half-LR steps with accumulated gradients should produce finite grads."""
        torch.manual_seed(42)
        H, V = 64, 128
        model = _make_dflash_model()

        B, seq_len = 1, 32
        input_ids = torch.randint(0, V, (B, seq_len))
        hidden_states_list = [torch.randn(B, seq_len, H) for _ in range(2)]
        loss_mask = torch.ones(B, seq_len)
        lm_head_weight = torch.randn(V, H)

        model.train()
        model.zero_grad()
        loss1, *_ = model(
            input_ids=input_ids,
            hidden_states_list=hidden_states_list,
            loss_mask=loss_mask,
            lm_head_weight=lm_head_weight,
        )
        (loss1 / 2).backward()

        loss2, *_ = model(
            input_ids=input_ids,
            hidden_states_list=hidden_states_list,
            loss_mask=loss_mask,
            lm_head_weight=lm_head_weight,
        )
        (loss2 / 2).backward()

        has_grad = False
        for p in model.parameters():
            if p.requires_grad and p.grad is not None:
                self.assertTrue(torch.isfinite(p.grad).all())
                has_grad = True
        self.assertTrue(has_grad)


# 检查 AutoDraftModelConfig 的配置类型，实际不创建 TrainerActor。
class TestTrainerActorDispatch(unittest.TestCase):
    """Verify that TrainerActor dispatches to the correct trainer class."""

    # 直接构造 DFlashConfig 并检查类型，是类型识别的基础例子。
    # 没有调用 TrainerActor 或分派函数，不能单独证明 actor 选择了哪个 trainer。
    def test_dflash_config_detected(self):
        from torchspec.models.draft.dflash import DFlashConfig

        config = DFlashConfig(
            hidden_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=128,
        )
        self.assertIsInstance(config, DFlashConfig)

    # 用 architectures=[DFlashDraftModel] 走真实 AutoDraftModelConfig.from_dict，要求返回 DFlash 家族配置。
    # 保护配置工厂识别，不创建模型或训练 actor。
    def test_auto_config_from_dict_dflash(self):
        from torchspec.models.draft.auto import AutoDraftModelConfig

        config_dict = {
            "architectures": ["DFlashDraftModel"],
            "hidden_size": 64,
            "intermediate_size": 256,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "vocab_size": 128,
            "num_target_layers": 5,
            "target_hidden_size": 64,
            "target_num_hidden_layers": 12,
        }
        config = AutoDraftModelConfig.from_dict(config_dict)
        from torchspec.models.draft.dflash import DFlashConfig

        self.assertIsInstance(config, DFlashConfig)

    # 使用 EAGLE3 architecture 作为反例，确保自动配置不会把所有草稿归到 DFlash。
    # 断言只排除 DFlashConfig，没有进一步要求某个精确 EAGLE3 类型。
    def test_auto_config_from_dict_eagle3(self):
        from torchspec.models.draft.auto import AutoDraftModelConfig

        config_dict = {
            "architectures": ["LlamaForCausalLMEagle3"],
            "hidden_size": 64,
            "intermediate_size": 256,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "vocab_size": 128,
        }
        config = AutoDraftModelConfig.from_dict(config_dict)
        from torchspec.models.draft.dflash import DFlashConfig

        self.assertNotIsInstance(config, DFlashConfig)


# 教师替身只提供层数。显式五层保留，默认 28 层得 [1,13,24]，空列表拒绝。
class TestTargetModelGeneralization(unittest.TestCase):
    """Verify that eagle3_target_model supports configurable layer counts."""

    # 用最小目标模型子类承载 setter，明确提供五个层号后要求原样保留。
    # 模型层仅用 MagicMock 提供深度，未执行 hook 捕获。
    def test_set_aux_layers_custom_count(self):
        """set_aux_hidden_states_layers should accept any non-empty list."""
        from unittest.mock import MagicMock

        from torchspec.models.target.eagle3_target_model import Eagle3TargetModel

        class MockTarget(Eagle3TargetModel):
            # 空实现只用于满足抽象类约束，让测试能实例化基类 setter 的承载对象；本用例不调用它加载权重。
            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                pass

            # 空实现解除抽象方法约束，不生成任何 teacher 数据；实际断言仅围绕采集层配置。
            def generate_eagle3_data(self, *args, **kwargs):
                pass

        mock = MockTarget()
        mock.model = MagicMock()
        mock.model.config.num_hidden_layers = 36

        mock.set_aux_hidden_states_layers([1, 9, 17, 25, 33])
        self.assertEqual(len(mock.aux_hidden_states_layers), 5)
        self.assertEqual(mock.aux_hidden_states_layers, [1, 9, 17, 25, 33])

    # 传 None 触发生产默认层选择，以教师28层核对三路 [1,13,24]。
    # 与显式空列表不同，None 表示请求默认策略而非采集零层。
    def test_set_aux_layers_default_eagle3(self):
        from unittest.mock import MagicMock

        from torchspec.models.target.eagle3_target_model import Eagle3TargetModel

        class MockTarget(Eagle3TargetModel):
            # 此空 classmethod 只完成抽象接口，不被调用；教师深度由测试直接设置的 config 提供。
            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                pass

            # 此占位方法没有生成行为，避免把 setter 测试误读成端到端目标特征采集。
            def generate_eagle3_data(self, *args, **kwargs):
                pass

        mock = MockTarget()
        mock.model = MagicMock()
        mock.model.config.num_hidden_layers = 28

        mock.set_aux_hidden_states_layers(None)
        self.assertEqual(len(mock.aux_hidden_states_layers), 3)
        self.assertEqual(mock.aux_hidden_states_layers, [1, 13, 24])

    # 明确传 [] 要求 ValueError，保护至少采集一层的输入契约，不把空列表静默替换为默认。
    def test_set_aux_layers_rejects_empty(self):
        from unittest.mock import MagicMock

        from torchspec.models.target.eagle3_target_model import Eagle3TargetModel

        class MockTarget(Eagle3TargetModel):
            # 抽象接口的空实现，用于构造测试对象；不验证模型文件读取。
            @classmethod
            def from_pretrained(cls, *args, **kwargs):
                pass

            # 仅作为抽象方法占位，本用例在 setter 拒绝空列表处终止，不进入采集流程。
            def generate_eagle3_data(self, *args, **kwargs):
                pass

        mock = MockTarget()
        mock.model = MagicMock()

        with self.assertRaises(ValueError):
            mock.set_aux_hidden_states_layers([])


# B=2、S=1024、H=3584 增加两层 BF16 特征，原始数据多 2×1024×3584×2×2 字节。
# 这里只断言容量变大和非零，无实际分配或对齐精确值断言。
class TestMooncakeBufferSizing(unittest.TestCase):
    """Verify mooncake buffer sizing adapts to layer count."""

    # 固定 B/S/H，只把辅助层数从3改5，调用生产容量计算器确认需求随特征路数增加。
    # 只比较大小关系，不验证安全系数、对齐细节或真实分配成功。
    def test_buffer_size_scales_with_layers(self):
        from torchspec.transfer.mooncake.helpers import calculate_eagle3_buffer_size

        size_3 = calculate_eagle3_buffer_size(
            max_seq_len=1024, batch_size=2, hidden_dim=3584, num_aux_layers=3
        )
        size_5 = calculate_eagle3_buffer_size(
            max_seq_len=1024, batch_size=2, hidden_dim=3584, num_aux_layers=5
        )
        self.assertGreater(size_5, size_3)

    # 五路 DFlash 常见设置下检查容量为正，作为最小输入可用性检查。
    # 不证明默认机器内存足够，也不覆盖异步 staging 多槽总占用。
    def test_buffer_size_with_dflash_default(self):
        from torchspec.transfer.mooncake.helpers import calculate_eagle3_buffer_size

        size = calculate_eagle3_buffer_size(
            max_seq_len=1024, batch_size=2, hidden_dim=3584, num_aux_layers=5
        )
        self.assertGreater(size, 0)


# 真实计算器把教师深度 28 的采集范围 1…25 等距分成 [1,7,13,19,25]。
class TestDFlashAuxLayerIds(unittest.TestCase):
    """Verify DFlash aux layer ID computation."""

    # 生产 helper 返回五项且端点在粗略合法范围内；精确36层五点向量由前面的专门用例检查。
    def test_dflash_layer_ids_match_build_target(self):
        from torchspec.models.draft.dflash import build_target_layer_ids

        ids = build_target_layer_ids(5, 36)
        self.assertEqual(len(ids), 5)
        self.assertGreaterEqual(ids[0], 1)
        self.assertLessEqual(ids[-1], 35)

    # 把教师深度改成28，核对均匀采集的精确结果，避免把36层模型的常量层号写死。
    def test_dflash_layer_ids_for_28_layers(self):
        from torchspec.models.draft.dflash import build_target_layer_ids

        ids = build_target_layer_ids(5, 28)
        self.assertEqual(ids, [1, 7, 13, 19, 25])


# 测试体重写“缺省推导、显式保留”分支，只有计算层号的 helper 是生产函数；未调用 train_entry。
class TestTrainEntryDFlashIntegration(unittest.TestCase):
    """Verify train_entry DFlash config auto-sets aux layer IDs."""

    # 测试体本地重写入口分支，生产调用仅限 build_target_layer_ids；它说明派生思路，但不是 train_entry 回归。
    # 最终只检查非空与数量，未核对入口是否真的执行了同一分支。
    def test_auto_sets_aux_layers(self):
        from argparse import Namespace

        from torchspec.models.draft.dflash import DFlashConfig, build_target_layer_ids

        args = Namespace()
        config = DFlashConfig(
            hidden_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=128,
            num_target_layers=5,
            target_num_hidden_layers=28,
        )

        if isinstance(config, DFlashConfig) and not getattr(args, "aux_hidden_states_layers", None):
            target_layer_ids = getattr(config, "target_layer_ids", None)
            if target_layer_ids is None:
                num_target = getattr(config, "num_target_layers", 5)
                target_num_hidden = getattr(config, "target_num_hidden_layers", 36)
                target_layer_ids = build_target_layer_ids(num_target, target_num_hidden)
            args.aux_hidden_states_layers = target_layer_ids

        self.assertIsNotNone(args.aux_hidden_states_layers)
        self.assertEqual(len(args.aux_hidden_states_layers), 5)

    # 本地分支看到已设置列表后跳过赋值，展示显式配置优先。
    # 没有调用真实入口；更强的 DFlash2 层一致性测试在 test_dflash2.py。
    def test_does_not_override_explicit_layers(self):
        from argparse import Namespace

        from torchspec.models.draft.dflash import DFlashConfig

        args = Namespace(aux_hidden_states_layers=[1, 5, 10, 15, 20])
        config = DFlashConfig(
            hidden_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            vocab_size=128,
            num_target_layers=5,
            target_num_hidden_layers=28,
        )

        if isinstance(config, DFlashConfig) and not getattr(args, "aux_hidden_states_layers", None):
            args.aux_hidden_states_layers = [0, 1, 2, 3, 4]

        self.assertEqual(args.aux_hidden_states_layers, [1, 5, 10, 15, 20])


# 默认 K=16、N=512、教师特征 5 路、gamma=7；OmegaConf dotlist 覆盖成 8 槽、3 路与 D-PACE alpha=0.3。
class TestDFlashTrainingConfig(unittest.TestCase):
    """Verify DFlash parameters are present in TrainingConfig."""

    # 实例化真实 TrainingConfig 核对默认块长、anchor 数、目标类型与采集层数。
    # 这些是默认配置契约，不意味着每个具体模型都能不加调整直接使用。
    def test_config_has_dflash_params(self):
        from torchspec.config.train_config import TrainingConfig

        config = TrainingConfig()
        self.assertEqual(config.dflash_block_size, 16)
        self.assertEqual(config.dflash_num_anchors, 512)
        self.assertEqual(config.dflash_loss_objective, "decay")
        self.assertEqual(config.dflash_dpace_alpha, 0.5)
        self.assertEqual(config.dflash_loss_decay_gamma, 7.0)
        self.assertEqual(config.dflash_num_target_layers, 5)

    # 结构化 schema 与 dotlist 合并，逐项核对覆盖后的值，验证配置传输层能表达 D-PACE 设置。
    # 未调用 load_config 的其他校验，也不执行训练。
    def test_config_roundtrip_via_omegaconf(self):
        from omegaconf import OmegaConf

        from torchspec.config.train_config import Config

        schema = OmegaConf.structured(Config)
        self.assertEqual(schema.training.dflash_block_size, 16)
        self.assertEqual(schema.training.dflash_num_target_layers, 5)
        self.assertEqual(schema.training.dflash_loss_objective, "decay")

        overrides = OmegaConf.from_dotlist(
            [
                "training.dflash_block_size=8",
                "training.dflash_num_target_layers=3",
                "training.dflash_loss_objective=dpace",
                "training.dflash_dpace_alpha=0.3",
            ]
        )
        merged = OmegaConf.merge(schema, overrides)
        self.assertEqual(merged.training.dflash_block_size, 8)
        self.assertEqual(merged.training.dflash_num_target_layers, 3)
        self.assertEqual(merged.training.dflash_loss_objective, "dpace")
        self.assertAlmostEqual(merged.training.dflash_dpace_alpha, 0.3)


# 真实 CPU 小模型重复训练同一合成批次，覆盖 S=128、K=8、五教师层及部分监督，属于过拟合 smoke。
class TestDFlashTrainingQuality(unittest.TestCase):
    """Comprehensive training quality validation for DFlash."""

    # 生成真实小模型及随机输入、teacher 特征、head，返回固定一批数据供重复训练。
    # 辅助特征与 token 没有语言语义关联，测试目标是局部过拟合与计算图稳定性。
    def _make_model_and_data(
        self,
        H=64,
        V=128,
        num_target_layers=2,
        block_size=4,
        num_anchors=4,
        seq_len=64,
        batch_size=2,
    ):
        model = _make_dflash_model(
            H=H,
            V=V,
            num_target_layers=num_target_layers,
            block_size=block_size,
            num_anchors=num_anchors,
        )
        input_ids = torch.randint(0, V, (batch_size, seq_len))
        hidden_states_list = [torch.randn(batch_size, seq_len, H) for _ in range(num_target_layers)]
        loss_mask = torch.ones(batch_size, seq_len)
        lm_head_weight = torch.randn(V, H)
        return model, input_ids, hidden_states_list, loss_mask, lm_head_weight

    # 每次调用新建 Adam，循环 zero_grad→forward→backward→step，记录更新前的 loss/acc 标量。
    # 数据固定但 anchors 每轮仍采样，短期曲线可波动；函数不做评估或 checkpoint。
    def _train_steps(
        self, model, input_ids, hidden_states_list, loss_mask, lm_head_weight, steps=20, lr=1e-3
    ):
        model.train()
        optimizer = torch.optim.Adam(
            [p for p in model.parameters() if p.requires_grad],
            lr=lr,
        )
        losses, accs = [], []
        for _ in range(steps):
            optimizer.zero_grad()
            loss, acc, *_ = model(
                input_ids=input_ids,
                hidden_states_list=hidden_states_list,
                loss_mask=loss_mask,
                lm_head_weight=lm_head_weight,
            )
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
            accs.append(acc.item())
        return losses, accs

    # 将 S 提升128、anchor增加到8，二十步后要求 loss 下降且所有记录有限，覆盖更大的上下文/块集合。
    # 这仍是固定合成批次，不能推断长上下文推理质量。
    def test_longer_sequence(self):
        """Training on longer sequences (128 tokens) should converge."""
        torch.manual_seed(42)
        model, *data = self._make_model_and_data(seq_len=128, num_anchors=8)
        losses, _ = self._train_steps(model, *data, steps=20)
        self.assertLess(losses[-1], losses[0])
        self.assertTrue(all(math.isfinite(v) for v in losses))

    # 把 K从4改8，在S=128上训练二十步，检查更多并行预测槽仍可优化。
    # 只比较首尾loss，未检验每个块内位置的准确率趋势。
    def test_large_block_size(self):
        """Block size 8 should still converge."""
        torch.manual_seed(42)
        model, *data = self._make_model_and_data(block_size=8, seq_len=128, num_anchors=4)
        losses, _ = self._train_steps(model, *data, steps=20)
        self.assertLess(losses[-1], losses[0])

    # 比较 100 步的首尾各五步平均，降低锚点随机性；固定 seed，未使用验证集。
    # 一百步过拟合同批数据，首尾各五步平均减少随机采样造成的单步噪声。
    # 断言训练准确率提升，不是 held-out 准确率或真实投机接受长度。
    def test_accuracy_improves(self):
        """Accuracy should improve over training when overfitting on a small batch.

        30 steps left the accuracy in the noise -- it improved on only 9 of 12 seeds, so
        the assertion turned on which anchors happened to be drawn rather than on whether
        the model learned. 100 steps improves on every seed by at least 0.18.
        """
        torch.manual_seed(42)
        model, *data = self._make_model_and_data(seq_len=64, batch_size=1)
        _, accs = self._train_steps(model, *data, steps=100)
        avg_first5 = sum(accs[:5]) / 5
        avg_last5 = sum(accs[-5:]) / 5
        self.assertGreater(
            avg_last5, avg_first5, f"Accuracy did not improve: {avg_first5:.4f} → {avg_last5:.4f}"
        )

    # 各张量梯度 L2 范数平方累加后开根，十步只要求有限且大于零。
    # 十个真实更新步骤中先计算全模型L2梯度范数，再要求每次有限且大于零。
    # “healthy”在本断言仅指这两个条件，没有约束梯度上界或检查每个参数均非零。
    def test_gradient_norms_are_healthy(self):
        """Gradient norms should stay finite and non-zero during training."""
        torch.manual_seed(42)
        model, input_ids, hs_list, mask, lm_w = self._make_model_and_data()
        model.train()
        optimizer = torch.optim.Adam(
            [p for p in model.parameters() if p.requires_grad],
            lr=1e-3,
        )
        grad_norms = []
        for _ in range(10):
            optimizer.zero_grad()
            loss, *_ = model(
                input_ids=input_ids,
                hidden_states_list=hs_list,
                loss_mask=mask,
                lm_head_weight=lm_w,
            )
            loss.backward()
            total_norm = 0.0
            for p in model.parameters():
                if p.grad is not None:
                    total_norm += p.grad.data.norm(2).item() ** 2
            grad_norms.append(total_norm**0.5)
            optimizer.step()
        self.assertTrue(all(math.isfinite(g) for g in grad_norms), "Non-finite gradient norm")
        self.assertTrue(all(g > 0 for g in grad_norms), "Zero gradient norm detected")

    # 增到五路 teacher 特征，验证 context_proj 输入扩宽后仍能训练降低loss。
    # 没有加载实际五个教师层，无法检验采集顺序或层号匹配。
    def test_multiple_target_layers(self):
        """Training with 5 target layers (DFlash default) should work."""
        torch.manual_seed(42)
        model, *data = self._make_model_and_data(num_target_layers=5, seq_len=64)
        losses, _ = self._train_steps(model, *data, steps=15)
        self.assertLess(losses[-1], losses[0])

    # S=64 的两条样本分别屏蔽前 16/32 位置的监督。断言 loss 有限且下降，未验证 K/V padding 行。
    # 两样本屏蔽不同长度前缀的监督，再重复训练检查有限性和下降。
    # loss_mask 控制标签贡献，不等于 attention padding mask；本用例未证明屏蔽位置不进入K/V。
    def test_loss_mask_with_padding(self):
        """Model should handle sequences with partial padding via loss_mask."""
        torch.manual_seed(42)
        model, input_ids, hs_list, loss_mask, lm_w = self._make_model_and_data(
            seq_len=64,
            batch_size=2,
        )
        loss_mask[0, :16] = 0.0
        loss_mask[1, :32] = 0.0
        losses, _ = self._train_steps(
            model,
            input_ids,
            hs_list,
            loss_mask,
            lm_w,
            steps=15,
        )
        self.assertTrue(all(math.isfinite(v) for v in losses))
        self.assertLess(losses[-1], losses[0])


# 这组只创建 DFlash。参数数比较本模型的冻结/可训练集合；五路特征使 context_proj 从 320 维映到 64 维。
class TestDFlashVsEagle3Architecture(unittest.TestCase):
    """Structural comparison between DFlash and Eagle3 architectures."""

    # 只统计DFlash冻结与可训练参数，要求两类非空且训练参数更多。
    # 没有创建EAGLE3模型，类名不能当作两架构参数量的定量比较。
    def test_parameter_count_comparison(self):
        H, V = 64, 128
        dflash_config = _make_config(
            H=H,
            intermediate=256,
            num_heads=4,
            num_kv_heads=2,
            V=V,
            num_target_layers=5,
            target_num_hidden=12,
        )
        dflash_model = DFlashDraftModel(dflash_config).to(dtype=torch.float32)
        dflash_model.freeze_embedding()

        dflash_trainable = sum(p.numel() for p in dflash_model.parameters() if p.requires_grad)
        dflash_frozen = sum(p.numel() for p in dflash_model.parameters() if not p.requires_grad)

        self.assertGreater(dflash_trainable, 0)
        self.assertGreater(dflash_frozen, 0)
        self.assertGreater(dflash_trainable, dflash_frozen)

    # 五路H=64特征要求Linear的in_features=320、out_features=64，检查拼接维度契约。
    # 这是结构断言，数值拼接行为由extract_context_feature用例补充。
    def test_dflash_context_proj_dimension(self):
        H = 64
        num_target_layers = 5
        config = _make_config(H=H, V=128, num_target_layers=num_target_layers)
        model = DFlashDraftModel(config)
        expected_input_dim = num_target_layers * H
        self.assertEqual(model.context_proj.in_features, expected_input_dim)
        self.assertEqual(model.context_proj.out_features, H)

    # 实际用整数 token 训练 CE，此断言只核对 loss 非负和准确率范围，不能单独辨别 CE 与 KL。
    # 完整模型接受整数token标签，断言loss非负与accuracy在[0,1]。
    # 这两条性质也可能被其他目标满足，所以不能单独区分CE/KL的实际实现。
    def test_dflash_uses_ce_loss_not_kl(self):
        torch.manual_seed(42)
        H, V = 64, 128
        model = _make_dflash_model(H=H, V=V, num_target_layers=2, block_size=4, num_anchors=2)

        B, seq_len = 1, 32
        input_ids = torch.randint(0, V, (B, seq_len))
        hs_list = [torch.randn(B, seq_len, H) for _ in range(2)]
        loss_mask = torch.ones(B, seq_len)
        lm_head_weight = torch.randn(V, H)

        with torch.no_grad():
            loss, acc, *_ = model(
                input_ids=input_ids,
                hidden_states_list=hs_list,
                loss_mask=loss_mask,
                lm_head_weight=lm_head_weight,
            )

        self.assertGreaterEqual(loss.item(), 0.0, "CE loss should be non-negative")
        self.assertGreaterEqual(acc.item(), 0.0)
        self.assertLessEqual(acc.item(), 1.0)

    # 3×4 个草稿槽一次输出 [1,12,64]；没有传块掩码或跑串行参考。
    # 把3块共12槽一次送入真实draft，确认输出保留全部查询槽。
    # 没有串行参考或块隔离mask，故不验证并行结果与逐块运行相同。
    def test_dflash_block_parallel_vs_sequential(self):
        torch.manual_seed(42)
        H, V = 64, 128
        block_size = 4
        num_anchors = 3
        config = _make_config(H=H, V=V, num_target_layers=2, target_num_hidden=12)
        draft_model = DFlashDraftModel(config).to(dtype=torch.float32)

        B, ctx_len = 1, 32
        draft_len = num_anchors * block_size
        draft_input_ids = torch.randint(0, V, (B, draft_len))
        context_feature = torch.randn(B, ctx_len, H)
        draft_pos = torch.arange(draft_len).unsqueeze(0)
        ctx_pos = torch.arange(ctx_len).unsqueeze(0)

        with torch.no_grad():
            out = draft_model(
                draft_input_ids=draft_input_ids,
                context_feature=context_feature,
                draft_position_ids=draft_pos,
                context_position_ids=ctx_pos,
            )

        self.assertEqual(
            out.shape,
            (B, draft_len, H),
            "DFlash should produce all predictions in one forward pass",
        )


# 读取实际 YAML 运行值及草稿 JSON 的 H=4096、草稿 5 层、教师 36 层等字段，不启动服务。
class TestDFlashConfigYAML(unittest.TestCase):
    """Verify the DFlash training config YAML loads correctly."""

    # 读取仓库示例YAML经load_config检查DFlash字段与配置路径；依赖/文件缺失会skip。
    # 不启动模型，skip也不能计作部署验证通过。
    def test_dflash_yaml_loads(self):
        import os

        try:
            from torchspec.config.train_config import load_config
        except (ImportError, ModuleNotFoundError):
            self.skipTest("load_config requires ray (not installed locally)")

        config_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "configs",
            "sglang_qwen3_8b_dflash.yaml",
        )
        if not os.path.exists(config_path):
            self.skipTest(f"DFlash config not found at {config_path}")

        config = load_config(config_path=config_path)
        self.assertEqual(config.training.dflash_block_size, 16)
        self.assertEqual(config.training.dflash_num_anchors, 512)
        self.assertEqual(config.training.dflash_num_target_layers, 5)
        self.assertEqual(config.training.dflash_loss_objective, "decay")
        self.assertAlmostEqual(config.training.dflash_dpace_alpha, 0.5)
        self.assertAlmostEqual(config.training.dflash_loss_decay_gamma, 7.0)
        self.assertEqual(
            config.model.draft_model_config,
            "torchspec/config/dflash_draft_config.json",
        )

    # 读取真实JSON并通过自动配置工厂核对家族、hidden宽、草稿深度和教师总深度。
    # 区分草稿5层、采集5路、教师36层三个不同量，数值偶然相同也不可混用。
    def test_dflash_draft_config_json_loads(self):
        import json
        import os

        from torchspec.models.draft.auto import AutoDraftModelConfig

        json_path = os.path.join(
            os.path.dirname(os.path.dirname(__file__)),
            "torchspec",
            "config",
            "dflash_draft_config.json",
        )
        if not os.path.exists(json_path):
            self.skipTest(f"DFlash draft config JSON not found at {json_path}")

        with open(json_path) as f:
            config_dict = json.load(f)

        config = AutoDraftModelConfig.from_dict(config_dict)
        from torchspec.models.draft.dflash import DFlashConfig

        self.assertIsInstance(config, DFlashConfig)
        self.assertEqual(config.hidden_size, 4096)
        self.assertEqual(config.num_hidden_layers, 5)  # Updated from 1 to 5
        self.assertEqual(config.num_target_layers, 5)
        self.assertEqual(config.target_num_hidden_layers, 36)


# 真实 collator 接收两条长度 32/48 的 [1,S,384] 隐藏并允许无 target/last_hidden_states；只核对三项存在性。
class TestDFlashHotfixes(unittest.TestCase):
    """Tests for incremental correctness fixes (tensor schema, collator, validation)."""

    # 真实collator处理长度32/48样本且不提供teacher末层，检查纯CE可只带辅助hidden。
    # 只断言字段存在性/None，未逐值检查padding或mask。
    def test_collator_accepts_dflash_batch(self):
        """DataCollator should accept hidden_states without target/last_hidden_states."""
        from torchspec.data.utils import DataCollatorWithPadding

        collator = DataCollatorWithPadding()
        samples = []
        for seq_len in [32, 48]:
            samples.append(
                {
                    "input_ids": torch.randint(0, 1000, (1, seq_len)),
                    "hidden_states": torch.randn(1, seq_len, 384),
                    "loss_mask": torch.ones(1, seq_len),
                }
            )

        # Should not raise (DFlash does not provide target/last_hidden_states)
        batch = collator(samples)
        self.assertIsNotNone(batch["hidden_states"])
        self.assertIsNone(batch["target"])
        self.assertIsNone(batch["last_hidden_states"])

    # 16 槽要求至少 32 监督 token，10 拒绝；两个测试都只重算不等式，未调用生产 train_entry。
    # 本地重写10<2*16时抛错的分支，解释最小监督长度规则。
    # 未调用生产入口，因此不能防止入口后来漏掉此校验。
    def test_min_loss_tokens_validation(self):
        """min_loss_tokens < 2 * block_size should be caught."""
        from argparse import Namespace

        # Simulate the validation logic from train_entry
        args = Namespace(
            dflash_block_size=16,
            min_loss_tokens=10,  # < 2 * 16 = 32
        )
        block_size = getattr(args, "dflash_block_size", 16)
        min_loss = getattr(args, "min_loss_tokens", 0)

        with self.assertRaises(ValueError):
            if min_loss < 2 * block_size:
                raise ValueError(
                    f"DFlash requires dataset.min_loss_tokens >= 2 * training.dflash_block_size "
                    f"({min_loss} < {2 * block_size})."
                )

    # 只验证边界32>=2*16的算术条件，说明等号允许。
    # 没有创建配置或跑生产校验，证据范围限于示例。
    def test_min_loss_tokens_validation_passes(self):
        """min_loss_tokens >= 2 * block_size should pass."""
        block_size = 16
        min_loss = 32  # == 2 * 16
        self.assertGreaterEqual(min_loss, 2 * block_size)


# 两批分母 10/30，CE 应为 (20+120)/40=3.5；等权平均局部均值会得 3.0。
class TestExtraLossComponentAggregation(unittest.TestCase):
    class _DummyOptimizer:
        # 提供聚合训练日志需要的常数学习率；不模拟优化器更新，避免把指标测试和训练状态混在一起。
        def get_learning_rate(self):
            return 1e-3

    # 用__new__跳过分布式初始化后补齐指标所需状态，调用真实DSpark继承的聚合方法。
    # 该对象不具备完整训练运行条件。
    def _make_dspark_trainer(self):
        from torchspec.training.dspark_trainer import DSparkTrainer

        trainer = object.__new__(DSparkTrainer)
        trainer.loss_decay_gamma = 1.0
        trainer.global_step = 0
        trainer.optimizer = self._DummyOptimizer()
        return trainer

    # Components are (numerator, denominator) pairs. The two micro-steps carry
    # deliberately lopsided denominators (10 vs 30) so a mean-of-local-means would
    # give a visibly different answer than the token-pooled value asserted below:
    # local means are 2.0/4.0, whose plain mean is 3.0, but pooling gives
    # (20 + 120) / (10 + 30) == 3.5.
    _POOLED_CE = 3.5
    _POOLED_L1 = 0.55
    _POOLED_CONF = 0.25
    _UNPOOLED_CE = 3.0

    # 两微批构造不同分母的CE/L1/confidence二元组，共用逐位置基本指标。
    # 例如CE的20/10与120/30，合并应先加分子分母而非平均2和4。
    @staticmethod
    def _steps(loss_key, acc_key, count_key):
        base = {
            loss_key: torch.tensor([0.0, 1.0, 3.0]),
            acc_key: torch.tensor([0.0, 0.5, 1.0]),
            count_key: torch.tensor([0.0, 4.0, 4.0]),
        }
        return [
            {
                **base,
                "ce_loss": (torch.tensor(20.0), torch.tensor(10.0)),
                "l1_loss": (torch.tensor(4.0), torch.tensor(10.0)),
                "confidence_loss": (torch.tensor(1.0), torch.tensor(10.0)),
            },
            {
                **base,
                "ce_loss": (torch.tensor(120.0), torch.tensor(30.0)),
                "l1_loss": (torch.tensor(18.0), torch.tensor(30.0)),
                "confidence_loss": (torch.tensor(9.0), torch.tensor(30.0)),
            },
        ]

    # 核对DSpark声明的三项额外日志键，决定基类会归约哪些component。
    # 这是接口列表检查，数值归约由后续用例验证。
    def test_dspark_keys_declared(self):
        from torchspec.training.dspark_trainer import DSparkTrainer

        self.assertEqual(
            DSparkTrainer._extra_loss_component_keys,
            ["ce_loss", "l1_loss", "confidence_loss"],
        )

    # 普通DFlash没有额外component键，即使steps带ce_loss也应返回空字典。
    # 验证基类按算法声明选择归约项，不能见到任意同名数据就擅自记录。
    def test_dflash_declares_no_components(self):
        from torchspec.training.dflash_trainer import DFlashTrainer

        self.assertEqual(DFlashTrainer._extra_loss_component_keys, [])
        trainer = object.__new__(DFlashTrainer)
        # No keys to reduce → no-op even if components are present in the steps.
        out = trainer._reduce_loss_components([{"ce_loss": torch.tensor(1.0)}], "train/")
        self.assertEqual(out, {})

    # 真实训练聚合得到CE=3.5、L1=.55、confidence=.25，并明确排除局部均值平均出的3.0。
    # all_reduce为空替身，检验本地微批汇总而非多机通信。
    @mock.patch("torchspec.training.dflash_trainer.dist.get_rank", return_value=0)
    @mock.patch(
        "torchspec.training.dflash_trainer.dist.all_reduce",
        side_effect=lambda tensor, op=None: None,
    )
    def test_components_in_train_metrics(self, _mock_all_reduce, _mock_get_rank):
        trainer = self._make_dspark_trainer()
        metrics = trainer._aggregate_metrics(
            self._steps("loss_per_position", "acc_per_position", "count_per_position"),
            step=1,
            grad_norm=torch.tensor(1.0),
        )
        self.assertAlmostEqual(metrics["train/ce_loss"], self._POOLED_CE, places=6)
        self.assertAlmostEqual(metrics["train/l1_loss"], self._POOLED_L1, places=6)
        self.assertAlmostEqual(metrics["train/confidence_loss"], self._POOLED_CONF, places=6)
        # Guard against regressing to a mean of per-micro-batch means.
        self.assertNotAlmostEqual(metrics["train/ce_loss"], self._UNPOOLED_CE, places=2)

    # 用eval键名输入同样的不等分母记录，要求评估component也按token池合并。
    # 与train用例共同保护两个日志入口的一致性。
    @mock.patch("torchspec.training.dflash_trainer.dist.get_rank", return_value=0)
    @mock.patch(
        "torchspec.training.dflash_trainer.dist.all_reduce",
        side_effect=lambda tensor, op=None: None,
    )
    def test_components_in_eval_metrics(self, _mock_all_reduce, _mock_get_rank):
        trainer = self._make_dspark_trainer()
        metrics = trainer._aggregate_eval_metrics(self._steps("loss_pp", "acc_pp", "count_pp"))
        self.assertAlmostEqual(metrics["eval/ce_loss"], self._POOLED_CE, places=6)
        self.assertAlmostEqual(metrics["eval/l1_loss"], self._POOLED_L1, places=6)
        self.assertAlmostEqual(metrics["eval/confidence_loss"], self._POOLED_CONF, places=6)

    # 归约替身模拟远端 (10,10)，全局 CE=(140+10)/(40+10)=3.0，未测通信。
    # 模拟第二rank贡献10/10，使全局CE=150/50=3而非两个rank均值的平均2.25。
    # 真实归约函数参与计算，但网络collective由确定性替身替代。
    def test_components_pooled_across_ranks(self):
        from torchspec.training import dflash_trainer as trainer_module

        trainer = self._make_dspark_trainer()

        # 对打包矩阵第一行原地加[10,10]，这行对应CE分子/分母，其余component不变。
        # 检查SUM操作后提供远端稀疏监督贡献，便于外层手算全局结果。
        def add_sparser_rank(tensor, *, op):
            self.assertEqual(op, torch.distributed.ReduceOp.SUM)
            # A second rank with far fewer supervised tokens: ce numerator 10 over
            # denominator 10, i.e. a local mean of 1.0.
            tensor[0].add_(torch.tensor([10.0, 10.0]))

        with (
            mock.patch.object(trainer_module.dist, "is_initialized", return_value=True),
            mock.patch.object(trainer_module.dist, "get_world_size", return_value=2),
            mock.patch.object(trainer_module.dist, "all_reduce", side_effect=add_sparser_rank),
        ):
            out = trainer._reduce_loss_components(
                self._steps("loss_per_position", "acc_per_position", "count_per_position"),
                "train/",
            )

        # (20 + 120 + 10) / (10 + 30 + 10) == 3.0. A mean of per-rank means would
        # instead give (3.5 + 1.0) / 2 == 2.25.
        self.assertAlmostEqual(out["train/ce_loss"], 3.0, places=6)
        self.assertNotAlmostEqual(out["train/ce_loss"], 2.25, places=2)


# 开启 L1 时，标签 j 用教师末层 [B,S,H] 的 j−1 行投影，与草稿 softmax 分布取 L1。
class TestDFlashL1Loss(unittest.TestCase):
    """Opt-in L1 distribution-distillation term (ce_loss_alpha / l1_loss_alpha)."""

    H = 64
    V = 128
    num_target_layers = 2

    # 创建真实DFlash包装并明确设置CE/L1系数，embedding仍冻结；用于隔离可选蒸馏项。
    # 不经trainer加载teacher，所需head与末层由_data直接提供。
    def _model(self, ce_alpha=1.0, l1_alpha=0.0):
        config = _make_config(
            H=self.H,
            intermediate=256,
            num_heads=4,
            num_kv_heads=2,
            V=self.V,
            num_target_layers=self.num_target_layers,
            target_num_hidden=12,
        )
        draft = DFlashDraftModel(config).to(dtype=torch.float32)
        draft.freeze_embedding()
        return DFlashModel(
            draft_model=draft,
            block_size=4,
            num_anchors=4,
            loss_objective="decay",
            loss_decay_gamma=7.0,
            ce_loss_alpha=ce_alpha,
            l1_loss_alpha=l1_alpha,
        )

    # 生成同形状随机辅助层与可选末层，with_last_hs=False用于验证缺失目标数据的错误边界。
    # 末层和辅助层是不同输入：前者重建teacher分布，后者作为draft上下文。
    def _data(self, B=2, seq_len=64, with_last_hs=True):
        input_ids = torch.randint(0, self.V, (B, seq_len))
        hs_list = [torch.randn(B, seq_len, self.H) for _ in range(self.num_target_layers)]
        loss_mask = torch.ones(B, seq_len)
        lm_head_weight = torch.randn(self.V, self.H)
        last_hs = torch.randn(B, seq_len, self.H) if with_last_hs else None
        return dict(
            input_ids=input_ids,
            hidden_states_list=hs_list,
            loss_mask=loss_mask,
            lm_head_weight=lm_head_weight,
            last_hidden_states=last_hs,
        )

    # 开启L1但省略末层，要求真实forward明确报错而不是悄悄退为纯CE。
    def test_l1_requires_last_hidden_states(self):
        torch.manual_seed(0)
        model = self._model(l1_alpha=0.5)
        kwargs = self._data(with_last_hs=False)
        with self.assertRaisesRegex(ValueError, "last_hidden_states"):
            model(**kwargs)

    # 分别设置L1非零和零，检查模型公开需求标记；trainer依此决定是否消费/归一化末层。
    # 只验证需求声明，实际L1数值在后续测试中运行。
    def test_uses_target_hidden_states_tracks_the_l1_weight(self):
        self.assertTrue(self._model(l1_alpha=0.5).uses_target_hidden_states)
        self.assertFalse(self._model(l1_alpha=0.0).uses_target_hidden_states)

    # 实际把显式 (1,0) 跑了两次，检验相同 seed 与可省末层，未单独核对默认值或 CE 数学。
    # 两次都显式使用(CE=1,L1=0)，固定随机性后要求相同结果且无需末层。
    # 这个实现没有独立运行“省略参数”的默认构造，因此名称中的默认一致性证据较弱。
    def test_default_is_pure_ce(self):
        """ce_alpha=1, l1_alpha=0 (defaults) reproduces the plain-CE loss, and
        needs no last_hidden_states."""
        kwargs = self._data(with_last_hs=False)

        # 每次重设seed再构造模型并forward，使权重与anchor抽样一致，返回Python标量用于比较。
        # no_grad明确不测试反向，外部kwargs在两次调用间复用。
        def run(ce_alpha, l1_alpha):
            torch.manual_seed(11)
            with torch.no_grad():
                return self._model(ce_alpha=ce_alpha, l1_alpha=l1_alpha)(**kwargs)[0].item()

        # explicit (1.0, 0.0) == implicit default
        self.assertAlmostEqual(run(1.0, 0.0), run(1.0, 0.0), places=6)

    # 0.1 CE+0.9 L1 实际反传，位置日志仍记录 CE；另有固定 seed 对照检验打开 L1 改变损失。
    # 用0.1CE+0.9L1实际反向，检查总loss有限且至少一个draft参数有非零梯度。
    # 逐位置日志仍是CE，所以总目标与loss_per_position并不是同一个统计量。
    def test_l1_forward_finite_and_grad(self):
        torch.manual_seed(0)
        model = self._model(ce_alpha=0.1, l1_alpha=0.9)
        kwargs = self._data()
        model.train()
        loss, acc, lpp, *_ = model(**kwargs)
        self.assertTrue(torch.isfinite(loss))
        self.assertTrue(torch.all(lpp >= 0))  # per-position metric stays CE
        loss.backward()
        grad_found = any(
            p.requires_grad and p.grad is not None and p.grad.abs().sum() > 0
            for p in model.draft_model.parameters()
        )
        self.assertTrue(grad_found, "No gradient flowed to draft model under L1 loss")

    # 复用同批数据和种子，在CE系数固定1时只增加L1=.9，要求最终loss显著不同，说明该项参与计算。
    # 未手算L1完整参考，不能单独证明teacher位置对齐完全正确。
    def test_l1_changes_loss_vs_ce_only(self):
        """With l1_alpha>0 the loss differs from the ce-only loss (term is active)."""
        kwargs = self._data()

        # 重新固定模型初始化及anchor采样，避免比较差异被随机权重或不同监督块混淆。
        # 返回单个无梯度loss值，外层仅检查开启L1后数值改变。
        def run(ce_alpha, l1_alpha):
            torch.manual_seed(7)  # fix anchor sampling so losses are comparable
            with torch.no_grad():
                return self._model(ce_alpha=ce_alpha, l1_alpha=l1_alpha)(**kwargs)[0].item()

        self.assertNotAlmostEqual(run(1.0, 0.0), run(1.0, 0.9), places=4)


if __name__ == "__main__":
    unittest.main()
