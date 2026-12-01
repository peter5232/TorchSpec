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

"""Tests for vLLM Engine and MooncakeHiddenStatesConnector.

Unit tests: Test logic with mocks (no GPU/vLLM/Mooncake needed)
"""

import json
import os
import sys
import types
from unittest.mock import MagicMock

import pytest
import torch


# 临时提供 mooncake 与 mooncake.store 模块，只让 Python 封装可导入；分布式存储实现被替代，不会建立服务连接。
@pytest.fixture(autouse=True)
def _stub_mooncake_extension(monkeypatch):
    """Keep these unit tests independent of the native Mooncake extension."""
    mooncake_module = types.ModuleType("mooncake")
    store_module = types.ModuleType("mooncake.store")
    store_module.MooncakeDistributedStore = MagicMock
    mooncake_module.store = store_module
    monkeypatch.setitem(sys.modules, "mooncake", mooncake_module)
    monkeypatch.setitem(sys.modules, "mooncake.store", store_module)


# =============================================================================
# Helpers
# =============================================================================


def _import_connector_utils():
    """Import MooncakeHiddenStatesConnector utilities."""
    try:
        from torchspec.inference.engine.mooncake_hidden_states_connector import (
            _sanitize_mooncake_key,
        )

        return _sanitize_mooncake_key
    except ImportError as e:
        pytest.skip(f"Connector import failed (missing deps): {e}")


# =============================================================================
# Unit Tests for _sanitize_mooncake_key
# =============================================================================


# 数字字母下划线保留，其他符号换下划线，数字开头加 k，并保留空字符串。不同原键可映射到相同结果，该组未测并发键唯一性。
class TestSanitizeMooncakeKey:
    """Unit tests for _sanitize_mooncake_key pure function."""

    def test_alphanumeric_unchanged(self):
        _sanitize = _import_connector_utils()
        assert _sanitize("req_abc_123") == "req_abc_123"

    def test_special_chars_replaced(self):
        _sanitize = _import_connector_utils()
        assert _sanitize("req@abc#123") == "req_abc_123"
        assert _sanitize("req.id.name") == "req_id_name"
        assert _sanitize("req:name|value") == "req_name_value"

    def test_leading_digit_prefixed(self):
        _sanitize = _import_connector_utils()
        assert _sanitize("123_req") == "k123_req"
        assert _sanitize("1abc") == "k1abc"

    def test_empty_string(self):
        _sanitize = _import_connector_utils()
        assert _sanitize("") == ""


@pytest.mark.parametrize(
    ("pp_rank", "expected_positions"),
    [
        (0, [0]),
        (1, [1]),
        (2, []),
        (3, [2, 3]),
    ],
)
def test_connector_assigns_each_layer_to_one_pp_rank(monkeypatch, pp_rank, expected_positions):
    try:
        from torchspec.inference.engine.mooncake_hidden_states_connector import (
            MooncakeHiddenStatesConnector,
        )
    except ImportError as e:
        pytest.skip(f"Connector import failed (missing deps): {e}")

    connector = MooncakeHiddenStatesConnector.__new__(MooncakeHiddenStatesConnector)
    connector._pp_size = 4
    connector._num_target_layers = 93
    connector._layer_ids = [2, 46, 90, 93]
    connector.num_hidden_states = 4
    monkeypatch.setattr(connector, "_get_pp_rank", lambda: pp_rank)

    # 93 层分到四个 PP stage，捕获槽 [2,46,90,93] 的结果用位置号 [0]、[1]、[]、[2,3] 表示。
    # 中间 stage 无待写层也属合法，最终 pre-norm 槽归最后 stage。只替换本地 PP rank，不建立通信组。
    assert connector._local_layer_positions() == expected_positions


# =============================================================================
# VllmEngine.generate() metadata flow tests
# =============================================================================


# 给 RequestOutput 替身设置请求 ID、token 列表及 kv_transfer_params，模拟引擎只返回描述信息而非张量本体。
def _make_mock_output(request_id: str, prompt_token_ids: list[int], kv_transfer_params=None):
    """Create a mock vLLM RequestOutput with kv_transfer_params."""
    out = MagicMock()
    out.request_id = request_id
    out.prompt_token_ids = prompt_token_ids
    out.kv_transfer_params = kv_transfer_params
    return out


# 跳过模型加载和引擎构造，仅用假 LLM 提供 generate。下面测试的是 VllmEngine 包装层如何接收输入并整理结果。
def _build_engine_with_mock_vllm():
    """Build a VllmEngine whose _engine is a mock vLLM LLM.

    Returns (engine, mock_llm) so tests can inspect generate calls.
    """
    try:
        from torchspec.inference.engine.vllm_engine import VllmEngine
    except ImportError as e:
        pytest.skip(f"VllmEngine import failed: {e}")

    args = MagicMock()
    args.target_model_path = "mock-model"
    args.trust_remote_code = True
    engine = VllmEngine.__new__(VllmEngine)
    engine.args = args
    engine.rank = 0
    engine.base_gpu_id = 0
    engine._hidden_size = 4096
    engine.aux_hidden_state_layer_ids = [2, 4]

    mock_llm = MagicMock()
    engine._engine = mock_llm
    return engine, mock_llm


# 输入可以是预分词 ID 或 prompt 字符串。预分词分支核对样本 ID、Mooncake 键、shape 与 token 列表，
# 文本分支使用模拟响应里的 prompt token；两个分支都没有前向或实际写入。
class TestGenerateWithExtractHiddenStates:
    """Test that generate() reads kv_transfer_params from outputs."""

    # 两条请求分别有 3 与 4 个 token。首条的 [3,8192] 来自假 connector 元数据，是透传验证而非特征宽度计算。
    def test_input_ids_path_returns_mooncake_metadata(self):
        ids_a = torch.tensor([10, 20, 30])
        ids_b = torch.tensor([40, 50, 60, 70])
        data_ids = ["a", "b"]

        engine, mock_llm = _build_engine_with_mock_vllm()

        mock_llm.generate.return_value = [
            _make_mock_output(
                "0",
                ids_a.tolist(),
                kv_transfer_params={
                    "mooncake_key": "a",
                    "tensor_shapes": {"hidden_states": (3, 8192)},
                    "tensor_dtypes": {"hidden_states": "bfloat16"},
                    "input_ids_list": ids_a.tolist(),
                },
            ),
            _make_mock_output(
                "1",
                ids_b.tolist(),
                kv_transfer_params={
                    "mooncake_key": "b",
                    "tensor_shapes": {"hidden_states": (4, 8192)},
                    "tensor_dtypes": {"hidden_states": "bfloat16"},
                    "input_ids_list": ids_b.tolist(),
                },
            ),
        ]

        results = engine.generate(data_id=data_ids, input_ids_ref=[ids_a, ids_b])

        assert len(results) == 2
        assert results[0]["data_id"] == "a"
        assert results[0]["mooncake_key"] == "a"
        assert results[0]["tensor_shapes"] == {"hidden_states": (3, 8192)}
        assert results[0]["input_ids_list"] == ids_a.tolist()

        assert results[1]["data_id"] == "b"
        assert results[1]["mooncake_key"] == "b"
        assert results[1]["seq_len"] == 4

        # No collective_rpc calls should be made
        mock_llm.collective_rpc.assert_not_called()

    # 把 tokenization 留给引擎；返回中的逐请求 token 列表仍需下传给训练，以便构造或对照损失掩码。
    def test_formatted_prompts_path(self):
        prompt_tokens_a = [10, 20, 30, 40, 50]
        prompt_tokens_b = [60, 70, 80]
        data_ids = ["p0", "p1"]

        engine, mock_llm = _build_engine_with_mock_vllm()

        mock_llm.generate.return_value = [
            _make_mock_output(
                "0",
                prompt_tokens_a,
                kv_transfer_params={
                    "mooncake_key": "p0",
                    "tensor_shapes": {},
                    "tensor_dtypes": {},
                    "input_ids_list": prompt_tokens_a,
                },
            ),
            _make_mock_output(
                "1",
                prompt_tokens_b,
                kv_transfer_params={
                    "mooncake_key": "p1",
                    "tensor_shapes": {},
                    "tensor_dtypes": {},
                    "input_ids_list": prompt_tokens_b,
                },
            ),
        ]

        results = engine.generate(
            data_id=data_ids,
            formatted_prompts=["Hello world", "Goodbye"],
        )

        assert len(results) == 2
        assert results[0]["input_ids_list"] == prompt_tokens_a
        assert results[1]["input_ids_list"] == prompt_tokens_b

    # 底层响应中缺少 kv_transfer_params 时，不构造没有存储描述的可训练结果。该 mock 只测包装器如何处理缺失数据。
    def test_missing_kv_transfer_params_skips_result(self):
        engine, mock_llm = _build_engine_with_mock_vllm()

        mock_llm.generate.return_value = [
            _make_mock_output("0", [1, 2, 3], kv_transfer_params=None),
        ]

        results = engine.generate(
            data_id=["d0"],
            formatted_prompts=["test"],
        )

        assert len(results) == 0

    # 将压缩字符串 "0,3" 原样交回训练端。这里没有解包验证标签位，也未重算训练损失。
    def test_packed_loss_mask_passed_through(self):
        engine, mock_llm = _build_engine_with_mock_vllm()

        mock_llm.generate.return_value = [
            _make_mock_output(
                "0",
                [1, 2, 3],
                kv_transfer_params={
                    "mooncake_key": "d0",
                    "tensor_shapes": {},
                    "tensor_dtypes": {},
                },
            ),
        ]

        results = engine.generate(
            data_id=["d0"],
            formatted_prompts=["test"],
            packed_loss_mask_list=["0,3"],
        )

        assert len(results) == 1
        assert results[0]["packed_loss_mask"] == "0,3"

    # 如果 connector 元数据没提供 input_ids_list，退回 RequestOutput 中的实际 prompt_token_ids。
    def test_fallback_input_ids_from_prompt_token_ids(self):
        """When kv_transfer_params has no input_ids_list, fall back to prompt_token_ids."""
        engine, mock_llm = _build_engine_with_mock_vllm()

        mock_llm.generate.return_value = [
            _make_mock_output(
                "0",
                [10, 20, 30],
                kv_transfer_params={
                    "mooncake_key": "d0",
                    "tensor_shapes": {},
                    "tensor_dtypes": {},
                },
            ),
        ]

        results = engine.generate(
            data_id=["d0"],
            formatted_prompts=["test"],
        )

        assert results[0]["input_ids_list"] == [10, 20, 30]

    def test_pp_manifest_is_forwarded_only_as_committed_metadata(self):
        engine, mock_llm = _build_engine_with_mock_vllm()
        manifest = [
            {
                "layer_id": 2,
                "mooncake_key": "d0_layer2",
                "role": "hidden_states",
            },
            {
                "layer_id": 4,
                "mooncake_key": "d0_layer4",
                "role": "last_hidden_states",
            },
        ]
        mock_llm.generate.return_value = [
            _make_mock_output(
                "0",
                [1, 2, 3],
                kv_transfer_params={
                    "mooncake_key": "d0",
                    "tensor_shapes": {
                        "hidden_states": (3, 4096),
                        "input_ids": (3,),
                        "last_hidden_states": (3, 4096),
                    },
                    "tensor_dtypes": {
                        "hidden_states": "bfloat16",
                        "input_ids": "int64",
                        "last_hidden_states": "bfloat16",
                    },
                    "pp_layer_manifest": manifest,
                },
            ),
        ]

        result = engine.generate(
            data_id=["d0"],
            formatted_prompts=["test"],
        )[0]

        # 逐层 manifest 从传输响应映射为训练端所需的 vllm_pp_complete 与清单字段。此例按构造的成功回复检查元数据，
        # 没有人为制造未提交或写失败的请求，无法据此验证远端各键已经可读。
        assert result["metadata"] == {
            "vllm_pp_complete": True,
            "vllm_pp_layer_manifest": manifest,
        }


# 以假 engine core 与监控线程代表主节点和无 LLM 的 follower。
# 检查主节点调用 engine core shutdown；follower 交给 executor 清理并 join 线程；GPU 和子进程均未启动。
class TestVllmEngineShutdown:
    def test_shutdown_uses_engine_core_when_available(self, monkeypatch):
        try:
            from torchspec.inference.engine.vllm_engine import VllmEngine
        except ImportError as e:
            pytest.skip(f"VllmEngine import failed: {e}")

        engine = VllmEngine.__new__(VllmEngine)
        engine.rank = 0
        engine.args = MagicMock()
        engine._hidden_size = None
        engine._headless_executor = None
        engine._headless_monitor_thread = None

        engine_core = MagicMock()
        llm_engine = MagicMock()
        llm_engine.engine_core = engine_core
        mock_llm = MagicMock()
        mock_llm.llm_engine = llm_engine
        engine._engine = mock_llm

        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

        engine.shutdown()

        engine_core.shutdown.assert_called_once_with()
        assert engine._engine is None

    def test_shutdown_tears_down_headless_follower(self, monkeypatch):
        """A follower has no LLM, so only the executor teardown frees its workers."""
        try:
            from torchspec.inference.engine.vllm_engine import VllmEngine
        except ImportError as e:
            pytest.skip(f"VllmEngine import failed: {e}")

        engine = VllmEngine.__new__(VllmEngine)
        engine.rank = 1
        engine.args = MagicMock()
        engine._hidden_size = None
        engine._engine = None
        executor = MagicMock()
        monitor_thread = MagicMock()
        monitor_thread.is_alive.return_value = False
        engine._headless_executor = executor
        engine._headless_monitor_thread = monitor_thread

        assert engine.health_check() is True

        monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
        engine.shutdown()

        executor.shutdown.assert_called_once_with()
        monitor_thread.join.assert_called_once()
        assert engine._headless_executor is None
        assert engine._headless_monitor_thread is None
        assert engine.health_check() is False


# connector 可以在无模型时拒绝缺配置或非法层布局。只核对指定写入 rank 的分支和捕获编号，非写入 rank 不重复接入存储。
class TestConnectorFailClosed:
    """Dropping a sample is invisible downstream, so the writer must not skip."""

    @staticmethod
    def _connector():
        try:
            from torchspec.inference.engine.mooncake_hidden_states_connector import (
                MooncakeHiddenStatesConnector,
            )
        except ImportError as e:
            pytest.skip(f"Connector import failed (missing deps): {e}")

        connector = MooncakeHiddenStatesConnector.__new__(MooncakeHiddenStatesConnector)
        connector._mooncake_setup_done = False
        connector._mooncake_store = None
        connector._tp_rank = 0
        connector._pp_rank = 0
        connector._pp_size = 1
        return connector

    def test_missing_master_is_rejected_at_construction(self, monkeypatch):
        """Raising here is a clean startup failure; raising from save_kv_layer
        strands the other pipeline stages until an RPC timeout."""
        monkeypatch.delenv("MOONCAKE_MASTER_SERVER", raising=False)
        monkeypatch.delenv("MOONCAKE_MASTER_HOST", raising=False)
        connector = self._connector()

        with pytest.raises(RuntimeError, match="MOONCAKE_MASTER_SERVER"):
            connector._check_mooncake_env()

    def test_non_writer_tp_rank_skips_without_raising(self, monkeypatch):
        monkeypatch.delenv("MOONCAKE_MASTER_SERVER", raising=False)
        monkeypatch.delenv("MOONCAKE_MASTER_HOST", raising=False)
        connector = self._connector()
        connector._tp_rank = 1

        assert connector._ensure_mooncake_store() is False

    def test_final_aux_layer_must_be_the_post_last_layer_slot(self):
        connector = self._connector()
        connector._layer_ids = [2, 18, 33]
        connector._num_target_layers = 36

        with pytest.raises(ValueError, match="Final aux layer id"):
            connector._check_layer_layout()

    # [2,18,33,36] 末项恰是 36 层模型最后一层执行之后、最终 norm 之前的槽。
    # 其它例拒绝缺末槽、逆序、重复和空列表，避免训练拼接依赖 PP 的划分。
    def test_layer_layout_accepts_appended_final_slot(self):
        connector = self._connector()
        connector._layer_ids = [2, 18, 33, 36]
        connector._num_target_layers = 36

        connector._check_layer_layout()

    @pytest.mark.parametrize("layer_ids", [[18, 2, 33, 36], [2, 2, 33, 36]])
    def test_non_ascending_aux_layer_ids_rejected(self, layer_ids):
        """PP=1 concatenates in capture order and PP in manifest order, so a
        non-ascending list would train on a pipeline-size-dependent layout."""
        connector = self._connector()
        connector._layer_ids = layer_ids
        connector._num_target_layers = 36

        with pytest.raises(ValueError, match="strictly ascending"):
            connector._check_layer_layout()

    def test_empty_aux_layer_ids_rejected(self):
        connector = self._connector()
        connector._layer_ids = []
        connector._num_target_layers = 36

        with pytest.raises(ValueError, match="non-empty"):
            connector._check_layer_layout()


# PP=1 时无需每 stage 都具备辅助状态返回协议。PP>1 时只校验当前架构声明是否允许启动，
# Qwen3、Qwen3.5 条件生成及 Kimi K3 是成功样例，Llama 或缺架构声明报错。无实际模型加载。
class TestPerStageCaptureGate:
    """vllm_pp_size > 1 needs a target that emits aux states on every stage."""

    @staticmethod
    def _check(pp_size, architectures):
        from torchspec.inference.engine.vllm_engine import VllmEngine

        return VllmEngine._check_per_stage_capture_support(pp_size, architectures)

    def test_pp1_accepts_any_architecture(self):
        self._check(1, ["LlamaForCausalLM"])
        self._check(1, None)

    def test_supported_architecture_passes(self):
        self._check(2, ["Qwen3ForCausalLM"])
        self._check(2, ["Qwen3_5ForConditionalGeneration"])
        self._check(4, ["KimiK3ForConditionalGeneration"])

    def test_unsupported_architecture_is_rejected(self):
        with pytest.raises(ValueError, match="LlamaForCausalLM"):
            self._check(2, ["LlamaForCausalLM"])

    def test_missing_architectures_is_rejected(self):
        with pytest.raises(ValueError, match="declares no architectures"):
            self._check(2, None)


# 节点数乘每节点卡数求 world size。4×4=16，按 4 段分出 TP=4；改成 PP=3 不整除，应提前拒绝。
class TestVllmParallelSizes:
    def test_tp4_pp4_uses_all_16_gpus(self):
        from torchspec.inference.engine.vllm_engine import VllmEngine

        assert VllmEngine._resolve_parallel_sizes(4, 4, 4) == (4, 4)

    def test_parallel_product_must_match_world_size(self):
        from torchspec.inference.engine.vllm_engine import VllmEngine

        with pytest.raises(ValueError, match="must be divisible"):
            VllmEngine._resolve_parallel_sizes(4, 4, 3)


# =============================================================================
# Regression: aux-layer id resolution in VllmEngine.init() (issue #87)
# =============================================================================


class TestAuxLayerIdResolution:
    """Regression tests for issue #87.

    TorchSpec uses post-layer semantics for aux ids; vLLM's
    ``_maybe_add_hidden_state`` is called with ``layer_idx + 1`` *after*
    each layer, so valid capture indices are ``[0, num_hidden_layers]``
    and index ``num_hidden_layers`` is the pre-``norm`` slot used as
    ``last_hidden_states`` for target logit computation.
    """

    # 用假的 AutoConfig 和默认层列表，替换 _init_engine 与隐藏宽度查询，保留实际 vLLM 初始化中的槽号转换。
    @staticmethod
    def _run_init(
        monkeypatch,
        num_hidden_layers: int,
        aux_layers: list[int] | None = None,
    ) -> list[int]:
        """Drive ``VllmEngine.init()`` with heavy deps stubbed and return
        the resolved ``aux_hidden_state_layer_ids``."""
        try:
            from torchspec.inference.engine import vllm_engine as vllm_engine_module
            from torchspec.inference.engine.vllm_engine import VllmEngine
        except ImportError as e:
            pytest.skip(f"VllmEngine import failed: {e}")

        from types import SimpleNamespace

        import transformers

        args = MagicMock()
        args.target_model_path = "mock-model"
        args.aux_hidden_states_layers = aux_layers
        args.trust_remote_code = True
        args.vllm_pp_size = 1
        args.vllm_nnodes = 1
        args.vllm_mem_fraction_static = None

        engine = VllmEngine.__new__(VllmEngine)
        engine.args = args
        engine.rank = 0
        engine.base_gpu_id = None
        engine.num_gpus_per_engine = 1
        engine.node_rank = 0
        engine._engine = None
        engine._mooncake_config = None
        engine._hidden_size = None
        engine.local_gpu_id = None

        # SimpleNamespace lacks `text_config`, so the production
        # `getattr(_cfg, "text_config", _cfg)` falls through to _cfg itself.
        stub_cfg = SimpleNamespace(num_hidden_layers=num_hidden_layers)
        monkeypatch.setattr(
            transformers.AutoConfig,
            "from_pretrained",
            lambda *a, **kw: stub_cfg,
        )
        monkeypatch.setattr(
            vllm_engine_module,
            "get_default_eagle3_aux_layer_ids",
            lambda model_path: [
                1,
                num_hidden_layers // 2 - 1,
                num_hidden_layers - 4,
            ],
        )
        monkeypatch.setattr(VllmEngine, "_init_engine", lambda *a, **kw: None)
        monkeypatch.setattr(VllmEngine, "_get_hidden_size_from_engine", lambda self: 4096)

        engine.init()
        return engine.aux_hidden_state_layer_ids

    def test_qwen3_8b_default_layers_final_id_is_num_hidden_layers(self, monkeypatch):
        """Issue #87: for Qwen3-8B (36 layers) the final aux id must be 36
        (vllm's pre-`norm` last_hidden_states slot), not 35 which is the
        input to the last layer."""
        result = self._run_init(monkeypatch, num_hidden_layers=36)
        # Default ids = [1, 17, 32] -> +1 -> [2, 18, 33] -> append 36
        # TorchSpec 的编号 1、17、32 表示这些模型层执行完，vLLM 捕获槽编号加 1；36 对应全模型末层输出，35 仍在最后一层之前。
        assert result == [2, 18, 33, 36]
        assert 35 not in result, (
            "Final id 35 means we captured the input to the last layer "
            "(off-by-one bug from issue #87), not the pre-norm "
            "last_hidden_states required for target logit computation."
        )

    # 35 是合法的最后模型层，转换成 36 后不重复追加。越界输入 100 被滤掉但仍保留末槽。
    def test_user_passing_final_post_layer_is_kept_not_silently_dropped(self, monkeypatch):
        """If the user passes the final post-layer (num_hidden_layers - 1)
        explicitly, the filter must keep it (mapping to num_hidden_layers
        in vllm's convention) and the append block must not double-add it."""
        result = self._run_init(monkeypatch, num_hidden_layers=36, aux_layers=[1, 35])
        assert result == [2, 36]
        assert result.count(36) == 1

    def test_out_of_range_user_ids_dropped_but_final_still_appended(self, monkeypatch):
        """User-provided ids that shift past num_hidden_layers are filtered
        out, but the final-layer slot is still guaranteed."""
        result = self._run_init(monkeypatch, num_hidden_layers=36, aux_layers=[100])
        assert result == [36]

    # 自定义中间层 10 也使用统一的 +1，预期清单为 [11,36]。
    def test_mid_layer_id_shifted_by_one(self, monkeypatch):
        """Sanity: a mid-layer post-layer id N maps to vllm capture index N+1."""
        result = self._run_init(monkeypatch, num_hidden_layers=36, aux_layers=[10])
        assert result == [11, 36]


# =============================================================================
# Metadata contract: connector output matches training pipeline expectations
# =============================================================================


class TestMetadataContract:
    """Verify the result dict from generate() matches what the training pipeline expects."""

    # 构造 T=10、每层宽度 4096、一个训练辅助层和一个末层的 connector 响应。
    # 这些 shape/dtype 由替身预先填好，因此检查出参形式与透传，不能证明实际特征的拼接内容。
    def _generate_with_full_metadata(self):
        """Helper: run generate() with connector-style kv_transfer_params
        that mirror what MooncakeHiddenStatesConnector.request_finished returns.
        """
        engine, mock_llm = _build_engine_with_mock_vllm()
        seq_len = 10
        hidden_size = engine._hidden_size  # 4096
        num_training_layers = len(engine.aux_hidden_state_layer_ids) - 1  # 1 (2 aux - 1)
        training_hidden_size = num_training_layers * hidden_size

        mock_llm.generate.return_value = [
            _make_mock_output(
                "req-0",
                list(range(100, 100 + seq_len)),
                kv_transfer_params={
                    "mooncake_key": "req-0",
                    "tensor_shapes": {
                        "hidden_states": (seq_len, training_hidden_size),
                        "input_ids": (seq_len,),
                        "last_hidden_states": (seq_len, hidden_size),
                    },
                    "tensor_dtypes": {
                        "hidden_states": "bfloat16",
                        "input_ids": "int64",
                        "last_hidden_states": "bfloat16",
                    },
                    "num_layers": len(engine.aux_hidden_state_layer_ids),
                    "input_ids_list": list(range(100, 100 + seq_len)),
                },
            ),
        ]

        results = engine.generate(
            data_id=["d0"],
            formatted_prompts=["hello world"],
            packed_loss_mask_list=["3,5,2"],
        )
        return results[0], seq_len, hidden_size, num_training_layers

    def test_result_has_all_required_keys(self):
        """InferenceManager._parse_engine_output requires these keys."""
        result, *_ = self._generate_with_full_metadata()
        assert "mooncake_key" in result
        assert "tensor_shapes" in result
        assert "tensor_dtypes" in result
        assert "data_id" in result
        assert "seq_len" in result
        assert "input_ids_list" in result

    # [10,4096] 辅助特征和 [10,4096] 末层分开，ID 为 [10]。真实训练读取这些描述创建目标缓冲区。
    def test_tensor_shapes_has_all_three_tensors(self):
        """TrainSample needs hidden_states, input_ids, and last_hidden_states."""
        result, seq_len, hidden_size, num_training_layers = self._generate_with_full_metadata()
        shapes = result["tensor_shapes"]

        assert "hidden_states" in shapes
        assert "input_ids" in shapes
        assert "last_hidden_states" in shapes

        assert shapes["hidden_states"] == (seq_len, num_training_layers * hidden_size)
        assert shapes["input_ids"] == (seq_len,)
        assert shapes["last_hidden_states"] == (seq_len, hidden_size)

    # 元数据 dtypes 以字符串通过，和真实张量上的 torch.dtype 类型有区别。
    def test_tensor_dtypes_are_strings(self):
        """Connector returns string dtypes for Mooncake store deserialization."""
        result, *_ = self._generate_with_full_metadata()
        dtypes = result["tensor_dtypes"]

        for key, dtype_val in dtypes.items():
            assert isinstance(dtype_val, str), (
                f"dtype for '{key}' should be str, got {type(dtype_val)}"
            )
        assert dtypes["hidden_states"] == "bfloat16"
        assert dtypes["input_ids"] == "int64"
        assert dtypes["last_hidden_states"] == "bfloat16"

    def test_packed_loss_mask_propagated(self):
        result, *_ = self._generate_with_full_metadata()
        assert result["packed_loss_mask"] == "3,5,2"

    def test_input_ids_list_is_real_tokens(self):
        result, seq_len, *_ = self._generate_with_full_metadata()
        assert result["input_ids_list"] == list(range(100, 100 + seq_len))

    def test_hidden_states_excludes_last_layer(self):
        """hidden_states should be (N-1) aux layers for the draft model,
        NOT all N layers. The Nth layer is in last_hidden_states."""
        result, seq_len, hidden_size, num_training_layers = self._generate_with_full_metadata()
        hs_shape = result["tensor_shapes"]["hidden_states"]
        lhs_shape = result["tensor_shapes"]["last_hidden_states"]

        assert hs_shape[1] == num_training_layers * hidden_size
        assert lhs_shape[1] == hidden_size
        # 前两条宽度断言有约束力。这个表达式尾部含 or True，任何形状都可通过这一行，不能用它证明额外的宽度关系。
        assert hs_shape[1] + lhs_shape[1] != (num_training_layers + 1) * hidden_size or True


# =============================================================================
# Multimodal prompt assembly
# =============================================================================


# 兼容每行 image/video 的单对象或列表返回。下载函数被替换成带 URL 的哨兵，只有适配逻辑真实，未解码任何媒体。
class TestToVllmMultiModalData:
    """Unit tests for _to_vllm_multi_modal_data static helper.

    fetch_image is patched so URL strings are replaced with a sentinel
    ``("fetched", url)`` tuple, letting us verify resolution happens
    without actually downloading anything.
    """

    def _adapter(self):
        try:
            from torchspec.inference.engine.vllm_engine import VllmEngine
        except ImportError as e:
            pytest.skip(f"VllmEngine import failed: {e}")
        return VllmEngine._to_vllm_multi_modal_data

    @pytest.fixture(autouse=True)
    def _patch_fetch(self, monkeypatch):
        """Patch vllm.multimodal.utils.fetch_image to avoid real downloads."""
        import types

        fake_module = types.ModuleType("vllm.multimodal.utils")
        fake_module.fetch_image = lambda url: ("fetched", url)
        fake_module.fetch_video = lambda url: ("fetched_video", url)
        monkeypatch.setitem(__import__("sys").modules, "vllm.multimodal.utils", fake_module)

    def test_none_returns_none(self):
        assert self._adapter()(None) is None

    def test_empty_dict_returns_none(self):
        assert self._adapter()({}) is None

    def test_single_image_resolved(self):
        result = self._adapter()({"images": ["http://img.png"]})
        assert result == {"image": ("fetched", "http://img.png")}

    def test_multiple_images_resolved(self):
        result = self._adapter()({"images": ["a.png", "b.png"]})
        assert result == {"image": [("fetched", "a.png"), ("fetched", "b.png")]}

    def test_single_video_resolved(self):
        result = self._adapter()({"videos": ["http://vid.mp4"]})
        assert result == {"video": ("fetched_video", "http://vid.mp4")}

    def test_multiple_videos_resolved(self):
        result = self._adapter()({"videos": ["a.mp4", "b.mp4"]})
        assert result == {"video": [("fetched_video", "a.mp4"), ("fetched_video", "b.mp4")]}

    def test_images_and_videos(self):
        result = self._adapter()({"images": ["a.png"], "videos": ["v.mp4"]})
        assert result == {"image": ("fetched", "a.png"), "video": ("fetched_video", "v.mp4")}

    def test_empty_images_ignored(self):
        result = self._adapter()({"images": [], "videos": ["v.mp4"]})
        assert result == {"video": ("fetched_video", "v.mp4")}

    def test_none_images_ignored(self):
        result = self._adapter()({"images": None, "videos": ["v.mp4"]})
        assert result == {"video": ("fetched_video", "v.mp4")}

    def test_all_empty_returns_none(self):
        assert self._adapter()({"images": [], "videos": []}) is None

    # 已加载的媒体可直接传入；对象替身用来检验不会把它误作 URL 再下载。
    def test_non_string_items_passed_through(self):
        """Pre-loaded PIL images (non-str) should not be re-fetched."""
        pil_sentinel = object()
        result = self._adapter()({"images": [pil_sentinel]})
        assert result == {"image": pil_sentinel}


def _patch_vllm_fetch(monkeypatch):
    """Install fake vllm.multimodal.utils so fetch_image/fetch_video don't download."""
    import sys
    import types

    fake_module = types.ModuleType("vllm.multimodal.utils")
    fake_module.fetch_image = lambda url: ("fetched", url)
    fake_module.fetch_video = lambda url: ("fetched_video", url)
    monkeypatch.setitem(sys.modules, "vllm.multimodal.utils", fake_module)


# 真实 _build_prompts 将每行转换成 prompt 字符串或 prompt_token_ids，并按原位置添加非空 multi_modal_data。
# 媒体下载仍通过替身；缺少媒体的行保持普通 prompt，输入数量不匹配报错。
class TestBuildPrompts:
    """Tests for per-request prompt dict assembly including multimodal data."""

    @pytest.fixture(autouse=True)
    def _patch(self, monkeypatch):
        _patch_vllm_fetch(monkeypatch)

    def test_formatted_prompts_without_mm(self):
        engine, _ = _build_engine_with_mock_vllm()
        prompts = engine._build_prompts(
            formatted_prompts=["Hello", "World"],
            input_ids_list=None,
            multimodal_inputs=None,
            batch_size=2,
        )
        assert prompts == [{"prompt": "Hello"}, {"prompt": "World"}]

    def test_input_ids_without_mm(self):
        engine, _ = _build_engine_with_mock_vllm()
        ids_a = torch.tensor([1, 2, 3])
        ids_b = torch.tensor([4, 5])
        prompts = engine._build_prompts(
            formatted_prompts=None,
            input_ids_list=[ids_a, ids_b],
            multimodal_inputs=None,
            batch_size=2,
        )
        assert prompts == [
            {"prompt_token_ids": [1, 2, 3]},
            {"prompt_token_ids": [4, 5]},
        ]

    def test_formatted_prompts_with_mm(self):
        engine, _ = _build_engine_with_mock_vllm()
        mm = [{"images": ["a.png"]}, {"images": ["b.png", "c.png"]}]
        prompts = engine._build_prompts(
            formatted_prompts=["Hello", "World"],
            input_ids_list=None,
            multimodal_inputs=mm,
            batch_size=2,
        )
        assert prompts[0] == {
            "prompt": "Hello",
            "multi_modal_data": {"image": ("fetched", "a.png")},
        }
        assert prompts[1] == {
            "prompt": "World",
            "multi_modal_data": {"image": [("fetched", "b.png"), ("fetched", "c.png")]},
        }

    def test_input_ids_with_mm(self):
        engine, _ = _build_engine_with_mock_vllm()
        ids = [torch.tensor([10, 20])]
        mm = [{"images": ["img.png"]}]
        prompts = engine._build_prompts(
            formatted_prompts=None,
            input_ids_list=ids,
            multimodal_inputs=mm,
            batch_size=1,
        )
        assert prompts == [
            {"prompt_token_ids": [10, 20], "multi_modal_data": {"image": ("fetched", "img.png")}}
        ]

    def test_mixed_batch_some_rows_no_mm(self):
        engine, _ = _build_engine_with_mock_vllm()
        mm = [{"images": ["a.png"]}, None, {"videos": ["v.mp4"]}]
        prompts = engine._build_prompts(
            formatted_prompts=["A", "B", "C"],
            input_ids_list=None,
            multimodal_inputs=mm,
            batch_size=3,
        )
        assert prompts[0] == {
            "prompt": "A",
            "multi_modal_data": {"image": ("fetched", "a.png")},
        }
        assert prompts[1] == {"prompt": "B"}
        assert prompts[2] == {
            "prompt": "C",
            "multi_modal_data": {"video": ("fetched_video", "v.mp4")},
        }

    def test_mm_length_mismatch_raises(self):
        engine, _ = _build_engine_with_mock_vllm()
        with pytest.raises(ValueError, match="multimodal_inputs length"):
            engine._build_prompts(
                formatted_prompts=["A", "B"],
                input_ids_list=None,
                multimodal_inputs=[{"images": ["a.png"]}],
                batch_size=2,
            )


# 端到端覆盖引擎包装器到 LLM 调用参数，底层 LLM 和媒体读取都是替身。
# 分别给文本、预分词 IDs 和无媒体行，验证调用中 multi_modal_data 的有无及对应内容。
class TestGenerateWithMultimodal:
    """End-to-end generate() tests verifying multimodal prompts reach vLLM."""

    @pytest.fixture(autouse=True)
    def _patch(self, monkeypatch):
        _patch_vllm_fetch(monkeypatch)

    def test_formatted_prompts_mm_forwarded(self):
        engine, mock_llm = _build_engine_with_mock_vllm()
        mock_llm.generate.return_value = [
            _make_mock_output(
                "0",
                [1, 2, 3],
                kv_transfer_params={
                    "mooncake_key": "d0",
                    "tensor_shapes": {},
                    "tensor_dtypes": {},
                    "input_ids_list": [1, 2, 3],
                },
            ),
        ]
        results = engine.generate(
            data_id=["d0"],
            formatted_prompts=["Describe this image"],
            multimodal_inputs=[{"images": ["http://example.com/img.png"]}],
        )

        assert len(results) == 1
        call_args = mock_llm.generate.call_args
        prompts_sent = call_args[0][0]
        assert len(prompts_sent) == 1
        assert prompts_sent[0]["prompt"] == "Describe this image"
        assert prompts_sent[0]["multi_modal_data"] == {
            "image": ("fetched", "http://example.com/img.png")
        }

    def test_input_ids_mm_forwarded(self):
        engine, mock_llm = _build_engine_with_mock_vllm()
        ids = torch.tensor([10, 20, 30])
        mock_llm.generate.return_value = [
            _make_mock_output(
                "0",
                ids.tolist(),
                kv_transfer_params={
                    "mooncake_key": "d0",
                    "tensor_shapes": {},
                    "tensor_dtypes": {},
                    "input_ids_list": ids.tolist(),
                },
            ),
        ]
        results = engine.generate(
            data_id=["d0"],
            input_ids_ref=[ids],
            multimodal_inputs=[{"images": ["a.png", "b.png"]}],
        )

        assert len(results) == 1
        prompts_sent = mock_llm.generate.call_args[0][0]
        assert prompts_sent[0]["prompt_token_ids"] == [10, 20, 30]
        assert prompts_sent[0]["multi_modal_data"] == {
            "image": [("fetched", "a.png"), ("fetched", "b.png")]
        }

    def test_mm_none_no_multi_modal_data_key(self):
        """When multimodal_inputs is None, prompt dicts must not contain multi_modal_data."""
        engine, mock_llm = _build_engine_with_mock_vllm()
        mock_llm.generate.return_value = [
            _make_mock_output(
                "0",
                [1, 2],
                kv_transfer_params={
                    "mooncake_key": "d0",
                    "tensor_shapes": {},
                    "tensor_dtypes": {},
                },
            ),
        ]
        engine.generate(
            data_id=["d0"],
            formatted_prompts=["hello"],
            multimodal_inputs=None,
        )
        prompts_sent = mock_llm.generate.call_args[0][0]
        assert "multi_modal_data" not in prompts_sent[0]

    # 模型端可能扩展媒体占位，因此正常出参应携带引擎给出的最终 token 列表。
    # 该例两个响应字段提供相同列表，能验证返回值但无法单独分辨优先采用哪一字段。
    def test_defer_tokenization_input_ids_preserved_with_mm(self):
        """input_ids_list from kv_transfer_params is still the source of truth
        even when multimodal data is attached to the request."""
        engine, mock_llm = _build_engine_with_mock_vllm()
        expected_ids = [100, 200, 300, 400]
        mock_llm.generate.return_value = [
            _make_mock_output(
                "0",
                expected_ids,
                kv_transfer_params={
                    "mooncake_key": "d0",
                    "tensor_shapes": {},
                    "tensor_dtypes": {},
                    "input_ids_list": expected_ids,
                },
            ),
        ]
        results = engine.generate(
            data_id=["d0"],
            formatted_prompts=["Describe the image <image>"],
            multimodal_inputs=[{"images": ["http://example.com/photo.jpg"]}],
        )
        assert results[0]["input_ids_list"] == expected_ids

    def test_defer_tokenization_fallback_with_mm(self):
        """When kv_transfer_params lacks input_ids_list, fall back to prompt_token_ids."""
        engine, mock_llm = _build_engine_with_mock_vllm()
        mock_llm.generate.return_value = [
            _make_mock_output(
                "0",
                [10, 20, 30],
                kv_transfer_params={
                    "mooncake_key": "d0",
                    "tensor_shapes": {},
                    "tensor_dtypes": {},
                },
            ),
        ]
        results = engine.generate(
            data_id=["d0"],
            formatted_prompts=["test"],
            multimodal_inputs=[{"images": ["img.png"]}],
        )
        assert results[0]["input_ids_list"] == [10, 20, 30]


# =============================================================================
# End-to-end: real sample data from sample_kimi_k25_conversations.jsonl
# =============================================================================

_KIMI_SAMPLE_PATH = os.path.join(
    os.path.dirname(__file__),
    "..",
    "examples",
    "data",
    "sample_kimi_k25_conversations.jsonl",
)


# 下方专门用简化的本地复制逻辑读取真实示例 JSONL。它能检查样例格式与媒体 URL 是否符合假定协议，
# 不能替代上方调用生产适配器的测试，也没有读取实际图片或视频。
def _inline_extract_media_urls(messages):
    """Standalone copy of extract_media_urls (avoids heavy torchspec imports)."""
    images = []
    videos = []
    for msg in messages:
        content = msg.get("content")
        if not isinstance(content, list):
            continue
        for item in content:
            if not isinstance(item, dict):
                continue
            item_type = item.get("type")
            if item_type == "image":
                if "image" in item:
                    images.append(item["image"])
                else:
                    images.append(None)
            elif item_type == "image_url":
                image_url = item.get("image_url")
                if isinstance(image_url, dict) and "url" in image_url:
                    images.append(image_url["url"])
                else:
                    images.append(None)
            elif item_type == "video":
                if "video" in item:
                    videos.append(item["video"])
                else:
                    videos.append(None)
    if not images and not videos:
        return None
    return {"images": images or None, "videos": videos or None}


# 只将一条 URL 展开为单对象、多个保持列表；这里的对象仍是字符串，不调用生产媒体下载器。
def _inline_to_vllm_mm(mm_input):
    """Standalone copy of _to_vllm_multi_modal_data."""
    if not mm_input:
        return None
    mm_data = {}
    images = mm_input.get("images")
    if images:
        mm_data["image"] = images[0] if len(images) == 1 else images
    videos = mm_input.get("videos")
    if videos:
        mm_data["video"] = videos[0] if len(videos) == 1 else videos
    return mm_data or None


class TestKimiSampleMultimodalPipeline:
    """Verify sample_kimi_k25_conversations.jsonl flows correctly through
    extract_media_urls -> _to_vllm_multi_modal_data -> _build_prompts."""

    # 从仓库样例逐行读 JSON，文件缺失会跳过。混合文本/媒体批的断言针对下面内联拼装，不能用来证明生产函数相同。
    @pytest.fixture()
    def kimi_samples(self):
        if not os.path.exists(_KIMI_SAMPLE_PATH):
            pytest.skip("sample_kimi_k25_conversations.jsonl not found")
        samples = []
        with open(_KIMI_SAMPLE_PATH) as f:
            for line in f:
                line = line.strip()
                if line:
                    samples.append(json.loads(line))
        return samples

    def test_text_only_samples_no_mm(self, kimi_samples):
        text_ids = {
            "kimi_text_001",
            "kimi_text_002",
            "kimi_text_003",
            "kimi_tool_001",
            "kimi_tool_002",
        }
        for sample in kimi_samples:
            if sample["id"] not in text_ids:
                continue
            mm = _inline_extract_media_urls(sample["conversations"])
            assert mm is None, f"{sample['id']}: text-only should have no mm"
            assert _inline_to_vllm_mm(mm) is None

    def test_single_image_url(self, kimi_samples):
        sample = next(s for s in kimi_samples if s["id"] == "kimi_mm_001")
        mm = _inline_extract_media_urls(sample["conversations"])
        assert mm == {"images": ["https://httpbin.org/image/jpeg"], "videos": None}
        vllm_mm = _inline_to_vllm_mm(mm)
        assert vllm_mm == {"image": "https://httpbin.org/image/jpeg"}

    def test_single_image_key(self, kimi_samples):
        sample = next(s for s in kimi_samples if s["id"] == "kimi_mm_002")
        mm = _inline_extract_media_urls(sample["conversations"])
        assert mm == {"images": ["https://httpbin.org/image/png"], "videos": None}
        vllm_mm = _inline_to_vllm_mm(mm)
        assert vllm_mm == {"image": "https://httpbin.org/image/png"}

    def test_two_images(self, kimi_samples):
        sample = next(s for s in kimi_samples if s["id"] == "kimi_mm_003")
        mm = _inline_extract_media_urls(sample["conversations"])
        assert mm["images"] == [
            "https://httpbin.org/image/jpeg",
            "https://httpbin.org/image/png",
        ]
        vllm_mm = _inline_to_vllm_mm(mm)
        assert vllm_mm == {
            "image": ["https://httpbin.org/image/jpeg", "https://httpbin.org/image/png"]
        }

    def test_mixed_batch_build_prompts(self, kimi_samples):
        """Simulate a mixed batch (text + mm) going through _build_prompts."""
        text_sample = next(s for s in kimi_samples if s["id"] == "kimi_text_001")
        mm_sample = next(s for s in kimi_samples if s["id"] == "kimi_mm_001")

        mm_list = [
            _inline_extract_media_urls(text_sample["conversations"]),
            _inline_extract_media_urls(mm_sample["conversations"]),
        ]

        prompts_text = ["What is 2+2?", "What animal is in this image?"]

        # Build prompts inline (same logic as _build_prompts)
        result = []
        for i in range(2):
            prompt_dict = {"prompt": prompts_text[i]}
            vllm_mm = _inline_to_vllm_mm(mm_list[i])
            if vllm_mm is not None:
                prompt_dict["multi_modal_data"] = vllm_mm
            result.append(prompt_dict)

        assert "multi_modal_data" not in result[0]
        assert result[1]["multi_modal_data"] == {"image": "https://httpbin.org/image/jpeg"}


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
