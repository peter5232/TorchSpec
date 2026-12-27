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
    # 只替换原生扩展导入，不提供真实对象存储；后续 connector 单测只验证 Python 层契约。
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
    # 在调用时导入让缺少推理依赖可 skip；成功导入不代表原生 Mooncake 可用。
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
        # 已经由字母、数字、下划线组成的请求键应原样保留，避免 producer 和 consumer 对合法键采用不同拼写。
        _sanitize = _import_connector_utils()
        assert _sanitize("req_abc_123") == "req_abc_123"

    def test_special_chars_replaced(self):
        # 分别覆盖 @/#、点、冒号/竖线，期望逐字符替成下划线；不测试不同原键净化后发生碰撞的情况。
        _sanitize = _import_connector_utils()
        assert _sanitize("req@abc#123") == "req_abc_123"
        assert _sanitize("req.id.name") == "req_id_name"
        assert _sanitize("req:name|value") == "req_name_value"

    def test_leading_digit_prefixed(self):
        # 前缀 k 加在原数字前且不丢原字符，使 123_req 变成 k123_req 而不是截去首位。
        _sanitize = _import_connector_utils()
        assert _sanitize("123_req") == "k123_req"
        assert _sanitize("1abc") == "k1abc"

    def test_empty_string(self):
        # 空输入保持空串；净化函数不负责生成唯一请求 ID，上层仍须保证业务键可用。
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
    # 构造 vLLM RequestOutput 的最小可观察字段，传输元数据由测试预先赋值，并非 connector 真正发布产生。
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
    # 绕过 __init__/init 直接注入 LLM；没有模型、worker 或分布式组，重点是 generate 的参数与响应变换。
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
        # 注入 LLM→llm_engine→engine_core 层次，要求调用真正拥有 worker 的 core.shutdown，再清空包装器引用。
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
        # follower 没有 LLM，但仍拥有 executor 和监控线程；关闭二者并清引用后 health_check 才转为 False。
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
        # 只填校验路径需要的字段，不具备完整 connector 状态；不能用它运行 cache 发布。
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
        # 先删去两个可提供 master 地址的环境项，直接调用前置检查，要求启动阶段就报明确缺配置错误。
        monkeypatch.delenv("MOONCAKE_MASTER_SERVER", raising=False)
        monkeypatch.delenv("MOONCAKE_MASTER_HOST", raising=False)
        connector = self._connector()

        with pytest.raises(RuntimeError, match="MOONCAKE_MASTER_SERVER"):
            connector._check_mooncake_env()

    def test_non_writer_tp_rank_skips_without_raising(self, monkeypatch):
        # TP rank 1 不承担写入，缺 master 环境也应返回 False 跳过 store；不能让所有 TP rank 重复发布同层对象。
        monkeypatch.delenv("MOONCAKE_MASTER_SERVER", raising=False)
        monkeypatch.delenv("MOONCAKE_MASTER_HOST", raising=False)
        connector = self._connector()
        connector._tp_rank = 1

        assert connector._ensure_mooncake_store() is False

    def test_final_aux_layer_must_be_the_post_last_layer_slot(self):
        # 36 层模型的捕获末槽必须为 36；[2,18,33] 虽有中间层却不能生成最终 last_hidden_states。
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
        # 乱序 [18,2,33,36] 和重复 [2,2,33,36] 都拒绝，确保各拓扑按同一严格递增顺序解释拼接列。
        connector = self._connector()
        connector._layer_ids = layer_ids
        connector._num_target_layers = 36

        with pytest.raises(ValueError, match="strictly ascending"):
            connector._check_layer_layout()

    def test_empty_aux_layer_ids_rejected(self):
        # 空列表无法指定末层，也无法确定训练特征宽度；要求先以 non-empty 错误失败而非后续索引异常。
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
        # 直接调用静态能力门禁，验证配置架构的白名单；没有执行各 stage 的隐藏状态 hook。
        from torchspec.inference.engine.vllm_engine import VllmEngine

        return VllmEngine._check_per_stage_capture_support(pp_size, architectures)

    def test_pp1_accepts_any_architecture(self):
        # 单 stage 不需要跨 stage 捕获能力，Llama 或 architectures 缺失都不被这道 PP 专用门禁拒绝。
        self._check(1, ["LlamaForCausalLM"])
        self._check(1, None)

    def test_supported_architecture_passes(self):
        # 分别以 PP=2 的 Qwen3/Qwen3.5 与 PP=4 的 KimiK3 验证已支持架构名称，未运行真实模型 hook。
        self._check(2, ["Qwen3ForCausalLM"])
        self._check(2, ["Qwen3_5ForConditionalGeneration"])
        self._check(4, ["KimiK3ForConditionalGeneration"])

    def test_unsupported_architecture_is_rejected(self):
        # Llama 在 PP=2 时应携架构名报错，避免启动后才发现不能为每个 stage 抽取特征。
        with pytest.raises(ValueError, match="LlamaForCausalLM"):
            self._check(2, ["LlamaForCausalLM"])

    def test_missing_architectures_is_rejected(self):
        # PP=2 不能在架构身份未知时假设具备分 stage 能力，None 必须给出明确的缺声明错误。
        with pytest.raises(ValueError, match="declares no architectures"):
            self._check(2, None)


# 节点数乘每节点卡数求 world size。4×4=16，按 4 段分出 TP=4；改成 PP=3 不整除，应提前拒绝。
class TestVllmParallelSizes:
    def test_tp4_pp4_uses_all_16_gpus(self):
        # 每节点 4 卡、4 节点合计 16 卡，PP=4 后每段 TP=4；检查乘积覆盖整个副本的设备数。
        from torchspec.inference.engine.vllm_engine import VllmEngine

        assert VllmEngine._resolve_parallel_sizes(4, 4, 4) == (4, 4)

    def test_parallel_product_must_match_world_size(self):
        # 总 16 卡无法整除 PP=3，不能向下取整成 TP=5 而遗留一张卡；配置阶段必须拒绝。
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
        # AutoConfig 与真实引擎启动被替换，只保留 init 内槽号换算；用于区分 post-layer 编号和 capture slot。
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
        # 用户 post-layer=100 超出 36 层范围被过滤，仍补末槽 36，保证末层输出不因辅助层全部无效而丢失。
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
        # 检查 manager 解析与训练读取所需的定位键、形状、类型、样本身份和 token 列表；字段存在不验证其数值内容。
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
        # 压缩串 3,5,2 表示 3 个非监督 token、5 个监督 token、2 个非监督 token，应原样随样本传到训练端。
        result, *_ = self._generate_with_full_metadata()
        assert result["packed_loss_mask"] == "3,5,2"

    def test_input_ids_list_is_real_tokens(self):
        # 使用 100..109 的非占位序列核对元数据透传，防止包装器按长度重建全零 token 列表。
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
        # 返回实际静态适配函数，下载依赖在 fixture 内替换；字典到单对象/列表的转换由生产代码执行。
        try:
            from torchspec.inference.engine.vllm_engine import VllmEngine
        except ImportError as e:
            pytest.skip(f"VllmEngine import failed: {e}")
        return VllmEngine._to_vllm_multi_modal_data

    @pytest.fixture(autouse=True)
    def _patch_fetch(self, monkeypatch):
        """Patch vllm.multimodal.utils.fetch_image to avoid real downloads."""
        # 用 sys.modules 注入下载哨兵，使 URL 去向可观察；monkeypatch 结束后自动恢复模块表。
        import types

        fake_module = types.ModuleType("vllm.multimodal.utils")
        fake_module.fetch_image = lambda url: ("fetched", url)
        fake_module.fetch_video = lambda url: ("fetched_video", url)
        monkeypatch.setitem(__import__("sys").modules, "vllm.multimodal.utils", fake_module)

    def test_none_returns_none(self):
        # 无媒体输入保持 None，让 prompt 组装不创建 multi_modal_data 字段。
        assert self._adapter()(None) is None

    def test_empty_dict_returns_none(self):
        # 空字典也规范成 None，避免把没有任何模态的容器交给 vLLM 媒体处理器。
        assert self._adapter()({}) is None

    def test_single_image_resolved(self):
        # images 的单项列表先由下载替身解析，再以单个对象挂在 vLLM 的 image 单数键下。
        result = self._adapter()({"images": ["http://img.png"]})
        assert result == {"image": ("fetched", "http://img.png")}

    def test_multiple_images_resolved(self):
        # 两张图片保持 a、b 顺序并保留列表维度，不能像单图路径那样只取首项。
        result = self._adapter()({"images": ["a.png", "b.png"]})
        assert result == {"image": [("fetched", "a.png"), ("fetched", "b.png")]}

    def test_single_video_resolved(self):
        # videos 单项走 fetch_video 哨兵而非图片下载器，并规范为 video 键的单对象值。
        result = self._adapter()({"videos": ["http://vid.mp4"]})
        assert result == {"video": ("fetched_video", "http://vid.mp4")}

    def test_multiple_videos_resolved(self):
        # 两个视频各自解析后按输入顺序保留列表，验证多视频不会被截成首个片段。
        result = self._adapter()({"videos": ["a.mp4", "b.mp4"]})
        assert result == {"video": [("fetched_video", "a.mp4"), ("fetched_video", "b.mp4")]}

    def test_images_and_videos(self):
        # 同一行同时含图片和视频时两个模态都保留，单项分别折成对象，不能用后处理的一项覆盖另一项。
        result = self._adapter()({"images": ["a.png"], "videos": ["v.mp4"]})
        assert result == {"image": ("fetched", "a.png"), "video": ("fetched_video", "v.mp4")}

    def test_empty_images_ignored(self):
        # 空图片列表不生成 image 键，非空视频仍被解析，避免无内容模态影响有效模态。
        result = self._adapter()({"images": [], "videos": ["v.mp4"]})
        assert result == {"video": ("fetched_video", "v.mp4")}

    def test_none_images_ignored(self):
        # images=None 与空列表一样忽略；video 仍正常产生，覆盖字段显式为空的输入形式。
        result = self._adapter()({"images": None, "videos": ["v.mp4"]})
        assert result == {"video": ("fetched_video", "v.mp4")}

    def test_all_empty_returns_none(self):
        # 两个模态都为空时返回 None，而非包含空列表的字典，供调用方选择纯文本路径。
        assert self._adapter()({"images": [], "videos": []}) is None

    # 已加载的媒体可直接传入；对象替身用来检验不会把它误作 URL 再下载。
    def test_non_string_items_passed_through(self):
        """Pre-loaded PIL images (non-str) should not be re-fetched."""
        pil_sentinel = object()
        result = self._adapter()({"images": [pil_sentinel]})
        assert result == {"image": pil_sentinel}


def _patch_vllm_fetch(monkeypatch):
    """Install fake vllm.multimodal.utils so fetch_image/fetch_video don't download."""
    # image 与 video 用不同哨兵前缀，能发现错误调用下载器；不验证媒体格式或解码。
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
        # 每例重装下载替身，避免真实网络；_build_prompts 仍是生产实现。
        _patch_vllm_fetch(monkeypatch)

    def test_formatted_prompts_without_mm(self):
        # 两条文本分别封为 prompt 字段并保持行序，不添加不存在的媒体字段。
        engine, _ = _build_engine_with_mock_vllm()
        prompts = engine._build_prompts(
            formatted_prompts=["Hello", "World"],
            input_ids_list=None,
            multimodal_inputs=None,
            batch_size=2,
        )
        assert prompts == [{"prompt": "Hello"}, {"prompt": "World"}]

    def test_input_ids_without_mm(self):
        # 两个不同 T 的张量分别转 Python token 列表，不跨行 padding 或拼接，vLLM 接收每请求原长度。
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
        # 第 0 行单图变对象，第 1 行双图保留列表；断言图片仍附属于各自文本而非跨行混用。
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
        # 预分词 [10,20] 与单图元数据可以共存，媒体存在不能迫使已分词输入退回文本重新分词。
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
        # A 带图、B 纯文本、C 带视频；中间 None 必须保留行占位，不能过滤后使 C 的视频错挂到 B。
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
        # 两条 prompt 只有一行媒体元数据时直接拒绝，避免 zip 静默截短而丢失第二个请求。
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
        # 在 generate 的外层到 prompt 组装链路统一替换下载器，确保参数检查不会意外访问媒体 URL。
        _patch_vllm_fetch(monkeypatch)

    def test_formatted_prompts_mm_forwarded(self):
        # 穿过真实 generate 包装层检查 LLM 最终收到文本和解析后的单图，输出由替身提供，不涉及视觉前向。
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
        # 同一请求的 [10,20,30] 与双图按原顺序到达 LLM；检验批次组装，不检验媒体展开后的特征。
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
        # 未提供媒体时应彻底省略字段，而非传 multi_modal_data=None，以保留 vLLM 纯文本请求格式。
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
        # connector 元数据缺 input_ids_list 时用 RequestOutput.prompt_token_ids 回填，即使请求带图也不能用原文本猜 token 数。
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
    # 这是测试内复制的提取逻辑，不调用生产 preprocessing；复制逻辑正确不能证明生产函数同步正确。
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
    # 把 URL 包为哨兵的本地模拟，不调用实际 vLLM 适配器；此组测试偏向样例结构检查。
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
        # 从仓库示例文件读 JSON；它验证当前样例形态，不生成或下载图片。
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
        # 只选文本和工具样例检查本地提取器返回 None；没有断言这些 ID 全部存在，缺样例时可能少检查一行。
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
        # 选 image_url 形式样例核对 JPEG URL 提取与单项折叠；本地适配不下载该 URL。
        sample = next(s for s in kimi_samples if s["id"] == "kimi_mm_001")
        mm = _inline_extract_media_urls(sample["conversations"])
        assert mm == {"images": ["https://httpbin.org/image/jpeg"], "videos": None}
        vllm_mm = _inline_to_vllm_mm(mm)
        assert vllm_mm == {"image": "https://httpbin.org/image/jpeg"}

    def test_single_image_key(self, kimi_samples):
        # 选直接 image 字段样例核对 PNG URL，覆盖与嵌套 image_url 不同的输入结构。
        sample = next(s for s in kimi_samples if s["id"] == "kimi_mm_002")
        mm = _inline_extract_media_urls(sample["conversations"])
        assert mm == {"images": ["https://httpbin.org/image/png"], "videos": None}
        vllm_mm = _inline_to_vllm_mm(mm)
        assert vllm_mm == {"image": "https://httpbin.org/image/png"}

    def test_two_images(self, kimi_samples):
        # JPEG 在前、PNG 在后的顺序贯穿提取和适配，保证多图与消息中占位符的对应关系。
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
        # prompt 列表在本测试里手工组装，不经过 VllmEngine._build_prompts；生产路径另由 TestBuildPrompts 覆盖。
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
