"""Tests for SGLang engine factory: topology, dist_init_addr negotiation, and tp_size validation."""

from argparse import Namespace
from unittest.mock import MagicMock, patch

import pytest

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_args(**overrides):
    """Build a minimal args Namespace for _init_sgl_engines."""
    # 参数模拟单副本 GPU 数与节点可用 GPU 数，nnodes 表示副本跨节点数，不是训练进程 world size。
    defaults = dict(
        target_model_path="/fake/model",
        inference_num_gpus=8,
        inference_num_gpus_per_engine=8,
        inference_num_gpus_per_node=8,
        sglang_nnodes=1,
        sglang_dist_init_addr=None,
        sglang_init_timeout=10,
        sglang_tp_size=None,
        sglang_pp_size=1,
        aux_hidden_states_layers=None,
        sglang_mem_fraction_static=0.8,
    )
    defaults.update(overrides)
    return Namespace(**defaults)


# 用等序 bundle 下标和 GPU ID 表示可用设备清单，pg 只是哨兵。factory 的切分与算 rank 保持真实执行。
def _make_pg(num_bundles):
    """Create a fake placement group tuple with *num_bundles* bundles.

    Returns (pg_obj, reordered_bundle_indices, reordered_gpu_ids) where
    indices and gpu_ids are simple identity lists.
    """
    # 返回连续的虚拟 GPU 编号供工厂算 base_gpu_id；无 Ray placement group 或真实设备预留。
    pg_obj = MagicMock(name="pg_obj")
    indices = list(range(num_bundles))
    gpu_ids = list(range(num_bundles))
    return (pg_obj, indices, gpu_ids)


# 替代 Ray actor 的 options/remote/get，让构造、init 及地址协商成为可检查的参数列表。
# 不会启动服务、进程组或绑定端口。
def _build_mock_ray_infrastructure():
    """Set up mock Ray so _init_sgl_engines can run without a real cluster.

    Returns (engines, init_calls, mock_ray_remote) where:
      - engines: list collecting every actor created via .remote()
      - init_calls: list of (engine, kwargs) for every engine.init.remote() call
    """
    # 所有 actor/remote 都是同步替身，只能检查拓扑组装；当前生产代码还要求 ray.get 返回预分配端口，这里的默认 None 不满足该新契约。
    engines = []
    init_calls = []

    def make_engine(**constructor_kwargs):
        # 每创建一次 actor 产生独立 mock，保存 init 入参，便于区分 replica 内 node_rank 和不同 replica。
        engine = MagicMock(name=f"engine_{len(engines)}")
        engine._constructor_kwargs = constructor_kwargs

        # .init.remote() → record call, return a sentinel ObjectRef
        def _init_remote(**kw):
            # 记录提交参数后立即返回引用替身；没有执行初始化，也不能证明跨节点 rendezvous 成功。
            ref = MagicMock(name=f"init_ref_{len(init_calls)}")
            init_calls.append((engine, kw))
            return ref

        engine.init.remote.side_effect = _init_remote

        # get_node_ip / find_free_port → return ObjectRefs resolved by ray.get
        engine.get_node_ip.remote.return_value = MagicMock(name="ip_ref")
        engine.find_free_port.remote.return_value = MagicMock(name="port_ref")

        engines.append(engine)
        return engine

    # ray.remote(SglEngine) → SglRayActor
    mock_sgl_ray_actor = MagicMock(name="SglRayActor")

    # SglRayActor.options(...).remote(**kwargs) → make_engine(**kwargs)
    mock_sgl_ray_actor.options.return_value.remote.side_effect = make_engine

    def mock_ray_remote(cls):
        # 模拟 ray.remote(...)(类) 返回 actor 工厂，避免真实启动子进程。
        return mock_sgl_ray_actor

    return engines, init_calls, mock_ray_remote


# ---------------------------------------------------------------------------
# Topology tests for _init_sgl_engines
# ---------------------------------------------------------------------------


# 一个推理副本可包含多个节点，每节点一个 actor；对外只返回头节点 actor，其余 worker 独立保活。
# 单节点组分别用 4×2 GPU 与 1×8 GPU 核对副本数和设备基址。
class TestSglEngineTopology:
    """Test engine count, replica count, and node_rank assignment."""

    def _call(self, args, pg, mooncake_config=None, ray_get_side_effect=None):
        # 补丁隔离 Ray 和环境，但工厂本身真实执行；若端口替身返回 None，测试可能在 topology 断言前就失败。
        engines, init_calls, mock_ray_remote = _build_mock_ray_infrastructure()

        with (
            patch("torchspec.inference.factory.ray") as mock_ray,
            patch("torchspec.inference.factory.get_torchspec_env_vars", return_value={}),
            patch("torchspec.inference.factory._alive_worker_engines", []) as alive_workers,
        ):
            mock_ray.remote.side_effect = mock_ray_remote
            mock_ray.get.side_effect = ray_get_side_effect or (lambda refs, **kw: None)

            from torchspec.inference.factory import _init_sgl_engines

            result = _init_sgl_engines(args, pg, mooncake_config)

        return result, engines, init_calls, alive_workers

    # -- Single-node cases --------------------------------------------------

    def test_single_node_4_engines(self):
        """8 GPUs, 2 GPUs/engine → 4 engines, all returned."""
        # 8 卡每副本 2 卡应产生 4 个 actor，均为单节点 node_rank=0，并全部作为可提交请求的 head 返回。
        args = _make_args(inference_num_gpus=8, inference_num_gpus_per_engine=2)
        pg = _make_pg(8)

        result, engines, init_calls, _ = self._call(args, pg)

        assert len(engines) == 4
        assert len(result) == 4
        # All node_rank == 0
        for e in engines:
            assert e._constructor_kwargs["node_rank"] == 0

    def test_single_node_1_engine(self):
        """8 GPUs, 8 GPUs/engine → 1 engine."""
        # 8 卡全分给一个副本，只返回一个 actor/head；这里检查工厂的数量计算，不启动真实 Ray。
        args = _make_args(inference_num_gpus=8, inference_num_gpus_per_engine=8)
        pg = _make_pg(8)

        result, engines, *_ = self._call(args, pg)

        assert len(engines) == 1
        assert len(result) == 1

    def test_single_node_gpu_ids(self):
        """base_gpu_id should be bundle_offset = i * gpus_per_engine."""
        # 四个 2 卡副本从 0、2、4、6 起分配，base_gpu_id 对应 bundle 起点而非副本序号。
        args = _make_args(inference_num_gpus=8, inference_num_gpus_per_engine=2)
        pg = _make_pg(8)

        _, engines, *_ = self._call(args, pg)

        for i, e in enumerate(engines):
            assert e._constructor_kwargs["base_gpu_id"] == i * 2

    # 单节点无需给同副本的其他节点协调地址，因此传给 init 的 dist_init_addr 为空。
    def test_single_node_no_dist_init_addr(self):
        """Single-node engines should NOT receive dist_init_addr."""
        args = _make_args(inference_num_gpus=8, inference_num_gpus_per_engine=2)
        pg = _make_pg(8)

        _, _, init_calls, _ = self._call(args, pg)

        for _, kw in init_calls:
            assert kw["dist_init_addr"] is None

    # -- Multi-node, single replica -----------------------------------------

    # 三节点共一个副本，构造三个 actor，node_rank 0/1/2，对外可调度的只是一份 head。
    def test_multi_node_single_replica_topology(self):
        """3 nodes × 8 GPUs = 24 total, 1 replica → 3 engines, 1 head + 2 workers."""
        args = _make_args(
            inference_num_gpus=24,
            inference_num_gpus_per_node=8,
            sglang_nnodes=3,
        )
        pg = _make_pg(24)

        def ray_get_side_effect(refs, **kw):
            # 成对引用表示旧式 IP/端口协商，返回固定 10.0.0.1:12345；其他引用返回 None，未模拟新增服务端口分配。
            if isinstance(refs, list) and len(refs) == 2:
                return ("10.0.0.1", 12345)
            return None

        result, engines, init_calls, alive_workers = self._call(
            args, pg, ray_get_side_effect=ray_get_side_effect
        )

        assert len(engines) == 3
        assert len(result) == 1  # only head
        assert len(alive_workers) == 2  # 2 workers stored

        # node_rank assignment: 0, 1, 2
        for i, e in enumerate(engines):
            assert e._constructor_kwargs["node_rank"] == i

    # 由 head 的虚拟 IP 与端口拼出地址，同一副本所有 actor 必须收到相同值；下面另测单副本的显式覆盖。
    def test_multi_node_dist_init_addr_negotiated(self):
        """Multi-node auto-negotiation calls get_node_ip + find_free_port on head engine."""
        # dist_init_addr 的协商端口与每 actor 的服务预分配端口用途不同；当前生产会额外找服务端口，因此一次 find_free_port 的旧断言不覆盖新契约。
        args = _make_args(
            inference_num_gpus=24,
            inference_num_gpus_per_node=8,
            sglang_nnodes=3,
        )
        pg = _make_pg(24)

        def ray_get_side_effect(refs, **kw):
            # 成对引用表示旧式 IP/端口协商，返回固定 10.0.0.1:12345；其他引用返回 None，未模拟新增服务端口分配。
            if isinstance(refs, list) and len(refs) == 2:
                return ("10.0.0.1", 12345)
            return None

        _, engines, init_calls, _ = self._call(args, pg, ray_get_side_effect=ray_get_side_effect)

        # Head engine (index 0) should have get_node_ip/find_free_port called
        engines[0].get_node_ip.remote.assert_called_once()
        engines[0].find_free_port.remote.assert_called_once()

        # All 3 engines should receive the same dist_init_addr
        for _, kw in init_calls:
            assert kw["dist_init_addr"] == "10.0.0.1:12345"

    def test_multi_node_configured_addr_override(self):
        """When sglang_dist_init_addr is set and single replica, use it directly."""
        # 指定集群 rendezvous 地址仍需给 actor 分配服务端口；旧的 find_free_port 未调用断言不能代表当前初始化行为。
        args = _make_args(
            inference_num_gpus=24,
            inference_num_gpus_per_node=8,
            sglang_nnodes=3,
            sglang_dist_init_addr="192.168.1.1:9999",
        )
        pg = _make_pg(24)

        _, engines, init_calls, _ = self._call(args, pg)

        # Should NOT call get_node_ip/find_free_port
        engines[0].get_node_ip.remote.assert_not_called()
        engines[0].find_free_port.remote.assert_not_called()

        # All engines get the configured addr
        for _, kw in init_calls:
            assert kw["dist_init_addr"] == "192.168.1.1:9999"

    # -- Multi-node, multiple replicas --------------------------------------

    # 48 张卡按每副本 3 节点、每节点 8 卡分成两副本，合计两个 head 四个 worker，node_rank 在第二副本重启编号。
    def test_multi_node_multi_replica_topology(self):
        """2 replicas × 3 nodes × 8 GPUs = 48 total → 6 engines, 2 heads + 4 workers."""
        args = _make_args(
            inference_num_gpus=48,
            inference_num_gpus_per_node=8,
            sglang_nnodes=3,
        )
        pg = _make_pg(48)

        call_count = [0]

        def ray_get_side_effect(refs, **kw):
            # 每次成对引用增加计数，给不同副本不同 IP/端口；非成对引用返回 None，无法满足新增的单个端口引用读取。
            if isinstance(refs, list) and len(refs) == 2:
                call_count[0] += 1
                return (f"10.0.{call_count[0]}.1", 10000 + call_count[0])
            return None

        result, engines, init_calls, alive_workers = self._call(
            args, pg, ray_get_side_effect=ray_get_side_effect
        )

        assert len(engines) == 6
        assert len(result) == 2  # 2 heads
        assert len(alive_workers) == 4  # 4 workers

        # node_rank pattern: [0,1,2, 0,1,2]
        expected_node_ranks = [0, 1, 2, 0, 1, 2]
        for i, e in enumerate(engines):
            assert e._constructor_kwargs["node_rank"] == expected_node_ranks[i]

    # 每个副本内部共享地址、两个副本间使用不同地址，避免并到一个 TP 进程组；显式单地址在多副本场景让位于自动协商。
    def test_multi_node_multi_replica_per_replica_addr(self):
        """Each replica gets its own dist_init_addr."""
        args = _make_args(
            inference_num_gpus=48,
            inference_num_gpus_per_node=8,
            sglang_nnodes=3,
        )
        pg = _make_pg(48)

        call_count = [0]

        def ray_get_side_effect(refs, **kw):
            # 每次成对引用增加计数，给不同副本不同 IP/端口；非成对引用返回 None，无法满足新增的单个端口引用读取。
            if isinstance(refs, list) and len(refs) == 2:
                call_count[0] += 1
                return (f"10.0.{call_count[0]}.1", 10000 + call_count[0])
            return None

        _, engines, init_calls, _ = self._call(args, pg, ray_get_side_effect=ray_get_side_effect)

        # Negotiation called on engine[0] (replica 0 head) and engine[3] (replica 1 head)
        engines[0].get_node_ip.remote.assert_called_once()
        engines[3].get_node_ip.remote.assert_called_once()
        # Worker engines should NOT be used for negotiation
        for idx in [1, 2, 4, 5]:
            engines[idx].get_node_ip.remote.assert_not_called()

        # Replica 0 engines (0,1,2) get addr from first negotiation
        # Replica 1 engines (3,4,5) get addr from second negotiation
        for i in range(3):
            assert init_calls[i][1]["dist_init_addr"] == "10.0.1.1:10001"
        for i in range(3, 6):
            assert init_calls[i][1]["dist_init_addr"] == "10.0.2.1:10002"

    def test_multi_node_multi_replica_configured_addr_ignored(self):
        """With multiple replicas, configured addr is ignored (auto-negotiate each)."""
        # 48 卡、每节点 8 卡、每副本 3 节点产生两个 head 0/3，分别查询地址，不能让两个 replica 共用固定 rendezvous。
        args = _make_args(
            inference_num_gpus=48,
            inference_num_gpus_per_node=8,
            sglang_nnodes=3,
            sglang_dist_init_addr="192.168.1.1:9999",
        )
        pg = _make_pg(48)

        call_count = [0]

        def ray_get_side_effect(refs, **kw):
            # 每次成对引用增加计数，给不同副本不同 IP/端口；非成对引用返回 None，无法满足新增的单个端口引用读取。
            if isinstance(refs, list) and len(refs) == 2:
                call_count[0] += 1
                return (f"10.0.{call_count[0]}.1", 10000 + call_count[0])
            return None

        _, engines, init_calls, _ = self._call(args, pg, ray_get_side_effect=ray_get_side_effect)

        # Should auto-negotiate despite configured_addr, because num_replicas > 1
        engines[0].get_node_ip.remote.assert_called_once()
        engines[3].get_node_ip.remote.assert_called_once()


# ---------------------------------------------------------------------------
# tp_size / pp_size validation in SglEngine.init()
# ---------------------------------------------------------------------------


# SGL 这条接入路径要求 PP=1。本地 init 保留校验逻辑，替换 GPU 设备选择、底层 Engine 和读取模型宽度。
# 因此只验证已选 TP 参数与实际资源拓扑一致。
class TestSglEngineTpSizeValidation:
    """Test tp_size and pp_size assertions in SglEngine.init()."""

    def _make_engine(self, num_gpus_per_engine=8, node_rank=0, **args_overrides):
        # 构造真实纯 Python SglEngine 对象以测配置验证，网络和模型启动留到 _init_engine 补丁隔离。
        from torchspec.inference.engine.sgl_engine import SglEngine

        args = _make_args(**args_overrides)
        return SglEngine(
            args=args,
            rank=0,
            base_gpu_id=0,
            num_gpus_per_engine=num_gpus_per_engine,
            node_rank=node_rank,
        )

    def _init_engine(self, engine):
        """Call engine.init() with all heavy deps mocked out."""
        # 当前 helper 未传生产 _init_engine 要求的 pre_allocated_port；合法 TP 用例可能先因端口缺失失败，不能把它解释为 TP 校验错误。
        mock_sgl = MagicMock()
        mock_sgl.Engine.return_value = MagicMock(model_config=MagicMock(hidden_size=4096))
        with (
            patch.object(engine, "setup_gpu", return_value=0),
            patch("torchspec.inference.engine.sgl_engine.sgl", mock_sgl),
            patch(
                "torchspec.inference.engine.sgl_engine.get_default_eagle3_aux_layer_ids",
                return_value=[0, 1, 2],
            ),
            patch.object(engine, "_get_hidden_size_from_engine", return_value=4096),
        ):
            engine.init(mooncake_config=None)
        return mock_sgl

    def test_pp_size_must_be_1(self):
        """pp_size != 1 should raise AssertionError."""
        # SGL 当前路径只允许 PP=1，PP=2 应在调用底层 Engine 前被断言拒绝。
        engine = self._make_engine(sglang_pp_size=2)

        with pytest.raises(AssertionError, match="pp_size must be 1"):
            self._init_engine(engine)

    def test_tp_size_correct_single_node(self):
        """sglang_tp_size=8, nnodes=1, gpus_per_engine=8 → OK, tp_size=8 passed to sgl.Engine."""
        # 单节点 8 卡要求传给 SGL 的 tp_size=8、nnodes=1；当前 helper 缺预分配端口，可能先在端口断言处失败。
        engine = self._make_engine(
            num_gpus_per_engine=8,
            sglang_tp_size=8,
            sglang_nnodes=1,
        )
        mock_sgl = self._init_engine(engine)
        kwargs = mock_sgl.Engine.call_args[1]
        assert kwargs["tp_size"] == 8
        assert kwargs["nnodes"] == 1

    # 三节点每节点 8 卡的同一副本 TP=24；显式 TP=8 会在后面失败用例报出期望 24。
    def test_tp_size_correct_multi_node(self):
        """sglang_tp_size=24, nnodes=3, gpus_per_engine=8 → OK, tp_size=24 passed to sgl.Engine."""
        engine = self._make_engine(
            num_gpus_per_engine=8,
            sglang_tp_size=24,
            sglang_nnodes=3,
        )
        mock_sgl = self._init_engine(engine)
        kwargs = mock_sgl.Engine.call_args[1]
        assert kwargs["tp_size"] == 24
        assert kwargs["nnodes"] == 3

    def test_tp_size_wrong_single_node(self):
        """sglang_tp_size=4 with gpus_per_engine=8 → AssertionError."""
        # 声明 TP=4 却给单副本 8 卡，配置应拒绝以免资源数与通信组大小不一致。
        engine = self._make_engine(
            num_gpus_per_engine=8,
            sglang_tp_size=4,
            sglang_nnodes=1,
        )
        with pytest.raises(AssertionError, match="sglang_tp_size"):
            self._init_engine(engine)

    def test_tp_size_wrong_multi_node(self):
        """sglang_tp_size=8 with nnodes=3, gpus_per_engine=8 → should be 24."""
        # 每节点 8 卡跨 3 节点应是全局 TP=24，传 8 不能误解为合法的每节点 TP，错误需带 8 与 24。
        engine = self._make_engine(
            num_gpus_per_engine=8,
            sglang_tp_size=8,
            sglang_nnodes=3,
        )
        with pytest.raises(AssertionError, match="sglang_tp_size.*8.*must equal.*24"):
            self._init_engine(engine)

    # 没有显式 TP 时 factory/engine 按节点数与每节点卡数乘得 24，而非用单节点的 8。
    def test_tp_size_defaults_when_not_configured(self):
        """When sglang_tp_size is None, no assertion, tp_size = nnodes * gpus_per_engine."""
        engine = self._make_engine(
            num_gpus_per_engine=8,
            sglang_tp_size=None,
            sglang_nnodes=3,
        )
        mock_sgl = self._init_engine(engine)
        kwargs = mock_sgl.Engine.call_args[1]
        assert kwargs["tp_size"] == 24  # 3 * 8


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
