import importlib.util
import sys
import types
from argparse import Namespace
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

repo_root = Path(__file__).resolve().parents[1]
torchspec_pkg = sys.modules.get("torchspec")
if torchspec_pkg is None and importlib.util.find_spec("torch") is None:
    torchspec_pkg = types.ModuleType("torchspec")
    torchspec_pkg.__path__ = [str(repo_root / "torchspec")]
    torchspec_pkg.__package__ = "torchspec"
    sys.modules["torchspec"] = torchspec_pkg

ray_stub = types.ModuleType("ray")
ray_util_stub = types.ModuleType("ray.util")
ray_pg_stub = types.ModuleType("ray.util.placement_group")
ray_sched_stub = types.ModuleType("ray.util.scheduling_strategies")


# 将 Ray 远程装饰与 placement group 类型换成轻量本地对象。真实资源预订与 actor 启动均不发生。
# 替代 Ray 两种装饰器写法以导入生产资源规划代码，返回原类而非远程 actor 类型。
def _remote(*args, **_kwargs):
    if args and len(args) == 1 and callable(args[0]):
        return args[0]

    # 承接 @ray.remote(...) 形式，忽略资源参数仅保持类本身，测试不验证 Ray 实际调度。
    def _decorator(obj):
        return obj

    return _decorator


# 底层 PG 创建的最小占位返回 MagicMock；多数用例另外替换生产 _create_placement_group 控制探测结果。
def _placement_group(*_args, **_kwargs):
    return MagicMock(name="placement_group")


class _PlacementGroup:
    pass


class _PlacementGroupSchedulingStrategy:
    # 仅保存关键字供导入/检查，未向 Ray 提交 bundle 绑定，不提供真实节点选择能力。
    def __init__(self, **kwargs):
        self.kwargs = kwargs


class _NodeAffinitySchedulingStrategy:
    # 本地保存 affinity 参数以替代外部类型，不能据此验证 IP 节点存在或硬亲和调度完成。
    def __init__(self, **kwargs):
        self.kwargs = kwargs


ray_stub.remote = _remote
ray_stub.ObjectRef = object
ray_stub.util = ray_util_stub
ray_pg_stub.PlacementGroup = _PlacementGroup
ray_pg_stub.placement_group = _placement_group
ray_sched_stub.PlacementGroupSchedulingStrategy = _PlacementGroupSchedulingStrategy
ray_sched_stub.NodeAffinitySchedulingStrategy = _NodeAffinitySchedulingStrategy
sys.modules["ray"] = ray_stub
sys.modules["ray.util"] = ray_util_stub
sys.modules["ray.util.placement_group"] = ray_pg_stub
sys.modules["ray.util.scheduling_strategies"] = ray_sched_stub

train_group_stub = types.ModuleType("torchspec.ray.train_group")
train_group_stub.RayTrainGroup = object
sys.modules["torchspec.ray.train_group"] = train_group_stub

from torchspec.ray.placement_group import (  # noqa: E402
    _build_custom_bundles,
    _NodeConstraint,
    _sort_probed_bundle_infos,
    create_placement_groups,
)


# 以一组默认训练/推理节点与 GPU 计数构造配置，各用例改动自己的拓扑参数，检查纯资源规划。
# 从一训练节点两卡、两推理卡的基础配置覆盖目标字段，供真实 create_placement_groups 分支选择。
def _make_args(**overrides):
    defaults = dict(
        placement_strategy="training_first",
        colocate=False,
        training_num_nodes=1,
        training_num_gpus_per_node=2,
        inference_num_gpus=2,
        inference_num_gpus_per_node=2,
        training_node_ips=None,
        inference_node_ips=None,
        training_node_selectors=None,
        inference_node_selectors=None,
    )
    defaults.update(overrides)
    return Namespace(**defaults)


# 每张 GPU 对应一个 bundle。两份来自第一个节点、第三份来自第二个节点，附加节点 IP 的 0.001 资源约束。
# 三卡分到两节点形成 2+1 bundle，精确检查 GPU/CPU/IP 资源、空 selector 与节点组序号三列表对齐。
def test_custom_ip_bundles_add_node_resources():
    bundles, selectors, node_groups = _build_custom_bundles(
        "training",
        [_NodeConstraint(ip="10.0.0.1"), _NodeConstraint(ip="10.0.0.2")],
        total_gpus=3,
        gpus_per_node=2,
    )

    assert bundles == [
        {"GPU": 1, "CPU": 1, "node:10.0.0.1": 0.001},
        {"GPU": 1, "CPU": 1, "node:10.0.0.1": 0.001},
        {"GPU": 1, "CPU": 1, "node:10.0.0.2": 0.001},
    ]
    assert selectors == [{}, {}, {}]
    assert node_groups == [0, 0, 1]


# 按节点标签时 selectors 与每个 bundle 一一对应；训练和推理的逻辑节点分组仍保持 [0,0,1]。
# 改用标签条件仍生成三 bundle，并要求两个首节点 selector 与一个次节点 selector 对应，不误加 IP 资源。
def test_custom_label_bundles_add_bundle_label_selectors():
    bundles, selectors, node_groups = _build_custom_bundles(
        "inference",
        [
            _NodeConstraint(label_selector=(("torchspec/node", "infer-0"),)),
            _NodeConstraint(label_selector=(("torchspec/node", "infer-1"),)),
        ],
        total_gpus=3,
        gpus_per_node=2,
    )

    assert bundles == [
        {"GPU": 1, "CPU": 1},
        {"GPU": 1, "CPU": 1},
        {"GPU": 1, "CPU": 1},
    ]
    assert selectors == [
        {"torchspec/node": "infer-0"},
        {"torchspec/node": "infer-0"},
        {"torchspec/node": "infer-1"},
    ]
    assert node_groups == [0, 0, 1]


# 三卡且每节点两卡必须两份约束，只有一个 IP 时真实 _build_custom_bundles 在调度前报数量错误。
def test_custom_bundles_validate_node_count():
    with pytest.raises(ValueError, match="expected 2 node"):
        _build_custom_bundles(
            "training",
            [_NodeConstraint(ip="10.0.0.1")],
            total_gpus=3,
            gpus_per_node=2,
        )


# 先按用户给出的节点次序，再按同一节点的 GPU ID。不能依据 IP 字符串或异步探测返回顺序直接分配 rank。
# 伪探测结果交错两节点/不同 GPU，断言原 bundle 索引变为 [3,1,2,0]，保护逻辑 rank 映射。
def test_custom_bundle_sort_preserves_user_node_order_then_gpu_id():
    gpu_ids = [
        ("10.0.0.2", 7),
        ("10.0.0.1", 1),
        ("10.0.0.2", 0),
        ("10.0.0.1", 0),
    ]

    sorted_infos = _sort_probed_bundle_infos(gpu_ids, node_group_indices=[1, 0, 1, 0])

    assert [info[0] for info in sorted_infos] == [3, 1, 2, 0]


# 传了自定义节点约束但 strategy 未选 custom，以及约束条数与节点数不符，均应在等待 GPU 前明确拒绝。
# 默认策略叠加节点 IP，真实入口应在等待 GPU 前失败；mock 只隔离初始化与资源等待。
def test_create_placement_groups_requires_custom_strategy_for_custom_fields():
    args = _make_args(training_node_ips=["10.0.0.1"])

    with (
        patch("torchspec.ray.placement_group._ensure_ray_initialized"),
        patch("torchspec.ray.placement_group._wait_for_gpu_resources") as wait_for_gpus,
        pytest.raises(ValueError, match="placement_strategy=custom"),
    ):
        create_placement_groups(args)

    wait_for_gpus.assert_not_called()


# 配置两训练节点却给一个 IP，要求错误指明训练节点数，且等待函数未进入，避免无意义长等。
def test_create_placement_groups_validates_custom_constraints_before_waiting_for_gpus():
    args = _make_args(
        placement_strategy="custom",
        training_num_nodes=2,
        training_num_gpus_per_node=2,
        training_node_ips=["10.0.0.1"],
        inference_node_ips=["10.0.0.2"],
    )

    with (
        patch("torchspec.ray.placement_group._ensure_ray_initialized"),
        patch("torchspec.ray.placement_group._wait_for_gpu_resources") as wait_for_gpus,
        pytest.raises(ValueError, match="training custom placement expected 2 node"),
    ):
        create_placement_groups(args)

    wait_for_gpus.assert_not_called()


# 用预制四 bundle 探测结果执行真实角色切分，训练取前两、推理取后两；同时检查一次 PG 与节点约束序号。
def test_create_placement_groups_custom_unified_uses_role_node_order():
    args = _make_args(
        placement_strategy="custom",
        training_num_nodes=1,
        training_num_gpus_per_node=2,
        inference_num_gpus=2,
        inference_num_gpus_per_node=2,
        training_node_ips=["10.0.0.1"],
        inference_node_ips=["10.0.0.2"],
    )
    fake_pg = MagicMock(name="pg")

    with (
        patch("torchspec.ray.placement_group._ensure_ray_initialized"),
        patch("torchspec.ray.placement_group._wait_for_gpu_resources"),
        patch(
            "torchspec.ray.placement_group._create_placement_group",
            return_value=(fake_pg, [0, 1, 2, 3], [0, 1, 0, 1]),
        ) as create_pg,
    ):
        result = create_placement_groups(args)

    assert create_pg.call_count == 1
    kwargs = create_pg.call_args.kwargs
    assert kwargs["bundles"][0]["node:10.0.0.1"] == 0.001
    assert kwargs["bundles"][2]["node:10.0.0.2"] == 0.001
    # 统一 placement group 只创建一次，但训练与推理各用自己的 bundle 下标范围。两边局部 GPU 顺序可各从 0 开始。
    assert kwargs["node_group_indices"] == [0, 0, 1, 1]
    assert result["training"] == (fake_pg, [0, 1], [0, 1])
    assert result["inference"] == (fake_pg, [2, 3], [0, 1])


# 允许训练占两份 bundle、推理只保留空下标和空 GPU 列表，无需给 CPU 回放占用推理卡。
# 推理卡为0时不要求推理节点约束，训练仍占两 bundle；返回 inference 的 PG 句柄不代表有 GPU 配额。
def test_create_placement_groups_custom_unified_allows_zero_inference_gpus():
    args = _make_args(
        placement_strategy="custom",
        training_num_nodes=1,
        training_num_gpus_per_node=2,
        inference_num_gpus=0,
        inference_num_gpus_per_node=2,
        training_node_ips=["10.0.0.1"],
        inference_node_ips=None,
    )
    fake_pg = MagicMock(name="pg")

    with (
        patch("torchspec.ray.placement_group._ensure_ray_initialized"),
        patch("torchspec.ray.placement_group._wait_for_gpu_resources"),
        patch(
            "torchspec.ray.placement_group._create_placement_group",
            return_value=(fake_pg, [0, 1], [0, 1]),
        ) as create_pg,
    ):
        result = create_placement_groups(args)

    kwargs = create_pg.call_args.kwargs
    assert kwargs["bundles"] == [
        {"GPU": 1, "CPU": 1, "node:10.0.0.1": 0.001},
        {"GPU": 1, "CPU": 1, "node:10.0.0.1": 0.001},
    ]
    assert kwargs["node_group_indices"] == [0, 0]
    assert result["training"] == (fake_pg, [0, 1], [0, 1])
    assert result["inference"] == (fake_pg, [], [])


# colocate 两角色复用同一个训练拓扑和 GPU bundle 序列，负载大小不能按两套卡数叠加。
# 约束来自 inference 但每节点卡数按训练 4 计算，八卡形成两组四；两角色共享完全相同映射。
def test_custom_colocate_uses_training_topology_for_inference_constraints():
    args = _make_args(
        placement_strategy="custom",
        colocate=True,
        training_num_nodes=2,
        training_num_gpus_per_node=4,
        inference_num_gpus_per_node=8,
        training_node_ips=None,
        inference_node_ips=["10.0.0.1", "10.0.0.2"],
    )
    fake_pg = MagicMock(name="pg")

    with (
        patch("torchspec.ray.placement_group._ensure_ray_initialized"),
        patch("torchspec.ray.placement_group._wait_for_gpu_resources"),
        patch(
            "torchspec.ray.placement_group._create_placement_group",
            return_value=(fake_pg, list(range(8)), list(range(8))),
        ) as create_pg,
    ):
        result = create_placement_groups(args)

    kwargs = create_pg.call_args.kwargs
    assert len(kwargs["bundles"]) == 8
    assert kwargs["bundles"][0]["node:10.0.0.1"] == 0.001
    assert kwargs["bundles"][4]["node:10.0.0.2"] == 0.001
    assert kwargs["node_group_indices"] == [0, 0, 0, 0, 1, 1, 1, 1]
    assert result["training"] == (fake_pg, list(range(8)), list(range(8)))
    assert result["inference"] == (fake_pg, list(range(8)), list(range(8)))


# 仅推理则训练描述为空；下面逆向例验证训练独占时按训练 GPU 计数分配，不受双角色排序约定影响。
# roles 只有 inference，要求只等待两卡并返回 training 空列表；替身 PG 不启动实际推理模型。
def test_inference_only_placement_reserves_only_inference_gpus():
    args = _make_args(inference_num_gpus=2)
    fake_pg = MagicMock(name="pg")

    with (
        patch("torchspec.ray.placement_group._ensure_ray_initialized"),
        patch("torchspec.ray.placement_group._wait_for_gpu_resources") as wait_for_gpus,
        patch(
            "torchspec.ray.placement_group._create_placement_group",
            return_value=(fake_pg, [0, 1], [0, 1]),
        ) as create_pg,
    ):
        result = create_placement_groups(args, roles={"inference"})

    wait_for_gpus.assert_called_once_with(2)
    create_pg.assert_called_once_with(2, strategy="PACK", name="inference_pg")
    assert result["training"] == (fake_pg, [], [])
    assert result["inference"] == (fake_pg, [0, 1], [0, 1])


# offline 训练独占即使 inference_first/推理8卡也只申请训练两卡，检验单角色优先于双角色排序配置。
def test_training_only_placement_ignores_role_ordering_strategy():
    args = _make_args(
        inference_engine_type="offline",
        placement_strategy="inference_first",
        inference_num_gpus=8,
    )
    fake_pg = MagicMock(name="pg")

    with (
        patch("torchspec.ray.placement_group._ensure_ray_initialized"),
        patch("torchspec.ray.placement_group._wait_for_gpu_resources") as wait_for_gpus,
        patch(
            "torchspec.ray.placement_group._create_placement_group",
            return_value=(fake_pg, [0, 1], [0, 1]),
        ) as create_pg,
    ):
        result = create_placement_groups(args, roles={"training"})

    wait_for_gpus.assert_called_once_with(2)
    create_pg.assert_called_once_with(2, strategy="PACK", name="training_pg")
    assert result["training"] == (fake_pg, [0, 1], [0, 1])
    assert result["inference"] == (fake_pg, [], [])


# 单角色入口不能直接使用双角色 custom 策略，此分支必须报明确配置错误。
# 训练单角色带 custom 节点字段，要求明确不支持组合且未等 GPU，防止悄悄丢弃节点约束。
def test_single_role_placement_rejects_custom_strategy():
    args = _make_args(
        inference_engine_type="offline",
        placement_strategy="custom",
        training_node_ips=["10.0.0.1"],
    )

    with (
        patch("torchspec.ray.placement_group._ensure_ray_initialized"),
        patch("torchspec.ray.placement_group._wait_for_gpu_resources") as wait_for_gpus,
        pytest.raises(ValueError, match="only supported when training and inference"),
    ):
        create_placement_groups(args, roles={"training"})

    wait_for_gpus.assert_not_called()
