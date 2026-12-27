"""Tests for the offline dataset, saver, and replay contract."""

from argparse import Namespace
from queue import Queue
from unittest.mock import MagicMock, patch

import pytest
import torch

from torchspec.offline.dataset import (
    OFFLINE_SCHEMA_VERSION,
    OfflineDataset,
)


# 构造回放/保存共用的小配置，overrides让测试只改路径或引擎策略；不访问示例target模型。
def _args(tmp_path, **overrides):
    values = {
        "offline_data_path": str(tmp_path),
        "target_model_path": "target/model",
        "target_model_backend": "sglang",
        "inference_engine_type": "sgl",
        "last_hidden_states_prenorm": False,
        "chat_template": "llama3",
        "max_seq_length": 128,
        "aux_hidden_states_layers": [1, 2, 3],
        "attention_backend": "sdpa",
        "sp_ulysses_size": 1,
        "sp_ring_size": 1,
        "ttt_length": 7,
    }
    values.update(overrides)
    return Namespace(**values)


# 构造 CPU [1,T] token、[1,T,6] 辅助隐藏状态、[1,T,2] 末层，target=None。
# 离线文件存的是教师特征，生成它们的真实模型不参与本例。
# CPU BF16辅助/末层特征与int64 ID构成真实张量载荷，None target用于检查可选字段省略。
def _tensors(seq_len=4):
    return {
        "input_ids": torch.arange(seq_len, dtype=torch.int64).unsqueeze(0),
        "hidden_states": torch.randn(1, seq_len, 6, dtype=torch.bfloat16),
        "last_hidden_states": torch.randn(1, seq_len, 2, dtype=torch.bfloat16),
        "target": None,
    }


# 在临时目录写 train/eval 各一行，分别为 T=4/3 与 RLE 掩码 2,2 / 1,2，后续用真实文件重新打开。
# 用真实OfflineDataset在临时根写train/eval各一份及manifest，后续回放测试从磁盘重开而非复用内存对象。
def _write_dataset(tmp_path):
    args = _args(tmp_path)
    writer = OfflineDataset(tmp_path, create=True, last_hidden_states_prenorm=False)
    writer.append(
        "train",
        data_id="train-1",
        tensors=_tensors(),
        packed_loss_mask="2,2",
        metadata={"source": "test"},
    )
    writer.append(
        "eval",
        data_id="eval-1",
        tensors=_tensors(3),
        packed_loss_mask="1,2",
    )
    return args, writer


# 重复 append 同一 split 的同一 ID 应返回 False，重开后仍只有一条。
# 单个根 manifest 记录两个 split，载荷字段不允许出现旧 input_ids_cpu 别名。
# 重复同split ID的append返回False，重开仍一条且schema/根manifest正确；载荷只保留标准input_ids字段。
def test_offline_dataset_round_trip_and_resume(tmp_path):
    _args_obj, writer = _write_dataset(tmp_path)

    assert writer.count("train") == 1
    assert not writer.append(
        "train",
        data_id="train-1",
        tensors=_tensors(),
        packed_loss_mask="2,2",
    )

    resumed = OfflineDataset(tmp_path)
    assert resumed.count("train") == 1
    assert resumed.metadata["version"] == OFFLINE_SCHEMA_VERSION
    assert (tmp_path / "manifest.jsonl").is_file()
    assert not (tmp_path / "train" / "manifest.jsonl").exists()
    record = resumed.load(resumed.rows("train")[0])
    assert record["data_id"] == "train-1"
    assert record["packed_loss_mask"] == "2,2"
    assert set(record) >= {"input_ids", "hidden_states", "last_hidden_states"}
    assert "input_ids_cpu" not in record


# DFlash 的示例允许没有 last_hidden_states/target。读取后确认必需的输入 ID 与辅助特征仍存在。
# 去掉末层后写真实数据，重读仍有ID与辅助特征、没有两个可选目标字段，覆盖DFlash最小载荷。
def test_offline_dataset_accepts_dflash_hidden_states_only(tmp_path):
    writer = OfflineDataset(tmp_path, create=True, last_hidden_states_prenorm=False)
    tensors = _tensors()
    tensors["last_hidden_states"] = None

    assert writer.append(
        "train",
        data_id="dflash-1",
        tensors=tensors,
        packed_loss_mask=None,
    )

    record = OfflineDataset(tmp_path).load("dflash-1")
    assert set(record) >= {"input_ids", "hidden_states"}
    assert "last_hidden_states" not in record
    assert "target" not in record


# 一个 ID 已在 train 使用就不能再落 eval，因为回放按 ID 寻址。载荷没有 hidden_states 同样报错。
# 分别破坏跨split身份唯一性与必需hidden字段，匹配不同错误，防止任何失败都被误当正确验证。
def test_offline_dataset_rejects_cross_split_ids_and_missing_tensors(tmp_path):
    _args_obj, writer = _write_dataset(tmp_path)

    with pytest.raises(ValueError, match="already exists in another split"):
        writer.append(
            "eval",
            data_id="train-1",
            tensors=_tensors(),
            packed_loss_mask="2,2",
        )

    with pytest.raises(ValueError, match="missing tensors"):
        writer.append(
            "train",
            data_id="broken",
            tensors={"input_ids": torch.ones(1, 2)},
            packed_loss_mask=None,
        )


# 替代实际 Mooncake put/flush，记录请求并用传入张量生成 shape/dtype 元数据。此替身没有传输、注册内存或等待进程。
class _FakeMooncakeStore:
    # 只保存PUT参数与flush次数，不实现注册内存或异步线程，隔离离线引擎到传输层的边界。
    def __init__(self):
        self.put_calls = []
        self.flush_count = 0

    # 从实际传入tensor生成shape/dtype，过滤None及控制参数，保证输出描述与生产回放发出的载荷一致。
    @staticmethod
    def _meta(kwargs):
        tensors = {
            key: value
            for key, value in kwargs.items()
            if key in ("input_ids", "hidden_states", "target", "last_hidden_states")
            and isinstance(value, torch.Tensor)
        }
        return {
            "shapes": {key: tuple(value.shape) for key, value in tensors.items()},
            "dtypes": {key: value.dtype for key, value in tensors.items()},
        }

    # 记录完整关键字后返回真实张量导出的元信息，供generate输出合同断言，不做网络写入。
    def put(self, **kwargs):
        self.put_calls.append(kwargs)
        return self._meta(kwargs)

    # 递增完成屏障调用数，验证引擎在返回前请求等待；无法证明真实异步PUT已对远端可见。
    def flush(self):
        self.flush_count += 1


# 直接装入真实 OfflineDataset 与 ID 索引，省略 Ray actor 初始化及日志。generate 仍走生产回放代码。
# 实例化真实OfflineReplayEngine后装入磁盘数据集/ID索引与伪store，省去actor初始化但保留generate逻辑。
def _make_replay_engine(tmp_path, args):
    from torchspec.inference.engine.offline_replay_engine import OfflineReplayEngine

    with patch("torchspec.inference.engine.offline_replay_engine.setup_file_logging"):
        engine = OfflineReplayEngine(args, rank=0)
    dataset = OfflineDataset(tmp_path)
    engine._dataset = dataset
    rows = dataset.rows("train") + dataset.rows("eval")
    engine._rows_by_id = {row["data_id"]: row for row in rows}
    engine._mooncake_store = _FakeMooncakeStore()
    return engine


# generate按train-1读取真实文件，输出key/mask/metadata/shapes与在线协议一致，并要求一次PUT和flush。
def test_replay_engine_returns_live_engine_contract(tmp_path):
    args, _writer = _write_dataset(tmp_path)
    engine = _make_replay_engine(tmp_path, args)

    outputs = engine.generate(data_id=["train-1"])

    assert len(outputs) == 1
    output = outputs[0]
    assert output["mooncake_key"]
    assert output["packed_loss_mask"] == "2,2"
    assert output["metadata"]["source"] == "test"
    assert output["tensor_shapes"]["input_ids"] == (1, 4)
    assert len(engine._mooncake_store.put_calls) == 1
    # 回放输出沿用 live 引擎的键、元数据和张量描述，并在返回前为本批调用 flush。只记录调用，不能验证跨进程可读。
    assert engine._mooncake_store.flush_count == 1


# 没有对应 manifest ID 时必须标出缺失项，不能误读相邻样本或重新推理补数据。
# 不存在ID必须KeyError并指出missing，不得回退相邻记录或悄悄启动teacher推理。
def test_replay_engine_rejects_unknown_data_id(tmp_path):
    args, _writer = _write_dataset(tmp_path)
    engine = _make_replay_engine(tmp_path, args)

    with pytest.raises(KeyError, match="missing"):
        engine.generate(data_id="missing")


# 真实保存 actor 方法接收本地队列的 TrainSample，fake store 返回 CPU 张量，fake dataset 记录 append，不写新文件。
# 断言 ID 保留，消费完成后请求删除数据键。
# 真实save_from_queue消费标准TrainSample，store/dataset为替身，断言append保持源ID且完成后请求删除远端键。
def test_saving_actor_consumes_normal_train_sample(tmp_path):
    from torchspec.offline.saving_actor import OfflineSavingActor
    from torchspec.training.data_fetcher import TrainSample

    actor_class = OfflineSavingActor.__ray_metadata__.modified_class
    actor = object.__new__(actor_class)
    actor.dataset = MagicMock()
    actor.dataset.append.return_value = True
    actor.store = MagicMock()
    actor.store.get.return_value.to_tensor_dict.return_value = _tensors()
    actor.queues = {"train": Queue()}
    actor.queues["train"].put(
        TrainSample(
            data_id="train-1",
            mooncake_key="key",
            tensor_shapes={"input_ids": (1, 4), "hidden_states": (1, 4, 6)},
            tensor_dtypes={"input_ids": "int64"},
            packed_loss_mask="2,2",
            metadata={"source": "test"},
        )
    )

    assert actor.save_from_queue("train") == 1
    assert actor.dataset.append.call_args.kwargs["data_id"] == "train-1"
    actor.store.remove_eagle3_tensors.assert_called_once()


# PP 元数据指向逐层 fragment，普通保存 actor 只会读取整份 base key。
# 因此遇到 PP 标志直接拒绝，并且不能先读或删除任何键。
# PP manifest不等于完整base载荷，真实保存actor在GET/remove前拒绝；检查失败路径没有破坏片段。
def test_saving_actor_rejects_vllm_pp_sample():
    """PP writes per-layer fragments, never the base key the actor reads."""
    from torchspec.offline.saving_actor import OfflineSavingActor
    from torchspec.training.data_fetcher import TrainSample

    actor_class = OfflineSavingActor.__ray_metadata__.modified_class
    actor = object.__new__(actor_class)
    actor.dataset = MagicMock()
    actor.store = MagicMock()
    actor.queues = {"train": Queue()}
    actor.queues["train"].put(
        TrainSample(
            data_id="train-1",
            mooncake_key="key",
            tensor_shapes={"input_ids": (1, 4), "hidden_states": (1, 4, 6)},
            tensor_dtypes={"input_ids": "int64"},
            metadata={
                "vllm_pp_complete": True,
                "vllm_pp_layer_manifest": [
                    {"layer_id": 4, "mooncake_key": "key_layer4", "role": "last_hidden_states"}
                ],
            },
        )
    )

    with pytest.raises(NotImplementedError, match="pipeline parallelism"):
        actor.save_from_queue("train")

    actor.store.get.assert_not_called()
    actor.store.remove_eagle3_tensors.assert_not_called()


# 用真实 manifest 生成队列项，只需要 data_id、长度和 offline_replay 标记。eval 的 input_ids 仍为空，之后由回放引擎补齐。
# 真实controller从磁盘manifest加载train/eval描述，eval保留原ID且无input_ids，供回放引擎按ID读取。
def test_controller_sources_manifest_ids_without_retokenizing(tmp_path):
    args, _writer = _write_dataset(tmp_path)
    args.inference_engine_type = "offline"
    args.per_dp_rank_batch_size = 1
    args.shuffle_dataset = False
    args.seed = 0

    from torchspec.controller.training_controller import AsyncTrainingController

    controller_class = AsyncTrainingController.__ray_metadata__.modified_class
    with patch("torchspec.controller.training_controller.Queue", side_effect=lambda: MagicMock()):
        controller = controller_class(args, dp_size=1)

    assert controller.load_dataset(args) == 1
    assert controller.load_eval_dataset(args) == 1
    assert controller._stored_dataset == [
        {"data_id": "train-1", "metadata": {"offline_replay": True}, "seq_len": 4}
    ]

    controller.submit_eval_chunk(0, 1)
    entry = controller.prompt_buffer.popleft()
    assert entry.data_id == "eval-1"
    assert entry.input_ids is None


# 替代对话数据读取，检查 train 使用原配置、eval 使用独立参数和 prompt_key，三条 eval 在 DP=2 中保留两条。
# 对话loader返回预制行，真实controller保留train args身份、为eval拷贝路径/prompt key，并把3条截成DP2的2条。
def test_controller_common_loader_handles_online_train_and_eval(tmp_path):
    from torchspec.controller.training_controller import AsyncTrainingController

    args = _args(
        tmp_path,
        train_data_path="train.jsonl",
        eval_data_path="eval.jsonl",
        eval_prompt_key="eval_prompt",
        per_dp_rank_batch_size=1,
    )
    controller_class = AsyncTrainingController.__ray_metadata__.modified_class
    with patch("torchspec.controller.training_controller.Queue", side_effect=lambda: MagicMock()):
        controller = controller_class(args, dp_size=2)

    train_rows = [{"data_id": "train-1"}]
    eval_rows = [{"data_id": f"eval-{i}"} for i in range(3)]
    with patch(
        "torchspec.data.dataset.load_conversation_dataset",
        side_effect=[train_rows, eval_rows],
    ) as load_conversation_dataset:
        assert controller.load_dataset(args) == 1
        assert controller.load_eval_dataset(args) == 2

    train_args = load_conversation_dataset.call_args_list[0].args[0]
    eval_args = load_conversation_dataset.call_args_list[1].args[0]
    assert train_args is args
    assert eval_args is not args
    assert eval_args.train_data_path == "eval.jsonl"
    assert eval_args.prompt_key == "eval_prompt"


# 抓住被派发的 TrainSample 对象，检查最初 ID 源样本身份仍完整，否则无法把序列定位到离线文件。
# 调用真实_dispatch_to_queues并捕获伪队列put参数，要求TrainSample身份不丢，后续离线写盘才能稳定寻址。
def test_controller_preserves_data_id_in_train_queue(tmp_path):
    from torchspec.controller.training_controller import AsyncTrainingController
    from torchspec.utils.types import InferenceOutput

    args, _writer = _write_dataset(tmp_path)
    args.per_dp_rank_batch_size = 1
    controller_class = AsyncTrainingController.__ray_metadata__.modified_class
    with patch("torchspec.controller.training_controller.Queue", side_effect=lambda: MagicMock()):
        controller = controller_class(args, dp_size=1)

    controller._dispatch_to_queues(
        [
            InferenceOutput(
                data_id="source-id",
                mooncake_key="key",
                tensor_shapes={},
                tensor_dtypes={},
            )
        ],
        controller.train_queues,
    )

    sample = controller.train_queues[0].put.call_args.args[0]
    assert sample.data_id == "source-id"


# Ray remote 由替身记录两个 actor 的资源声明，各 1 CPU、0 GPU。这里没有创建 Ray worker。
# 真实factory选择两回放actor，伪Ray链记录每个1CPU/0GPU，检查离线路径不无谓占推理GPU。
def test_factory_creates_cpu_replay_actors(tmp_path):
    args, _writer = _write_dataset(tmp_path)
    args.offline_num_engines = 2
    actor_class = MagicMock()
    actor_class.options.return_value.remote.side_effect = [MagicMock(), MagicMock()]

    with (
        patch("torchspec.inference.factory.ray.remote", return_value=actor_class),
        patch("torchspec.inference.factory.get_torchspec_env_vars", return_value={}),
    ):
        from torchspec.inference.factory import _prepare_offline_replay_engines

        engines, refs = _prepare_offline_replay_engines(args, MagicMock())

    assert len(engines) == 2
    assert len(refs) == 2
    for call in actor_class.options.call_args_list:
        assert call.kwargs["num_gpus"] == 0
        assert call.kwargs["num_cpus"] == 1


# 从真实 CLI 配置入口选 offline。检查固定 ID/掩码的数据路径覆盖了 defer_tokenization 与动态 mask 开关，
# last_hidden_states_prenorm 留为 None 以交由离线数据元信息确定。
# 真实load_config和flat转换接收offline CLI，要求路径/引擎数正确并关闭defer/dynamic mask，保留prenorm未决状态。
def test_offline_training_is_selected_by_engine_type(tmp_path):
    from torchspec.config.train_config import config_to_flat_args, load_config

    config = load_config(
        cli_args=[
            "inference.inference_engine_type=offline",
            f"inference.offline.data_path={tmp_path}",
            "inference.offline.num_engines=3",
            "dataset.defer_tokenization=true",
        ]
    )
    args = config_to_flat_args(config)

    assert args.inference_engine_type == "offline"
    assert args.offline_data_path == str(tmp_path)
    assert args.offline_num_engines == 3
    assert not hasattr(args, "offline_enabled")
    assert args.last_hidden_states_prenorm is None
    assert args.defer_tokenization is False
    assert args.dynamic_loss_mask is False


# 沿用在线路径的 ray.put 参数形状，但还没有 token 张量，因此 [None] 也封装成输入引用并转发。
# 真实准备函数把未加载ID的[None]交ray.put，与在线共用参数合同；替身只返回引用哨兵。
def test_inference_manager_uses_its_normal_input_path_for_offline(tmp_path):
    from torchspec.controller.inference_manager import AsyncInferenceManager
    from torchspec.utils.types import InferenceInput

    args = _args(tmp_path, inference_engine_type="offline", defer_tokenization=False)
    manager_class = AsyncInferenceManager.__ray_metadata__.modified_class
    manager = manager_class(
        args,
        controller=MagicMock(),
        inference_engines=[MagicMock()],
    )
    entry = InferenceInput(data_id="train-1")

    with patch(
        "torchspec.controller.inference_manager.ray.put", return_value="input-ref"
    ) as ray_put:
        inputs = manager._prepare_engine_inputs([entry])

    ray_put.assert_called_once_with([None])
    assert inputs["input_ids_ref"] == "input-ref"


# USP 训练期待按序列切片的预处理契约，此离线入口没有相应支持。配置加载时明确报错。
# offline与USP组合在配置入口抛明确错误，防止到训练侧才拿完整序列冒充预切分片。
def test_offline_rejects_usp(tmp_path):
    from torchspec.config.train_config import load_config

    with pytest.raises(ValueError, match="usp is not supported offline"):
        load_config(
            cli_args=[
                "inference.inference_engine_type=offline",
                f"inference.offline.data_path={tmp_path}",
                "training.attention_backend=usp",
            ]
        )


# 两个 float32 元素表示 8 字节。Host buffer 和 staging 替身只交付地址与长度，断言异步提交不附带 CUDA 等待事件。
# 真实_put_raw_tensors接CPU两float32元素，伪staging给地址/8字节，要求异步提交无CUDA等待事件。
def test_mooncake_put_accepts_cpu_replay_tensors_without_cuda_events():
    from torchspec.transfer.mooncake.eagle_store import EagleMooncakeStore

    store = object.__new__(EagleMooncakeStore)
    store._gpu_direct_available = False
    store._gpu_send_buffer = None
    buffer = MagicMock(ptr=123)
    store._host_buffer_pool = MagicMock()
    store._host_buffer_pool.get_buffer.return_value = buffer
    store._async_put_manager = MagicMock()
    store._stage_tensors_into_buffer = MagicMock(return_value=([123], [8]))

    store._put_raw_tensors(["key"], [torch.ones(2)])

    store._async_put_manager.submit.assert_called_once_with(["key"], [123], [8], 123)


# 模拟所在机器有可用 CUDA，但客户端显式在 CPU，真实 setup 不应创建流。Mooncake 原生客户端已替换。
# 系统有CUDA但setup指定CPU，真实store不应创建CUDA Stream；native客户端替代后仍调用真实close回收封装资源。
def test_mooncake_cpu_client_does_not_create_cuda_stream():
    from torchspec.config.mooncake_config import MooncakeConfig
    from torchspec.transfer.mooncake.store import MooncakeHiddenStateStore

    client = MagicMock()
    client.setup.return_value = 0
    client.batch_remove.__doc__ = "batch_remove(keys, force=False)"
    config = MooncakeConfig(async_put_pool_size=0, enable_gpu_direct=False)
    store = MooncakeHiddenStateStore(config)

    with (
        patch(
            "torchspec.transfer.mooncake.store.MooncakeDistributedStore",
            return_value=client,
        ),
        patch("torchspec.transfer.mooncake.store.torch.cuda.is_available", return_value=True),
        patch("torchspec.transfer.mooncake.store.torch.cuda.Stream") as cuda_stream,
    ):
        store.setup(device=torch.device("cpu"))

    cuda_stream.assert_not_called()
    store.close()
