"""Tests for MooncakeDataFetcher and create_mooncake_dataloader."""

import queue
import time
from typing import Dict, List, Tuple
from unittest.mock import MagicMock

import pytest
import torch

from torchspec.data.utils import pack_loss_mask, serialize_packed_loss_mask
from torchspec.training.data_fetcher import (
    MooncakeDataFetcher,
    MooncakeDataset,
    TrainSample,
    _clone_fragment_before_receive_buffer_reuse,
    create_mooncake_dataloader,
)


# 用标准库线程队列模拟需要 put/get 和 None 哨兵的 Ray 队列契约，不覆盖 Ray 序列化、对象存储或多进程等待。
class MockRayQueue:
    """Mock Ray Queue using stdlib queue."""

    # 每用例建立独立线程队列替代 Ray Queue，不连接 actor 或对象存储；后续 None 保留真实结束协议。
    def __init__(self):
        self._q: queue.Queue = queue.Queue()

    # 把 TrainSample 或结束哨兵直接放入本地队列，供生产 Dataset 阻塞读取，不做序列化复制。
    def put(self, item):
        self._q.put(item)

    # 原样转发 block/timeout 给标准队列，保留缺料阻塞与超时异常形态，省去 Ray RPC。
    def get(self, block=True, timeout=None):
        return self._q.get(block=block, timeout=timeout)


class MockTargetOutput:
    """Wraps a dict of tensors with a to_tensor_dict() method, like Eagle3TargetOutput."""

    # 保存 store 替身产生的 tensor 字典，模拟生产 get 返回的输出容器接口。
    def __init__(self, tensors: Dict[str, torch.Tensor]):
        self._tensors = tensors

    # 返回浅拷贝字典但张量仍共享，允许测试真实 Dataset 决定何时补维/clone，容器不暗中深拷贝。
    def to_tensor_dict(self) -> Dict[str, torch.Tensor]:
        return dict(self._tensors)


# 接收区可在下一次 get 时覆写。用假 CUDA 张量区分 clone 前后身份，假 current_stream 记录一次同步。
# 这不执行实际异步复制，断言也只证明同步被调用一次，未直接比对 clone 和 synchronize 的调用顺序。
# 调用真实 clone helper，以带 is_cuda 的替身检查每张量 clone 及 stream synchronize；不执行 CUDA 复制。
def test_clone_fragment_synchronizes_cuda_before_receive_buffer_reuse(monkeypatch):
    clone_stream = MagicMock()
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device: clone_stream)

    class FakeTensor:
        is_cuda = True
        device = torch.device("cuda:0")

        # 名称标识原值或复制值，供返回结果断言识别 clone 是否发生；device/is_cuda 仅触发生产分支。
        def __init__(self, name):
            self.name = name

        # 返回新名称对象模拟独立存储，无法证明异步复制与外部 GPUDirect 写入的实际时序。
        def clone(self):
            return FakeTensor(f"{self.name}-clone")

    cloned = _clone_fragment_before_receive_buffer_reuse(
        {"hidden_states": FakeTensor("hs"), "input_ids": FakeTensor("ids")}
    )

    assert cloned["hidden_states"].name == "hs-clone"
    assert cloned["input_ids"].name == "ids-clone"
    clone_stream.synchronize.assert_called_once_with()


# 用内存字典替代传输客户端；没提前写入的键会按 shape/dtype 合成张量。
# 因此普通取数测试可核对批形状和 get 数量，但不能验证真实键不存在时的行为。
class MockMooncakeStore:
    """Mock mooncake store that stores tensors or returns random ones."""

    # 建立独立内存载荷及调用计数/时间列表，latency 用来让同步读取发生可见等待，不是网络性能模型。
    def __init__(self, latency: float = 0.0):
        self._data: Dict[str, Dict[str, torch.Tensor]] = {}
        self._key_counter = 0
        self.latency = latency
        self.call_count = 0
        self.call_times: List[float] = []

    # 生成递增 mc_ 键并保存原 tensor 引用，供测试构造先写入后描述的数据流，不模拟远端 PUT。
    def put(self, tensors: Dict[str, torch.Tensor]) -> str:
        """Store tensors and return a generated key."""
        key = f"mc_{self._key_counter}"
        self._key_counter += 1
        self._data[key] = tensors
        return key

    # 指定键写入用于 PP/USP 分片用例，使生产 Dataset 的 key 派生能命中可预测常数张量。
    def put_tensors(self, key: str, tensors: Dict[str, torch.Tensor]):
        """Store tensors with a provided key."""
        self._data[key] = tensors

    # 整数 dtype 用 randint，浮点用 randn，避免合成 token 时错误调用浮点随机工厂；形状由生产 GET 参数提供。
    def _create_random_tensor(
        self, shape: Tuple[int, ...], dtype: torch.dtype, device: torch.device
    ) -> torch.Tensor:
        """Create a random tensor, handling both float and integer dtypes."""
        if dtype in (torch.long, torch.int, torch.int32, torch.int64, torch.int16, torch.int8):
            return torch.randint(0, 100, shape, dtype=dtype, device=device)
        return torch.randn(shape, dtype=dtype, device=device)

    # 计数后读取预置数据或按 shapes 合成，因此未知键不会报错；只有显式预置片段用例才能断言具体内容。
    def get(
        self,
        key: str,
        shapes: Dict[str, Tuple[int, ...]],
        dtypes: Dict[str, torch.dtype],
        device: torch.device,
    ) -> "MockTargetOutput":
        self.call_count += 1
        self.call_times.append(time.time())
        if self.latency > 0:
            time.sleep(self.latency)

        if key in self._data:
            tensors = {k: v.to(device) for k, v in self._data[key].items()}
            return MockTargetOutput(tensors)

        tensors = {
            name: self._create_random_tensor(shape, dtypes.get(name, torch.float32), device)
            for name, shape in shapes.items()
        }
        return MockTargetOutput(tensors)

    # 删除字典登记模拟消费后回收；附加 tensor 标志未参与替身行为，不覆盖真实 store 分键删除。
    def remove_eagle3_tensors(
        self, key: str, has_last_hidden_states: bool = False, has_target: bool = True
    ):
        """Remove tensors from store (no-op for mock)."""
        # 这个替身的删除只清理进程内登记的键，不模拟真实存储的硬钉住、延迟回收或跨进程可见性。
        self._data.pop(key, None)


# 样本已有一维 batch 包装 [1,T]，再 stack 成 [B,1,T]。这是本文件的简化 collator，避免把这些断言当作生产 padding 布局。
# 测试用 stack 保留 Dataset 已补出的单例维，结果 [B,1,T] 与生产 padding collator 的布局不同。
def simple_collator(samples: List[Dict]) -> Dict[str, torch.Tensor]:
    """Stack samples into batched tensors."""
    keys = samples[0].keys()
    return {k: torch.stack([s[k] for s in samples]) for k in keys}


# 队列中放 TrainSample 描述而非 payload；两个字段各是长度 128 的整数序列，由存储替身在取数时提供。
# 固定 128 长度的 input_ids/labels 描述供普通取数用例复用；没有载荷 PUT，由替身 GET 合成 CPU 张量。
def make_sample(idx: int) -> TrainSample:
    return TrainSample(
        mooncake_key=f"sample_{idx}",
        tensor_shapes={"input_ids": (128,), "labels": (128,)},
        tensor_dtypes={"input_ids": torch.long, "labels": torch.long},
    )


class TestMooncakeDataset:
    # 队列三描述加 None，真实 Dataset 应产生三条 [1,128] 且 GET 三次，验证补 batch 维和逐条消费。
    def test_iterates_samples(self):
        ray_queue = MockRayQueue()
        store = MockMooncakeStore()
        device = torch.device("cpu")

        for i in range(3):
            ray_queue.put(make_sample(i))
        ray_queue.put(None)

        dataset = MooncakeDataset(ray_queue, store, device, prefetch_factor=2)
        samples = list(dataset)

        assert len(samples) == 3
        assert store.call_count == 3
        for s in samples:
            assert "input_ids" in s
            assert "labels" in s
            assert s["input_ids"].shape == (1, 128)

    # 先入一个样本，再入 None。迭代器应恰好产出一个样本后终止，哨兵不被当作待获取的键。
    # 一条描述后 None 应只产一项，保护 sentinel 不被访问 mooncake_key 或当作普通样本。
    def test_stops_on_none_sentinel(self):
        ray_queue = MockRayQueue()
        store = MockMooncakeStore()
        device = torch.device("cpu")

        ray_queue.put(make_sample(0))
        ray_queue.put(None)

        dataset = MooncakeDataset(ray_queue, store, device, prefetch_factor=2)
        samples = list(dataset)

        assert len(samples) == 1

    # 用常数 2、8、12 区别各层的 BF16 [3,2] 数据，模拟 PP 分别发布逐层片段后的 manifest。
    # 三片常数层经真实 manifest 装配，辅助层2/8按末维拼接、层12独立作末层；CPU store 替身不覆盖跨stage提交。
    def test_vllm_pp_manifest_reassembles_layers_after_commit(self):
        ray_queue = MockRayQueue()
        store = MockMooncakeStore()
        input_ids = torch.tensor([10, 20, 30])
        layer_2 = torch.full((3, 2), 2, dtype=torch.bfloat16)
        layer_8 = torch.full((3, 2), 8, dtype=torch.bfloat16)
        layer_12 = torch.full((3, 2), 12, dtype=torch.bfloat16)
        for layer_id, hidden_states in (
            (2, layer_2),
            (8, layer_8),
            (12, layer_12),
        ):
            store.put_tensors(
                f"sample_layer{layer_id}",
                {
                    "hidden_states": hidden_states,
                    "input_ids": input_ids,
                },
            )

        ray_queue.put(
            TrainSample(
                mooncake_key="sample",
                tensor_shapes={
                    "hidden_states": (3, 4),
                    "input_ids": (3,),
                    "last_hidden_states": (3, 2),
                },
                tensor_dtypes={
                    "hidden_states": torch.bfloat16,
                    "input_ids": torch.int64,
                    "last_hidden_states": torch.bfloat16,
                },
                metadata={
                    "vllm_pp_complete": True,
                    "vllm_pp_layer_manifest": [
                        {
                            "layer_id": 2,
                            "mooncake_key": "sample_layer2",
                            "role": "hidden_states",
                        },
                        {
                            "layer_id": 8,
                            "mooncake_key": "sample_layer8",
                            "role": "hidden_states",
                        },
                        {
                            "layer_id": 12,
                            "mooncake_key": "sample_layer12",
                            "role": "last_hidden_states",
                        },
                    ],
                },
            )
        )
        ray_queue.put(None)

        dataset = MooncakeDataset(ray_queue, store, torch.device("cpu"))
        samples = list(dataset)

        assert len(samples) == 1
        sample = samples[0]
        # 辅助特征沿最后一维拼成 [3,4]，末层 [3,2] 独立保存，input_ids 沿用原三项。
        # 每片 get 一次。已提交由预构造元数据给出，没有等待真实跨 stage commit。
        assert torch.equal(sample["hidden_states"][0], torch.cat([layer_2, layer_8], dim=-1))
        assert torch.equal(sample["last_hidden_states"][0], layer_12)
        assert torch.equal(sample["input_ids"][0], input_ids)
        assert store.call_count == 3

    # 没有完成位的逻辑样本不可读，即使已有 base key 文本与 shape，也不应当作普通完整样本。
    # 完成位 False 配空 manifest，真实 _load_from_mooncake 必须在 GET 之前拒绝，防止读取未发布完整样本。
    def test_vllm_pp_manifest_rejects_uncommitted_sample(self):
        dataset = MooncakeDataset(
            MockRayQueue(),
            MockMooncakeStore(),
            torch.device("cpu"),
        )
        sample = TrainSample(
            mooncake_key="sample",
            tensor_shapes={
                "hidden_states": (3, 2),
                "input_ids": (3,),
                "last_hidden_states": (3, 2),
            },
            metadata={
                "vllm_pp_complete": False,
                "vllm_pp_layer_manifest": [],
            },
        )

        with pytest.raises(RuntimeError, match="Incomplete vLLM PP sample"):
            dataset._load_from_mooncake(sample)

    # 三份 mask 有效数2/6/0、阈值4，要求仍产三项且仅中间有监督，保护各 rank 同步窗口计数。
    def test_subthreshold_samples_neutralized_not_dropped(self):
        """Empty / sub-min_loss_tokens samples are kept as zero-mask micro-batches,
        not dropped — a per-rank drop would desync FSDP collectives."""

        # 通过生产 pack+serialize 把 CPU mask 变成队列元数据，确保中和测试也经过真实解包协议。
        def packed(mask):
            return serialize_packed_loss_mask(pack_loss_mask(mask))

        ray_queue = MockRayQueue()
        store = MockMooncakeStore()
        masks = {
            "sub": torch.tensor([0, 0, 1, 1, 0, 0, 0, 0], dtype=torch.long),  # sum 2 < 4
            "valid": torch.tensor([0, 0, 1, 1, 1, 1, 1, 1], dtype=torch.long),  # sum 6
            "empty": torch.zeros(8, dtype=torch.long),  # sum 0
        }
        for key, mask in masks.items():
            ray_queue.put(
                TrainSample(
                    mooncake_key=key,
                    tensor_shapes={"input_ids": (8,)},
                    tensor_dtypes={"input_ids": torch.long},
                    packed_loss_mask=packed(mask),
                )
            )
        ray_queue.put(None)

        dataset = MooncakeDataset(ray_queue, store, torch.device("cpu"), min_loss_tokens=4)
        samples = list(dataset)

        # 同一个 batch 的各 rank 必须走相同步数。掩码 sum=2 与 0 均低于 4，清零后仍各产一条，sum=6 的样本仍参与监督。
        # 这里检查数据层保留计数，真实 FSDP collective 或反向梯度未执行。
        # Count preserved (lockstep): every dispatched sample yields one micro-batch.
        assert len(samples) == 3
        sub, valid, empty = samples
        assert not sub["loss_mask"].any()
        assert valid["loss_mask"].any()
        assert not empty["loss_mask"].any()

    # 依次模拟 SP0/1，前片全prompt而全局仍有response；两片都返回且未被中和，决策必须依据全局 packed mask。
    def test_usp_sharded_keeps_local_zero_loss_shard_when_global_loss_exists(self):
        """A local all-zero USP shard must not be skipped independently.

        With SP=2, the first rank can own only prompt tokens while the second
        rank owns loss-bearing response tokens.  If rank 0 skips locally and
        rank 1 trains, subsequent USP collectives are ordered differently.
        """
        full_loss_mask = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.long)
        packed_loss_mask = serialize_packed_loss_mask(pack_loss_mask(full_loss_mask))
        sample = TrainSample(
            mooncake_key="sample",
            tensor_shapes={
                "input_ids": (1, 8),
                "hidden_states": (1, 8, 2),
                "target": (1, 8, 2),
            },
            tensor_dtypes={
                "input_ids": torch.long,
                "hidden_states": torch.bfloat16,
                "target": torch.bfloat16,
            },
            packed_loss_mask=packed_loss_mask,
            metadata={"usp_sharded": True},
        )

        outputs = []
        for sp_rank in (0, 1):
            ray_queue = MockRayQueue()
            ray_queue.put(sample)
            ray_queue.put(None)

            store = MockMooncakeStore()
            store.put_tensors(
                f"sample_usp{sp_rank}",
                {
                    "input_ids": torch.arange(sp_rank * 4, sp_rank * 4 + 4).view(1, 4),
                    "hidden_states": torch.zeros(1, 4, 2, dtype=torch.bfloat16),
                    "target": torch.zeros(1, 4, 2, dtype=torch.bfloat16),
                },
            )

            dataset = MooncakeDataset(
                ray_queue,
                store,
                torch.device("cpu"),
                usp_enabled=True,
                ttt_length=0,
            )
            dataset._sp_world_size = 2
            dataset._sp_rank = sp_rank
            dataset._sp_ring_size = 1

            tensors, skipped = dataset._usp_get_sharded_item(neutralized_count=0)
            outputs.append((tensors, skipped))

        # 完整掩码前四项全 0、后四项全 1。测试依次构造两个 SP rank 的本地 shard，断言两边都不跳过，
        # 即只保留提示词的一侧也进同一个训练 step。无进程组，因此不直接验证通信顺序。
        rank0_tensors, rank0_skipped = outputs[0]
        rank1_tensors, rank1_skipped = outputs[1]

        assert rank0_tensors is not None
        assert rank1_tensors is not None
        assert rank0_skipped == 0
        assert rank1_skipped == 0
        assert not rank0_tensors["loss_mask"].any()
        assert rank1_tensors["loss_mask"].any()


# 检验默认每批 1 条、显式 4 条同批、以及 batch_size=2 时末批只一条仍会交给调用者。
class TestCreateMooncakeDataloader:
    # 真实 DataLoader 包装四条输入，默认产四个 [1,1,128] 测试批，第二个单例维来自简化 collator。
    def test_default_batch_size_is_one(self):
        """Default batch_size=1 yields one sample at a time."""
        ray_queue = MockRayQueue()
        store = MockMooncakeStore()
        device = torch.device("cpu")

        for i in range(4):
            ray_queue.put(make_sample(i))
        ray_queue.put(None)

        dataloader = create_mooncake_dataloader(
            ray_queue=ray_queue,
            mooncake_store=store,
            collator=simple_collator,
            device=device,
            prefetch_factor=2,
        )

        batches = list(dataloader)
        assert len(batches) == 4
        for batch in batches:
            assert batch["input_ids"].shape == (1, 1, 128)
            assert batch["labels"].shape == (1, 1, 128)

    # 显式 batch=4 将四条合为一个 [4,1,128]，检查工厂传参，不测试变长 padding。
    def test_batch_size_batches_samples_together(self):
        """batch_size > 1 batches multiple samples together (with padding)."""
        ray_queue = MockRayQueue()
        store = MockMooncakeStore()
        device = torch.device("cpu")

        for i in range(4):
            ray_queue.put(make_sample(i))
        ray_queue.put(None)

        dataloader = create_mooncake_dataloader(
            ray_queue=ray_queue,
            mooncake_store=store,
            collator=simple_collator,
            device=device,
            batch_size=4,
        )

        batches = list(dataloader)
        assert len(batches) == 1
        assert batches[0]["input_ids"].shape == (4, 1, 128)
        assert batches[0]["labels"].shape == (4, 1, 128)

    # 三条输入、batch=2 产2+1两批，验证 DataLoader 没启用 drop_last；不意味着训练窗口可任意短缺。
    def test_handles_incomplete_final_batch(self):
        """Incomplete final batch still yields remaining samples."""
        ray_queue = MockRayQueue()
        store = MockMooncakeStore()
        device = torch.device("cpu")

        for i in range(3):
            ray_queue.put(make_sample(i))
        ray_queue.put(None)

        dataloader = create_mooncake_dataloader(
            ray_queue=ray_queue,
            mooncake_store=store,
            collator=simple_collator,
            device=device,
            batch_size=2,
        )

        batches = list(dataloader)
        assert len(batches) == 2
        assert batches[0]["input_ids"].shape == (2, 1, 128)
        assert batches[1]["input_ids"].shape == (1, 1, 128)


# 验证包装器把 batch_size 交给真实 dataloader，分别统计三个单样本批和一批四个样本。
class TestMooncakeDataFetcher:
    # 经过真实 Fetcher→DataLoader→Dataset，三条默认产三批，同时公开 batch_size 保持1。
    def test_default_batch_size_one(self):
        """Default batch_size=1 yields one sample at a time."""
        ray_queue = MockRayQueue()
        store = MockMooncakeStore()
        device = torch.device("cpu")

        for i in range(3):
            ray_queue.put(make_sample(i))
        ray_queue.put(None)

        fetcher = MooncakeDataFetcher(
            queue=ray_queue,
            mooncake_store=store,
            collator=simple_collator,
            device=device,
        )

        batches = list(fetcher)
        assert len(batches) == 3
        assert fetcher.batch_size == 1

    # 四条输入显式 batch=4，断言一个批及属性值4，检查包装层没有吞掉调用方 batch 参数。
    def test_batch_size_parameter(self):
        """batch_size parameter controls batching (= per_dp_rank_batch_size)."""
        ray_queue = MockRayQueue()
        store = MockMooncakeStore()
        device = torch.device("cpu")

        for i in range(4):
            ray_queue.put(make_sample(i))
        ray_queue.put(None)

        fetcher = MooncakeDataFetcher(
            queue=ray_queue,
            mooncake_store=store,
            collator=simple_collator,
            device=device,
            batch_size=4,
        )

        batches = list(fetcher)
        assert len(batches) == 1
        assert fetcher.batch_size == 4


# 逐批请求到哨兵结束，对照 get 次数与样本数。一部分模拟延时用于触发等待路径，不用作性能指标。
class TestSynchronousFetching:
    # 每次 GET 人为延迟10ms，四条应完整产出且调用四次；未使用时间阈值断言，因此不是预取吞吐基准。
    def test_fetches_samples_synchronously(self):
        """Verify samples are fetched one at a time synchronously."""
        ray_queue = MockRayQueue()
        num_samples = 4
        store = MockMooncakeStore(latency=0.01)
        device = torch.device("cpu")

        for i in range(num_samples):
            ray_queue.put(make_sample(i))
        ray_queue.put(None)

        dataloader = create_mooncake_dataloader(
            ray_queue=ray_queue,
            mooncake_store=store,
            collator=simple_collator,
            device=device,
            prefetch_factor=4,
        )

        batch_count = 0
        for batch in dataloader:
            batch_count += 1

        assert batch_count == num_samples
        assert store.call_count == num_samples


# 用本地循环缓存 eval 迭代器的前 N 条。既核对取 3 条的字段，也核对先消费 2 再消费 3 后累计 5。
# 此处重建取数循环，未调用 trainer 的实际缓存方法或落盘协议。
class TestCacheEvalSamples:
    """Tests that cache_eval_samples drains individual samples into a flat cache."""

    # 真实 Fetcher 配本地缓存循环取前三条，检查每项字段保留；没有调用 Trainer.cache_eval_samples 本体。
    def test_cache_eval_samples_drains_count(self):
        """Drain 3 samples in one call, verify _eval_cache has 3 entries."""
        import itertools

        ray_queue = MockRayQueue()
        store = MockMooncakeStore()
        device = torch.device("cpu")

        for i in range(3):
            ray_queue.put(make_sample(i))
        ray_queue.put(None)

        fetcher = MooncakeDataFetcher(
            queue=ray_queue,
            mooncake_store=store,
            collator=simple_collator,
            device=device,
            batch_size=1,
        )

        eval_cache: list[dict] = []

        # islice 限制本轮消费并把 tensor 转CPU追加本地列表，返回累计量；这是测试重写逻辑，不是生产缓存替身回调。
        def cache_eval_samples(count):
            for sample in itertools.islice(fetcher, count):
                cpu_sample = {
                    k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in sample.items()
                }
                eval_cache.append(cpu_sample)
            return len(eval_cache)

        assert cache_eval_samples(3) == 3
        assert len(eval_cache) == 3

        for sample in eval_cache:
            assert "input_ids" in sample
            assert "labels" in sample

    # 同一 Fetcher 先取2再取3，累计应为5，验证底层队列继续消费而非重新从头；未测试持久化。
    def test_cache_eval_samples_incremental(self):
        """Drain samples incrementally across multiple calls."""
        import itertools

        ray_queue = MockRayQueue()
        store = MockMooncakeStore()
        device = torch.device("cpu")

        for i in range(5):
            ray_queue.put(make_sample(i))
        ray_queue.put(None)

        fetcher = MooncakeDataFetcher(
            queue=ray_queue,
            mooncake_store=store,
            collator=simple_collator,
            device=device,
            batch_size=1,
        )

        eval_cache: list[dict] = []

        # 重复建立有限 islice 但共用队列与列表，第二次返回总数5而非新增3，呼应训练缓存接口计数语义。
        def cache_eval_samples(count):
            for sample in itertools.islice(fetcher, count):
                cpu_sample = {
                    k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in sample.items()
                }
                eval_cache.append(cpu_sample)
            return len(eval_cache)

        assert cache_eval_samples(2) == 2
        assert cache_eval_samples(3) == 5
        assert len(eval_cache) == 5
