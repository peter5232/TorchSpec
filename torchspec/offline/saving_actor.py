# 中文导读：用“从队列取数据并写盘”替代训练消费者，证明生产与消费是通过协议解耦的。
# 这是 CPU actor；它从 Mooncake 拉取张量到 CPU，写完后移除存储中的临时对象。

"""Queue consumer that saves inference outputs instead of training on them."""

from __future__ import annotations

import dataclasses

import ray
import torch

from torchspec.offline.dataset import OfflineDataset
from torchspec.ray.ray_actor import RayActor
from torchspec.transfer.mooncake.eagle_store import EagleMooncakeStore


# 常驻磁盘消费者，拥有一个数据清单写者和独立 Mooncake 客户端。
@ray.remote(num_cpus=1, num_gpus=0)
class OfflineSavingActor:
    """Consume the normal training queues and persist their tensors."""

    # 打开已有输出目录，建立不贡献存储段、不启用 GPU direct 的 CPU 读取客户端。
    def __init__(self, output_dir, mooncake_config) -> None:
        # materialize先在driver创建输出目录再构造此actor，要求该路径对actor节点可见；
        # config副本关闭发送pool和GPU Direct，只保留从Mooncake下载的消费能力，不加载teacher或draft。
        self.dataset = OfflineDataset(output_dir)
        config = dataclasses.replace(
            mooncake_config,
            local_hostname=RayActor.get_node_ip(),
            global_segment_size=0,
            async_put_pool_size=0,
            enable_gpu_direct=False,
        )
        self.store = EagleMooncakeStore(config)
        self.store.setup(device=torch.device("cpu"))
        self.queues = {}

    # 保存训练/评估两个队列句柄，后续按 split 选择正确数据流。
    def set_queues(self, train_queue, eval_queue) -> None:
        # materialize传controller的第0组train/eval队列；这里只保存句柄，
        # 不会启动后台拉取线程，真正消费由后续save_from_queue RPC逐次触发。
        self.queues = {"train": train_queue, "eval": eval_queue}

    # 精确取 count 条并保存，返回新增文件数（重复 ID 不重复记数）。
    # PP 分层 manifest 当前不支持，提前拒绝以免误读不存在的基础 key 并漏删碎片。
    # 成功 get 后无论写盘是否成功都在 finally 释放 Mooncake 临时张量。
    def save_from_queue(self, split: str, count: int = 1) -> int:
        """Save exactly ``count`` items and return the number newly written."""
        # 拒绝条件是manifest存在而非pp_size>1；当前connector连PP=1也返回逐层manifest，
        # 所以错误文本里“设vllm_pp_size=1”的建议并不能绕过此条件，单纯切PP不会让基键实体出现。
        written = 0
        for _ in range(count):
            sample = self.queues[split].get()
            if not sample.data_id:
                raise ValueError("Offline saving requires TrainSample.data_id")
            if (sample.metadata or {}).get("vllm_pp_layer_manifest") is not None:
                # Under vLLM pipeline parallelism each stage writes its own
                # per-layer fragments and the base key is never written, so a
                # plain get() here would miss the data and then "clean up" a
                # key that does not exist while every fragment leaks.
                raise NotImplementedError(
                    "Offline saving does not support vLLM pipeline parallelism yet; "
                    f"sample {sample.data_id} carries a per-layer PP manifest. "
                    "Generate offline data with vllm_pp_size=1."
                )
            # TrainSample 是小描述符，不含 hidden 的大块字节；shapes/dtypes 告诉 get 如何分配接收张量。
            # 例如 "torch.bfloat16" 必须还原为 torch.bfloat16，不能当字符串参与字节尺寸计算。
            dtypes = {
                key: getattr(torch, value.replace("torch.", ""))
                if isinstance(value, str)
                else value
                for key, value in (sample.tensor_dtypes or {}).items()
            }
            output = self.store.get(
                key=sample.mooncake_key,
                shapes=sample.tensor_shapes,
                dtypes=dtypes,
                device=torch.device("cpu"),
            )
            # get 已正常返回才进入这个 finally；若 get 自己失败，下面的 remove 不会执行。
            # CPU 输出可能来自可复用接收缓冲，因此本轮 append 同步写完后才进行下一次 get。
            try:
                written += self.dataset.append(
                    split,
                    data_id=sample.data_id,
                    tensors=output.to_tensor_dict(),
                    packed_loss_mask=sample.packed_loss_mask,
                    metadata=sample.metadata,
                )
            # written 统计新增磁盘记录，不是拉取次数。已有 ID 返回 False 时仍清理本次发布的临时对象。
            finally:
                # 即使磁盘 append 抛错也会清理：队列消费+落盘不是可回滚事务，
                # 失败后不能指望原队列项还在；重新生成需要由外部重新提交源样本。
                self.store.remove_eagle3_tensors(
                    sample.mooncake_key,
                    has_last_hidden_states="last_hidden_states" in sample.tensor_shapes,
                    has_target="target" in sample.tensor_shapes,
                )
        return written

    # 报告磁盘索引中各 split 的总数，而非本次调用刚写入的数量。
    def counts(self) -> dict[str, int]:
        # 返回去重后的manifest计数；save_from_queue返回的是本次新增数，
        # materialize的processed则是本次已消费数，三者在续写重复ID时可能不同。
        return {split: self.dataset.count(split) for split in ("train", "eval")}

    # 关闭存储客户端，归还注册缓冲和相关资源。
    def close(self) -> None:
        # 仅关闭本actor的store，数据文件由append每次同步打开/关闭；
        # 此处不会清空队列或删除未消费的远端对象，生产者停机仍由materialize finally统一协调。
        self.store.close()
