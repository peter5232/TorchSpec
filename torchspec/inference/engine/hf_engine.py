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

# Hugging Face 后端的远程外壳：处理 actor 的 GPU 定位、日志和 ObjectRef，模型计算交给 HFRunner。
# 这条路径最接近常规 PyTorch 前向，适合先理解 teacher 数据如何变成训练样本。

"""
HF Ray actor engine for distributed deployment across multiple nodes.

This wraps HFRunner as a Ray actor with placement group support.

Accepts pre-tokenized input_ids and loss_mask from batch preprocessing.
"""

from typing import Any

import ray
import torch

from torchspec.inference.engine.base import InferenceEngine
from torchspec.ray.ray_actor import RayActor
from torchspec.utils.logging import logger, setup_file_logging


# 把普通 HFRunner 包装成 Ray 可部署对象；实例创建和真正加载权重分开。
class HFEngine(InferenceEngine, RayActor):
    """Ray actor wrapper for HFRunner with distributed deployment support.

    This allows HF engines to be deployed across multiple nodes using Ray
    placement groups.

    Accepts pre-tokenized input_ids and loss_mask instead of raw prompts.
    """

    # 保存 rank、GPU 基址及尚未初始化的 runner；日志按引擎组区分，构造阶段不加载权重。
    def __init__(
        self,
        args,
        rank: int,
        base_gpu_id: int | None = None,
        engine_group: int = 0,
    ):
        # factory._create_and_init_actors 把 rank 与物理 GPU 基址传入；rank 用于身份和日志，
        # 不直接代表 CUDA_VISIBLE_DEVICES 内的设备下标。
        self.args = args
        self.rank = rank
        self.base_gpu_id = base_gpu_id
        self._engine = None
        self._mooncake_config = None
        setup_file_logging("inference", self.rank, group=engine_group)

    # 先将物理 GPU 映射到 actor 可见设备，再检查 Mooncake 可达性并加载目标模型及捕获层配置。
    def init(self, mooncake_config=None) -> None:
        """Initialize the HFRunner on the allocated GPU.

        This is called after the Ray actor is scheduled on a node.

        Args:
            mooncake_config: MooncakeConfig object for distributed storage.
        """
        # 模型加载与 store.setup 在 HFRunner.from_pretrained 内同步完成，
        # 所以工厂等待这个 init 的 Ray ObjectRef，实际等到 runner 的整体 setup 结束。
        from torchspec.inference.engine.hf_runner import HFRunner

        if self.base_gpu_id is not None:
            local_gpu_id = self.setup_gpu(self.base_gpu_id)
            logger.info(
                f"HFEngine rank {self.rank}: base_gpu_id={self.base_gpu_id}, "
                f"using local GPU {local_gpu_id}"
            )

        self._mooncake_config = mooncake_config

        if mooncake_config is not None:
            from torchspec.transfer.mooncake.utils import (
                check_mooncake_master_available,
            )

            check_mooncake_master_available(
                mooncake_config.master_server_address, mooncake_config.metadata_server
            )

        # 这里调用 runner 的配置包装；max_seq_length/trust_remote_code 虽被保存到配置，
        # runner 的 _setup_target_model 当前只传模型路径和 dtype，不能据此声称已截断或透传信任开关。
        self._engine = HFRunner.from_pretrained(
            pretrained_model_name_or_path=self.args.target_model_path,
            max_seq_length=getattr(self.args, "max_seq_length", 8192),
            trust_remote_code=getattr(self.args, "trust_remote_code", True),
            aux_hidden_states_layers=getattr(self.args, "aux_hidden_states_layers", None),
            mooncake_config=mooncake_config,
        )

        logger.info(f"HFEngine rank {self.rank}: initialized from {self.args.target_model_path}")

    # 解引用输入张量列表，合并批次标识并交给 runner；packed loss mask 原样随样本传递。
    # 此实现没有使用文本、多模态和返回选项；实际输出由 runner 的完整 teacher 前向决定。
    def generate(
        self,
        data_id: str | list[str],
        input_ids_ref: ray.ObjectRef | list[torch.Tensor] | None = None,
        packed_loss_mask_list: list[str] | None = None,
        formatted_prompts: list[str] | None = None,
        return_last_hidden_states: bool = False,
        return_logits: bool = True,
        multimodal_inputs: list[dict] | None = None,
    ) -> list[dict[str, Any]]:
        """Generate training data from pre-tokenized inputs.

        Args:
            data_id: Data ID(s) for the batch.
            input_ids_ref: Ray ObjectRef or list of input_ids tensors.
            packed_loss_mask_list: List of packed loss_mask strings (e.g. "2,3,2,2,1").
            formatted_prompts: Unused (accepted for interface compatibility).
            return_last_hidden_states: Unused (accepted for interface compatibility).
            return_logits: Unused (accepted for interface compatibility).
            multimodal_inputs: Unused (accepted for interface compatibility).

        Returns:
            List of dicts with mooncake_key or tensors.
        """
        # InferenceManager 调用本 RPC 后按返回位置配对样本；ray.get 仅解开传入的 ObjectRef，
        # 不改变张量设备，真正搬到 CUDA 的动作在 HFRunner.generate。
        if self._engine is None:
            raise RuntimeError("HFEngine not initialized. Call init() first.")

        assert input_ids_ref is not None, "input_ids_ref must not be None"
        assert packed_loss_mask_list is not None, "packed_loss_mask_list must not be None"

        # 贯穿样本 local_000000｜InferenceManager 用 ray.put 放入变长列表，顶层引用通常已由 Ray 解开。
        # 找到 data_id 对应的下标 i，列表第 i 项是 int64[1,124]，同下标的监督段长是 "28,96"。
        # 文件首行经打乱后未必排在 i=0。推理一次可收 4 条，训练每卡取 1 条不改变这个上限。
        if isinstance(input_ids_ref, ray.ObjectRef):
            input_ids_list = ray.get(input_ids_ref)
        else:
            input_ids_list = input_ids_ref

        # ID 列表这里只被拼为日志标识，没有按 ID 查询或重排输入；mask 仍以相同 i 配对。
        # 所以调用方必须同时保持 ids_list 和 packed_loss_mask_list 的顺序、数量一致。
        if isinstance(data_id, list):
            batch_data_id = ",".join(data_id)
        else:
            batch_data_id = data_id

        logger.info(
            f"HFEngine rank {self.rank}: processing data_id={batch_data_id}, shapes: {[ids.shape for ids in input_ids_list]}"
        )

        # 例如 ids=[A的5个token,B的3个token]：runner 仍分别前向两次，返回顺序 A、B。
        # batch_data_id 用于标识调用，不是存储键；runner 每次 put 都另建 UUID。
        result = self._engine.generate(
            data_id=batch_data_id,
            input_ids_list=input_ids_list,
            packed_loss_mask_list=packed_loss_mask_list,
        )
        return result

    # 只判断 runner 是否已创建；timeout 在此实现中不触发额外探测。
    def health_check(self, timeout: float = 5.0) -> bool:
        """Check if the engine is healthy."""
        # _engine 在 from_pretrained 成功返回后才赋值；这个标志能区分首次初始化成功与否，
        # 但无法发现成功后才发生的 Mooncake 网络故障。
        return self._engine is not None

    # 先让 runner 回收存储和模型，再清空引用，使后续生成明确报未初始化。
    def shutdown(self) -> None:
        """Clean up resources."""
        # controller.loop 的停止流程会发送此 RPC；如果 runner.shutdown 抛错，
        # _engine=None 尚未执行，不能把 health_check 仍为 True 解释成关闭成功。
        if self._engine is not None:
            self._engine.shutdown()
            self._engine = None
        logger.info(f"HFEngine rank {self.rank}: shutdown complete")

    # 汇报 actor 的 rank、初始化标志和 GPU 基址，供编排层查看部署位置。
    def get_status(self) -> dict:
        """Get engine status."""
        # base_gpu_id 是工厂选定的物理位置，不是 runner 中当前 torch.cuda.current_device；
        # 返回值不会执行跨进程 GPU 探测。
        return {
            "rank": self.rank,
            "initialized": self._engine is not None,
            "base_gpu_id": self.base_gpu_id,
        }
